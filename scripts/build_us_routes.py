"""Build US long-haul route instances from public data.

    python scripts/build_us_routes.py --n 60          # writes data/us_routes.json

Pipeline (one route = origin + n deliveries, like the Alcaraz routes):
  1. Lanes: FAF5.7.1 truck flows (BTS/ORNL), 2024 tons between domestic FAF zones
     (metro CFS areas and "rest of state" remainders; Alaska and Hawaii excluded).
     The final destination is drawn from long-haul lanes (>= 500 mi distance band),
     weighted by tons (clipped at the 99th percentile, because a few modelled lanes
     look implausibly large). Intermediate drops are zones that receive truck freight
     from the origin and lie on the way (great-circle detour <= 15%).
  2. Stop locations: area-weighted centroids of the 2017 CFS area / FAF zone polygons.
  3. Roads: OSRM (OpenStreetMap data) driving routes for each leg. Road 0 is the
     fastest route; road 1 is an OSRM alternative, or a route forced through an
     offset via-point, kept if it is at most 30% longer and mostly distinct.
     Responses are cached in data/raw/osrm_cache/ (the public demo server is used
     at <= 1 request/s).
  4. Decision points: NTAD Truck Stop Parking (FHWA, public rest areas) within 2 km
     of the route. Gaps longer than --max-gap km get evenly spaced "assumed" stops
     (private truck stops are not in NTAD).
  5. Segment attributes: truck speed = min(0.92 * OSRM car speed, 100 km/h);
     road risk = 1.0 on interstates, 1.6 elsewhere (km-weighted); lighting is still
     synthetic (lit near the metro endpoints, otherwise random), until OSM lit=* is added.

Time windows, departure and service times are not stored: they are sampled by
truckrl.instance.us_route_instance(), the same way as for synthetic instances.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
FAF_CSV = RAW / "faf5" / "flows" / "FAF5.7.1_2018-2024.csv"
FAF_META = RAW / "faf5" / "FAF5_metadata.xlsx"
ZONES_SHP = RAW / "faf5" / "zones" / "2017_CFS_Metro_Areas_with_FAF"
PARKING = RAW / "truck_parking" / "ntad_truck_stop_parking.geojson"
OD_CACHE = RAW / "faf5" / "truck_od_2024_metro.csv"
OSRM = "https://router.project-osrm.org/route/v1/driving/"
UA = "truckrl-research/0.1 (course project)"
R_EARTH = 6371.0


# ---------------------------------------------------------------- geometry
def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * R_EARTH * np.arcsin(np.sqrt(np.minimum(a, 1.0)))


def polygon_centroid(points, parts) -> tuple[float, float]:
    """Area-weighted centroid over all rings (lon/lat, fine at metro scale)."""
    pts = np.asarray(points)
    bounds = list(parts) + [len(pts)]
    A = cx = cy = 0.0
    for i in range(len(parts)):
        ring = pts[bounds[i]:bounds[i + 1]]
        x, y = ring[:, 0], ring[:, 1]
        x1, y1 = np.roll(x, -1), np.roll(y, -1)
        cross = x * y1 - x1 * y
        a = cross.sum() / 2
        if abs(a) < 1e-12:
            continue
        A += a
        cx += ((x + x1) * cross).sum() / 6
        cy += ((y + y1) * cross).sum() / 6
    return cy / A, cx / A


# ---------------------------------------------------------------- data
def load_zones() -> pd.DataFrame:
    import shapefile
    names = pd.read_excel(FAF_META, sheet_name="FAF Zone (Domestic)").set_index("Numeric Label")["Short Description"]
    r = shapefile.Reader(str(ZONES_SHP))
    rows = []
    for sr in r.iterShapeRecords():
        z = int(sr.record["FAF_Zone"])
        if z // 10 in (2, 15):            # Alaska, Hawaii
            continue
        lat, lon = polygon_centroid(sr.shape.points, sr.shape.parts)
        rows.append(dict(zone=z, name=str(names.get(z, sr.record["FAF_Zone_D"])).strip(), lat=lat, lon=lon))
    return pd.DataFrame(rows).groupby("zone").first().reset_index()


def load_od(zones: pd.DataFrame) -> pd.DataFrame:
    """Truck (dms_mode 1) tons in 2024 between FAF zones, with distance band and top commodity."""
    if OD_CACHE.exists():
        return pd.read_csv(OD_CACHE)
    df = pd.read_csv(FAF_CSV, usecols=["dms_orig", "dms_dest", "dms_mode", "sctg2", "dist_band", "tons_2024"])
    df = df[(df.dms_mode == 1) & df.dms_orig.isin(zones.zone) & df.dms_dest.isin(zones.zone)
            & (df.dms_orig != df.dms_dest)]
    comm = pd.read_excel(FAF_META, sheet_name="Commodity (SCTG2)")
    comm = comm.set_index(comm.columns[0])[comm.columns[1]]
    g = df.groupby(["dms_orig", "dms_dest"])
    od = g.agg(tons=("tons_2024", "sum"), dist_band=("dist_band", "max")).reset_index()
    top = df.loc[df.groupby(["dms_orig", "dms_dest"]).tons_2024.idxmax(), ["dms_orig", "dms_dest", "sctg2"]]
    od = od.merge(top, on=["dms_orig", "dms_dest"])
    od["commodity"] = od.sctg2.map(comm)
    od = od.rename(columns={"dms_orig": "o", "dms_dest": "d"})
    od.to_csv(OD_CACHE, index=False)
    return od


def load_parking() -> np.ndarray:
    feats = json.loads(PARKING.read_text())["features"]
    rows = []
    for f in feats:
        p = f["properties"]
        lon, lat = f["geometry"]["coordinates"]
        rows.append((lat, lon, p.get("nhs_rest_stop") or "", p.get("highway_route") or "", p.get("number_of_spots") or 0))
    return np.array(rows, dtype=object)


# ---------------------------------------------------------------- OSRM
_last_call = [0.0]


def osrm(coords: list[tuple[float, float]], alternatives: bool) -> dict:
    """coords: [(lat, lon), ...]. Cached; rate-limited to 1 request/s."""
    path = ";".join(f"{lon:.5f},{lat:.5f}" for lat, lon in coords)
    url = (f"{OSRM}{path}?overview=false&steps=true&geometries=geojson"
           f"&alternatives={'true' if alternatives else 'false'}")
    cache = RAW / "osrm_cache" / (hashlib.sha1(url.encode()).hexdigest() + ".json")
    if cache.exists():
        return json.loads(cache.read_text())
    wait = 1.1 - (time.time() - _last_call[0])
    if wait > 0:
        time.sleep(wait)
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = json.loads(r.read())
            break
        except Exception as e:  # noqa: BLE001
            print(f"    osrm retry {attempt}: {e}", file=sys.stderr)
            time.sleep(5 * (attempt + 1))
    else:
        raise RuntimeError("OSRM unavailable")
    _last_call[0] = time.time()
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(data))
    return data


def route_polyline(route: dict) -> dict:
    """Flatten OSRM steps into vertices with per-edge length, car speed and interstate flag."""
    lats, lons, speed, inter = [], [], [], []
    for leg in route["legs"]:
        for st in leg["steps"]:
            c = st["geometry"]["coordinates"]
            if len(c) < 2 or st["distance"] <= 0:
                continue
            v = st["distance"] / max(st["duration"], 1e-3) * 3.6
            ref = (st.get("ref") or "") + ";" + (st.get("name") or "")
            is_i = any(tok.strip().startswith("I ") or tok.strip().startswith("I-") for tok in ref.split(";"))
            start = 0 if not lats else 1
            if lats and (abs(lats[-1] - c[0][1]) > 1e-6 or abs(lons[-1] - c[0][0]) > 1e-6):
                start = 0
            for lon, lat in c[start:]:
                lats.append(lat); lons.append(lon)
            n_new = len(c) - start
            speed.extend([v] * n_new); inter.extend([is_i] * n_new)
    lat, lon = np.array(lats), np.array(lons)
    edge_km = haversine(lat[:-1], lon[:-1], lat[1:], lon[1:])
    # attributes of edge i are those of its end vertex's step
    return dict(lat=lat, lon=lon, edge_km=edge_km, cum=np.concatenate([[0.0], np.cumsum(edge_km)]),
                speed=np.array(speed[1:]), inter=np.array(inter[1:]), distance_km=route["distance"] / 1000,
                duration_h=route["duration"] / 3600, summary=", ".join(l.get("summary", "") for l in route["legs"]))


def _resample(road: dict, step_km: float) -> tuple[np.ndarray, np.ndarray]:
    x = np.arange(0.0, road["cum"][-1], step_km)
    return np.interp(x, road["cum"], road["lat"]), np.interp(x, road["cum"], road["lon"])


def overlap(a: dict, b: dict, tol_km: float = 1.5) -> float:
    """Share of b's length that lies within tol_km of a (both resampled by distance)."""
    alat, alon = _resample(a, 1.0)
    blat, blon = _resample(b, 5.0)
    hits = np.zeros(len(blat), dtype=bool)
    for i in range(0, len(blat), 100):
        d = haversine(blat[i:i + 100, None], blon[i:i + 100, None], alat[None, :], alon[None, :])
        hits[i:i + 100] = d.min(axis=1) < tol_km
    return float(hits.mean())


def leg_roads(A: tuple[float, float], B: tuple[float, float], max_ratio: float = 1.3,
              max_overlap: float = 0.75) -> list[dict]:
    data = osrm([A, B], alternatives=True)
    if data.get("code") != "Ok":
        raise RuntimeError(data.get("message"))
    roads = [route_polyline(data["routes"][0])]
    for alt in data["routes"][1:]:
        p = route_polyline(alt)
        if p["distance_km"] <= max_ratio * roads[0]["distance_km"] and overlap(roads[0], p) < max_overlap:
            roads.append(p)
            return roads
    # force an alternative through a via-point offset perpendicular to the leg
    L = float(haversine(A[0], A[1], B[0], B[1]))
    mid = ((A[0] + B[0]) / 2, (A[1] + B[1]) / 2)
    dlat, dlon = B[0] - A[0], (B[1] - A[1]) * math.cos(math.radians(mid[0]))
    norm = math.hypot(dlat, dlon) or 1.0
    off_km = max(40.0, 0.08 * L)
    for sign in (1, -1):
        plat = mid[0] + sign * (-dlon / norm) * off_km / 111.0
        plon = mid[1] + sign * (dlat / norm) * off_km / (111.0 * math.cos(math.radians(mid[0])))
        data = osrm([A, (plat, plon), B], alternatives=False)
        if data.get("code") != "Ok":
            continue
        p = route_polyline(data["routes"][0])
        if p["distance_km"] <= max_ratio * roads[0]["distance_km"] and overlap(roads[0], p) < max_overlap:
            roads.append(p)
            break
    return roads


# ---------------------------------------------------------------- segments
def segments_for(road: dict, parking: np.ndarray, rng: np.random.Generator, max_gap: float,
                 snap_km: float = 2.0, min_seg: float = 15.0) -> list[dict]:
    lat, lon, cum = road["lat"], road["lon"], road["cum"]
    total = cum[-1]
    # NTAD rest areas near the route
    plat = parking[:, 0].astype(float)
    plon = parking[:, 1].astype(float)
    box = (plat > lat.min() - 0.1) & (plat < lat.max() + 0.1) & (plon > lon.min() - 0.1) & (plon < lon.max() + 0.1)
    cuts = []
    step = max(1, len(lat) // 20000)
    vi = np.arange(0, len(lat), step)
    for k in np.flatnonzero(box):
        d = haversine(plat[k], plon[k], lat[vi], lon[vi])
        j = int(d.argmin())
        if d[j] < snap_km:
            cuts.append((float(cum[vi[j]]), "ntad", str(parking[k, 2]), str(parking[k, 3])))
    cuts.sort()
    kept = []
    for c in cuts:
        if c[0] < min_seg or c[0] > total - min_seg:
            continue
        if kept and c[0] - kept[-1][0] < min_seg:
            continue
        kept.append(c)
    # fill long gaps with assumed (private) truck stops
    full, prev = [], 0.0
    for c in kept + [(total, "stop", "", "")]:
        gap = c[0] - prev
        if gap > max_gap:
            n = math.ceil(gap / max_gap)
            for i in range(1, n):
                full.append((prev + gap * i / n, "assumed", "", ""))
        full.append(c)
        prev = c[0]

    # truck speed per edge
    v_truck = np.minimum(0.92 * road["speed"], 100.0)
    v_truck = np.maximum(v_truck, 15.0)
    edge_h = road["edge_km"] / v_truck
    cum_h = np.concatenate([[0.0], np.cumsum(edge_h)])
    cum_inter = np.concatenate([[0.0], np.cumsum(road["edge_km"] * road["inter"])])
    segs, prev = [], 0.0
    for km_end, kind, name, hwy in full:
        def at(arr, x):
            return float(np.interp(x, cum, arr))
        km = km_end - prev
        hours = at(cum_h, km_end) - at(cum_h, prev)
        share_i = (at(cum_inter, km_end) - at(cum_inter, prev)) / max(km, 1e-9)
        mid = (prev + km_end) / 2
        urban = mid < 30.0 or mid > total - 30.0
        lit = bool(urban or rng.random() < (0.35 if share_i > 0.5 else 0.05))
        j = int(np.searchsorted(cum, km_end).clip(0, len(lat) - 1))
        segs.append(dict(km=round(km, 2), speed=round(km / max(hours, 1e-9), 2), lit=lit,
                         risk=round(1.0 + 0.6 * (1.0 - share_i), 3), interstate_share=round(share_i, 3),
                         end=kind, end_name=name, end_highway=hwy,
                         end_lat=round(float(lat[j]), 5), end_lon=round(float(lon[j]), 5)))
        prev = km_end
    return segs


# ---------------------------------------------------------------- sampling
def sample_stops(rng, zones: pd.DataFrame, od: pd.DataFrame, n_deliveries: int, min_band: int):
    zi = zones.set_index("zone")
    lanes = od[od.dist_band >= min_band]
    w = lanes.tons.clip(upper=lanes.tons.quantile(0.99)).to_numpy()
    lane = lanes.iloc[rng.choice(len(lanes), p=w / w.sum())]
    O, D = int(lane.o), int(lane.d)

    def gc(a, b):
        return float(haversine(zi.lat[a], zi.lon[a], zi.lat[b], zi.lon[b]))
    direct = gc(O, D)
    cand = od[(od.o == O) & ~od.d.isin([O, D])]
    ok = []
    for _, r in cand.iterrows():
        x = int(r.d)
        a, b = gc(O, x), gc(x, D)
        if a >= 200.0 and b >= 100.0 and (a + b) / direct <= 1.15:
            ok.append((x, r.tons, a))
    mids = []
    if ok and n_deliveries > 1:
        w = np.array([t for _, t, _ in ok])
        k = min(n_deliveries - 1, len(ok))
        idx = rng.choice(len(ok), size=k, replace=False, p=w / w.sum())
        mids = sorted((ok[i] for i in idx), key=lambda t: t[2])
    stops = [O] + [m[0] for m in mids] + [D]
    return stops, dict(lane_tons_2024_kt=round(float(lane.tons), 1), lane_commodity=str(lane.commodity),
                       lane_dist_band=int(lane.dist_band), great_circle_km=round(direct, 1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=60)
    p.add_argument("--deliveries", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--min-band", type=int, default=4, help="FAF distance band of the lane (4 = 500-749 mi)")
    p.add_argument("--max-gap", type=float, default=160.0)
    p.add_argument("--test-every", type=int, default=5, help="every k-th route is a test route")
    p.add_argument("--out", default=str(ROOT / "data" / "us_routes.json"))
    a = p.parse_args()

    rng = np.random.default_rng(a.seed)
    zones = load_zones()
    od = load_od(zones)
    parking = load_parking()
    zi = zones.set_index("zone")
    print(f"{len(zones)} FAF zones, {len(od)} truck OD pairs, {len(parking)} NTAD rest areas")

    routes, seen, tries = [], set(), 0
    while len(routes) < a.n and tries < 5 * a.n:
        tries += 1
        stops, lane = sample_stops(rng, zones, od, a.deliveries, a.min_band)
        if tuple(stops) in seen or len(stops) < 2:
            continue
        seen.add(tuple(stops))
        names = [zi.name[z] for z in stops]
        print(f"[{len(routes):3d}] " + " -> ".join(names))
        try:
            legs = []
            for A, B in zip(stops[:-1], stops[1:]):
                roads = leg_roads((zi.lat[A], zi.lon[A]), (zi.lat[B], zi.lon[B]))
                legs.append([dict(name=f"osrm{k}:{r['summary']}", distance_km=round(r["distance_km"], 1),
                                  osrm_car_hours=round(r["duration_h"], 2),
                                  segments=segments_for(r, parking, rng, a.max_gap)) for k, r in enumerate(roads)])
        except RuntimeError as e:
            print("   skipped:", e)
            continue
        idx = len(routes)
        routes.append(dict(
            id=idx, name=f"us-{idx}", split="test" if idx % a.test_every == a.test_every - 1 else "train",
            stops=[dict(zone=int(z), name=zi.name[z], lat=round(float(zi.lat[z]), 5), lon=round(float(zi.lon[z]), 5))
                   for z in stops],
            legs=legs, **lane))

    meta = dict(
        created=time.strftime("%Y-%m-%d"), n_routes=len(routes), seed=a.seed, deliveries=a.deliveries,
        min_band=a.min_band, max_gap_km=a.max_gap,
        sources=dict(
            lanes="FAF5.7.1 (BTS/ORNL), truck mode, 2024 tons, zone-to-zone (lower 48)",
            zones="2017 CFS Metro Areas with FAF zones (area-weighted polygon centroids)",
            roads="OSRM demo server, OpenStreetMap data (c) OpenStreetMap contributors, ODbL",
            rest_areas="NTAD Truck Stop Parking (FHWA, 2019), public rest areas",
            lighting="synthetic (lit within 30 km of the metro endpoints, else p=0.35 interstate / 0.05 other)"))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(meta=meta, routes=routes), indent=1))
    print(f"wrote {len(routes)} routes to {out}")


if __name__ == "__main__":
    main()
