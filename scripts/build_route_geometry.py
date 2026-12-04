"""Road shapes of the US routes, for drawing them on a map (demo.py).

    python scripts/build_route_geometry.py        # writes data/us_routes_geometry.json

data/us_routes.json keeps only what the simulator needs (segment lengths, speeds, the rest areas that end
them). This script rebuilds the road polylines of every leg from the cached OSRM responses that
scripts/build_us_routes.py saved in data/raw/osrm_cache/ (same calls, same choice of the alternative road),
simplifies them (Douglas-Peucker, about 100 m) and stores them per route, leg and road as encoded polylines
(the Google format, precision 1e-5; truckrl/demo_page.html decodes them). It never calls the
OSRM server: a road whose response is not cached is stored as the straight lines through its rest areas.
Road data: OpenStreetMap contributors (ODbL), routed by OSRM.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_us_routes as bur  # noqa: E402

OUT = ROOT / "data" / "us_routes_geometry.json"
TOL_DEG = 0.001          # simplification tolerance, about 100 m


class NotCached(RuntimeError):
    pass


def _cache_file(coords, alternatives) -> Path:
    path = ";".join(f"{lon:.5f},{lat:.5f}" for lat, lon in coords)
    url = (f"{bur.OSRM}{path}?overview=false&steps=true&geometries=geojson"
           f"&alternatives={'true' if alternatives else 'false'}")
    return bur.RAW / "osrm_cache" / (hashlib.sha1(url.encode()).hexdigest() + ".json")


def cached_osrm(coords, alternatives):
    """The cached response of build_us_routes.osrm(). The stops in us_routes.json are rounded to 5 decimals,
    so a via-point computed from them can differ from the original one in the last digit: try the neighbours."""
    cands = [coords]
    if len(coords) == 3:
        (alat, alon), (plat, plon), (blat, blon) = coords
        cands += [[(alat, alon), (plat + i * 1e-5, plon + j * 1e-5), (blat, blon)]
                  for i in range(-3, 4) for j in range(-3, 4) if i or j]
    for c in cands:
        f = _cache_file(c, alternatives)
        if f.exists():
            return json.loads(f.read_text())
    raise NotCached(str(coords))


bur.osrm = cached_osrm      # leg_roads() looks the name up at call time


def rdp(pts: np.ndarray, tol: float) -> np.ndarray:
    """Douglas-Peucker on (lat, lon) with an explicit stack (polylines have up to ~50k vertices)."""
    keep = np.zeros(len(pts), dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(pts) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        p, q = pts[a], pts[b]
        seg = q - p
        n = float(np.hypot(*seg))
        mid = pts[a + 1:b] - p
        d = np.abs(seg[0] * mid[:, 1] - seg[1] * mid[:, 0]) / n if n > 0 else np.hypot(mid[:, 0], mid[:, 1])
        k = int(d.argmax())
        if d[k] > tol:
            keep[a + 1 + k] = True
            stack += [(a, a + 1 + k), (a + 1 + k, b)]
    return pts[keep]


def encode_polyline(pts) -> str:
    """Google encoded-polyline string of [(lat, lon), ...] at precision 1e-5."""
    out, prev = [], (0, 0)
    for lat, lon in pts:
        cur = (int(round(lat * 1e5)), int(round(lon * 1e5)))
        for v in (cur[0] - prev[0], cur[1] - prev[1]):
            v = ~(v << 1) if v < 0 else v << 1
            while v >= 0x20:
                out.append(chr((0x20 | (v & 0x1F)) + 63))
                v >>= 5
            out.append(chr(v + 63))
        prev = cur
    return "".join(out)


def main():
    data = json.loads((ROOT / "data" / "us_routes.json").read_text())
    out, n_ok, n_fallback = {}, 0, 0
    for r in data["routes"]:
        legs = []
        for k, leg in enumerate(r["legs"]):
            A, B = r["stops"][k], r["stops"][k + 1]
            try:
                polys = bur.leg_roads((A["lat"], A["lon"]), (B["lat"], B["lon"]))
            except NotCached:
                polys = []
            roads = []
            for j, road in enumerate(leg):
                p = polys[j] if j < len(polys) else None
                if p is not None and abs(p["distance_km"] - road["distance_km"]) < 1.0:
                    pts = rdp(np.column_stack([p["lat"], p["lon"]]), TOL_DEG)
                    n_ok += 1
                else:
                    pts = np.array([[A["lat"], A["lon"]]] + [[s["end_lat"], s["end_lon"]] for s in road["segments"]])
                    n_fallback += 1
                roads.append(encode_polyline(pts))
            legs.append(roads)
        out[str(r["id"])] = legs
    meta = dict(format="encoded polyline, precision 1e-5", source="OpenStreetMap contributors (ODbL), routed by OSRM; see scripts/build_us_routes.py",
                simplification_deg=TOL_DEG, roads_from_osrm=n_ok, roads_as_straight_lines=n_fallback)
    OUT.write_text(json.dumps(dict(meta=meta, routes=out), separators=(",", ":")))
    print(f"wrote {OUT} ({OUT.stat().st_size // 1024} KB): {n_ok} roads from OSRM, {n_fallback} as straight lines")


if __name__ == "__main__":
    main()
