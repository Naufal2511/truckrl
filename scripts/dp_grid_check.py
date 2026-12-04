"""DP grid check (report, Table 2: DP grid row): coarse (0.5 h x 0.04) vs fine (0.25 h x 0.02) on the first E2 trips, no rules, same noise."""
import sys; sys.path.insert(0, 'scripts'); sys.path.insert(0, '.')
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from run_experiments import TEST_SEED0, dp_eval
from truckrl.config import EnvConfig, accident_preset
from truckrl.dp import Grid
from truckrl.instance import make_instance
from truckrl.sim import Simulator

def job(a):
    idx, fine = a
    cfg = EnvConfig(rules="none", accident=accident_preset("combined"))
    sim = Simulator(make_instance(np.random.default_rng(TEST_SEED0 + idx), n_deliveries=3, name=f"test{idx}"), cfg)
    g = Grid(dt=0.25, dF=0.02) if fine else Grid(dt=0.5, dF=0.04)
    df = dp_eval(sim, 40, g, idx); df["grid"] = "fine" if fine else "coarse"
    return df

if __name__ == "__main__":
    with ProcessPoolExecutor(6) as ex:
        d = pd.concat(ex.map(job, [(i, f) for i in range(6) for f in (0, 1)]))
    d.to_csv(sys.argv[1] if len(sys.argv) > 1 else "results/dp_grid_check.csv", index=False)
    p = d.pivot_table(index=["instance_idx", "run"], columns="grid", values="cost")
    diff = 100 * (p.fine - p.coarse) / p.coarse.mean()
    per = diff.groupby(level=0).mean()
    from scipy import stats
    h = stats.t.ppf(0.975, len(per) - 1) * per.std(ddof=1) / np.sqrt(len(per))
    print(d.groupby("grid")[["cost", "dp_seconds", "dp_states"]].mean())
    print(f"fine vs coarse: {per.mean():+.2f}% +- {h:.2f} (CI over {len(per)} trips); per trip: {per.round(2).tolist()}")
