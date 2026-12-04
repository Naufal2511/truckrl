import math
from pathlib import Path

import numpy as np
import pytest

from truckrl.config import EnvConfig
from truckrl.dp import DPSolver, Grid
from truckrl.gym_env import OBS_DIM, TruckEnv, encode
from truckrl.instance import load_alcaraz_route, load_us_routes, make_instance, us_route_instance
from truckrl.policies import FixedRestDriver, RandomLegal, RegulationDriver
from truckrl.sim import DONE, Noise, Simulator, run_episode, sample_noise


def sims(rules, n=5):
    return [Simulator(make_instance(np.random.default_rng(i)), EnvConfig(rules=rules)) for i in range(n)]


@pytest.mark.parametrize("rules", ["none", "us", "eu"])
def test_random_policy_never_breaks_rules_and_terminates(rules):
    for sim in sims(rules):
        for k in range(20):
            rng = np.random.default_rng(k)
            s, _ = run_episode(sim, RandomLegal(rng), rng)
            assert s.phase == DONE
            assert not s.illegal
            assert 0.0 <= s.max_F <= 1.0


@pytest.mark.parametrize("rules", ["us", "eu"])
def test_regulation_driver_is_legal_and_finishes(rules):
    for sim in sims(rules):
        s, _ = run_episode(sim, RegulationDriver(), np.random.default_rng(0))
        assert not s.illegal and not s.truncated


def test_us_limits_bind():
    sim = sims("us", 1)[0]
    s, ev = run_episode(sim, RegulationDriver(), np.random.default_rng(0), record=True)
    assert s.drive_hours > 11  # needed at least one 10 h rest
    assert any(sim.action_name(e[2]) == "REST_10h" for e in ev)


def test_step_is_pure_and_deterministic():
    sim = sims("us", 1)[0]
    s0 = sim.reset()
    s1, c1 = sim.step(s0, 2, Noise(z_service=0.3))
    s2, c2 = sim.step(s0, 2, Noise(z_service=0.3))
    assert s0.t == sim.inst.departure and s1 == s2 and c1 == c2


def test_fatigue_dynamics():
    sim = sims("none", 1)[0]
    s = sim.reset()
    s, _ = sim.step(s, 2, Noise())          # load
    s_drive, _ = sim.step(s, 0, Noise())
    assert s_drive.F > s.F
    s_rest, _ = sim.step(s_drive, sim.rest_action(10.0), Noise())
    assert s_rest.F == pytest.approx(s_drive.F * math.exp(-0.3 * 10))


def test_costs_add_up():
    sim = sims("none", 1)[0]
    rng = np.random.default_rng(3)
    s = sim.reset()
    total = 0.0
    while s.phase != DONE:
        s, c = sim.step(s, FixedRestDriver(8)(sim, s), sample_noise(rng))
        total += c
    assert total == pytest.approx(s.cost)


def test_alcaraz_routes_load_and_run():
    try:
        inst = load_alcaraz_route(1)
    except FileNotFoundError:
        pytest.skip("external/mbrl-route not cloned")
    sim = Simulator(inst, EnvConfig(rules="eu"))
    s, _ = run_episode(sim, RegulationDriver(), np.random.default_rng(0))
    assert s.phase == DONE and not s.illegal


def test_gym_env_masks():
    env = TruckEnv(EnvConfig(rules="us"), seed=0)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (OBS_DIM,)
    done, steps = False, 0
    rng = np.random.default_rng(0)
    while not done:
        m = env.action_masks()
        obs, r, done, _, info = env.step(int(rng.choice(np.flatnonzero(m))))
        assert np.all(np.isfinite(obs))
        steps += 1
    assert "cost" in info and steps > 5


def test_dp_beats_baselines_on_tiny_instance():
    inst = make_instance(np.random.default_rng(1), n_deliveries=2)
    sim = Simulator(inst, EnvConfig(rules="none"))
    dp = DPSolver(sim, Grid(dt=0.5, dF=0.05))
    v = dp.solve()
    for pol in (FixedRestDriver(8), FixedRestDriver(math.inf)):
        costs = [run_episode(sim, pol, np.random.default_rng(k))[0].cost for k in range(50)]
        assert v <= np.mean(costs) * 1.02


US = Path(__file__).resolve().parents[1] / "data" / "us_routes.json"


@pytest.mark.skipif(not US.exists(), reason="run scripts/build_us_routes.py first")
@pytest.mark.parametrize("rules", ["none", "us", "eu"])
def test_us_routes_load_and_run(rules):
    routes = load_us_routes(US)
    assert routes and {r["split"] for r in routes} == {"train", "test"}
    for r in routes[:6]:
        inst = us_route_instance(r)
        assert len(inst.stops) == len(inst.legs) + 1
        for leg, raw in zip(inst.legs, r["legs"]):
            for road, rr in zip(leg, raw):
                assert abs(road.km - rr["distance_km"]) / rr["distance_km"] < 0.05
                assert all(10.0 < s.speed <= 100.0 and s.km > 0 for s in road.segments)
        assert inst == us_route_instance(r)          # seeded by route id
        sim = Simulator(inst, EnvConfig(rules=rules))
        for k in range(3):
            s, _ = run_episode(sim, RegulationDriver(), np.random.default_rng(k))
            assert s.phase == DONE and not s.illegal
        s, _ = run_episode(sim, RandomLegal(np.random.default_rng(0)), np.random.default_rng(0))
        assert s.phase == DONE and not s.illegal
        assert encode(sim, sim.reset()).shape == (OBS_DIM,)


@pytest.mark.skipif(not US.exists(), reason="run scripts/build_us_routes.py first")
def test_mixed_sampler_draws_all_kinds_and_holds_out_test_routes():
    from collections import Counter

    from truckrl.instance import mixed_instance_fn, parse_mix
    assert parse_mix("us=2,synth=1,long=1") == {"us": 0.5, "synth": 0.25, "long": 0.25}
    with pytest.raises(ValueError):
        parse_mix("alcaraz=1")
    test_names = {r["name"] for r in load_us_routes(US, split="test")}
    train_names = {r["name"] for r in load_us_routes(US, split="train")}
    fn = mixed_instance_fn()
    rng = np.random.default_rng(0)
    insts = [fn(rng) for _ in range(300)]
    kinds = Counter("us" if i.name in train_names else i.name.rstrip("0123456789") for i in insts)
    assert set(kinds) == {"us", "synth", "long"} and min(kinds.values()) > 50
    assert not any(i.name in test_names for i in insts)
    synth_n = {len(i.legs) for i in insts if i.name.startswith("synth")}
    long_km = [sum(l[0].km for l in i.legs) for i in insts if i.name.startswith("long")]
    assert synth_n == set(range(2, 9)) and min(long_km) > 1500 and max(long_km) < 8200
    for inst in insts[:20]:
        sim = Simulator(inst, EnvConfig(rules="us"))
        s, _ = run_episode(sim, RegulationDriver(), np.random.default_rng(1))
        assert s.phase == DONE and not s.illegal


def test_old_32_feature_models_still_run():
    """PPO models trained before the trip-length features were added still load and act."""
    model_path = Path(__file__).resolve().parents[1] / "results" / "models" / "ppo_us_combined_s0.zip"
    if not model_path.exists():
        pytest.skip("no trained model")
    from sb3_contrib import MaskablePPO
    from truckrl.gym_env import PPOPolicy
    model = MaskablePPO.load(str(model_path), device="cpu")
    sim = Simulator(make_instance(np.random.default_rng(3), n_deliveries=3), EnvConfig(rules="us"))
    s, _ = run_episode(sim, PPOPolicy(model), np.random.default_rng(0))
    assert s.phase == DONE and not s.illegal


def test_sequencing_instance_orders_run_and_share_legs():
    from truckrl.sequencing import by_window, make_seq_instance, nearest_neighbour
    si = make_seq_instance(np.random.default_rng(5), n=5)
    a, b = si.to_instance((1, 2, 3, 4, 5)), si.to_instance((3, 2, 1, 5, 4))
    assert a.legs[1] == b.legs[2]                 # 1->2 in a and 2->1 in b use the same roads
    assert sorted(nearest_neighbour(si)) == sorted(by_window(si)) == [1, 2, 3, 4, 5]
    for rules in ("none", "us", "eu"):
        sim = Simulator(b, EnvConfig(rules=rules))
        s, _ = run_episode(sim, RegulationDriver(), np.random.default_rng(0))
        assert s.phase == DONE and not s.illegal and s.stop == 5


def test_mask_dead_rest_hides_only_nonqualifying_9_and_10h_rests():
    from truckrl.sim import REST0
    inst = make_instance(np.random.default_rng(0), n_deliveries=2)
    on = Simulator(inst, EnvConfig(rules="eu", mask_dead_rest=True))
    off = Simulator(inst, EnvConfig(rules="eu"))
    s = on.reset()
    r9 = REST0 + on.rest_hours.index(9.0)
    assert r9 in on.legal_actions(s)              # reduced rests still available
    s.red_left = 0
    assert r9 not in on.legal_actions(s) and r9 in off.legal_actions(s)
    r10 = REST0 + on.rest_hours.index(10.0)
    assert set(off.legal_actions(s)) - set(on.legal_actions(s)) == {r9, r10}
    us = Simulator(inst, EnvConfig(rules="us", mask_dead_rest=True))
    assert us.legal_actions(us.reset()) == Simulator(inst, EnvConfig(rules="us")).legal_actions(us.reset())


def test_paper_objective_counts_late_pallets_reductions_and_extensions():
    """EnvConfig(objective="paper") scores a route as in Alcaraz et al. (2022)."""
    import math as _m
    from truckrl.instance import Instance, Road, Segment, Stop
    road = Road("r", (Segment(800.0, 80.0, True),))
    stops = (Stop("o", 6.0, _m.inf, 0.5), Stop("late", 6.0, 8.0, 1.0, pallets=12.0))
    inst = Instance(stops, ((road,),), 6.0)
    sim = Simulator(inst, EnvConfig(rules="eu", objective="paper"))
    s, _ = run_episode(sim, RegulationDriver(use_reduced_rest=False, use_extension=False), np.random.default_rng(0))
    assert s.phase == DONE and s.late_pallets == 12.0
    assert s.cost == 12.0                                   # no reductions or extensions used
    s2, _ = run_episode(sim, RegulationDriver(), np.random.default_rng(0))
    used = (3 - s2.red_left) + (2 - s2.ext_left)
    assert s2.cost == s2.late_pallets + used
    usd = Simulator(inst, EnvConfig(rules="eu"))
    assert run_episode(usd, RegulationDriver(), np.random.default_rng(0))[0].cost > 100   # default stays in USD


def test_dp_step_cost_is_an_increment_when_a_window_has_closed():
    """A DP grid point starts with zeroed accounting; its step cost must still be the increment, so
    lateness of an unserved late stop is not charged again at every decision."""
    from truckrl.sim import BREAK
    sim = Simulator(make_instance(np.random.default_rng(10_000), n_deliveries=3), EnvConfig(rules="none"))
    s = sim.reset()
    s.t = sim.inst.stops[1].tw_close + 1.0           # already late for stop 1, not served yet
    sim.refresh_cost(s)
    solver = DPSolver(sim, Grid(dt=0.5, dF=0.04))
    for _ in range(4):
        nxt, c_true = sim.step(s, BREAK, Noise())
        _, rep = solver.snap(s)
        _, c_dp = sim.step(rep, BREAK, Noise())
        # same activity; the grid point only differs by snapping (t within 0.25 h -> lateness within $25)
        assert abs(c_dp - c_true) < 30.0
        s = nxt


@pytest.mark.parametrize("use_extension", [True, False])
def test_eu_driver_takes_no_break_when_the_daily_limit_also_binds(use_extension):
    """At the daily driving limit the daily rest is due; a 45-min break first would be wasted time."""
    from truckrl.sim import BREAK
    driver = RegulationDriver(use_extension=use_extension)
    for rid in range(19):
        try:
            inst = load_alcaraz_route(rid)
        except FileNotFoundError:
            pytest.skip("Alcaraz routes not downloaded")
        sim = Simulator(inst, EnvConfig(rules="eu"))
        s, rng = sim.reset(), np.random.default_rng(rid)
        while s.phase != DONE:
            a = driver(sim, s)
            if a == BREAK:
                r = sim.rules
                ext = use_extension and (s.ext_today or s.ext_left > 0)
                assert s.drive_since_rest < (r.extended_drive if ext else r.max_drive) - 0.05
            s, _ = sim.step(s, a, sample_noise(rng))
