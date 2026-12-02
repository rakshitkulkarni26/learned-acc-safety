import json

import numpy as np
import pandas as pd
import pytest

from lacc.learn.baselines import IDM_DEFAULT
from lacc.learn.replay import replay_recorded_controller, simulate
from lacc.search.evaluate import Context, run_scenarios, score
from lacc.search.methods import bo, distinct, plausible_uniform, run_method
from lacc.search.plausibility import (
    Plausibility,
    extract_manoeuvres,
    inverse_transform,
    transform,
)
from lacc.search.space import NAMES, Space, lead_speed, make_rec

BOUNDS = {"v0": [1.5, 25], "thw0": [0.3, 6], "dv0": [-4, 4], "decel": [0.3, 4], "drop": [0.02, 1]}
SCEN = {"duration_s": 20.0, "stop_hold_s": 2.0, "reaccel_mps2": 1.0}


def ctx():
    return Context(ensemble=None, idm_params=IDM_DEFAULT, ecdfs={}, thresholds={},
                   scenario=SCEN)  # fmt: skip


def test_lead_speed_brakes_holds_and_recovers():
    v = lead_speed(np.array([[10.0, 1.5, 0.0, 2.0, 1.0]]), 200, 0.1, 2.0, 1.0)[0]
    t = np.arange(200) * 0.1
    assert v[0] == pytest.approx(10.0)
    assert v[np.searchsorted(t, 2.5)] == pytest.approx(5.0, abs=1e-9)  # 10 - 2*2.5
    assert np.all(v[(t >= 5.0) & (t < 7.0)] == 0.0)  # stopped, then holds 2 s
    assert v[-1] == pytest.approx(10.0)  # back to v0 after 10 s at 1 m/s^2
    partial = lead_speed(np.array([[10.0, 1.5, 0.0, 2.0, 0.4]]), 200, 0.1, 2.0, 1.0)[0]
    assert partial.min() == pytest.approx(6.0)


def test_make_rec_initial_state_and_geometry():
    P = np.array([[12.0, 1.2, 1.0, 3.0, 0.5], [5.0, 2.0, -1.0, 1.0, 1.0]])
    rec = make_rec(P, duration_s=10.0)
    k0 = 34
    v_e = P[:, 0] + P[:, 2]
    np.testing.assert_allclose(rec["gap"][:, k0], P[:, 1] * v_e)
    np.testing.assert_allclose(rec["v_ego"][:, k0], v_e)
    np.testing.assert_allclose(rec["rear_lead"][:, k0] - rec["x_ego"][:, k0], rec["gap"][:, k0])
    # constant speeds in the warm-up: the gap changes linearly with dv0
    d = np.diff(rec["gap"][0, : k0 + 1])
    np.testing.assert_allclose(d, -P[0, 2] * 0.1)


def test_ego_holding_speed_reproduces_scenario_gap():
    """A controller that never accelerates must see exactly the analytic gap."""
    P = np.array([[10.0, 3.0, 0.0, 1.0, 0.3]])
    rec = make_rec(P, duration_s=10.0)
    rec["a_ego"][:] = 0.0
    sim = simulate(rec, replay_recorded_controller(rec))
    k = np.arange(34, rec["gap"].shape[1])
    expected = rec["rear_lead"][0, k] - 10.0 * (k - 34) * 0.1
    np.testing.assert_allclose(sim["gap"][0, k], expected, atol=1e-9)


def test_criticality_matches_protocol_failure_definition():
    c = ctx()
    P = np.array([[10.0, 2.5, 0.0, 1.0, 0.3], [20.0, 0.35, 3.0, 4.0, 1.0]])
    rec = make_rec(P, duration_s=20.0)
    rec["a_ego"][:] = 0.0  # ego never brakes: the second scenario must crash
    sim = simulate(rec, replay_recorded_controller(rec))
    r = score(rec, sim, c)
    assert r["collision"][1] and r["f"][1] == 0.0 and r["failure"][1]
    assert (r["f"] < 1.0).tolist() == r["failure"].tolist()


def test_idm_scenarios_run_end_to_end():
    r = run_scenarios(np.array([[15.0, 2.0, 0.0, 1.0, 0.3]]), "idm", ctx())
    assert not r["failure"][0] and r["f"][0] > 1.0
    assert "warned_uncertainty" not in r  # IDM has no ensemble


def _events(n_events=40, n=300, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for e in range(n_events):
        t = np.arange(n) * 0.1
        tb, d = rng.uniform(5, 15), rng.uniform(0.8, 3.0)
        a_lead = np.where((t >= tb) & (t < tb + 2.0), -d, 0.0)
        v_lead = 15 + np.concatenate([[0], np.cumsum(a_lead[:-1] * 0.1)])
        rows.append(pd.DataFrame({"event_id": e, "frame_id": np.arange(n), "gap": 20.0,
                                  "v_ego": v_lead + 0.5, "v_lead": v_lead, "a_lead": a_lead,
                                  "artefact": False}))  # fmt: skip
    return pd.concat(rows, ignore_index=True)


def test_extract_manoeuvres_finds_each_brake_with_right_parameters():
    m = extract_manoeuvres(_events())
    assert len(m) == 40
    assert m["v0"].round(6).eq(15.0).all()
    np.testing.assert_allclose(m["thw0"], 20.0 / 15.5)
    np.testing.assert_allclose(m["dv0"], 0.5)
    np.testing.assert_allclose(m["duration_s"], 2.0, atol=0.11)
    assert set(NAMES) <= set(m.columns)


def test_transform_roundtrip_and_plausibility():
    rng = np.random.default_rng(1)
    man = pd.DataFrame({"v0": rng.normal(10, 2, 2000), "thw0": rng.lognormal(0.3, 0.3, 2000),
                        "dv0": rng.normal(0, 0.5, 2000), "decel": rng.lognormal(0, 0.3, 2000),
                        "drop": rng.uniform(0.1, 0.5, 2000)})  # fmt: skip
    P = man[list(NAMES)].to_numpy()
    np.testing.assert_allclose(inverse_transform(transform(P)), P, rtol=1e-9)
    pl = Plausibility(man, percentile=1.0, max_reference=1000)
    typical = np.array([[10.0, 1.35, 0.0, 1.0, 0.3]])
    extreme = np.array([[25.0, 0.3, 4.0, 4.0, 1.0]])
    assert pl.plausible(typical)[0] and not pl.plausible(extreme)[0]
    assert pl.plausible(np.array([[2.0, 1.35, -1.5, 1.0, 0.3]]))[0] == False  # noqa: E712 ego < 1 m/s
    s = pl.sample(500, rng)
    assert abs(np.median(s[:, 0]) - 10) < 1.0


def test_scenarios_that_start_in_a_violation_are_excluded():
    rng = np.random.default_rng(2)
    man = pd.DataFrame({"v0": rng.normal(3, 0.5, 3000), "thw0": rng.lognormal(-0.7, 0.3, 3000),
                        "dv0": rng.normal(1, 0.8, 3000), "decel": rng.lognormal(0, 0.3, 3000),
                        "drop": rng.uniform(0.1, 0.5, 3000)})  # fmt: skip
    pl = Plausibility(man, percentile=1.0, max_reference=1500)
    early = np.array([[3.0, 0.35, 2.0, 1.0, 0.3]])  # TTC at start = 0.35 * 5 / 2 = 0.875 s
    later = np.array([[3.0, 0.6, 1.0, 1.0, 0.3]])  # TTC at start = 0.6 * 4 / 1 = 2.4 s
    assert pl.logpdf(early)[0] >= pl.threshold  # typical enough ...
    assert not pl.plausible(early)[0]  # ... but the failure would be decided at t = 0
    assert pl.plausible(later)[0]


def test_distinct_and_methods_with_a_toy_objective():
    U = np.array([[0, 0, 0, 0, 0], [0.05, 0, 0, 0, 0], [0.5, 0, 0, 0, 0.0]], dtype=float)
    assert distinct(U, 0.1).tolist() == [True, False, True]

    rng = np.random.default_rng(0)
    man = pd.DataFrame(rng.uniform(0, 1, (3000, 5)), columns=list(NAMES))
    man["v0"] = 3 + 20 * man["v0"]
    man["thw0"] = 0.5 + 3 * man["thw0"]
    man["dv0"] = -1 + 3 * man["dv0"]
    man["decel"] = 0.3 + 3 * man["decel"]
    man["drop"] = 0.05 + 0.9 * man["drop"]
    pl = Plausibility(man, percentile=5.0, max_reference=1500)
    space = Space(BOUNDS)

    def evaluate(P):  # failures where the lead brakes hard at a short headway
        f = 0.6 * P[:, 1] + 1.5 / P[:, 3]
        return {"f": f, "collision": f < 0.5, "failure": f < 1.0}

    P = plausible_uniform(200, space, pl, rng)
    assert pl.plausible(P).all() and space.inside(P).all()
    Pb, rb = bo(evaluate, 120, space, pl, rng, init=30, batch=15, candidates=500)
    assert len(Pb) == 120 and pl.plausible(Pb).all()
    Pm, rm = run_method("mc_uniform", evaluate, 120, space, pl, rng, {})
    assert (rb["f"] < 1).sum() >= (rm["f"] < 1).sum()  # BO concentrates on failures


def test_openscenario_export_and_esmini_comparison(tmp_path):
    pytest.importorskip("scenariogeneration")
    from lacc.search.export import LENGTH, X_START, _road, compare, write_xosc

    _road(tmp_path / "road.xodr")
    t = np.arange(0, 5.0001, 0.1)
    ego = 11.0 * t
    vals = {"LeadSpeed": 10.0, "EgoSpeed": 11.0, "InitGap": 8.0, "BrakeRate": 3.0,
            "EndSpeed": 0.0, "HoldTime": 2.0, "ReaccelRate": 1.0, "Duration": 5.0}  # fmt: skip
    write_xosc(tmp_path / "s.xosc", "road.xodr", vals, t, ego)
    text = (tmp_path / "s.xosc").read_text()
    for needle in ('name="BrakeRate"', "$EndSpeed", "FollowTrajectoryAction", "road.xodr"):
        assert needle in text

    # synthetic esmini output that matches the reference exactly -> zero difference
    lead_v = np.full_like(t, 10.0)
    lead_rear = 8.0 + 10.0 * t
    ref = pd.DataFrame({"t": t, "gap": lead_rear - ego, "lead_v": lead_v})
    es = pd.concat([
        pd.DataFrame({"time": t, "name": "Ego", "x": X_START + ego - LENGTH / 2, "speed": 11.0}),
        pd.DataFrame({"time": t, "name": "Lead", "x": X_START + lead_rear + LENGTH / 2,
                      "speed": lead_v}),
    ])  # fmt: skip
    r = compare(ref, es)
    assert r["max_abs_gap_diff_m"] < 1e-9 and r["max_abs_lead_speed_diff_mps"] < 1e-9
    json.dumps(r)
