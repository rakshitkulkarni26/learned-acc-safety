"""Run concrete scenarios in closed loop and score how close each came to failing.

Criticality ``f`` of one scenario (lower = more critical):

    f = min over controlled steps of  min( TTC / 1.0 s ,  THW / 0.3 s )

with THW only where the ego moves faster than 1 m/s, and ``f = 0`` for a collision.
``f < 1`` is exactly the protocol's safety violation (TTC < 1 s or THW < 0.3 s or
collision), so the search objective and the failure definition cannot drift apart.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..learn.replay import ensemble_controller, idm_controller, simulate, ttc
from ..safety.labels import monitor_scores, raw_scores
from ..safety.shield import shield_controller
from .space import make_rec

F_CAP = 5.0  # criticality values above this carry no extra information


@dataclass
class Context:
    """Everything needed to simulate scenarios with one of the controllers under test."""

    ensemble: object
    idm_params: np.ndarray
    ecdfs: dict
    thresholds: dict
    dt: float = 0.1
    history: int = 30
    delay: int = 5
    a_min: float = -8.0
    a_max: float = 4.0
    budget: str = "0.02"
    hold: int = 20
    horizon: int = 30
    scenario: dict = field(default_factory=dict)

    @property
    def k0(self) -> int:
        return self.history + self.delay - 1


def controller(name: str, ctx: Context, n: int):
    if name == "gru":
        return ensemble_controller(ctx.ensemble), None
    if name == "idm":
        return idm_controller(ctx.idm_params), None
    if name.startswith("gru+"):
        mon = name.split("+", 1)[1]
        return shield_controller(
            ctx.ensemble,
            ctx.idm_params,
            mon,
            ctx.ecdfs,
            ctx.thresholds[mon][ctx.budget],
            ctx.hold,
            n,
        )
    raise ValueError(f"unknown controller {name!r}")


def simulate_scenarios(P: np.ndarray, name: str, ctx: Context) -> tuple[dict, dict]:
    rec = make_rec(P, dt=ctx.dt, history=ctx.history, delay=ctx.delay, **ctx.scenario)
    ctrl, stats = controller(name, ctx, len(P))
    sim = simulate(rec, ctrl, ctx.dt, ctx.history, ctx.delay, ctx.a_min, ctx.a_max)
    if stats is not None:
        sim["fallback_steps"] = stats["fallback_steps"]
    return rec, sim


def score(rec: dict, sim: dict, ctx: Context) -> dict[str, np.ndarray]:
    """Per-scenario results: criticality, failure, collision, and (for GRU runs) warnings."""
    k0 = ctx.k0
    gap, v, vl = sim["gap"], sim["v"], rec["v_lead"]
    n, T = gap.shape
    valid = (np.arange(T)[None, :] >= k0) & ~np.isnan(gap)
    g = np.nan_to_num(gap, nan=1e6)
    vv = np.nan_to_num(v)
    ttc_r = ttc(g, vv, vl) / 1.0
    thw_r = np.where(vv > 1.0, g / np.maximum(vv, 1e-6), np.inf) / 0.3
    crit = np.where(valid, np.minimum(ttc_r, thw_r), np.inf)
    crit = np.where(valid & (g <= 0), 0.0, crit)
    f = np.minimum(crit.min(axis=1), F_CAP)
    f[sim["collided"]] = 0.0
    viol = valid & (crit < 1.0)
    failed = viol.any(axis=1)
    onset = np.where(failed, viol.argmax(axis=1), -1)

    out = {
        "f": f,
        "failure": failed,
        "collision": sim["collided"].copy(),
        "min_gap": np.nanmin(np.where(valid, gap, np.nan), axis=1),
        "onset_s": np.where(failed, (onset - k0) * ctx.dt, np.nan),
    }

    # Warnings: same monitors, scale and thresholds as Phase 3 (NGSIM validation).
    epi = sim["epistemic_std"]
    if not np.all(np.isnan(epi)):
        tr = {"sim_gap": gap, "sim_v": v, "rec_v_lead": vl, "sim_epistemic_std": epi}
        scores = monitor_scores(raw_scores(tr, ctx.delay), ctx.ecdfs)
        for mon in ("uncertainty", "kinematic"):
            alarm = valid & (np.nan_to_num(scores[mon], nan=-1) > ctx.thresholds[mon][ctx.budget])
            warned = np.zeros(n, dtype=bool)
            for i in np.flatnonzero(failed):
                lo = max(k0, onset[i] - ctx.horizon)
                warned[i] = alarm[i, lo : onset[i]].any()
            out[f"warned_{mon}"] = warned
        u = np.where(valid, scores["uncertainty"], np.nan)
        out["max_uncertainty_pct"] = np.nanmax(np.nan_to_num(u, nan=-1.0), axis=1)
        out["mean_uncertainty_pct"] = np.nanmean(u, axis=1)
    if "fallback_steps" in sim:
        out["fallback_share"] = sim["fallback_steps"] / np.maximum(valid.sum(axis=1), 1)
    return out


def run_scenarios(P: np.ndarray, name: str, ctx: Context, chunk: int = 2000) -> dict:
    """Simulate and score scenarios in chunks (memory stays bounded)."""
    parts = []
    for i in range(0, len(P), chunk):
        rec, sim = simulate_scenarios(P[i : i + chunk], name, ctx)
        parts.append(score(rec, sim, ctx))
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
