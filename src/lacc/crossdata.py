"""Cross-dataset evaluation: the NGSIM-trained policy on highD (never seen in training).

Everything that was fixed on NGSIM stays fixed: the trained ensemble, the IDM
parameters, and the monitor thresholds (set on the NGSIM validation replay).
Only one thing adapts to the new road: IDM's desired speed v0 is taken from the
recording's speed limit (or ``v0_unlimited_mps`` where there is none), because
desired speed describes the road, not the driving style (protocol change log).

Questions answered:
1. Does the policy predict and drive worse on unfamiliar traffic?
2. Is the ensemble more uncertain there (shift detection)?
3. Do the monitors warn as well as on NGSIM, and does uncertainty now add value?
4. Does the monitor-triggered fallback still remove collisions?
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .learn.baselines import idm_accel
from .learn.replay import ensemble_controller, event_metrics, pad_events, simulate, summarise
from .learn.windows import build_windows
from .safety.evaluate import offline, thresholds
from .safety.labels import fit_ecdfs, load_traces, monitor_scores, raw_scores, step_masks
from .safety.run import _jsonable
from .safety.shield import idm_for, rms_jerk, shield_controller


def _v0(speed_limit: np.ndarray, unlimited: float) -> np.ndarray:
    sl = np.asarray(speed_limit, dtype=float)
    return np.where((sl > 0) & np.isfinite(sl), sl, unlimited)


def idm_controller_v0(params, v0_events):
    def ctrl(win, k, idx):
        gap, v, dv = win[:, -1, 0], win[:, -1, 1], win[:, -1, 2]
        return idm_accel(idm_for(params, v0_events, idx), gap, v, v + dv), None

    return ctrl


def run(cfg: dict, log=print) -> dict:
    from .learn.model import Ensemble

    pcfg = yaml.safe_load(Path(cfg["evaluate"]["policy_config"]).read_text())
    ev_cfg = cfg["evaluate"]
    dt = pcfg.get("dt", 0.1)
    H = int(round(pcfg["windows"]["history_s"] / dt))
    D = int(round(pcfg["windows"]["delay_s"] / dt))
    s = pcfg["safety"]
    budgets, main_b = s["alarm_budgets"], s["main_alarm_budget"]
    ens = Ensemble.load(Path(pcfg["out_dir"]))

    # ---- fixed on NGSIM: monitor scale and thresholds, IDM parameters
    val = load_traces(Path(s["val_traces"]))
    mv = step_masks(val)
    normal_val = mv["valid"] & ~mv["violation"]
    raw_val = raw_scores(val, D)
    ecdfs = fit_ecdfs(raw_val, normal_val)
    thr = thresholds(monitor_scores(raw_val, ecdfs), normal_val, budgets)
    pol = json.loads((Path(pcfg["report_dir"]) / "policy_metrics.json").read_text())
    acc_params = np.array(list(pol["idm_calibrated"]["params"].values()))
    rep = json.loads((Path(pcfg["replay"]["report_dir"]) / "replay_metrics.json").read_text())
    sp_params = np.array(list(rep["idm_spacing_calibration"]["params"].values()))

    # ---- highD sample
    events = pd.read_parquet(cfg["events"])
    rng = np.random.default_rng(ev_cfg["seed"])
    ids = events["event_id"].unique()
    if ev_cfg.get("max_events") and len(ids) > ev_cfg["max_events"]:
        ids = rng.choice(ids, ev_cfg["max_events"], replace=False)
    events = events[events["event_id"].isin(ids)]
    log(f"highD: {len(ids)} events ({len(events) * dt / 3600:.1f} h)")

    # ---- 1. open loop
    w = build_windows(events, dt, **pcfg["windows"])
    v0_win = _v0(
        events.groupby("event_id")["speed_limit_mps"].first().reindex(w["event_id"]).to_numpy(),
        ev_cfg["v0_unlimited_mps"],
    )
    p = ens.predict(w["X"])
    last = w["X"][:, -1]
    rmse = lambda a: float(np.sqrt(np.mean((a - w["y"]) ** 2)))  # noqa: E731
    idm_acc = np.clip(
        idm_accel((v0_win, *acc_params[1:]), last[:, 0], last[:, 1], last[:, 1] + last[:, 2]),
        -8,
        2.5,
    )
    epi_pct = ecdfs["uncertainty"](p["epistemic_std"])
    open_loop = {
        "windows": int(len(w["y"])),
        "rmse_zero": rmse(0 * w["y"]),
        "rmse_idm_accel_calibrated": rmse(idm_acc),
        "rmse_gru_ensemble": rmse(p["mean"]),
        "mean_epistemic_std": float(p["epistemic_std"].mean()),
        "ngsim_val_mean_epistemic_std": float(np.nanmean(raw_val["uncertainty"][normal_val])),
        "share_above_ngsim_p95": float((epi_pct > 0.95).mean()),
        "share_above_ngsim_p99": float((epi_pct > 0.99).mean()),
    }
    log(
        f"  open loop: GRU RMSE {open_loop['rmse_gru_ensemble']:.3f}, mean epistemic std "
        f"{open_loop['mean_epistemic_std']:.3f}"
        f" (NGSIM {open_loop['ngsim_val_mean_epistemic_std']:.3f})"
    )

    # ---- 2. closed loop: GRU replay (traces kept for the monitor analysis)
    rec = pad_events(events, dt)
    sl = events.groupby("event_id")["speed_limit_mps"].first().reindex(rec["event_id"]).to_numpy()
    v0_ev = _v0(sl, ev_cfg["v0_unlimited_mps"])
    a_min, a_max = pcfg["replay"]["a_min"], pcfg["replay"]["a_max"]
    log("  replay: GRU ensemble ...")
    gru = simulate(rec, ensemble_controller(ens), dt, H, D, a_min, a_max)
    log("  replay: IDM (spacing-calibrated, v0 from speed limit) ...")
    idm = simulate(rec, idm_controller_v0(sp_params, v0_ev), dt, H, D, a_min, a_max)
    traces = {**{f"rec_{k}": v for k, v in rec.items()}, **{f"sim_{k}": v for k, v in gru.items()}}

    closed = {}

    def record(name, sim, stats=None):
        m = event_metrics(rec, sim, dt)
        summ = summarise(m)
        valid = step_masks(
            {**{f"rec_{k}": v for k, v in rec.items()}, **{f"sim_{k}": v for k, v in sim.items()}}
        )["valid"]
        summ["rms_jerk"] = rms_jerk(sim, valid, dt)
        if stats is not None:
            summ["interventions_per_hour"] = float(
                stats["interventions"].sum() / max(summ["controlled_hours"], 1e-9)
            )
            summ["fallback_time_share"] = float(stats["fallback_steps"].sum() / max(valid.sum(), 1))
        closed[name] = summ
        return m

    record("fallback_idm_only", idm)
    m_gru = record("gru_only", gru)
    closed["human"] = {
        "events": int(len(m_gru)),
        "events_with_violation": int(m_gru["human_violation"].sum()),
    }

    # ---- 3. monitors on the GRU replay, thresholds from NGSIM
    mt = step_masks(traces)
    scores = monitor_scores(raw_scores(traces, D), ecdfs)
    log("  monitor evaluation ...")
    off = offline(
        scores,
        mt,
        thr,
        pcfg["safety"]["horizons_s"],
        budgets,
        s["main_horizon_s"],
        main_b,
        dt,
        s["n_boot"],
        s["bootstrap_stride"],
    )

    # ---- 4. fallback in closed loop
    hold = int(round(s["fallback_hold_s"] / dt))
    for mon in ("kinematic", "uncertainty", "combined"):
        log(f"  replay: GRU + {mon} monitor -> fallback ...")
        ctrl, st = shield_controller(
            ens, sp_params, mon, ecdfs, thr[mon][str(main_b)], hold, len(rec["length"]), v0_ev
        )
        record(f"gru+{mon}", simulate(rec, ctrl, dt, H, D, a_min, a_max), st)

    out = _jsonable(
        {
            "open_loop": open_loop,
            "closed_loop": closed,
            "offline": off,
            "events": len(ids),
            "settings": {
                k: s[k]
                for k in (
                    "horizons_s",
                    "main_horizon_s",
                    "alarm_budgets",
                    "main_alarm_budget",
                    "fallback_hold_s",
                )
            },
        }
    )
    rd = Path(cfg["report_dir"])
    rd.mkdir(parents=True, exist_ok=True)
    (rd / "highd_metrics.json").write_text(json.dumps(out, indent=2))
    _plot(out, epi_pct, rd / "highd_report.png")
    return out


def _plot(out, epi_pct, path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    ax[0].hist(epi_pct, bins=50, range=(0, 1), color="#d1495b")
    ax[0].axvline(0.95, color="k", ls=":", lw=1)
    ax[0].set_xlabel("ensemble disagreement, percentile of NGSIM normal driving")
    ax[0].set_ylabel("highD windows")
    ax[0].set_title("Is the model more uncertain on highD?")

    hz = out["offline"]["ranking"]
    h = str(out["settings"]["main_horizon_s"])
    mons = ["uncertainty", "ttc", "thw", "kinematic", "combined"]
    vals = [hz[h][m]["auroc"] for m in mons]
    ci = np.array([hz[h][m]["auroc_ci95"] for m in mons])
    ax[1].bar(
        mons,
        vals,
        color=["#d1495b", "#8fb3d9", "#2b4a6f", "#3b6ea5", "#5a9e6f"],
        yerr=[np.array(vals) - ci[:, 0], ci[:, 1] - np.array(vals)],
        capsize=3,
    )
    ax[1].axhline(0.5, color="grey", ls=":", lw=1)
    ax[1].set_ylim(0.3, 1.0)
    ax[1].set_ylabel(f"AUROC, failure within {h} s")
    ax[1].set_title("Monitors on highD (NGSIM thresholds)")

    cl = {k: v for k, v in out["closed_loop"].items() if "collisions" in v}
    names = list(cl)
    x = np.arange(len(names))
    ax[2].bar(
        x - 0.2, [cl[k]["collisions"] for k in names], 0.4, color="#d1495b", label="collisions"
    )
    ax[2].bar(
        x + 0.2,
        [cl[k]["events_with_violation"] for k in names],
        0.4,
        color="#3b6ea5",
        label="events with violation",
    )
    ax[2].set_xticks(x, [n.replace("fallback_", "") for n in names], rotation=15, fontsize=8)
    ax[2].set_title("Closed loop on highD")
    ax[2].legend(fontsize=8)
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
