"""Phase 4-5 end to end: fit plausibility, search for failures, compare search methods."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ..safety.evaluate import thresholds
from ..safety.labels import fit_ecdfs, load_traces, monitor_scores, raw_scores, step_masks
from ..safety.run import _jsonable
from .evaluate import Context, run_scenarios
from .methods import distinct, run_method
from .plausibility import Plausibility, extract_manoeuvres
from .space import NAMES, Space


def load_config(path: Path) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    cfg["_policy"] = yaml.safe_load(Path(cfg["policy_config"]).read_text())
    return cfg


def make_context(cfg: dict) -> Context:
    """Trained ensemble, fallback IDM and monitor thresholds, all fixed in Phases 2-3."""
    from ..learn.model import Ensemble

    p = cfg["_policy"]
    dt = p.get("dt", 0.1)
    H = int(round(p["windows"]["history_s"] / dt))
    D = int(round(p["windows"]["delay_s"] / dt))
    s = p["safety"]
    val = load_traces(Path(s["val_traces"]))
    mv = step_masks(val)
    normal = mv["valid"] & ~mv["violation"]
    raw = raw_scores(val, D)
    ecdfs = fit_ecdfs(raw, normal)
    thr = thresholds(monitor_scores(raw, ecdfs), normal, s["alarm_budgets"])
    rep = json.loads((Path(p["replay"]["report_dir"]) / "replay_metrics.json").read_text())
    idm = np.array(list(rep["idm_spacing_calibration"]["params"].values()))
    sc = cfg["scenario"]
    return Context(
        ensemble=Ensemble.load(Path(p["out_dir"])),
        idm_params=idm,
        ecdfs=ecdfs,
        thresholds=thr,
        dt=dt,
        history=H,
        delay=D,
        a_min=p["replay"]["a_min"],
        a_max=p["replay"]["a_max"],
        budget=str(s["main_alarm_budget"]),
        hold=int(round(s["fallback_hold_s"] / dt)),
        horizon=int(round(s["main_horizon_s"] / dt)),
        scenario={k: sc[k] for k in ("duration_s", "stop_hold_s", "reaccel_mps2")},
    )


def _plausibility(cfg: dict) -> Plausibility:
    man = pd.read_parquet(cfg["manoeuvres"])
    f = cfg["fit"]
    return Plausibility(man, f["plausibility_percentile"], f["max_reference"], f["seed"])


# ----------------------------------------------------------------- fit
def fit(cfg: dict, log=print) -> dict:
    p, f = cfg["_policy"], cfg["fit"]
    events = pd.read_parquet(p["events"])
    events = events[events["split"] == f["split"]]
    log(
        f"Extracting lead braking manoeuvres from {events['event_id'].nunique():,} "
        f"{f['split']} events ..."
    )
    man = extract_manoeuvres(events, p.get("dt", 0.1), f["brake_threshold_mps2"], f["min_brake_s"])
    Path(cfg["manoeuvres"]).parent.mkdir(parents=True, exist_ok=True)
    man.to_parquet(cfg["manoeuvres"], index=False)
    plaus = _plausibility(cfg)
    space = Space(cfg["scenario"]["bounds"])
    rng = np.random.default_rng(f["seed"])
    U = space.from_unit(rng.random((50_000, len(NAMES))))
    P = man[list(NAMES)].to_numpy()
    out = {
        "manoeuvres": int(len(man)),
        "kde_fit_manoeuvres": plaus.n_fit,
        "percentile": plaus.percentile,
        "logpdf_threshold": plaus.threshold,
        "share_of_search_box_plausible": float(plaus.plausible(U).mean()),
        "share_of_real_manoeuvres_inside_box": float(space.inside(P).mean()),
        "parameter_quantiles_p1_p50_p99": {
            n: np.percentile(man[n], [1, 50, 99]).round(3).tolist() for n in NAMES
        },
        "full_stop_share": float((man["drop"] >= 1.0).mean()),
        "median_reacceleration_after_brake_mps2": float(
            man.loc[man["reaccel_after"] > 0, "reaccel_after"].median()
        ),
    }
    rd = Path(cfg["report_dir"])
    rd.mkdir(parents=True, exist_ok=True)
    (rd / "plausibility.json").write_text(json.dumps(_jsonable(out), indent=2))
    _plot_fit(man, space, plaus, rd / "plausibility.png")
    return out


# ----------------------------------------------------------------- search
def _summary(res: dict, P: np.ndarray, space: Space, radius: float) -> dict:
    fail = res["f"] < 1.0
    U = space.to_unit(P[fail])
    out = {
        "simulations": int(len(P)),
        "failures": int(fail.sum()),
        "distinct_failures": int(distinct(U, radius).sum()),
        "collisions": int(res["collision"].sum()),
        "first_failure_at": int(np.argmax(fail) + 1) if fail.any() else None,
        "min_f": float(res["f"].min()),
    }
    for mon in ("uncertainty", "kinematic"):
        if f"warned_{mon}" in res and fail.any():
            out[f"warned_{mon}_share"] = float(res[f"warned_{mon}"][fail].mean())
    return out


def _curve(res: dict, P: np.ndarray, space: Space, radius: float) -> list[int]:
    fail = res["f"] < 1.0
    keep = np.zeros(len(P), dtype=bool)
    keep[np.flatnonzero(fail)] = distinct(space.to_unit(P[fail]), radius)
    return np.cumsum(keep).tolist()


def _aggregate(runs: list[dict]) -> dict:
    out = {}
    for k in ("failures", "distinct_failures", "collisions", "min_f"):
        x = np.array([r[k] for r in runs], dtype=float)
        out[k] = {"mean": float(x.mean()), "sd": float(x.std(ddof=1)) if len(x) > 1 else 0.0}
    first = [r["first_failure_at"] for r in runs]
    found = [x for x in first if x is not None]
    out["runs_with_failure"] = f"{len(found)}/{len(runs)}"
    out["first_failure_at_median"] = float(np.median(found)) if found else None
    return out


def search(cfg: dict, log=print) -> dict:
    s = cfg["search"]
    ctx = make_context(cfg)
    plaus = _plausibility(cfg)
    space = Space(cfg["scenario"]["bounds"])
    grid = space.grid(s["grid_levels"])
    grid = grid[plaus.plausible(grid)]
    log(
        f"Plausibility threshold: log-density >= {plaus.threshold:.2f} (p{plaus.percentile:g}"
        f" of held-out real manoeuvres); {len(grid)} plausible grid points"
    )

    results, rows, curves = {}, [], {}
    for name in s["controllers"]:
        results[name], curves[name] = {}, {}
        for method in s["methods"]:
            runs, cs = [], []
            for seed in range(s["seeds"]):
                rng = np.random.default_rng(1000 * seed + 7)
                ev = lambda P, _n=name: run_scenarios(P, _n, ctx)  # noqa: E731
                P, res = run_method(method, ev, s["budget"], space, plaus, rng, s, grid)
                runs.append(_summary(res, P, space, s["distinct_radius"]))
                cs.append(_curve(res, P, space, s["distinct_radius"]))
                fail = np.flatnonzero(res["f"] < 1.0)
                lp = plaus.logpdf(P[fail]) if fail.size else []
                for j, i in enumerate(fail):
                    rows.append(
                        {
                            "controller": name,
                            "method": method,
                            "seed": seed,
                            "order": int(i),
                            **dict(zip(NAMES, P[i], strict=True)),
                            "logpdf": float(lp[j]),
                            **{
                                k: (v[i].item() if hasattr(v[i], "item") else v[i])
                                for k, v in res.items()
                            },
                        }
                    )
            agg = _aggregate(runs)
            results[name][method] = {"runs": runs, **agg}
            n = min(len(c) for c in cs)
            curves[name][method] = np.mean([c[:n] for c in cs], axis=0).tolist()
            d = agg["distinct_failures"]
            log(
                f"  {name:<14} {method:<16} distinct failures {d['mean']:6.1f} ± {d['sd']:4.1f}"
                f"   failures {agg['failures']['mean']:6.1f}"
                f"   runs with failure {agg['runs_with_failure']}"
            )

    # Out-of-distribution check: is the ensemble more uncertain in implausible scenarios?
    rng = np.random.default_rng(99)
    U = space.from_unit(rng.random((s["ood_samples"], len(NAMES))))
    r = run_scenarios(U, "gru", ctx)
    pl = plaus.plausible(U)
    ood = {
        "scenarios": int(len(U)),
        "plausible": int(pl.sum()),
        "median_mean_uncertainty_pct_plausible": float(np.median(r["mean_uncertainty_pct"][pl])),
        "median_mean_uncertainty_pct_implausible": float(np.median(r["mean_uncertainty_pct"][~pl])),
        "share_above_p98_plausible": float((r["mean_uncertainty_pct"][pl] > 0.98).mean()),
        "share_above_p98_implausible": float((r["mean_uncertainty_pct"][~pl] > 0.98).mean()),
        "failure_rate_plausible": float(r["failure"][pl].mean()),
        "failure_rate_implausible": float(r["failure"][~pl].mean()),
    }

    out = _jsonable(
        {
            "plausibility": {
                "threshold": plaus.threshold,
                "percentile": plaus.percentile,
                "plausible_grid_points": int(len(grid)),
            },
            "settings": {
                k: s[k] for k in ("budget", "seeds", "grid_levels", "distinct_radius", "bo")
            },
            "results": results,
            "curves_distinct_failures": curves,
            "ood_check": ood,
        }
    )
    rd = Path(cfg["report_dir"])
    rd.mkdir(parents=True, exist_ok=True)
    (rd / "search_metrics.json").write_text(json.dumps(out, indent=2))
    pd.DataFrame(rows).to_csv(rd / "failures.csv", index=False)
    _plot_search(out, pd.DataFrame(rows), space, rd / "search_report.png", s["budget"])
    return out


def worst_failures(cfg: dict, controller: str, k: int) -> pd.DataFrame:
    """Most critical distinct plausible failures found for ``controller`` (any method).

    Ties in criticality (all collisions have f = 0) are broken by plausibility, so the
    exported scenarios are the most realistic of the worst ones.
    """
    df = pd.read_csv(Path(cfg["report_dir"]) / "failures.csv")
    # most critical first; among equally critical (e.g. collisions), most typical first
    df = df[df["controller"] == controller].sort_values(
        ["f", "logpdf"], ascending=[True, False], kind="mergesort"
    )
    space = Space(cfg["scenario"]["bounds"])
    keep = distinct(space.to_unit(df[list(NAMES)].to_numpy()), cfg["search"]["distinct_radius"])
    return df[keep].head(k).reset_index(drop=True)


# ----------------------------------------------------------------- plots
def _plot_fit(man, space, plaus, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 6, figsize=(20, 3.4))
    for a, n in zip(ax[:5], NAMES, strict=True):
        a.hist(man[n].clip(*np.percentile(man[n], [0.5, 99.5])), bins=60, color="#3b6ea5")
        a.axvline(space.lo[NAMES.index(n)], color="k", ls=":")
        a.axvline(space.hi[NAMES.index(n)], color="k", ls=":")
        a.set_xlabel(n)
    s = man.sample(min(len(man), 4000), random_state=0)
    ok = plaus.plausible(s[list(NAMES)].to_numpy())
    ax[5].scatter(s["v0"], s["decel"], s=3, c=np.where(ok, "#5a9e6f", "#d1495b"))
    ax[5].set_xlabel("v0 [m/s]")
    ax[5].set_ylabel("decel [m/s²]")
    ax[5].set_title("real manoeuvres (red: below threshold)", fontsize=8)
    fig.suptitle("NGSIM lead braking manoeuvres (dotted: search bounds)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _plot_search(out, fails, space, path, budget):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {
        "grid": "#8c8c8c",
        "mc_uniform": "#3b6ea5",
        "mc_naturalistic": "#5a9e6f",
        "bo": "#d1495b",
    }
    ctrls = list(out["curves_distinct_failures"])
    fig, ax = plt.subplots(2, max(len(ctrls), 2), figsize=(5 * max(len(ctrls), 2), 8.5))
    for j, c in enumerate(ctrls):
        for m, y in out["curves_distinct_failures"][c].items():
            ax[0, j].plot(np.arange(1, len(y) + 1), y, color=colors.get(m), label=m)
        ax[0, j].set_title(f"{c}: distinct plausible failures found")
        ax[0, j].set_xlabel("simulations")
        ax[0, j].legend(fontsize=8)
    g = fails[fails["controller"] == ctrls[0]] if len(fails) else fails
    for j, (xa, ya) in enumerate([("v0", "decel"), ("thw0", "dv0")]):
        for m in colors:
            d = g[g["method"] == m] if len(g) else g
            if len(d):
                ax[1, j].scatter(d[xa], d[ya], s=8, alpha=0.6, color=colors[m], label=m)
        ax[1, j].set_xlim(space.lo[NAMES.index(xa)], space.hi[NAMES.index(xa)])
        ax[1, j].set_ylim(space.lo[NAMES.index(ya)], space.hi[NAMES.index(ya)])
        ax[1, j].set_xlabel(xa)
        ax[1, j].set_ylabel(ya)
        ax[1, j].set_title(f"{ctrls[0]}: where the failures are", fontsize=9)
    for a in ax[1, 2:]:
        a.axis("off")
    for a in ax.flat:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
