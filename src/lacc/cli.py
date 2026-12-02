"""Command-line entry point: ``lacc demo``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from .controllers import IDM
from .metrics import kpis, time_to_collision
from .scenarios import LeadBrake
from .sim import VehicleParams, simulate


def _plot(trace, path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ttc = time_to_collision(trace.gap, trace.v_ego, trace.v_lead)
    fig, ax = plt.subplots(4, 1, figsize=(8, 8), sharex=True)
    ax[0].plot(trace.t, trace.v_ego * 3.6, label="ego")
    ax[0].plot(trace.t, trace.v_lead * 3.6, "--", label="lead")
    ax[0].set_ylabel("speed [km/h]")
    ax[0].legend(loc="lower left")
    ax[1].plot(trace.t, trace.gap)
    ax[1].set_ylabel("gap [m]")
    ax[2].plot(trace.t, trace.a_ego, label="actual")
    ax[2].plot(trace.t, trace.a_cmd, ":", label="command")
    ax[2].set_ylabel("accel [m/s²]")
    ax[2].legend(loc="lower left")
    ax[3].plot(trace.t, ttc)
    ax[3].set_ylim(0, 15)
    ax[3].set_ylabel("TTC [s]")
    ax[3].set_xlabel("time [s]")
    for a in ax:
        a.grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def run_demo(config_path: Path, out_dir: Path) -> dict:
    cfg = yaml.safe_load(config_path.read_text())
    scenario = LeadBrake(**cfg.get("scenario", {}))
    controller = IDM(**cfg.get("idm", {}))
    params = VehicleParams(**cfg.get("vehicle", {}))

    trace = simulate(
        controller,
        scenario.lead_profile(),
        v_ego0=scenario.v_ego0,
        v_lead0=scenario.v_lead0,
        gap0=scenario.gap0,
        duration=scenario.duration,
        dt=cfg.get("dt", 0.1),
        params=params,
    )
    result = {"scenario": scenario.as_dict(), "kpis": kpis(trace)}

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "demo_kpis.json").write_text(json.dumps(result, indent=2))
    _plot(trace, out_dir / "demo_trace.png", "IDM baseline: lead-vehicle braking")
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="lacc")
    sub = parser.add_subparsers(dest="cmd", required=True)
    demo = sub.add_parser("demo", help="run the baseline demo scenario (no dataset needed)")
    demo.add_argument("--config", type=Path, default=Path("configs/demo.yaml"))
    demo.add_argument("--out", type=Path, default=Path("reports"))

    data = sub.add_parser("data", help="dataset download and preparation")
    data_sub = data.add_subparsers(dest="data_cmd", required=True)
    dl = data_sub.add_parser("download", help="download the NGSIM trajectory CSV (~1.5 GB)")
    dl.add_argument("--out", type=Path, default=Path("data/raw/ngsim_trajectories.csv"))
    prep = data_sub.add_parser("prepare", help="clean, smooth, extract events, split")
    prep.add_argument("--config", type=Path, default=Path("configs/data_ngsim.yaml"))

    pol = sub.add_parser("policy", help="learned car-following policy (Phase 2)")
    pol_sub = pol.add_subparsers(dest="policy_cmd", required=True)
    win = pol_sub.add_parser("windows", help="slice events into training windows")
    win.add_argument("--config", type=Path, default=Path("configs/policy_gru.yaml"))
    tr = pol_sub.add_parser("train", help="train the GRU ensemble and evaluate it")
    tr.add_argument("--config", type=Path, default=Path("configs/policy_gru.yaml"))
    tr.add_argument("--members", type=int, help="override ensemble size (e.g. 1 for a quick test)")
    tr.add_argument(
        "--max-train-windows", type=int, help="subsample training data for a quick test"
    )
    rp = pol_sub.add_parser("replay", help="closed-loop replay of test events (Phase 2b)")
    rp.add_argument("--config", type=Path, default=Path("configs/policy_gru.yaml"))
    rp.add_argument("--max-events", type=int, help="replay a random subset for a quick test")

    hd = sub.add_parser("highd", help="cross-dataset evaluation on highD")
    hd_sub = hd.add_subparsers(dest="highd_cmd", required=True)
    for name, text in (
        ("prepare", "highD recordings -> car-following events"),
        ("evaluate", "NGSIM-trained policy and monitors on highD"),
    ):
        sp = hd_sub.add_parser(name, help=text)
        sp.add_argument("--config", type=Path, default=Path("configs/highd.yaml"))

    sc = sub.add_parser("scenarios", help="plausible scenario search + OpenSCENARIO (Phases 4-5)")
    sc_sub = sc.add_subparsers(dest="scenarios_cmd", required=True)
    for name, text in (
        ("fit", "measure real lead braking manoeuvres and fit the plausibility model"),
        ("search", "compare grid / Monte Carlo / Bayesian optimisation for finding failures"),
        ("export", "write the worst failures as OpenSCENARIO files"),
        ("esmini", "re-run the exported OpenSCENARIO files in esmini and compare"),
    ):
        sp = sc_sub.add_parser(name, help=text)
        sp.add_argument("--config", type=Path, default=Path("configs/scenarios.yaml"))
        if name == "search":
            sp.add_argument("--quick", action="store_true", help="small budget, 1 seed (test run)")
        if name == "esmini":
            sp.add_argument(
                "--esmini-bin",
                type=Path,
                required=True,
                help="esmini bin folder containing esmini(.exe) and dat2csv(.exe)",
            )

    saf = sub.add_parser("safety", help="failure warnings and fallback (Phase 3)")
    saf_sub = saf.add_subparsers(dest="safety_cmd", required=True)
    ev = saf_sub.add_parser("evaluate", help="monitors offline + closed-loop fallback on test")
    ev.add_argument("--config", type=Path, default=Path("configs/policy_gru.yaml"))
    ev.add_argument(
        "--max-events", type=int, help="use a random subset of test events (quick test)"
    )

    args = parser.parse_args(argv)

    if args.cmd == "demo":
        result = run_demo(args.config, args.out)
        print("KPIs:")
        for k, v in result["kpis"].items():
            print(f"  {k:<20} {v:.3f}" if isinstance(v, float) else f"  {k:<20} {v}")
        print(f"Wrote {args.out / 'demo_kpis.json'} and {args.out / 'demo_trace.png'}")

    elif args.cmd == "data" and args.data_cmd == "download":
        from .data.ngsim import download

        print(f"Downloading NGSIM to {args.out} ...")
        download(args.out)

    elif args.cmd == "data" and args.data_cmd == "prepare":
        from .data.pipeline import prepare

        report = prepare(args.config)
        print("\nRecordings found:")
        for rec, info in report["clean"]["recordings"].items():
            print(f"  {rec:<12} {info['vehicles']:>5} vehicles  {info['duration_min']:>5} min")
        print(f"\nEvents: {report['events']['events']}  ({report['events']['event_hours']} h)")
        print(f"Per split (events): {report['splits']['events_per_split']}")
        print(f"Test recordings: {report['splits']['test_recordings']}")
        for w in report["warnings"]:
            print(f"WARNING: {w}")
        print("\nReport: reports/data_ngsim/data_report.json and data_report.png")

    elif args.cmd == "policy" and args.policy_cmd == "windows":
        from .learn.train import load_config, make_windows

        cfg = load_config(args.config)
        print(f"Building windows from {cfg['events']} ...")
        for split, info in make_windows(cfg).items():
            print(
                f"  {split:<5} {info['windows']:>9,} windows  {info['events']:>6,} events"
                f"  ({info['artefact_targets']:,} artefact targets)"
            )
        print(f"Saved {cfg['windows_file']}")

    elif args.cmd == "policy" and args.policy_cmd == "train":
        from .learn.train import load_config, train_ensemble

        cfg = load_config(args.config)
        if args.members:
            cfg["train"]["members"] = args.members
        if args.max_train_windows:
            cfg["train"]["max_train_windows"] = args.max_train_windows
        m = train_ensemble(cfg)
        print("\nOpen-loop RMSE of acceleration [m/s^2]       val     test")
        for key, label in [
            ("rmse_zero", "predict 0"),
            ("rmse_idm_default", "IDM, textbook parameters"),
            ("rmse_idm_calibrated", "IDM, calibrated on train"),
            ("rmse_gru_ensemble", "GRU ensemble"),
        ]:
            print(f"  {label:<38} {m['val'][key]:6.3f}   {m['test'][key]:6.3f}")
        print(
            f"\nMean epistemic std  val {m['val']['mean_epistemic_std']:.3f}"
            f"  test {m['test']['mean_epistemic_std']:.3f} m/s^2"
        )
        print(
            "Spearman(epistemic std, |error|)  "
            + "  ".join(
                f"{s} {m[s]['spearman_epistemic_vs_abs_error']:.2f}"
                if m[s]["spearman_epistemic_vs_abs_error"] is not None
                else f"{s} n/a (needs 2+ members)"
                for s in ("val", "test")
            )
        )
        print(f"\nModels: {cfg['out_dir']}   Report: {cfg['report_dir']}/policy_report.png")

    elif args.cmd == "policy" and args.policy_cmd == "replay":
        from .learn.replay import run
        from .learn.train import load_config

        cfg = load_config(args.config)
        if args.max_events:
            cfg["replay"]["max_events"] = args.max_events
        out = run(cfg)
        r = out["results"]
        names = [
            ("idm_accel_calibrated", "IDM, calibrated on acceleration"),
            ("idm_spacing_calibrated", "IDM, calibrated on spacing"),
            ("gru_ensemble", "GRU ensemble"),
        ]
        print(
            "\nClosed-loop replay                 spacing RMSE [m]  speed RMSE  collisions"
            "  events w/ violation"
        )
        print("                                   mean   median     [m/s]")
        for key, label in names:
            x = r[key]
            print(
                f"  {label:<32} {x['spacing_rmse_mean']:5.2f}  {x['spacing_rmse_median']:6.2f}"
                f"   {x['speed_rmse_mean']:6.2f}     {x['collisions']:>5}     "
                f"{x['events_with_violation']:>5} / {x['events']}"
            )
        h = r["human"]
        print(
            f"  {'Human (recorded)':<32}    -       -         -          -      "
            f"{h['events_with_violation']:>5} / {h['events']}"
        )
        rd = cfg["replay"]["report_dir"] + (f"_subset{args.max_events}" if args.max_events else "")
        print(f"\nReport: {rd}/replay_report.png")

    elif args.cmd == "highd":
        import yaml

        cfg = yaml.safe_load(args.config.read_text())
        if args.highd_cmd == "prepare":
            from .data.highd import prepare as prepare_highd

            print(f"Reading highD from {cfg['raw_dir']} ...")
            r = prepare_highd(cfg)
            print(
                f"\nRecordings: {r['recordings']}   events: {r['events']:,}"
                f"   ({r['event_hours']} h)"
            )
            print(f"Ego speed p1/p50/p99 [m/s]: {r['v_ego_mps_p1_p50_p99']}")
            print(f"Gap p1/p50/p99 [m]:          {r['gap_m_p1_p50_p99']}")
            print(f"Saved {cfg['events']}")
        else:
            from .crossdata import run as run_highd

            out = run_highd(cfg)
            o = out["open_loop"]
            print("\nOpen loop on highD (RMSE acceleration, m/s^2)")
            print(
                f"  predict 0 {o['rmse_zero']:.3f}   IDM {o['rmse_idm_accel_calibrated']:.3f}"
                f"   GRU ensemble {o['rmse_gru_ensemble']:.3f}"
            )
            print(
                f"  ensemble disagreement: mean {o['mean_epistemic_std']:.3f} m/s^2 "
                f"(NGSIM {o['ngsim_val_mean_epistemic_std']:.3f}); above NGSIM p95: "
                f"{o['share_above_ngsim_p95'] * 100:.1f} %, above p99: "
                f"{o['share_above_ngsim_p99'] * 100:.1f} %"
            )
            _print_safety(out)
            print(
                "  human (recorded): "
                f"{out['closed_loop']['human']['events_with_violation']} events with violation"
            )
            print(f"\nReport: {cfg['report_dir']}/highd_report.png")

    elif args.cmd == "scenarios":
        _scenarios(args)

    elif args.cmd == "safety" and args.safety_cmd == "evaluate":
        from .learn.train import load_config
        from .safety.run import run as run_safety

        cfg = load_config(args.config)
        out = run_safety(cfg, max_events=args.max_events)
        _print_safety(out)
        rd = cfg["safety"]["report_dir"] + (f"_subset{args.max_events}" if args.max_events else "")
        print(f"\nReport: {rd}/safety_report.png")


def _scenarios(args) -> None:
    from .search import run as srun

    cfg = srun.load_config(args.config)
    rd = cfg["report_dir"]
    if args.scenarios_cmd == "fit":
        r = srun.fit(cfg)
        print(
            f"\nReal lead braking manoeuvres: {r['manoeuvres']:,} "
            f"({r['full_stop_share'] * 100:.1f} % to a full stop)"
        )
        print("Parameter p1 / p50 / p99:")
        for k, v in r["parameter_quantiles_p1_p50_p99"].items():
            print(f"  {k:<6} {v[0]:8.2f} {v[1]:8.2f} {v[2]:8.2f}")
        print(
            f"Real manoeuvres inside the search box: "
            f"{r['share_of_real_manoeuvres_inside_box'] * 100:.1f} %"
        )
        print(
            f"Search box that is plausible:          "
            f"{r['share_of_search_box_plausible'] * 100:.1f} %"
        )
        print(f"\nReport: {rd}/plausibility.json and plausibility.png")
    elif args.scenarios_cmd == "search":
        if args.quick:
            cfg["search"].update(budget=100, seeds=1, ood_samples=200)
            cfg["report_dir"] = rd = rd + "_quick"
        out = srun.search(cfg)
        print("\nRQ4  Plausible failures found per run (mean ± sd over seeds)")
        print(
            "     controller      method            simulations  failures   distinct   "
            "collisions  1st failure at (median)"
        )
        for c, ms in out["results"].items():
            for m, r in ms.items():
                sims = int(np.mean([x["simulations"] for x in r["runs"]]))
                first = r["first_failure_at_median"]
                print(
                    f"     {c:<15} {m:<17} {sims:>6}    {r['failures']['mean']:6.1f}   "
                    f"{r['distinct_failures']['mean']:5.1f} ± {r['distinct_failures']['sd']:4.1f}"
                    f"   {r['collisions']['mean']:6.1f}     "
                    f"{'-' if first is None else f'{first:.0f}'} ({r['runs_with_failure']} runs)"
                )
        g = out["results"].get("gru", {})
        shares = [(m, r["runs"]) for m, r in g.items()]
        u = [x.get("warned_uncertainty_share") for _, rs in shares for x in rs]
        k = [x.get("warned_kinematic_share") for _, rs in shares for x in rs]
        u, k = [x for x in u if x is not None], [x for x in k if x is not None]
        if u:
            print(
                f"\n     GRU failures warned within 3 s (mean over runs): uncertainty "
                f"{np.mean(u) * 100:.0f} %, kinematic {np.mean(k) * 100:.0f} %"
            )
        o = out["ood_check"]
        print(
            f"     Uncertainty out of distribution: median scenario-mean percentile "
            f"{o['median_mean_uncertainty_pct_plausible']:.3f} (plausible) vs "
            f"{o['median_mean_uncertainty_pct_implausible']:.3f} (implausible)"
        )
        print(f"\nReport: {rd}/search_report.png, search_metrics.json, failures.csv")
    elif args.scenarios_cmd == "export":
        from .search.export import export

        worst = srun.worst_failures(cfg, cfg["export"]["controller"], cfg["export"]["top_k"])
        if worst.empty:
            print("No failures found for this controller; nothing to export.")
            return
        export(cfg, srun.make_context(cfg), worst)
        print(f"\nOpenSCENARIO files: {cfg['export']['out_dir']}")
    elif args.scenarios_cmd == "esmini":
        from .search.export import check_esmini

        check_esmini(cfg, args.esmini_bin)
        print(f"\nResults: {cfg['export']['out_dir']}/esmini_check.json")


def _print_safety(out: dict) -> None:
    s = out["settings"]
    h, b = str(s["main_horizon_s"]), str(s["main_alarm_budget"])
    rk = out["offline"]["ranking"][h]
    print(
        f"\nRQ1  Failure onset within {h} s"
        f"  (positives {rk['positives']:,}, rate {rk['positive_rate']:.4f})"
    )
    print("     monitor        AUROC [95% CI]          AUPRC [95% CI]")
    for m in ("uncertainty", "ttc", "thw", "kinematic", "combined"):
        r = rk[m]
        print(
            f"     {m:<13} {r['auroc']:.3f} [{r['auroc_ci95'][0]:.3f}-{r['auroc_ci95'][1]:.3f}]"
            f"    {r['auprc']:.4f} [{r['auprc_ci95'][0]:.4f}-{r['auprc_ci95'][1]:.4f}]"
        )
    al = out["offline"]["alarms"][b]
    print(
        f"\nRQ2  Alarm budget {float(b) * 100:.0f} % of normal driving (thresholds from validation)"
    )
    print("     monitor        warned   median lead   false alarms/h   alarm time (test)")
    for m in ("uncertainty", "kinematic", "combined"):
        r = al[m]
        print(
            f"     {m:<13} {r['warned_share'] * 100:5.1f} %    {r['median_lead_s']:5.1f} s"
            f"        {r['false_alarms_per_hour']:6.1f}"
            f"          {r['alarm_time_share'] * 100:4.1f} %"
        )
    c = out["offline"]["complementarity_main"]
    print(
        f"     failures warned only by uncertainty: {c['uncertainty_only']}, only by kinematic: "
        f"{c['kinematic_only']}, by both: {c['both']}, by neither: {c['neither']}"
    )
    print(
        "\nRQ3  Closed loop on test        collisions  events w/ violation  spacing RMSE  RMS jerk"
        "  interventions/h  fallback time"
    )
    for name, r in out["closed_loop"].items():
        if "collisions" not in r:  # e.g. the recorded-human reference row
            continue
        extra = (
            f"   {r['interventions_per_hour']:8.1f}       {r['fallback_time_share'] * 100:5.1f} %"
            if "interventions_per_hour" in r
            else ""
        )
        print(
            f"     {name:<26} {r['collisions']:>6}"
            f"     {r['events_with_violation']:>6} / {r['events']}"
            f"      {r['spacing_rmse_mean']:6.2f} m   {r['rms_jerk']:5.2f}{extra}"
        )


if __name__ == "__main__":
    main()
