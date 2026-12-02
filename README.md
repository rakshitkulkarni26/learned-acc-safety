# When does a learned ACC fail, and does it know?

![CI](https://github.com/rakshitkulkarni26/learned-acc-safety/actions/workflows/ci.yml/badge.svg)

Learned components are entering driving functions such as Adaptive Cruise Control, but they are hard to validate: the scenario space is huge and a learned controller can fail in situations nobody thought to test.

This project trains a car-following policy on real traffic data and asks:

> **When does the policy's own uncertainty give actionable early warning of safety failures, and does acting on that warning improve closed-loop safety beyond a conventional safety monitor?**

A second question: can those failures be found efficiently **without** relying on unrealistic scenario parameters?

Definitions, baselines and metrics are fixed in advance in [`docs/EXPERIMENT_PROTOCOL.md`](docs/EXPERIMENT_PROTOCOL.md). New here? Start with [`docs/PROJECT_GUIDE.md`](docs/PROJECT_GUIDE.md).

## Pipeline

```
NGSIM / highD ─► data pipeline ─► learned policy (GRU deep ensemble) ─┐
                      │                                                ▼
                      └─► scenario distributions ─► closed-loop simulator + safety shield
                                                                       │
                                     scenario search (MC / grid / BO) ◄┘
                                                                       │
                              KPIs, uncertainty evaluation, OpenSCENARIO export → esmini
```

## Status

| Phase | Content | Status |
|---|---|---|
| 0 | Repo, CI, deterministic simulator, IDM baseline, KPIs, experiment protocol | ✅ |
| 1 | NGSIM pipeline: recording detection, smoothing, event extraction, leakage-safe splits — **13,411 events, 177 vehicle-hours** | ✅ |
| 2 | Learned policy: GRU deep ensemble — **32 % lower acceleration RMSE than calibrated IDM**; closed-loop replay on 4,537 test events | ✅ |
| 3 | Uncertainty vs TTC/headway monitors at equal alarm budget; monitor-triggered fallback — **hybrid removes all 38 collisions** | ✅ |
| 4 | Plausibility-constrained scenario search (plausibility measured on 44k real braking manoeuvres), OpenSCENARIO 1.3 export — **all exported failures reproduced in esmini (gap within 5 cm)** | ✅ |
| 5 | Bayesian optimisation vs grid / Monte Carlo (RQ4) — **5.6× more distinct failures than Monte Carlo** ✅; highD cross-dataset test ⏳ (data download pending); technical report ⏳ | 🔧 |

## Quickstart (no dataset needed)

```bash
git clone https://github.com/rakshitkulkarni26/learned-acc-safety.git
cd learned-acc-safety
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"

pytest                      # unit + scenario regression tests
lacc demo                   # IDM baseline, lead vehicle braking
```

`lacc demo` writes `reports/demo_kpis.json` and `reports/demo_trace.png`.

## Real data (NGSIM)

```bash
lacc data download          # ~1.5 GB public US DOT trajectory data
lacc data prepare           # car-following events + data quality report
```

Processing choices and their validation: [`docs/DATA.md`](docs/DATA.md).

## Learned policy (Phase 2)

```bash
pip install -e ".[dev,ml]"  # adds PyTorch
lacc policy windows         # events -> 3 s input windows + targets
lacc policy train           # 5-member GRU ensemble, compared with calibrated IDM
lacc policy replay          # closed loop: the model drives behind recorded leaders
```

Results (test split, 4,537 events, 63 h): the GRU ensemble is the most human-like controller (spacing RMSE 4.2 m vs 4.9 m for spacing-calibrated IDM) but collides in 38 events (0.8 %, mostly slow stop-and-go contact), while spacing-calibrated IDM has none. Details: [`docs/POLICY.md`](docs/POLICY.md).

## Failure warnings and fallback (Phase 3)

```bash
lacc safety evaluate        # uncertainty vs TTC/headway monitors; fallback on alarm
```

Results on the test split (thresholds set on validation, alarm budget 2 % of normal driving):

| | Collisions | Events with violation | Spacing RMSE vs human |
|---|---|---|---|
| Rule-based fallback (IDM) only | 0 | 9 | 4.86 m |
| Learned policy (GRU ensemble) only | 38 | 208 | 4.16 m |
| GRU + TTC/headway monitor → fallback | **0** | **14** | 4.44 m |
| GRU + uncertainty monitor → fallback | 25 | 191 | 4.22 m |

Ensemble disagreement does rise before failures (AUROC 0.65) but is clearly weaker than a TTC/headway monitor (0.85) on in-distribution traffic, and it caught none of the 15 failures (of 228) that the kinematic monitor missed. Its alarm threshold also does not transfer between driver groups: set to alarm 2 % of the time on validation drivers, it alarmed only 0.3 % of the time on test drivers. Method and full results: [`docs/SAFETY.md`](docs/SAFETY.md).

## Scenario search (Phases 4–5)

```bash
pip install -e ".[dev,ml,scenarios]"   # adds scikit-learn and scenariogeneration
lacc scenarios fit          # real lead braking manoeuvres -> plausibility model
lacc scenarios search       # grid vs Monte Carlo vs Bayesian optimisation (RQ4)
lacc scenarios export       # worst failures -> OpenSCENARIO + OpenDRIVE
lacc scenarios esmini --esmini-bin path/to/esmini/bin   # re-run them in esmini
```

Every searched scenario must be at least as typical as 99 % of 44,119 real lead braking manoeuvres measured in NGSIM, and must not start in a violation.

Distinct plausible failures found in 500 simulations (mean of 5 runs):

| Controller | Grid | Monte Carlo (naturalistic) | Monte Carlo (uniform) | Bayesian optimisation |
|---|---|---|---|---|
| GRU ensemble | 12 | 5.0 | 15.4 | **86.0** |
| GRU + TTC/headway monitor → fallback | 0 | 0 | 0.2 | 5.0 near-misses, **0 collisions** |
| Fallback IDM | 0 | 0 | 0 | 0 |

Bayesian optimisation finds 5.6× more distinct failures than uniform Monte Carlo; sampling like real traffic finds the fewest. Searched failures include motorway-speed collisions that the NGSIM replay never showed. On searched failures, uncertainty warned 40 % of the time (vs 9 % on replay) and it is clearly higher in implausible scenarios, so it detects unfamiliar situations, but TTC/headway still warned before 99 %. The five most realistic collisions are exported as OpenSCENARIO 1.3 and reproduce in esmini to within 5 cm. Method and results: [`docs/SCENARIOS.md`](docs/SCENARIOS.md).

## Cross-dataset test on highD

```bash
lacc highd prepare          # highD (German motorways, licence required) -> car-following events
lacc highd evaluate         # NGSIM-trained policy and monitors on unseen traffic
```

Method: [`docs/HIGHD.md`](docs/HIGHD.md). The highD data itself is never committed.

## Repository layout

```
src/lacc/        simulator, controllers, scenarios, metrics, CLI
src/lacc/data/   NGSIM and highD loading, cleaning, smoothing, event extraction, splits
src/lacc/learn/  training windows, GRU ensemble, IDM baselines, training, closed-loop replay
src/lacc/safety/ failure labels, monitors, AUROC/AUPRC, monitor-triggered fallback
src/lacc/search/ logical scenario, plausibility model, grid/MC/BO search, OpenSCENARIO export
src/lacc/crossdata.py  cross-dataset evaluation on highD
tests/           unit tests, safety invariants, scenario regression, synthetic-data pipeline tests
configs/         versioned scenario / controller / vehicle / data parameters
docs/            experiment protocol (pre-registered definitions), data processing
data/            local only, never committed
reports/         generated outputs
```

## Scope and honesty notes

- The learned model imitates human drivers (behaviour cloning). It is the **system under test**, not a proposed safe ACC.
- The safety shield is inspired by RSS, with its assumptions documented; it is not a full RSS implementation.
- This is SOTIF-oriented validation work, not an ISO 21448 compliance claim.
- Uncertainty-aware control, safety shields and scenario-based testing are established research areas. The contribution here is a controlled comparison and a reproducible open pipeline.

## Data

See [`data/README.md`](data/README.md). No dataset files are stored in this repository.

## License

MIT, see [LICENSE](LICENSE).
