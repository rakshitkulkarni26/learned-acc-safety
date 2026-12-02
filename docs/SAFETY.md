# Phase 3: does the policy know when it is about to fail?

Command: `lacc safety evaluate` (settings in the `safety` section of `configs/policy_gru.yaml`).

## Inputs

- **Test replay** from Phase 2b: the GRU ensemble drives 4,537 test events behind recorded leaders; every step stores gap, speed, acceleration and the ensemble's disagreement (epistemic std).
- **Validation replay**: the same for the 1,292 validation events, created automatically on first run. Used only to set thresholds.

## Labels (as in the experiment protocol)

- **Violation step:** collision, TTC < 1 s, or time headway < 0.3 s (ego speed > 1 m/s).
- **Failure event:** a run of violation steps; it starts at its *onset*.
- **Positive step:** a failure onset occurs within the next 3 s (1.5 s and 5 s as sensitivity). Steps already in violation are excluded, because announcing an ongoing failure is trivial.

## Monitors

| Monitor | Raw signal | Meaning |
|---|---|---|
| uncertainty | ensemble std of predicted acceleration | "the models disagree" |
| ttc | 1 / TTC | "closing in fast" |
| thw | 1 / time headway | "following too close" |
| kinematic | TTC or headway | the conventional engineering monitor |
| combined | uncertainty or kinematic | does uncertainty add anything? |

Each raw signal is converted to its **percentile among normal driving steps on validation**, so all monitors share one scale. A monitor made of several signals takes the highest percentile. All monitors use the same delayed observation as the policy (0.5 s old).

## Thresholds: equal alarm budget

A monitor that alarms all the time catches every failure, so monitors must be compared at an equal cost. The threshold of each monitor is set on **validation** so that it is in alarm during a fixed share of normal driving time: 1 %, **2 % (main)** or 5 %. Test data never influences thresholds.

## Metrics

**RQ1 (ranking, offline):** AUROC and AUPRC of each monitor for "failure within the horizon", with 95 % bootstrap confidence intervals that resample whole events.

**RQ2 (warning, offline, per budget):**
- share of failures with at least one alarm in the 3 s before onset
- median lead time (first alarm to onset)
- false alarms per hour: alarm episodes during normal driving with no failure in the following 3 s
- complementarity: failures warned only by uncertainty, only by kinematic, by both, by neither

**RQ3 (closed loop, test):** when the monitor alarms, the fallback controller (IDM calibrated on spacing) takes over for at least 2 s and as long as the alarm lasts. Compared setups:

| Setup | Protocol baseline |
|---|---|
| fallback IDM only | 1 |
| GRU only | 2 |
| GRU + kinematic monitor | 3 |
| GRU + uncertainty monitor | 4 |
| GRU + combined monitor | 5 |

Reported: collisions, events with violation, spacing RMSE against the human (how human-like the driving stays), RMS jerk (comfort), interventions per hour, share of time in fallback.

## Outputs

| File | Content |
|---|---|
| `reports/safety/safety_metrics.json` | Thresholds, all offline and closed-loop metrics |
| `reports/safety/safety_report.png` | AUROC with CIs, warned share vs false alarms, closed-loop comparison, an example collision |
| `data/processed/ngsim/replay_val_traces.npz` | Validation replay (local only) |

## Results (4,537 test events, 63 h; thresholds from 1,292 validation events)

Final run on 2 Dec 2026 with the retrained model (I-80 lane 6 included). The first run (21 Oct, 4,037 test events) is summarised at the end of this section.

### RQ1: ranking of pre-failure moments (failure onset within 3 s; 6,124 positive steps, rate 0.27 %)

| Monitor | AUROC [95 % CI] | AUPRC [95 % CI] |
|---|---|---|
| uncertainty | 0.648 [0.617–0.666] | 0.0073 [0.0058–0.0091] |
| ttc | 0.779 [0.750–0.799] | 0.0250 [0.0201–0.0297] |
| thw | 0.838 [0.814–0.858] | 0.0278 [0.0188–0.0396] |
| kinematic (ttc or thw) | **0.850** [0.830–0.865] | **0.0344** [0.0271–0.0416] |
| combined (+ uncertainty) | 0.844 [0.826–0.860] | 0.0326 [0.0258–0.0394] |

Sensitivity: with a 1.5 s horizon, uncertainty reaches AUROC 0.75 vs 0.94 for the kinematic monitor; with 5 s, 0.60 vs 0.78. Ensemble disagreement is informative (AUROC above 0.5, AUPRC about 2.7× the base rate) but clearly weaker than the kinematic monitor at every horizon, and the confidence intervals never overlap.

### RQ2: warnings at an alarm budget of 2 % of normal driving

| Monitor | Failures warned in the 3 s before onset | Median lead time | False alarms per hour | Alarm time on test |
|---|---|---|---|---|
| uncertainty | 9.2 % | 0.7 s | 42.3 | **0.3 %** |
| kinematic | **93.4 %** | 0.8 s | 44.1 | 2.0 % |
| combined | 87.3 % | 0.7 s | 43.9 | 1.4 % |

Of 228 failure events, 0 were warned only by uncertainty, 192 only by the kinematic monitor, 21 by both and 15 by neither. At a 5 % budget the uncertainty monitor warns before 45 % of failures (kinematic 96 %); at 1 %, 5 % (kinematic 82 %).

**Why the uncertainty monitor is so much weaker at a fixed budget:** its threshold is set on validation so that it alarms during 2 % of normal driving, but on test it alarmed during only 0.3 %. Ensemble disagreement is systematically lower on the test drivers than on the validation drivers (mean 0.040 vs 0.048 m/s²), so a threshold calibrated on one group of drivers does not transfer to another. The kinematic monitor's alarm time transfers exactly (2.0 % on test). This calibration shift, not only the ranking quality, is what makes uncertainty hard to use as a stand-alone trigger.

### RQ3: closed loop, alarm hands control to the fallback (≥ 2 s)

| Setup | Collisions | Events with violation | Spacing RMSE vs human | RMS jerk | Interventions per hour | Time in fallback |
|---|---|---|---|---|---|---|
| fallback IDM only | 0 | 9 | 4.86 m | 1.35 m/s³ | – | – |
| GRU only | 38 | 208 | 4.16 m | 0.97 m/s³ | – | – |
| GRU + kinematic | **0** | **14** | 4.44 m | 1.76 m/s³ | 43.7 | 3.1 % |
| GRU + uncertainty | 25 | 191 | 4.22 m | 1.01 m/s³ | 14.6 | 1.2 % |
| GRU + combined | 0 | 27 | 4.41 m | 1.68 m/s³ | 34.4 | 2.9 % |

### Answers

1. **RQ1/RQ2:** On in-distribution traffic, ensemble disagreement rises before failures, but it is clearly weaker than a TTC/headway monitor and caught none of the 15 failures (of 228) that the kinematic monitor missed. Its threshold also does not transfer between driver groups.
2. **RQ3:** The hybrid of learned policy + kinematic monitor + rule-based fallback removes all 38 collisions and comes close to the fallback's safety (14 vs 9 violation events), while staying more human-like than the fallback alone (spacing RMSE 4.44 vs 4.86 m). The fallback is active 3.1 % of the time.
3. Adding uncertainty to the kinematic monitor at the same alarm budget makes things slightly worse (27 vs 14 violation events): the budget is split across more signals.
4. **Cost:** hard switching between controllers raises RMS jerk from 0.97 (GRU alone) to 1.76 m/s³. Blending instead of switching is an obvious improvement.

These are in-distribution results. Phase 4 (docs/SCENARIOS.md) tests the same monitors on searched scenarios, further from the training data: there uncertainty warns before 40 % of GRU failures instead of 9 %.

**First run (21 Oct, before the lane fix; 4,037 test events):** same conclusions. Uncertainty AUROC 0.72 vs kinematic 0.88; warned share at 2 % budget 49 % vs 93 %; GRU alone 30 collisions; hybrid 0 collisions and 8 violation events.

## Limitations

- In-distribution only: training, validation and test all come from NGSIM. Unfamiliar situations are tested with the scenario search (docs/SCENARIOS.md) and highD (docs/HIGHD.md).
- Thresholds are fixed on one group of drivers (validation) and applied to another (test); for uncertainty this shift is large (see RQ2).
- The deep ensemble captures epistemic uncertainty only; a confidently wrong policy is invisible to it (see `tests/test_safety.py`).
- Failures are defined by the same kinematic quantities (TTC, headway) that the kinematic monitor watches. This favours the kinematic monitor by construction, and is reported as such.
