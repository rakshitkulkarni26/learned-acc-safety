# Scenario search (Phases 4–5)

Commands (settings in `configs/scenarios.yaml`):

```bash
pip install -e ".[dev,ml,scenarios]"   # adds scikit-learn (Gaussian process) and scenariogeneration
lacc scenarios fit       # real lead braking manoeuvres -> plausibility model
lacc scenarios search    # grid vs Monte Carlo vs Bayesian optimisation, three controllers
lacc scenarios export    # worst failures of the learned policy -> OpenSCENARIO 1.3 + OpenDRIVE
lacc scenarios esmini --esmini-bin <path to esmini/bin>   # re-run them in esmini and compare
```

## Why

Phases 2–3 tested the policy only behind leaders that really drove in NGSIM. Real traffic rarely contains critical situations, so replay can miss failures. Scenario search asks the opposite question: **which realistic situations make the policy fail, and how cheaply can they be found?** (RQ4 in the protocol.)

The catch is realism. An optimiser will happily find failures in situations that never happen (a lead braking at 8 m/s² from 90 km/h with a 0.3 s gap). Such failures say nothing about the policy. Here every scenario must pass a **plausibility constraint** measured on real traffic before it is simulated.

## Logical scenario (`src/lacc/search/space.py`)

The lead vehicle brakes at a constant rate, possibly to a stop, waits, and drives off again. Five parameters:

| Parameter | Meaning | Search range |
|---|---|---|
| `v0` | lead speed when braking starts | 1.5–25 m/s |
| `thw0` | ego time headway at that moment | 0.3–6 s |
| `dv0` | ego speed − lead speed (+ = closing) | −4 to +4 m/s |
| `decel` | lead braking rate | 0.3–4 m/s² |
| `drop` | share of its speed the lead loses (1 = full stop) | 0.02–1 |

After braking the lead holds standstill for 2 s (only if it stopped) and accelerates back to `v0` at 1 m/s². Each scenario runs 30 s after braking starts.

Scenarios are simulated with **exactly the Phase 2–3 machinery**: the same replay simulator, 0.5 s input delay, 3 s input window, acceleration limits, fallback IDM, monitor thresholds and failure definition. Before braking there is a 3.4 s warm-up at constant speeds to fill the input window.

## Plausibility (`src/lacc/search/plausibility.py`)

1. Every braking manoeuvre of a lead vehicle in the NGSIM **training** events is found: lead acceleration below −0.5 m/s² for at least 0.5 s, not cut by the event boundary, no interpolation artefacts, both cars faster than 1 m/s.
2. The same five parameters are measured at the start of each manoeuvre.
3. A Gaussian kernel density estimate (KDE) is fitted on half of them (log scale for `thw0` and `decel`, logit for `drop`).
4. The threshold is the 1st percentile of the KDE log-density of the **other half** (held out). A scenario is plausible if its log-density is at least that high, i.e. it is at least as typical as all but the 1 % least typical real manoeuvres. The ego must also move faster than 1 m/s, like in the measured data, and the scenario must not start in a violation (TTC ≥ 1 s when the lead starts braking), so every failure happens after the controller has had a chance to act.

Plausibility is a **constraint, never part of the objective** (protocol). It costs no simulation, so every method only simulates plausible scenarios.

## Objective (`src/lacc/search/evaluate.py`)

Criticality of one scenario: `f = min over time of min(TTC / 1 s, THW / 0.3 s)`, with `f = 0` for a collision. **`f < 1` is exactly the protocol's safety violation**, so the objective and the failure definition cannot drift apart.

## Search methods (`src/lacc/search/methods.py`)

| Method | How it picks scenarios |
|---|---|
| Grid | 5 levels per parameter (3,125 points), plausible points only, in random order |
| Monte Carlo, uniform | uniformly random inside the plausible region |
| Monte Carlo, naturalistic | drawn from the real-traffic distribution (what test driving on public roads would meet) |
| Bayesian optimisation | a Gaussian process (Matérn 5/2) learns `f` from all simulations so far; each batch of 25 takes the candidates with the highest probability of failure P(f < 1) that are at least 0.1 (unit cube) away from each other and from failures already found |

Each method gets 500 simulations per run, 5 runs with different seeds. Failures closer than 0.2 in the unit cube count as one **distinct** failure. This radius is larger than BO's diversity rule (0.1), so BO's own spacing does not automatically make its failures count as distinct.

Controllers under test: the GRU ensemble alone, GRU + kinematic monitor → IDM fallback (the Phase 3 hybrid), and the fallback IDM alone.

Two extra checks link back to RQ1–3:
- For every GRU failure found: did the uncertainty or the kinematic monitor alarm in the 3 s before it (same thresholds as Phase 3)?
- Out of distribution: 1,000 scenarios drawn uniformly from the whole box, ignoring plausibility. Is the ensemble more uncertain in the implausible ones?

## OpenSCENARIO export and esmini (`src/lacc/search/export.py`)

The most critical distinct failures of the GRU (ties broken by plausibility, so the most realistic collisions come first) are written as OpenSCENARIO 1.3 files with a straight OpenDRIVE road:
- the **lead** is described by `ParameterDeclarations` (speeds, braking rate, hold time, re-acceleration) and standard `SpeedAction` events, so another tool can replay the manoeuvre against its own ACC by replacing the ego;
- the **ego** follows the timed trajectory the GRU drove (`FollowTrajectoryAction`), so the failure itself is reproduced.

`lacc scenarios esmini` runs each file headless in [esmini](https://github.com/esmini/esmini) (free, open source) and compares esmini's gap and lead speed with this project's simulator. Small differences show the files really describe the searched scenarios.

## Results (final model, 2 Dec 2026)

### Plausibility model

44,119 real lead braking manoeuvres in the NGSIM training split (2.7 % to a full stop). Median: lead speed 9.3 m/s, headway 1.75 s, braking 0.94 m/s², speed lost 15 %. 96.8 % of real manoeuvres lie inside the search box; 23 % of the box is plausible.

### RQ4: plausible failures found in 500 simulations (mean ± sd over 5 runs)

| Controller | Method | Failures | Distinct failures | Collisions | First failure after (median) |
|---|---|---|---|---|---|
| GRU | grid (283 plausible points) | 12.0 | 12.0 | 6.0 | 11 simulations |
| GRU | Monte Carlo, uniform | 19.0 | 15.4 ± 3.2 | 6.8 | 27 |
| GRU | Monte Carlo, naturalistic | 6.6 | 5.0 ± 2.4 | 1.6 | 53 |
| GRU | **Bayesian optimisation** | **374.0** | **86.0 ± 3.9** | 131.4 | 27 |
| GRU + kinematic → IDM | grid | 0 | 0 | 0 | – |
| GRU + kinematic → IDM | Monte Carlo, uniform | 0.2 | 0.2 ± 0.4 | 0 | (1 of 5 runs) |
| GRU + kinematic → IDM | Monte Carlo, naturalistic | 0 | 0 | 0 | – |
| GRU + kinematic → IDM | **Bayesian optimisation** | 9.6 | **5.0 ± 1.0** | **0** | 62 |
| IDM alone | all four methods | 0 | 0 | 0 | – |

- **Bayesian optimisation finds 5.6× more distinct plausible failures than uniform Monte Carlo and 17× more than naturalistic sampling** for the same number of simulations. Its first failure comes as early as with uniform sampling (the first 50 simulations are random); after that, almost every pick fails.
- **Naturalistic sampling** (what test driving on real roads would meet) finds the fewest: about 1 failure per 100 simulations.
- **The Phase 3 hybrid holds up under search.** No method found a collision. BO found about 5 distinct near-misses per run (lowest criticality f = 0.69: headway briefly below 0.3 s or TTC just below 1 s), mostly at low speed with the lead braking hard to a stop. **IDM alone** never violated the safety limits.
- Grid search is competitive with uniform Monte Carlo per simulation here, but it only has 283 plausible points at 5 levels and stops there.

### Where the GRU fails

Searched GRU failures (all methods) sit at short to medium headway (median 0.75 s for BO, 0.8 s for Monte Carlo) and moderate-to-firm lead braking (median about 2 m/s²); about a third end in a collision. Most are at city-traffic speeds (median lead speed 8 m/s), but 18 % are above 15 m/s.

The five exported collisions (most realistic first):

| Scenario | Lead speed | Headway | Closing speed | Braking | Speed lost | Collision after |
|---|---|---|---|---|---|---|
| failure_01 | 1.5 m/s | 0.97 s | +1.6 m/s | 1.12 m/s² | 98 % | 2.5 s |
| failure_02 | 5.7 m/s | 1.09 s | +1.8 m/s | 1.78 m/s² | 99 % | 3.4 s |
| failure_03 | 6.1 m/s | 0.75 s | +0.7 m/s | 2.28 m/s² | 74 % | 2.5 s |
| failure_04 | 24.9 m/s | 1.49 s | −3.8 m/s | 2.77 m/s² | 29 % | 29.1 s |
| failure_05 | 21.2 m/s | 0.73 s | +1.1 m/s | 1.96 m/s² | 12 % | 27.7 s |

Two kinds of failure appear:
1. **Stop-and-go (01–03):** the lead brakes to (almost) a stop and the GRU stops too late, the same pattern as the 38 NGSIM replay collisions.
2. **Motorway speed (04–05):** new compared with replay. The collision comes late (after 28–29 s), when the lead is back at cruising speed: the GRU slowly closes the gap at 20–25 m/s. These speeds are above 99 % of NGSIM ego speeds (18 m/s), so the policy is outside its training range. The plausibility check covers the manoeuvre at the moment braking starts, not the long cruise afterwards, which is a limitation of this logical scenario.

### Do the monitors warn before searched failures?

Before GRU failures found by the search (3 s horizon, Phase 3 thresholds), the kinematic monitor alarmed in **98–100 %** of cases and the uncertainty monitor in **32–47 %** (40 % on average over all runs). On NGSIM replay the uncertainty monitor warned before only 9 % of failures, so ensemble disagreement is clearly more useful on searched situations than on in-distribution traffic, but still well behind TTC/headway.

**Out-of-distribution check:** of 1,000 scenarios drawn uniformly from the whole box, 210 are plausible. The median per-scenario uncertainty percentile is 0.43 for plausible and **0.71 for implausible** scenarios, and 6.7 % vs 0.5 % of scenarios have mean uncertainty above the 98th percentile of normal driving. The GRU fails in 17 % of implausible but only 3.8 % of plausible scenarios. Ensemble disagreement therefore does detect unfamiliar situations, even though it is a weak warning signal for individual failures.

### OpenSCENARIO + esmini

All five exported collisions re-run in esmini (headless, 0.01 s step) reproduce the result of this project's simulator:

| Scenario | Max gap difference | Max lead speed difference | Minimum gap esmini / ours |
|---|---|---|---|
| failure_01 | 0.009 m | 0.000 m/s | −0.02 / −0.01 m |
| failure_02 | 0.032 m | 0.000 m/s | −0.12 / −0.09 m |
| failure_03 | 0.026 m | 0.006 m/s | −0.05 / −0.03 m |
| failure_04 | 0.044 m | 0.006 m/s | −1.41 / −1.37 m |
| failure_05 | 0.027 m | 0.009 m/s | −0.20 / −0.18 m |

The small differences come from esmini's finer time step. The parameterised lead manoeuvre in the `.xosc` files therefore reproduces the searched scenarios; anyone can replay them with their own ACC by replacing the ego.

### Limitations

- One logical scenario family (lead braking, longitudinal only). Cut-ins, lane changes and multi-vehicle interactions are not covered.
- Plausibility is measured at the start of the manoeuvre only; the 30 s that follow (e.g. long cruising at 25 m/s) are not checked against real traffic.
- Plausibility comes from NGSIM, which is mostly congested US traffic; "realistic" here means realistic for that traffic.
- BO's advantage is measured in distinct failures at a fixed budget; with a different distinctness radius the ratio changes (the radius was fixed before the final run, see the protocol).
