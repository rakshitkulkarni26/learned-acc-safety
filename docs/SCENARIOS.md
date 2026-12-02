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

## Results

To be filled in after the run on the final (lane-fixed) model.
