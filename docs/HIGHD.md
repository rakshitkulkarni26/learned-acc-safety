# Cross-dataset evaluation on highD

Commands: `lacc highd prepare`, then `lacc highd evaluate` (settings in `configs/highd.yaml`).

## Why

On NGSIM test data (same roads, same year as training), ensemble uncertainty was informative but added nothing beyond a TTC/headway monitor (docs/SAFETY.md). The open question is whether uncertainty becomes useful on traffic **unlike the training data**. highD is the test: German motorways, drone video, 2017–2018, mostly free-flowing traffic at much higher speeds than NGSIM's congested US traffic.

This is a **cross-dataset generalisation** test. Country, year, road layout, speed, vehicle mix and recording method all change at once, so a result cannot be attributed to one single factor.

## Data

highD: 60 recordings at 6 locations near Cologne, 25 Hz, ~420 m road sections, about 110,000 vehicles. Free for non-commercial research after registration; redistribution of the data or modified versions is not allowed. Raw and processed files stay in `data/` (ignored by git); only code and aggregate results are published.

## Processing (`src/lacc/data/highd.py`)

| Step | Choice | Reason |
|---|---|---|
| Coordinates | Front position along the driving direction: s = x + length (direction 2) or s = −x (direction 1); speed and acceleration flipped to the driving direction | highD's x, y is the upper-left corner of the bounding box in image coordinates, and the two carriageways move in opposite x directions |
| Gap | s_leader − length_leader − s_ego | Same definition as NGSIM |
| Kinematics | highD's own speed and acceleration | Already smoothed by the dataset authors; drone positions are far less noisy than NGSIM's |
| Events | Car as ego, same leader and lane, **≥ 10 s** (NGSIM: 15 s); same plausibility filters | A ~420 m section at 100–130 km/h is visible for only 12–15 s |
| Rate | Linear interpolation from 25 Hz to 10 Hz | The policy works at 10 Hz |
| Sample | 4,000 random events (seed 0) | Similar size to the NGSIM test set |

Tests in `tests/test_highd.py` check both driving directions, the gap, the resampling and the speed limit on synthetic files in the exact highD format.

## What stays fixed from NGSIM

The trained ensemble, the windows (3 s input, 0.5 s delay), the IDM parameters and the monitor thresholds (percentile scale and 1/2/5 % alarm budgets set on the NGSIM validation replay). Nothing is re-tuned on highD.

**One adaptation:** IDM's desired speed v0 is set to each recording's speed limit, or 36.1 m/s (130 km/h) where there is none. The NGSIM calibration produced v0 ≈ 20 m/s (73 km/h); applied unchanged, IDM would brake hard on every free-flowing motorway, which says nothing about its car-following. Desired speed describes the road, not the driving style. All other IDM parameters stay as calibrated. The GRU has no desired-speed input and is used unchanged.

## Outputs

`reports/highd/highd_metrics.json` and `highd_report.png`: open-loop accuracy; ensemble disagreement relative to NGSIM (share of highD moments above NGSIM's 95th/99th percentile); monitor AUROC/AUPRC, warnings and false alarms at the NGSIM thresholds; closed loop for IDM, GRU and the three monitor-triggered fallbacks; violations of the recorded humans for reference.

## Results

To be filled in after the run.

## Reference

The highD terms of use require citing the dataset in any work that uses it:

R. Krajewski, J. Bock, L. Kloeker and L. Eckstein, "The highD Dataset: A Drone Dataset of Naturalistic Vehicle Trajectories on German Highways for Validation of Highly Automated Driving Systems," *2018 21st International Conference on Intelligent Transportation Systems (ITSC)*, pp. 2118–2125, 2018.
