"""Export critical scenarios to ASAM OpenSCENARIO 1.x and re-run them in esmini.

Each exported scenario is a pair of files:

- ``<name>.xosc``: the **lead vehicle** is described by the logical scenario's
  parameters (``ParameterDeclarations``: speeds, braking rate, hold time,
  re-acceleration) and driven by standard ``SpeedAction`` events, so any
  OpenSCENARIO tool can replay the manoeuvre against its own ACC by replacing
  the ego. The **ego** follows the timed trajectory our learned policy drove in
  closed loop (``FollowTrajectoryAction``), so the failure itself is reproduced.
- ``road.xodr``: a straight two-lane road (OpenDRIVE).

``check_esmini`` runs every exported file in esmini (free, open source) and
compares esmini's gap and lead speed with our simulator. Agreement shows that
the parameter-to-OpenSCENARIO mapping is right, i.e. that the exported files
really describe the scenarios that were searched.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluate import Context, simulate_scenarios
from .space import NAMES

LENGTH = 4.5  # m, both vehicles (gap = bumper to bumper, as in the simulator)
X_START = 50.0  # m, ego front bumper position on the road at t = 0
LANE_Y = -1.75  # m, centre of the first right-hand lane (lane width 3.5 m)


def _road(path: Path) -> None:
    from scenariogeneration import xodr

    road = xodr.create_road(xodr.Line(3000), id=0, left_lanes=0, right_lanes=2, lane_width=3.5)
    odr = xodr.OpenDrive("straight_road")
    odr.add_road(road)
    odr.adjust_roads_and_lanes()
    odr.write_xml(str(path))


def scenario_values(p: np.ndarray, ctx: Context) -> dict[str, float]:
    v0, thw0, dv0, decel, drop = map(float, p)
    v_end = v0 * (1 - drop)
    v_end = 0.0 if v_end < 0.05 else v_end
    v_ego = max(v0 + dv0, 0.0)
    return {
        "LeadSpeed": v0,
        "EgoSpeed": v_ego,
        "InitGap": thw0 * v_ego,
        "BrakeRate": decel,
        "EndSpeed": v_end,
        "HoldTime": ctx.scenario["stop_hold_s"] if v_end == 0.0 else 0.0,
        "ReaccelRate": ctx.scenario["reaccel_mps2"],
        "Duration": ctx.scenario["duration_s"],
    }


def _vehicle(name: str):
    from scenariogeneration import xosc

    bb = xosc.BoundingBox(1.8, LENGTH, 1.5, 0.0, 0.0, 0.75)
    fa = xosc.Axle(0.5, 0.8, 1.6, 1.4, 0.4)
    ra = xosc.Axle(0.0, 0.8, 1.6, -1.4, 0.4)
    return xosc.Vehicle(name, xosc.VehicleCategory.car, bb, fa, ra, 70, 10, 10)


def write_xosc(path: Path, road: str, values: dict, t: np.ndarray, ego_front: np.ndarray) -> None:
    """One concrete scenario. ``ego_front`` is the ego front-bumper position at times ``t``."""
    from scenariogeneration import xosc

    params = xosc.ParameterDeclarations()
    for k, v in values.items():
        params.add_parameter(xosc.Parameter(k, xosc.ParameterType.double, f"{v:.6f}"))

    ents = xosc.Entities()
    ents.add_scenario_object("Ego", _vehicle("ego_car"))
    ents.add_scenario_object("Lead", _vehicle("lead_car"))

    init = xosc.Init()
    step = xosc.TransitionDynamics(xosc.DynamicsShapes.step, xosc.DynamicsDimension.time, 0)
    x_ego = X_START - LENGTH / 2
    x_lead = X_START + values["InitGap"] + LENGTH / 2
    init.add_init_action("Ego", xosc.TeleportAction(xosc.WorldPosition(x_ego, LANE_Y, 0, 0)))
    init.add_init_action("Ego", xosc.AbsoluteSpeedAction("$EgoSpeed", step))
    init.add_init_action("Lead", xosc.TeleportAction(xosc.WorldPosition(x_lead, LANE_Y, 0, 0)))
    init.add_init_action("Lead", xosc.AbsoluteSpeedAction("$LeadSpeed", step))

    # lead: brake at a constant rate, (hold), accelerate back
    brake = xosc.Event("lead_brake", xosc.Priority.override)
    brake.add_action(
        "brake",
        xosc.AbsoluteSpeedAction(
            "$EndSpeed",
            xosc.TransitionDynamics(
                xosc.DynamicsShapes.linear, xosc.DynamicsDimension.rate, "$BrakeRate"
            ),
        ),
    )
    brake.add_trigger(
        xosc.ValueTrigger(
            "at_start",
            0,
            xosc.ConditionEdge.none,
            xosc.SimulationTimeCondition(0, xosc.Rule.greaterOrEqual),
        )
    )
    drive_off = xosc.Event("lead_drive_off", xosc.Priority.override)
    drive_off.add_action(
        "reaccelerate",
        xosc.AbsoluteSpeedAction(
            "$LeadSpeed",
            xosc.TransitionDynamics(
                xosc.DynamicsShapes.linear, xosc.DynamicsDimension.rate, "$ReaccelRate"
            ),
        ),
    )
    drive_off.add_trigger(
        xosc.ValueTrigger(
            "after_brake",
            "$HoldTime",
            xosc.ConditionEdge.rising,
            xosc.StoryboardElementStateCondition(
                xosc.StoryboardElementType.event,
                "lead_brake",
                xosc.StoryboardElementState.endTransition,
            ),
        )
    )
    lead_man = xosc.Maneuver("lead_manoeuvre")
    lead_man.add_event(brake)
    lead_man.add_event(drive_off)
    lead_mg = xosc.ManeuverGroup("lead_group")
    lead_mg.add_actor("Lead")
    lead_mg.add_maneuver(lead_man)

    # ego: the trajectory driven by the policy under test in closed loop
    poly = xosc.Polyline(
        [float(x) for x in t],
        [xosc.WorldPosition(float(x - LENGTH / 2), LANE_Y, 0, 0) for x in X_START + ego_front],
    )
    traj = xosc.Trajectory("policy_trajectory", False)
    traj.add_shape(poly)
    follow = xosc.FollowTrajectoryAction(
        traj, xosc.FollowingMode.position, xosc.ReferenceContext.absolute, 1, 0
    )
    ego_ev = xosc.Event("ego_replay", xosc.Priority.override)
    ego_ev.add_action("follow", follow)
    ego_ev.add_trigger(
        xosc.ValueTrigger(
            "at_start",
            0,
            xosc.ConditionEdge.none,
            xosc.SimulationTimeCondition(0, xosc.Rule.greaterOrEqual),
        )
    )
    ego_man = xosc.Maneuver("ego_manoeuvre")
    ego_man.add_event(ego_ev)
    ego_mg = xosc.ManeuverGroup("ego_group")
    ego_mg.add_actor("Ego")
    ego_mg.add_maneuver(ego_man)

    act = xosc.Act(
        "act",
        xosc.ValueTrigger(
            "start",
            0,
            xosc.ConditionEdge.none,
            xosc.SimulationTimeCondition(0, xosc.Rule.greaterOrEqual),
        ),
    )
    act.add_maneuver_group(lead_mg)
    act.add_maneuver_group(ego_mg)
    story = xosc.Story("story")
    story.add_act(act)
    stop = xosc.ValueTrigger(
        "end",
        0,
        xosc.ConditionEdge.rising,
        xosc.SimulationTimeCondition(float(t[-1]), xosc.Rule.greaterThan),
        "stop",
    )
    sb = xosc.StoryBoard(init, stop)
    sb.add_story(story)
    sce = xosc.Scenario(
        path.stem,
        "learned-acc-safety (lacc)",
        params,
        ents,
        sb,
        xosc.RoadNetwork(roadfile=road),
        xosc.Catalog(),
    )
    sce.write_xml(str(path))


def export(cfg: dict, ctx: Context, worst: pd.DataFrame, log=print) -> list[dict]:
    """Write OpenSCENARIO + our reference trajectories for the selected failures."""
    out_dir = Path(cfg["export"]["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    _road(out_dir / "road.xodr")
    controller = cfg["export"]["controller"]
    P = worst[list(NAMES)].to_numpy()
    rec, sim = simulate_scenarios(P, controller, ctx)
    k0, dt = ctx.k0, ctx.dt
    index = []
    for i, p in enumerate(P):
        name = f"failure_{i + 1:02d}_{controller.replace('+', '_')}"
        ok = ~np.isnan(sim["gap"][i])
        last = int(np.flatnonzero(ok)[-1])
        ks = np.arange(k0, last + 1)
        t = (ks - k0) * dt
        # ego front-bumper position, integrated like the simulator
        v = sim["v"][i, ks]
        ego_front = np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * dt)])
        values = scenario_values(p, ctx)
        write_xosc(out_dir / f"{name}.xosc", "road.xodr", values, t, ego_front)
        lead_rear = ego_front + sim["gap"][i, ks]
        pd.DataFrame(
            {
                "t": t,
                "ego_front_x": ego_front,
                "ego_v": v,
                "lead_rear_x": lead_rear,
                "lead_v": rec["v_lead"][i, ks],
                "gap": sim["gap"][i, ks],
            }
        ).to_csv(out_dir / f"{name}_reference.csv", index=False)
        entry = {
            "name": name,
            **dict(zip(NAMES, map(float, p), strict=True)),
            "f": float(worst["f"].iloc[i]),
            "collision": bool(sim["collided"][i]),
            "min_gap_m": float(np.nanmin(sim["gap"][i, ks])),
            "controlled_s": float(t[-1]),
            "parameters": values,
        }
        index.append(entry)
        flag = "  COLLISION" if entry["collision"] else ""
        log(
            f"  {name}.xosc  v0={p[0]:.1f} m/s decel={p[3]:.2f} m/s^2 drop={p[4]:.2f}"
            f"  min gap {entry['min_gap_m']:.2f} m{flag}"
        )
    (out_dir / "index.json").write_text(json.dumps(index, indent=2))
    return index


# ----------------------------------------------------------------- esmini
def _read_esmini_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, skipinitialspace=True)
    df.columns = [c.strip().lower() for c in df.columns]
    name_col = next(c for c in df.columns if c in ("name", "entity_name", "entityname"))
    df = df.rename(columns={name_col: "name"})
    df["name"] = df["name"].astype(str).str.strip()
    return df[["time", "name", "x", "speed"]]


def compare(reference: pd.DataFrame, esmini: pd.DataFrame) -> dict:
    """Gap and lead-speed difference between esmini and our simulator."""
    ego = esmini[esmini["name"] == "Ego"].sort_values("time")
    lead = esmini[esmini["name"] == "Lead"].sort_values("time")
    t = reference["t"].to_numpy()
    t = t[t <= min(ego["time"].max(), lead["time"].max())]
    ex = np.interp(t, ego["time"], ego["x"])
    lx = np.interp(t, lead["time"], lead["x"])
    lv = np.interp(t, lead["time"], lead["speed"])
    gap = (lx - LENGTH / 2) - (ex + LENGTH / 2)
    ref = reference.iloc[: len(t)]
    return {
        "compared_s": float(t[-1]) if len(t) else 0.0,
        "max_abs_gap_diff_m": float(np.max(np.abs(gap - ref["gap"].to_numpy()))),
        "max_abs_lead_speed_diff_mps": float(np.max(np.abs(lv - ref["lead_v"].to_numpy()))),
        "esmini_min_gap_m": float(gap.min()),
        "reference_min_gap_m": float(ref["gap"].min()),
    }


def _run(cmd: list[str], cwd: Path) -> None:
    """Run an esmini tool; on failure show its own output (and esmini's log.txt)."""
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, errors="replace")
    if p.returncode != 0:
        logfile = cwd / "log.txt"
        tail = logfile.read_text(errors="replace")[-2000:] if logfile.exists() else ""
        raise RuntimeError(
            f"{Path(cmd[0]).name} failed (exit code {p.returncode}).\n"
            f"Command: {' '.join(cmd)}\n--- output ---\n{(p.stdout + p.stderr)[-2000:]}"
            f"\n--- log.txt ---\n{tail}"
        )


def check_esmini(cfg: dict, esmini_dir: Path, log=print) -> list[dict]:
    """Run each exported scenario headless in esmini and compare with our simulator."""
    out_dir = Path(cfg["export"]["out_dir"])

    def exe(n: str) -> Path | None:
        return next((p for p in (esmini_dir / n, esmini_dir / f"{n}.exe") if p.exists()), None)

    esmini_dir = Path(esmini_dir)
    esmini, dat2csv = exe("esmini"), exe("dat2csv")
    if esmini is None or dat2csv is None:
        raise FileNotFoundError(
            f"esmini and dat2csv not found in {esmini_dir} (use its bin folder)"
        )
    out_dir = out_dir.resolve()  # esmini runs inside out_dir, so all paths must be absolute
    results = []
    for entry in json.loads((out_dir / "index.json").read_text()):
        xosc_path = out_dir / f"{entry['name']}.xosc"
        dat = out_dir / f"{entry['name']}_esmini.dat"
        _run(
            [
                str(esmini.resolve()),
                "--headless",
                "--osc",
                str(xosc_path),
                "--fixed_timestep",
                "0.01",
                "--record",
                str(dat),
            ],
            out_dir,
        )
        _run([str(dat2csv.resolve()), str(dat)], out_dir)
        ref = pd.read_csv(out_dir / f"{entry['name']}_reference.csv")
        r = {"name": entry["name"], **compare(ref, _read_esmini_csv(dat.with_suffix(".csv")))}
        results.append(r)
        log(
            f"  {r['name']}: max |gap diff| {r['max_abs_gap_diff_m']:.3f} m, max |lead speed diff|"
            f" {r['max_abs_lead_speed_diff_mps']:.3f} m/s, min gap esmini "
            f"{r['esmini_min_gap_m']:.2f} m vs ours {r['reference_min_gap_m']:.2f} m"
        )
    (out_dir / "esmini_check.json").write_text(json.dumps(results, indent=2))
    return results
