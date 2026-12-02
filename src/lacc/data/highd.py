"""highD (German motorways, drone video, 25 Hz) -> car-following events at 10 Hz.

highD is used only for **evaluation** (cross-dataset generalisation): the policy is
trained on NGSIM and never sees highD. The licence forbids redistributing highD,
so raw and processed files stay in data/ (ignored by git).

File format (per recording XX = 01..60):
- XX_tracks.csv: frame, id, x, y (upper-left corner of the bounding box, m),
  width (= vehicle length), xVelocity, xAcceleration, precedingId, laneId, ...
- XX_tracksMeta.csv: id, width, class (Car/Truck), drivingDirection
  (1 = upper lanes, moving towards -x; 2 = lower lanes, moving towards +x), ...
- XX_recordingMeta.csv: id, frameRate, locationId, speedLimit (m/s, -1 = none), ...

Conversion: every vehicle gets a *longitudinal* front position ``s`` that grows
in its driving direction: s = x + length (direction 2) or s = -x (direction 1).
Speed and acceleration are flipped to the driving direction the same way. The gap
to the leader is then s_leader - length_leader - s_ego, as for NGSIM.
highD trajectories are already smoothed by the dataset authors, so their speed
and acceleration columns are used directly.
"""

from __future__ import annotations

import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd

TRACK_COLS = ["frame", "id", "x", "width", "xVelocity", "xAcceleration", "precedingId", "laneId"]


def find_recordings(raw_dir: str | Path) -> list[str]:
    """Paths of all *_tracks.csv files below raw_dir, sorted."""
    return sorted(glob.glob(os.path.join(str(raw_dir), "**", "*_tracks.csv"), recursive=True))


def load_recording(tracks_path: str) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    tracks = pd.read_csv(tracks_path, usecols=TRACK_COLS)
    meta = pd.read_csv(tracks_path.replace("_tracks.csv", "_tracksMeta.csv"))
    rec = pd.read_csv(tracks_path.replace("_tracks.csv", "_recordingMeta.csv")).iloc[0].to_dict()
    return tracks, meta, rec


def longitudinal(tracks: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """Add driving-direction quantities: s (front position), v, a, length, class."""
    m = meta.set_index("id")
    direction = tracks["id"].map(m["drivingDirection"]).to_numpy()
    sign = np.where(direction == 2, 1.0, -1.0)
    length = tracks["width"].to_numpy(dtype=float)
    x = tracks["x"].to_numpy(dtype=float)
    return tracks.assign(
        s=np.where(direction == 2, x + length, -x),
        v=sign * tracks["xVelocity"].to_numpy(dtype=float),
        a=sign * tracks["xAcceleration"].to_numpy(dtype=float),
        length=length,
        cls=tracks["id"].map(m["class"]).astype(str).to_numpy(),
        direction=direction,
    )


def _runs(df: pd.DataFrame) -> np.ndarray:
    new = (
        df["id"].ne(df["id"].shift())
        | df["frame"].diff().ne(1)
        | df["precedingId"].ne(df["precedingId"].shift())
        | df["laneId"].ne(df["laneId"].shift())
    )
    return np.cumsum(new.to_numpy()) - 1


def recording_events(
    tracks: pd.DataFrame,
    meta: pd.DataFrame,
    rec: dict,
    dt: float = 0.1,
    min_duration_s: float = 10.0,
    ego_classes: tuple[str, ...] = ("Car",),
    max_abs_accel: float = 8.0,
    min_gap_m: float = 0.5,
) -> tuple[pd.DataFrame, dict]:
    """Car-following events of one recording, resampled to ``dt``."""
    fps = float(rec.get("frameRate", 25))
    df = longitudinal(tracks, meta).sort_values(["id", "frame"], kind="mergesort")
    lead = df[["frame", "id", "s", "v", "a", "length", "cls"]].rename(
        columns={
            "id": "precedingId",
            "s": "s_lead",
            "v": "v_lead",
            "a": "a_lead",
            "length": "length_lead",
            "cls": "class_lead",
        }
    )
    ego = df[(df["precedingId"] > 0) & df["cls"].isin(ego_classes)]
    m = ego.merge(lead, on=["frame", "precedingId"], how="inner").sort_values(
        ["id", "frame"], kind="mergesort"
    )
    m = m.reset_index(drop=True)
    m["gap"] = m["s_lead"] - m["length_lead"] - m["s"]
    m["run"] = _runs(m)

    min_frames = int(round(min_duration_s * fps))
    size = m.groupby("run")["frame"].transform("size")
    bad = (
        (m["gap"] < min_gap_m)
        | (m["a"].abs() > max_abs_accel)
        | (m["a_lead"].abs() > max_abs_accel)
        | (m["v"] < -0.5)
        | (m["v_lead"] < -0.5)
    )
    run_bad = bad.groupby(m["run"]).transform("any")
    stats = {
        "candidate_runs": int(m["run"].nunique()),
        "runs_too_short": int(m.loc[size < min_frames, "run"].nunique()),
        "runs_rejected_implausible": int(m.loc[(size >= min_frames) & run_bad, "run"].nunique()),
    }
    keep = m[(size >= min_frames) & ~run_bad]

    rows = []
    for _, g in keep.groupby("run", sort=False):
        t_src = (g["frame"].to_numpy() - g["frame"].iloc[0]) / fps
        t = np.arange(0.0, t_src[-1] + 1e-9, dt)
        out = {
            c: np.interp(t, t_src, g[c].to_numpy(dtype=float))
            for c in ("gap", "v", "v_lead", "a", "a_lead")
        }
        rows.append(
            pd.DataFrame(
                {
                    "ego_id": int(g["id"].iloc[0]),
                    "leader_id": int(g["precedingId"].iloc[0]),
                    "frame_id": np.arange(len(t)),
                    "t": t,
                    "lane": int(g["laneId"].iloc[0]),
                    "gap": out["gap"],
                    "v_ego": out["v"],
                    "v_lead": out["v_lead"],
                    "a_ego": out["a"],
                    "a_lead": out["a_lead"],
                    "class_lead": g["class_lead"].iloc[0],
                }
            )
        )
    ev = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    stats["events"] = len(rows)
    return ev, stats


def prepare(cfg: dict, log=print) -> dict:
    """All recordings -> one events table (split 'test') + a small report."""
    paths = find_recordings(cfg["raw_dir"])
    if not paths:
        raise FileNotFoundError(f"No *_tracks.csv found below {cfg['raw_dir']}")
    dt = cfg.get("dt", 0.1)
    parts, per_rec, offset = [], {}, 0
    for p in paths:
        tracks, meta, rec = load_recording(p)
        rid = int(rec.get("id", len(per_rec) + 1))
        ev, st = recording_events(
            tracks,
            meta,
            rec,
            dt,
            cfg["min_duration_s"],
            tuple(cfg["ego_classes"]),
            cfg["max_abs_accel"],
            cfg["min_gap_m"],
        )
        speed_limit = float(rec.get("speedLimit", -1))
        st.update(location=int(rec.get("locationId", -1)), speed_limit_mps=speed_limit)
        per_rec[f"highd_{rid:02d}"] = st
        log(f"  recording {rid:02d}: {st['events']:>5} events")
        if len(ev):
            # rows are stacked run by run, each starting at frame_id 0 -> one id per run
            ev["event_id"] = (ev["frame_id"].eq(0).cumsum() - 1) + offset
            offset = int(ev["event_id"].max()) + 1
            ev["recording"] = f"highd_{rid:02d}"
            ev["location"] = f"highd_loc{int(rec.get('locationId', -1))}"
            ev["speed_limit_mps"] = speed_limit
            ev["artefact"] = False
            ev["split"] = "test"
            parts.append(ev)
    events = pd.concat(parts, ignore_index=True)
    out = Path(cfg["events"])
    out.parent.mkdir(parents=True, exist_ok=True)
    events.to_parquet(out, index=False)
    q = lambda c: events[c].quantile([0.01, 0.5, 0.99]).round(2).tolist()  # noqa: E731
    return {
        "recordings": len(paths),
        "events": int(events["event_id"].nunique()),
        "event_hours": round(len(events) * dt / 3600, 2),
        "v_ego_mps_p1_p50_p99": q("v_ego"),
        "gap_m_p1_p50_p99": q("gap"),
        "per_recording": per_rec,
    }
