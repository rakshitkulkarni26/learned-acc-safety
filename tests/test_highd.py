"""highD parsing on synthetic files in the exact highD format (both driving directions)."""

import numpy as np
import pandas as pd
import pytest

from lacc.data.highd import longitudinal, prepare, recording_events

FPS = 25


def _write_recording(folder, rid=1, n=400, speed_limit=-1.0):
    """Two cars per direction: a leader at 30 m/s and a follower 40 m behind (gap), 16 s long."""
    rows, meta = [], []
    t = np.arange(n) / FPS
    L = 4.5
    for direction, (lead_id, fol_id) in ((2, (1, 2)), (1, (3, 4))):
        v_lead = 30 + np.sin(t)
        s_lead = 500 + np.concatenate([[0], np.cumsum(v_lead[:-1] / FPS)])  # front position
        gap = 40 + 2 * np.cos(0.5 * t)
        s_fol = s_lead - L - gap
        v_fol = np.gradient(s_fol, 1 / FPS)
        sign = 1 if direction == 2 else -1
        for vid, s, v, prec in ((lead_id, s_lead, v_lead, 0), (fol_id, s_fol, v_fol, lead_id)):
            x = s - L if direction == 2 else -s  # upper-left corner from front position
            rows.append(
                pd.DataFrame(
                    {
                        "frame": np.arange(1, n + 1),
                        "id": vid,
                        "x": x,
                        "y": 10.0,
                        "width": L,
                        "height": 1.8,
                        "xVelocity": sign * v,
                        "yVelocity": 0.0,
                        "xAcceleration": sign * np.gradient(v, 1 / FPS),
                        "yAcceleration": 0.0,
                        "precedingId": prec,
                        "laneId": 2 if direction == 1 else 5,
                    }
                )
            )
            meta.append(
                {
                    "id": vid,
                    "width": L,
                    "height": 1.8,
                    "class": "Car",
                    "drivingDirection": direction,
                }
            )
    pd.concat(rows).to_csv(folder / f"{rid:02d}_tracks.csv", index=False)
    pd.DataFrame(meta).to_csv(folder / f"{rid:02d}_tracksMeta.csv", index=False)
    pd.DataFrame(
        [{"id": rid, "frameRate": FPS, "locationId": 2, "speedLimit": speed_limit}]
    ).to_csv(folder / f"{rid:02d}_recordingMeta.csv", index=False)
    return t, gap


def _load(folder, rid=1):
    tr = pd.read_csv(folder / f"{rid:02d}_tracks.csv")
    me = pd.read_csv(folder / f"{rid:02d}_tracksMeta.csv")
    rc = pd.read_csv(folder / f"{rid:02d}_recordingMeta.csv").iloc[0].to_dict()
    return tr, me, rc


def test_longitudinal_speed_is_positive_in_both_directions(tmp_path):
    _write_recording(tmp_path)
    tr, me, _ = _load(tmp_path)
    df = longitudinal(tr, me)
    assert (df["v"] > 25).all()
    for vid in (1, 3):  # leaders move forward in their own direction
        s = df.loc[df["id"] == vid, "s"].to_numpy()
        assert np.all(np.diff(s) > 0)


def test_gap_and_resampling_both_directions(tmp_path):
    t, gap = _write_recording(tmp_path)
    tr, me, rc = _load(tmp_path)
    ev, st = recording_events(tr, me, rc, dt=0.1, min_duration_s=10.0)
    assert st["events"] == 2  # one follower per direction
    for _, e in ev.groupby("ego_id"):
        assert np.allclose(np.diff(e["t"]), 0.1)
        truth = np.interp(e["t"], t, gap)
        assert np.abs(e["gap"].to_numpy() - truth).max() < 1e-6
        assert (e["v_ego"] > 25).all()


def test_short_runs_are_dropped(tmp_path):
    _write_recording(tmp_path, n=200)  # 8 s only
    tr, me, rc = _load(tmp_path)
    ev, st = recording_events(tr, me, rc, min_duration_s=10.0)
    assert st["events"] == 0 and len(ev) == 0


def test_prepare_writes_events_with_speed_limit(tmp_path):
    raw = tmp_path / "highD" / "data"
    raw.mkdir(parents=True)
    _write_recording(raw, rid=1, speed_limit=-1.0)
    _write_recording(raw, rid=2, speed_limit=33.33)
    cfg = {
        "raw_dir": str(tmp_path / "highD"),
        "events": str(tmp_path / "ev.parquet"),
        "dt": 0.1,
        "min_duration_s": 10.0,
        "ego_classes": ["Car"],
        "max_abs_accel": 8.0,
        "min_gap_m": 0.5,
    }
    r = prepare(cfg, log=lambda *_: None)
    assert r["recordings"] == 2 and r["events"] == 4
    ev = pd.read_parquet(tmp_path / "ev.parquet")
    assert set(ev["split"]) == {"test"} and not ev["artefact"].any()
    assert sorted(ev.groupby("recording")["speed_limit_mps"].first().round(2)) == [-1.0, 33.33]
    assert ev["event_id"].nunique() == 4
    assert (ev.groupby("event_id")["frame_id"].min() == 0).all()


def test_missing_folder_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        prepare({"raw_dir": str(tmp_path / "nothing"), "events": str(tmp_path / "e.parquet")})
