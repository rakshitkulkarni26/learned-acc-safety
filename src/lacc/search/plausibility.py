"""How realistic is a concrete scenario? Measured against real NGSIM braking manoeuvres.

1. ``extract_manoeuvres`` finds every braking manoeuvre of a lead vehicle in the
   NGSIM car-following events: a run of at least ``min_brake_s`` with lead
   acceleration below ``-brake_threshold``. For each it measures the same five
   parameters as the logical scenario (``space.py``) at the moment braking starts.
2. ``Plausibility`` fits a Gaussian kernel density estimate (KDE) to these
   manoeuvres in a transformed space (logs and logit, so all axes are unbounded).
3. A scenario is *plausible* if its log-density is at least the ``percentile``-th
   percentile of the log-density of real manoeuvres held out from the KDE fit
   (protocol: plausibility is a constraint, never part of the objective).
   With percentile 1, a plausible scenario is at least as typical as all but the
   1 % least typical real manoeuvres.

Only manoeuvres from the training split are used, so test drivers stay unseen.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from .space import NAMES

_DROP_CLIP = (0.02, 0.98)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """(start, end) of runs of True; end exclusive."""
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1), strict=True))


def extract_manoeuvres(
    events: pd.DataFrame,
    dt: float = 0.1,
    brake_threshold: float = 0.5,
    min_brake_s: float = 0.5,
    min_speed: float = 1.0,
    reaccel_window_s: float = 3.0,
) -> pd.DataFrame:
    """One row per lead braking manoeuvre with the five scenario parameters."""
    min_len = int(round(min_brake_s / dt))
    w = int(round(reaccel_window_s / dt))
    rows = []
    events = events.sort_values(["event_id", "frame_id"], kind="mergesort")
    for eid, g in events.groupby("event_id", sort=False):
        a = g["a_lead"].to_numpy()
        vl = g["v_lead"].to_numpy()
        ve = g["v_ego"].to_numpy()
        gap = g["gap"].to_numpy()
        art = g["artefact"].to_numpy() if "artefact" in g else np.zeros(len(g), bool)
        for s, e in _runs(a < -brake_threshold):
            # skip runs cut by the event boundary, too short, or touching artefacts
            if s == 0 or e >= len(g) or e - s < min_len or art[s:e].any():
                continue
            if vl[s] < min_speed or ve[s] < min_speed:
                continue
            v_end = vl[e]
            drop = 1.0 if v_end < 0.3 else float((vl[s] - v_end) / vl[s])
            # re-acceleration after the stop / brake (information only, not a parameter)
            after = a[e : e + w]
            rows.append(
                {
                    "event_id": eid,
                    "v0": float(vl[s]),
                    "thw0": float(gap[s] / ve[s]),
                    "dv0": float(ve[s] - vl[s]),
                    "decel": float(-a[s:e].mean()),
                    "drop": float(np.clip(drop, 0.0, 1.0)),
                    "duration_s": (e - s) * dt,
                    "reaccel_after": float(after[after > 0].mean()) if (after > 0).any() else 0.0,
                }
            )
    return pd.DataFrame(rows)


def transform(P: np.ndarray) -> np.ndarray:
    """Physical parameters -> unbounded coordinates for the KDE."""
    P = np.atleast_2d(np.asarray(P, dtype=float))
    d = np.clip(P[:, 4], *_DROP_CLIP)
    return np.stack(
        [
            P[:, 0],
            np.log(np.maximum(P[:, 1], 1e-3)),
            P[:, 2],
            np.log(np.maximum(P[:, 3], 1e-3)),
            np.log(d / (1 - d)),
        ],
        axis=1,
    )


def inverse_transform(Z: np.ndarray) -> np.ndarray:
    Z = np.atleast_2d(Z)
    return np.stack(
        [Z[:, 0], np.exp(Z[:, 1]), Z[:, 2], np.exp(Z[:, 3]), 1 / (1 + np.exp(-Z[:, 4]))], axis=1
    )


class Plausibility:
    def __init__(
        self,
        manoeuvres: pd.DataFrame,
        percentile: float = 1.0,
        max_reference: int = 5000,
        seed: int = 0,
    ):
        rng = np.random.default_rng(seed)
        P = manoeuvres[list(NAMES)].to_numpy(dtype=float)
        idx = rng.permutation(len(P))
        half = len(idx) // 2
        fit_idx, hold_idx = idx[:half][:max_reference], idx[half:][:max_reference]
        self.kde = gaussian_kde(transform(P[fit_idx]).T)
        self.held_out_logpdf = self.logpdf(P[hold_idx])
        self.percentile = percentile
        self.threshold = float(np.percentile(self.held_out_logpdf, percentile))
        self.n_manoeuvres = len(P)
        self.n_fit = len(fit_idx)

    def logpdf(self, P: np.ndarray) -> np.ndarray:
        return self.kde.logpdf(transform(P).T)

    def plausible(self, P: np.ndarray) -> np.ndarray:
        """Typical enough, and a fair test of the controller.

        - log-density at least the threshold (typical enough);
        - the ego moves (real manoeuvres were measured at ego > 1 m/s);
        - the scenario does not *start* in a violation: TTC >= 1 s when the lead
          starts braking (THW >= 0.3 s holds by the search bounds). Otherwise the
          failure is decided before the controller acts.
        """
        P = np.atleast_2d(P)
        v_e = P[:, 0] + P[:, 2]
        closing = P[:, 2] > 0
        ttc0 = np.where(closing, P[:, 1] * v_e / np.where(closing, P[:, 2], 1.0), np.inf)
        return (self.logpdf(P) >= self.threshold) & (v_e >= 1.0) & (ttc0 >= 1.0)

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Naturalistic sampling: scenarios drawn from the fitted real-traffic distribution."""
        Z = self.kde.resample(n, seed=rng).T
        return inverse_transform(Z)
