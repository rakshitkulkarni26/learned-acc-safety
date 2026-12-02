"""Logical scenario: the lead vehicle brakes, (possibly) stops, and drives off again.

Five parameters describe one concrete scenario:

=========  ==========================================================  =====
name       meaning                                                     unit
=========  ==========================================================  =====
v0         lead speed when it starts braking                           m/s
thw0       ego time headway (gap / ego speed) when the lead brakes     s
dv0        ego speed minus lead speed at that moment (+ = closing)     m/s
decel      lead braking rate (constant)                                m/s^2
drop       share of its speed the lead loses (1.0 = brakes to a stop)  -
=========  ==========================================================  =====

After braking, the lead waits ``stop_hold_s`` if it came to a standstill, then
accelerates at ``reaccel_mps2`` back to ``v0`` and cruises. The same five
quantities are measured on every real braking manoeuvre of a lead vehicle in
NGSIM (``plausibility.py``), so a scenario can be checked against real traffic.

Concrete scenarios are turned into the same padded arrays the Phase 2 replay
uses (``lacc.learn.replay.simulate``), so the policy, simulator, delays, limits
and safety definitions are exactly those of Phases 2-3. Before the lead brakes
there is a 3.4 s warm-up in which ego and lead keep constant speeds; it fills
the controller's delayed 3 s input window.
"""

from __future__ import annotations

import numpy as np

NAMES = ("v0", "thw0", "dv0", "decel", "drop")
UNITS = ("m/s", "s", "m/s", "m/s^2", "-")


class Space:
    """Box bounds plus the conversion between physical and unit-cube coordinates."""

    def __init__(self, bounds: dict):
        self.lo = np.array([bounds[n][0] for n in NAMES], dtype=float)
        self.hi = np.array([bounds[n][1] for n in NAMES], dtype=float)

    def to_unit(self, P: np.ndarray) -> np.ndarray:
        return (np.asarray(P, dtype=float) - self.lo) / (self.hi - self.lo)

    def from_unit(self, U: np.ndarray) -> np.ndarray:
        return self.lo + np.asarray(U, dtype=float) * (self.hi - self.lo)

    def inside(self, P: np.ndarray) -> np.ndarray:
        P = np.atleast_2d(P)
        return np.all((P >= self.lo) & (P <= self.hi), axis=1)

    def grid(self, levels: int) -> np.ndarray:
        axes = [np.linspace(0.0, 1.0, levels)] * len(NAMES)
        U = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, len(NAMES))
        return self.from_unit(U)


def lead_speed(P: np.ndarray, n_steps: int, dt: float, stop_hold_s: float, reaccel: float):
    """Lead speed (n, n_steps) from the first braking step on; piecewise linear in time."""
    P = np.atleast_2d(P)
    v0, decel, drop = P[:, 0:1], P[:, 3:4], P[:, 4:5]
    v_end = v0 * (1.0 - drop)
    v_end = np.where(v_end < 0.05, 0.0, v_end)
    t = np.arange(n_steps)[None, :] * dt
    t_brake = (v0 - v_end) / decel
    hold = np.where(v_end == 0.0, stop_hold_s, 0.0)
    t_go = t_brake + hold
    v = np.where(
        t < t_brake,
        v0 - decel * t,
        np.where(t < t_go, v_end, np.minimum(v_end + reaccel * (t - t_go), v0)),
    )
    return np.maximum(v, 0.0)


def make_rec(
    P: np.ndarray,
    *,
    dt: float = 0.1,
    history: int = 30,
    delay: int = 5,
    duration_s: float = 30.0,
    stop_hold_s: float = 2.0,
    reaccel_mps2: float = 1.0,
) -> dict[str, np.ndarray]:
    """Concrete scenarios -> padded arrays accepted by ``lacc.learn.replay.simulate``.

    Step ``k0 = history + delay - 1`` is the first controlled step and the moment
    the lead starts braking. Before it, both vehicles hold constant speeds.
    """
    P = np.atleast_2d(np.asarray(P, dtype=float))
    n = len(P)
    k0 = history + delay - 1
    n_ctrl = int(round(duration_s / dt)) + 1
    T = k0 + n_ctrl
    v0, thw0, dv0 = P[:, 0], P[:, 1], P[:, 2]
    v_e = np.maximum(v0 + dv0, 0.0)
    gap0 = thw0 * v_e

    steps = np.arange(T)[None, :]
    before = (k0 - steps) * dt  # time until braking starts (>= 0 in the warm-up)
    v_lead = np.empty((n, T))
    v_lead[:, :k0] = v0[:, None]
    v_lead[:, k0:] = lead_speed(P, n_ctrl, dt, stop_hold_s, reaccel_mps2)

    # positions: ego front bumper is 0 at k0; lead rear bumper is gap0 at k0
    x_ego = np.where(steps <= k0, -v_e[:, None] * before, np.nan)
    rear = np.empty((n, T))
    rear[:, : k0 + 1] = gap0[:, None] - v0[:, None] * before[:, : k0 + 1]
    seg = 0.5 * (v_lead[:, k0 + 1 :] + v_lead[:, k0:-1]) * dt
    rear[:, k0 + 1 :] = gap0[:, None] + np.cumsum(seg, axis=1)

    gap = np.full((n, T), np.nan)
    v_ego = np.full((n, T), np.nan)
    gap[:, : k0 + 1] = rear[:, : k0 + 1] - x_ego[:, : k0 + 1]
    v_ego[:, : k0 + 1] = v_e[:, None]
    return {
        "gap": gap,
        "v_ego": v_ego,
        "v_lead": v_lead,
        "a_ego": np.zeros((n, T)),
        "x_ego": np.nan_to_num(x_ego),
        "rear_lead": rear,
        "length": np.full(n, T),
        "event_id": np.arange(n),
    }
