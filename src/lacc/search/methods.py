"""Search strategies compared in RQ4, all restricted to plausible scenarios.

Plausibility is cheap to compute (no simulation), so every method only ever
*simulates* plausible scenarios; the comparison is how many simulations each
needs to find failures.

- ``grid``: full-factorial grid, plausible points only, simulated in random order.
- ``mc_uniform``: uniform random sampling inside the plausible region.
- ``mc_naturalistic``: sampling from the real-traffic distribution itself
  (how often a test drive on public roads would meet such a scenario).
- ``bo``: Bayesian optimisation. A Gaussian process learns criticality ``f`` from
  all simulations so far; each batch takes the candidates with the highest
  probability of failure, P(f < 1), while staying at least ``diversity`` (in the
  unit cube) away from each other and from failures already found, so the search
  keeps looking for *new* failures instead of re-finding one.
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy.stats import norm

from .plausibility import Plausibility
from .space import Space

METHODS = ("grid", "mc_uniform", "mc_naturalistic", "bo")


def plausible_uniform(n: int, space: Space, plaus: Plausibility, rng, batch: int = 20000):
    out, tries = [], 0
    while sum(len(o) for o in out) < n:
        P = space.from_unit(rng.random((batch, len(space.lo))))
        out.append(P[plaus.plausible(P)])
        tries += 1
        if tries > 200:
            raise RuntimeError("plausible region is (almost) empty inside the search bounds")
    return np.concatenate(out)[:n]


def naturalistic(n: int, space: Space, plaus: Plausibility, rng, batch: int = 20000):
    out = []
    while sum(len(o) for o in out) < n:
        P = plaus.sample(batch, rng)
        P = P[space.inside(P)]
        out.append(P[plaus.plausible(P)])
    return np.concatenate(out)[:n]


def distinct(U: np.ndarray, radius: float) -> np.ndarray:
    """Greedy de-duplication in the unit cube; returns a mask of kept rows (in order)."""
    kept = np.zeros(len(U), dtype=bool)
    centres: list[np.ndarray] = []
    for i, u in enumerate(U):
        if not centres or np.min(np.linalg.norm(np.array(centres) - u, axis=1)) > radius:
            kept[i] = True
            centres.append(u)
    return kept


def _gp():
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

    kernel = ConstantKernel(1.0, (1e-2, 1e2)) * Matern(
        length_scale=np.full(5, 0.3), length_scale_bounds=(0.03, 3.0), nu=2.5
    ) + WhiteKernel(1e-3, (1e-6, 1e-1))
    return GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=1)


def bo(
    evaluate,
    budget: int,
    space: Space,
    plaus: Plausibility,
    rng,
    init: int = 50,
    batch: int = 25,
    candidates: int = 4000,
    diversity: float = 0.1,
):
    """Batch Bayesian optimisation for failure discovery. Returns (P, results)."""
    P = plausible_uniform(min(init, budget), space, plaus, rng)
    res = evaluate(P)
    pool = plausible_uniform(candidates * 4, space, plaus, rng)
    used = np.zeros(len(pool), dtype=bool)
    while len(P) < budget:
        q = min(batch, budget - len(P))
        X = space.to_unit(P)
        gp = _gp()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gp.fit(X, res["f"])
        cand_idx = rng.choice(
            np.flatnonzero(~used), size=min(candidates, (~used).sum()), replace=False
        )
        C = space.to_unit(pool[cand_idx])
        mu, sd = gp.predict(C, return_std=True)
        pof = norm.cdf((1.0 - mu) / np.maximum(sd, 1e-9))
        failures = X[res["f"] < 1.0]
        chosen: list[int] = []
        for j in np.argsort(-pof):
            c = C[j]
            near = [*failures, *C[chosen]]
            if near and np.min(np.linalg.norm(np.array(near) - c, axis=1)) <= diversity:
                continue
            chosen.append(j)
            if len(chosen) == q:
                break
        if len(chosen) < q:  # region saturated: fill with the most uncertain candidates
            rest = [j for j in np.argsort(-sd) if j not in chosen]
            chosen += rest[: q - len(chosen)]
        new = pool[cand_idx[chosen]]
        used[cand_idx[chosen]] = True
        r = evaluate(new)
        P = np.concatenate([P, new])
        res = {k: np.concatenate([res[k], r[k]]) for k in res}
    return P, res


def run_method(
    method: str,
    evaluate,
    budget: int,
    space: Space,
    plaus: Plausibility,
    rng,
    cfg: dict,
    grid_P: np.ndarray | None = None,
):
    if method == "grid":
        P = grid_P[rng.permutation(len(grid_P))][:budget]
    elif method == "mc_uniform":
        P = plausible_uniform(budget, space, plaus, rng)
    elif method == "mc_naturalistic":
        P = naturalistic(budget, space, plaus, rng)
    elif method == "bo":
        return bo(evaluate, budget, space, plaus, rng, **cfg.get("bo", {}))
    else:
        raise ValueError(method)
    return P, evaluate(P)
