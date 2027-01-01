"""Predeclared paired endpoints, complete denominators and multiplicity families."""
from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import binomtest, wilcoxon

if "." in __package__:
    from ..sim.metrics import paired_endpoints
    from ..sim.types import EpisodeResult
else:
    from sim.metrics import paired_endpoints
    from sim.types import EpisodeResult

Array = NDArray[np.float64]


def _pair(a: ArrayLike, b: ArrayLike) -> tuple[Array, Array]:
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if x.ndim != 1 or x.size == 0 or x.shape != y.shape or not np.isfinite(x+y).all():
        raise ValueError("need a complete finite vector per arm")
    return x, y


def mcnemar(a: ArrayLike, b: ArrayLike) -> dict[str, int | float]:
    """Exact two-sided conditional binomial test, independent discordant pairs."""
    x, y = _pair(a, b)
    if not np.isin(x, (0, 1)).all() or not np.isin(y, (0, 1)).all():
        raise ValueError("binary paired outcomes required")
    plus, minus = int(np.sum(x > y)), int(np.sum(x < y))
    p = binomtest(plus, plus+minus, .5).pvalue if plus + minus else 1.
    return {"n": len(x), "a_only": plus, "b_only": minus,
            "difference": float((x-y).mean()), "p": float(p)}


def signed_rank(a: ArrayLike, b: ArrayLike) -> float:
    """Two-sided signed-rank with Pratt zero handling and explicit all-tie case."""
    x, y = _pair(a, b)
    d = np.round(x-y, 12)
    if not d.any():
        return 1.
    return float(wilcoxon(d, zero_method="pratt", alternative="two-sided",
                           method="auto", correction=True).pvalue)


def holm(values: Mapping[str, float]) -> dict[str, float]:
    """Step-down FWER adjusted p-values, preserving names and ties."""
    upper = 0.
    out = {}
    for i, (k, p) in enumerate(sorted(values.items(), key=lambda kv: (kv[1], kv[0]))):
        if not 0 <= p <= 1:
            raise ValueError("invalid p-value")
        upper = max(upper, min(1., p*(len(values)-i)))
        out[k] = upper
    return out


def paired_bootstrap(a: ArrayLike, b: ArrayLike, strata: Sequence[str] | None = None, *,
                     seed: int = 47471, repeats: int = 10_000,
                     family_size: int = 1) -> tuple[float, float]:
    """Percentile interval for mean paired difference, blocked within strata.

    Supply one row per independent seed, collapsing exact repeats within that
    block first. family_size>1 requests the simultaneous Bonferroni endpoint.
    """
    x, y = _pair(a, b)
    if family_size < 1 or repeats < 2 or (strata is not None and len(strata) != len(x)):
        raise ValueError("invalid resampling plan")
    rng = np.random.default_rng(seed)
    by_group: dict[str, list[float]] = defaultdict(list)
    for i, d in enumerate(x-y):
        by_group[strata[i] if strata is not None else "*"].append(float(d))
    sums = np.zeros(repeats)
    for key in sorted(by_group):
        vals = np.asarray(by_group[key])
        for lo in range(0, repeats, 256):
            runs = min(256, repeats-lo)
            index = rng.integers(len(vals), size=(runs, len(vals)))
            sums[lo:lo+runs] += vals[index].sum(axis=1)
    alpha = .025 / family_size
    low, high = np.quantile(sums / len(x), (alpha, 1-alpha))
    return float(low), float(high)


def compare(a: Iterable[EpisodeResult], b: Iterable[EpisodeResult], *,
            expected: Sequence[tuple[str, int, int, str]]) -> list[dict[str, float | int | str]]:
    """Join the full roster, rejecting omissions and duplicates, including failures."""
    def index(rows: Iterable[EpisodeResult]) -> dict[tuple[str, int, int, str], EpisodeResult]:
        lookup = {}
        for r in rows:
            key = (r.scenario, r.seed, r.n, r.layout)
            if key in lookup:
                raise ValueError(f"duplicated trial {key}")
            lookup[key] = r
        if set(lookup) != set(expected) or len(lookup) != len(expected):
            raise ValueError("incomplete or extra denominator")
        return lookup

    x, y = index(a), index(b)
    result = []
    for key in expected:
        a0, b0 = x[key], y[key]
        u, v = paired_endpoints(a0, b0)
        row = dict(scenario=key[0], seed=key[1], n=key[2], layout=key[3], common_s=u.time_s)
        for name, trial, endpoint in (("a", a0, u), ("b", b0, v)):
            row.update({name+"_own_s": trial.elapsed_s, name+"_own_progress": trial.progress,
                        name+"_own_survived": int(trial.survived),
                        name+"_prefix_survived": int(endpoint.survived),
                        name+"_prefix_progress": endpoint.progress,
                        name+"_margin_complete": int(trial.margin_complete)})
        result.append(row)
    return result

