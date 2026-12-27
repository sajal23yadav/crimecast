"""Crime-forecasting metrics.

Accuracy metrics like RMSE are nearly useless here: predicting zero everywhere
scores well because ~93% of cell-months are zero. What a force actually cares
about is *coverage* — if I can patrol 5% of the map, how much of next month's
crime is inside that 5%? These are the standard measures for that.

* **Hit rate @ k%** - share of next-month incidents inside the top k% of cells.
* **PAI** (Predictive Accuracy Index) = hit-rate / area-share. PAI = 1 is a
  coin toss; PAI = 8 at 5% coverage means eight times better than random.
* **PEI** (Predictive Efficiency Index) = PAI / PAI of a perfect ranking. It
  answers "how close to the best possible map is this?", which matters because
  PAI's ceiling depends on how concentrated crime happened to be that month.
"""

from __future__ import annotations

import numpy as np


def _top_k_mask(scores: np.ndarray, coverage: float) -> np.ndarray:
    n = len(scores)
    k = max(1, int(round(coverage * n)))
    idx = np.argpartition(-scores, k - 1)[:k]
    mask = np.zeros(n, dtype=bool)
    mask[idx] = True
    return mask


def hit_rate(y_true: np.ndarray, scores: np.ndarray, coverage: float, missed: float = 0.0) -> float:
    """``missed`` counts incidents in places the map does not cover at all."""
    total = float(y_true.sum()) + missed
    if total <= 0:
        return float("nan")
    return float(y_true[_top_k_mask(scores, coverage)].sum() / total)


def pai(y_true: np.ndarray, scores: np.ndarray, coverage: float, missed: float = 0.0) -> float:
    hr = hit_rate(y_true, scores, coverage, missed)
    return float("nan") if np.isnan(hr) else hr / coverage


def pei(y_true: np.ndarray, scores: np.ndarray, coverage: float) -> float:
    """PAI relative to the best achievable ranking for this month."""
    best = pai(y_true, y_true.astype(float), coverage)
    got = pai(y_true, scores, coverage)
    if np.isnan(best) or best <= 0:
        return float("nan")
    return float(got / best)


def evaluate(
    y_true: np.ndarray,
    scores: np.ndarray,
    coverages: tuple[float, ...] = (0.01, 0.05, 0.10, 0.20),
    missed: float = 0.0,
) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    scores = np.asarray(scores, dtype=float)
    out: dict[str, float] = {}
    for c in coverages:
        tag = f"{c:.0%}".replace("%", "pct")
        out[f"hit_rate_{tag}"] = hit_rate(y_true, scores, c, missed)
        out[f"pai_{tag}"] = pai(y_true, scores, c, missed)
        out[f"pei_{tag}"] = pei(y_true, scores, c)
    out["spearman"] = _spearman(y_true, scores)
    out["total_crimes"] = float(y_true.sum()) + missed
    out["unmapped_crimes"] = float(missed)
    out["n_cells"] = float(len(y_true))
    return out


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3:
        return float("nan")
    ra, rb = _rank(a), _rank(b)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    denom = np.sqrt((ra**2).sum() * (rb**2).sum())
    return float((ra * rb).sum() / denom) if denom > 0 else float("nan")


def _rank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    ranks = np.empty(len(x), dtype=float)
    ranks[order] = np.arange(len(x), dtype=float)
    # average ties so that a map of all-zeros does not get an arbitrary order
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    sums = np.zeros(len(counts))
    np.add.at(sums, inv, ranks)
    return (sums / counts)[inv]
