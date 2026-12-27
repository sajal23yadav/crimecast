"""The methods a police force already has, implemented honestly.

A new model is only interesting if it beats what is on the wall today, so the
incumbents get a fair implementation rather than a straw man:

* **Persistence** - last month's count. The thing a "hotspot map" usually is.
* **Historical mean** - long-run average per cell. Hard to beat on stable crime.
* **EWMA** - exponentially weighted recent history; persistence with memory.
* **KDE** - the classic kernel density hotspot map, Gaussian-smoothed counts
  over a recent window.
* **Prospective hotspotting (ProMap)** - Bowers/Johnson-style: every recent
  incident raises risk nearby, decaying in both space and time. This is the
  method that formalises near-repeat victimisation, and it is the strongest
  non-learned baseline.

All share one signature so the backtest can treat them interchangeably:
``predict(history, target_rows) -> np.ndarray`` aligned to ``target_rows``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter


class Baseline:
    name = "baseline"

    def predict(self, history: pd.DataFrame, target_rows: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError


class Persistence(Baseline):
    name = "persistence"

    def predict(self, history, target_rows):
        last_t = history["t"].max()
        last = history[history.t == last_t].set_index("cell_id")["y"]
        return target_rows["cell_id"].map(last).fillna(0.0).to_numpy(dtype=float)


class HistoricalMean(Baseline):
    name = "historical_mean"

    def predict(self, history, target_rows):
        mean = history.groupby("cell_id")["y"].mean()
        return target_rows["cell_id"].map(mean).fillna(0.0).to_numpy(dtype=float)


class Ewma(Baseline):
    name = "ewma"

    def __init__(self, halflife: float = 3.0):
        self.halflife = halflife
        self.name = f"ewma_hl{halflife:g}"

    def predict(self, history, target_rows):
        h = history.sort_values("t")
        vals = h.groupby("cell_id")["y"].apply(
            lambda s: s.ewm(halflife=self.halflife, adjust=False).mean().iloc[-1]
        )
        return target_rows["cell_id"].map(vals).fillna(0.0).to_numpy(dtype=float)


def _dense(
    history: pd.DataFrame, months: int, all_cells: pd.DataFrame
) -> tuple[np.ndarray, int, int]:
    """Counts from the last `months` months laid out on a dense (cx, cy) array."""
    last_t = history["t"].max()
    window = history[history.t > last_t - months]
    x0, y0 = all_cells.cx.min(), all_cells.cy.min()
    w = int(all_cells.cx.max() - x0 + 1)
    h = int(all_cells.cy.max() - y0 + 1)
    grid = np.zeros((w, h), dtype=np.float32)
    np.add.at(
        grid,
        (window.cx.to_numpy() - x0, window.cy.to_numpy() - y0),
        window.y.to_numpy(dtype=np.float32),
    )
    return grid, int(x0), int(y0)


class Kde(Baseline):
    """Gaussian-smoothed recent counts: the standard hotspot map."""

    name = "kde"

    def __init__(self, months: int = 3, bandwidth_cells: float = 2.0):
        self.months, self.bw = months, bandwidth_cells
        self.name = f"kde_{months}m"

    def predict(self, history, target_rows):
        grid, x0, y0 = _dense(history, self.months, history)
        smooth = gaussian_filter(grid, sigma=self.bw, mode="constant")
        return smooth[target_rows.cx.to_numpy() - x0, target_rows.cy.to_numpy() - y0].astype(float)


class ProspectiveHotspot(Baseline):
    """ProMap-style risk surface with separate spatial and temporal decay.

    risk(cell) = sum over months m in window of
                 (temporal weight) * (spatially smoothed counts of month m)

    Implemented as one Gaussian blur per month rather than a pairwise
    event-distance loop: identical result, orders of magnitude faster.
    """

    name = "prospective_hotspot"

    def __init__(self, months: int = 4, bandwidth_cells: float = 1.5, time_decay: float = 0.55):
        self.months, self.bw, self.decay = months, bandwidth_cells, time_decay

    def predict(self, history, target_rows):
        last_t = history["t"].max()
        x0, y0 = history.cx.min(), history.cy.min()
        w = int(history.cx.max() - x0 + 1)
        h = int(history.cy.max() - y0 + 1)
        acc = np.zeros((w, h), dtype=np.float32)
        for back in range(self.months):
            m = history[history.t == last_t - back]
            if m.empty:
                continue
            grid = np.zeros((w, h), dtype=np.float32)
            np.add.at(
                grid, (m.cx.to_numpy() - x0, m.cy.to_numpy() - y0), m.y.to_numpy(dtype=np.float32)
            )
            acc += (self.decay**back) * gaussian_filter(grid, sigma=self.bw, mode="constant")
        return acc[target_rows.cx.to_numpy() - x0, target_rows.cy.to_numpy() - y0].astype(float)


ALL: tuple[Baseline, ...] = (
    Persistence(),
    HistoricalMean(),
    Ewma(3.0),
    Kde(3),
    ProspectiveHotspot(),
)
