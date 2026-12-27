"""Build the cell x month panel that every model consumes.

Two decisions that matter:

* **Zeros are kept.** Most cells have no crime in most months. Dropping those
  rows turns "where is risk" into "where was there already crime", which is
  exactly the question a hotspot map already answers badly.
* **Cells are chosen from the past only.** With ``holdout`` months set aside, a cell
  is on the map if it had enough incidents *before* them. Choosing cells on the
  full history would quietly tell the model where future crime will appear.
  Target incidents outside the map are counted in ``unmapped`` so the backtest can
  score them as misses instead of forgetting them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DEFAULT_TARGET, GRID, GridConfig
from .grid import GridSpec, assign, fit


def month_index(months: pd.Series) -> pd.Series:
    """'2021-03' -> an integer month counter, so lags are arithmetic."""
    y = months.str.slice(0, 4).astype(int)
    m = months.str.slice(5, 7).astype(int)
    return y * 12 + (m - 1)


def build(
    crimes: pd.DataFrame,
    target: str = DEFAULT_TARGET,
    cfg: GridConfig = GRID,
    spec: GridSpec | None = None,
    holdout: int = 0,
) -> tuple[pd.DataFrame, GridSpec]:
    spec = spec or fit(crimes, cfg)
    df = assign(crimes, spec)

    months = sorted(df.month.unique())
    known = df[df.month.isin(months[: len(months) - holdout])]
    totals = known.groupby("cell_id").size()
    on_map = df.cell_id.isin(set(totals[totals >= cfg.min_crimes_per_cell].index))
    unmapped = df[~on_map & (df.crime_type == target)].groupby("month").size()
    df = df[on_map]
    if df.empty:
        raise ValueError("no cells survived the min_crimes_per_cell filter")

    cells = df[["cell_id", "cx", "cy"]].drop_duplicates("cell_id")

    tgt = df[df.crime_type == target].groupby(["cell_id", "month"]).size().rename("y").reset_index()
    allc = df.groupby(["cell_id", "month"]).size().rename("y_all").reset_index()

    # Full cartesian product: every cell in every month, zeros included.
    panel = (
        cells.merge(pd.DataFrame({"month": months}), how="cross")
        .merge(tgt, on=["cell_id", "month"], how="left")
        .merge(allc, on=["cell_id", "month"], how="left")
    )
    panel[["y", "y_all"]] = panel[["y", "y_all"]].fillna(0).astype(np.int32)
    panel["unmapped"] = panel["month"].map(unmapped).fillna(0).astype(np.int32)
    panel["t"] = month_index(panel["month"])
    panel = panel.sort_values(["cell_id", "t"]).reset_index(drop=True)

    lon, lat = spec.cell_centre(panel.cx.to_numpy(), panel.cy.to_numpy())
    panel["lon"], panel["lat"] = lon, lat
    return panel, spec


def summarise(panel: pd.DataFrame, target: str) -> str:
    n_cells = panel.cell_id.nunique()
    n_months = panel.month.nunique()
    total = int(panel.y.sum())
    share = panel.groupby("cell_id").y.sum().sort_values(ascending=False).head(
        max(1, int(0.05 * n_cells))
    ).sum() / max(total, 1)
    return (
        f"panel: {n_cells:,} cells x {n_months} months = {len(panel):,} rows\n"
        f"target '{target}': {total:,} incidents, "
        f"{(panel.y > 0).mean() * 100:.1f}% of cell-months non-zero, "
        f"top 5% of cells hold {share * 100:.1f}% of them"
    )
