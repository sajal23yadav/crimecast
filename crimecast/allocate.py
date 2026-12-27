"""Turn a risk surface into a patrol plan.

Ranking cells by risk and taking the top k is the obvious thing and it is
usually wrong operationally: the top k cells are frequently adjacent, so a
"plan" becomes one officer standing in a single block while the rest of the
map is uncovered. Two alternatives are provided and measured.

The allocator is evaluated on *realised* crime, not on predicted crime, so a
strategy that looks good on the model's own numbers but covers the wrong
places is penalised.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Plan:
    cells: pd.DataFrame  # chosen cells with rank, score, lon, lat
    strategy: str
    budget_cells: int

    @property
    def expected(self) -> float:
        return float(self.cells["score"].sum())

    def realised(self, truth: pd.DataFrame) -> float:
        """Share of actual crime in the chosen cells."""
        total = float(truth["y"].sum())
        if total <= 0:
            return float("nan")
        hit = truth[truth.cell_id.isin(set(self.cells.cell_id))]["y"].sum()
        return float(hit / total)

    def to_geojson(self) -> dict:
        return {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "geometry": {"type": "Point", "coordinates": [float(r.lon), float(r.lat)]},
                    "properties": {
                        "cell_id": r.cell_id,
                        "rank": int(r["rank"]),
                        "score": round(float(r.score), 4),
                    },
                }
                for _, r in self.cells.iterrows()
            ],
        }


def top_k(rows: pd.DataFrame, scores: np.ndarray, budget_cells: int) -> Plan:
    """Pure greedy: the highest-risk cells, wherever they are."""
    df = rows.assign(score=scores).sort_values("score", ascending=False).head(budget_cells).copy()
    df["rank"] = range(1, len(df) + 1)
    return Plan(df[["cell_id", "cx", "cy", "lon", "lat", "score", "rank"]], "top_k", budget_cells)


def dispersed(
    rows: pd.DataFrame, scores: np.ndarray, budget_cells: int, min_separation_cells: int = 3
) -> Plan:
    """Greedy with a minimum separation, so patrols are not stacked in one block.

    Classic facility-location trade-off: accept a slightly lower expected catch
    per cell in exchange for covering more distinct places.
    """
    df = rows.assign(score=scores).sort_values("score", ascending=False)
    chosen: list[pd.Series] = []
    cxs, cys = [], []
    for _, r in df.iterrows():
        if len(chosen) >= budget_cells:
            break
        if chosen:
            d = np.maximum(np.abs(np.array(cxs) - r.cx), np.abs(np.array(cys) - r.cy))
            if d.min() < min_separation_cells:
                continue
        chosen.append(r)
        cxs.append(r.cx)
        cys.append(r.cy)
    out = pd.DataFrame(chosen)
    out["rank"] = range(1, len(out) + 1)
    return Plan(
        out[["cell_id", "cx", "cy", "lon", "lat", "score", "rank"]],
        f"dispersed_{min_separation_cells}",
        budget_cells,
    )


def compare(
    rows: pd.DataFrame,
    scores: np.ndarray,
    truth: pd.DataFrame,
    budget_cells: int,
    separations: tuple[int, ...] = (2, 3, 5),
) -> pd.DataFrame:
    """Realised coverage for each strategy at one budget."""
    plans = [top_k(rows, scores, budget_cells)]
    plans += [dispersed(rows, scores, budget_cells, s) for s in separations]
    return pd.DataFrame(
        [
            {
                "strategy": p.strategy,
                "cells": len(p.cells),
                "expected_crimes": round(p.expected, 2),
                "realised_share": round(p.realised(truth), 4),
                "distinct_blocks": int(
                    len({(c // 5, d // 5) for c, d in zip(p.cells.cx, p.cells.cy, strict=True)})
                ),
            }
            for p in plans
        ]
    )
