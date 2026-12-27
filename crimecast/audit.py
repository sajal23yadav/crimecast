"""Fairness and feedback audit.

The model is trained on *recorded* crime, which is a product of two things:
crime, and where police were looking. Deploy the model's output as patrol
guidance and the second term starts depending on the first — a feedback loop
that can entrench a patrol pattern regardless of whether crime moved.

This module does not pretend to resolve that. It measures it:

1. **Concentration** - a Lorenz curve of recorded crime over cells, with a
   Gini coefficient. High concentration is exactly the condition under which a
   feedback loop bites hardest.
2. **Feedback simulation** - run the deployment loop forward. Patrolled cells
   get a higher chance of *recording* the same underlying crime; the model
   retrains on that record; repeat. Report how much the targeted set drifts
   and how concentrated it becomes.
3. **Group disparity** - when real data with LSOA codes is present, join any
   area-level attribute table the user supplies (deprivation decile, for
   instance) and report targeting share by group. No demographic data is
   invented here; without a supplied table this step is skipped.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def lorenz(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    v = np.sort(np.asarray(values, dtype=float))[::-1]
    total = v.sum()
    if total <= 0:
        return np.array([0.0, 1.0]), np.array([0.0, 1.0])
    share_area = np.arange(1, len(v) + 1) / len(v)
    share_crime = np.cumsum(v) / total
    return share_area, share_crime


def gini(values: np.ndarray) -> float:
    v = np.sort(np.asarray(values, dtype=float))
    n = len(v)
    if n == 0 or v.sum() <= 0:
        return float("nan")
    idx = np.arange(1, n + 1)
    return float((2 * (idx * v).sum()) / (n * v.sum()) - (n + 1) / n)


def concentration(panel: pd.DataFrame) -> dict:
    per_cell = panel.groupby("cell_id")["y"].sum().to_numpy()
    area, crime = lorenz(per_cell)

    def at(p: float) -> float:
        i = max(0, int(p * len(area)) - 1)
        return float(crime[i])

    return {
        "gini": round(gini(per_cell), 4),
        "crime_share_top_1pct": round(at(0.01), 4),
        "crime_share_top_5pct": round(at(0.05), 4),
        "crime_share_top_20pct": round(at(0.20), 4),
        "cells": int(len(per_cell)),
    }


def feedback_simulation(
    panel: pd.DataFrame,
    rounds: int = 6,
    coverage: float = 0.05,
    detection_uplift: float = 0.35,
    seed: int = 0,
) -> pd.DataFrame:
    """Deploy -> record -> retrain -> deploy, and watch the targeted set drift.

    The underlying crime process is held *fixed*: only recording changes. Any
    drift in the targeted set is therefore caused by the loop itself, not by
    crime moving. That is the point of the experiment.
    """
    rng = np.random.default_rng(seed)
    latent = panel.groupby("cell_id")["y"].mean().rename("latent").reset_index()
    latent["recorded"] = latent["latent"]
    n_target = max(1, int(coverage * len(latent)))
    previous: set[str] = set()
    rows = []

    for r in range(1, rounds + 1):
        ranked = latent.sort_values("recorded", ascending=False)
        targeted = set(ranked.head(n_target)["cell_id"])
        overlap = len(targeted & previous) / max(len(targeted), 1) if previous else float("nan")

        # Patrolled cells record more of the same underlying crime.
        uplift = np.where(latent.cell_id.isin(targeted), 1.0 + detection_uplift, 1.0)
        observed = rng.poisson(np.maximum(latent["latent"].to_numpy() * uplift, 0))
        # Exponentially weighted memory of what has been recorded so far.
        latent["recorded"] = 0.6 * latent["recorded"] + 0.4 * observed

        rows.append(
            {
                "round": r,
                "targeted_cells": len(targeted),
                "overlap_with_previous": None if previous and np.isnan(overlap) else overlap,
                "gini_recorded": round(gini(latent["recorded"].to_numpy()), 4),
                "share_of_latent_crime_covered": round(
                    float(
                        latent[latent.cell_id.isin(targeted)]["latent"].sum()
                        / max(latent["latent"].sum(), 1e-9)
                    ),
                    4,
                ),
            }
        )
        previous = targeted
    return pd.DataFrame(rows)


def group_disparity(
    panel: pd.DataFrame, scores: pd.Series, groups: pd.DataFrame, coverage: float = 0.05
) -> pd.DataFrame:
    """Targeting share by an externally supplied area attribute.

    ``groups`` must have columns [cell_id, group]. Nothing demographic is
    synthesised: if the caller has no such table, this is not run.
    """
    df = panel[["cell_id", "y"]].copy()
    df["score"] = scores.to_numpy()
    df = df.merge(groups, on="cell_id", how="inner")
    if df.empty:
        return pd.DataFrame()
    k = max(1, int(coverage * len(df)))
    targeted = set(df.sort_values("score", ascending=False).head(k)["cell_id"])
    out = []
    for g, sub in df.groupby("group"):
        share_targeted = sub.cell_id.isin(targeted).mean()
        out.append(
            {
                "group": g,
                "cells": len(sub),
                "share_of_group_targeted": round(float(share_targeted), 4),
                "crime_per_cell": round(float(sub["y"].mean()), 4),
            }
        )
    return pd.DataFrame(out).sort_values("group").reset_index(drop=True)
