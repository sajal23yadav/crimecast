"""Glue: data -> panel -> features -> model -> risk map for the next month."""

from __future__ import annotations

import json

import pandas as pd

from .config import DEFAULT_TARGET, PATHS, Paths
from .features import build as build_features
from .features import feature_columns
from .grid import GridSpec
from .models.baselines import ProspectiveHotspot
from .models.gbm import GbmForecaster
from .panel import build as build_panel


def prepare(
    crimes: pd.DataFrame, paths: Paths = PATHS, target: str = DEFAULT_TARGET, holdout: int = 0
) -> tuple[pd.DataFrame, GridSpec]:
    paths.ensure()
    panel, spec = build_panel(crimes, target=target, holdout=holdout)
    panel.to_parquet(paths.panel, index=False)
    feats = build_features(panel)
    feats.to_parquet(paths.features, index=False)
    (paths.root / "grid.json").write_text(json.dumps({**spec.to_dict(), "target": target}))
    return feats, spec


class RiskMap:
    """Trains on everything available and scores the next month."""

    def __init__(self, paths: Paths = PATHS):
        self.paths = paths
        self.features = pd.read_parquet(paths.features)
        self.grid = json.loads((paths.root / "grid.json").read_text())
        self.target = self.grid.get("target", DEFAULT_TARGET)
        self.columns = feature_columns(self.features)
        self.model: GbmForecaster | None = None

    def fit(self) -> "RiskMap":
        self.model = GbmForecaster().fit(self.features, self.columns)
        return self

    def latest_month(self) -> str:
        return str(self.features.sort_values("t")["month"].iloc[-1])

    def score_latest(self) -> pd.DataFrame:
        """Risk for the most recent month in the panel, using only prior data."""
        t_last = int(self.features["t"].max())
        rows = self.features[self.features.t == t_last].sort_values("cell_id").copy()
        if self.model is None:
            train = self.features[self.features.t < t_last]
            self.model = GbmForecaster().fit(train, self.columns)
        rows["score"] = self.model.predict(rows)
        rows["heuristic"] = ProspectiveHotspot().predict(
            self.features[self.features.t < t_last], rows
        )
        return rows[["cell_id", "cx", "cy", "lon", "lat", "month", "y", "score", "heuristic"]]

    def top(self, coverage: float = 0.05) -> pd.DataFrame:
        scored = self.score_latest()
        k = max(1, int(coverage * len(scored)))
        return scored.sort_values("score", ascending=False).head(k).reset_index(drop=True)
