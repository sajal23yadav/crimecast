"""Configuration for the forecaster, the backtest and the allocator."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class GridConfig:
    """Spatial discretisation.

    150 m is chosen to match the resolution of the published data: police.uk
    snaps every crime to an anonymised map point rather than its true address,
    so finer cells would model the snapping grid, not crime.
    """

    cell_metres: float = 150.0
    min_crimes_per_cell: int = 3  # cells below this are dropped as noise


@dataclass(frozen=True)
class FeatureConfig:
    lags: tuple[int, ...] = (1, 2, 3, 6, 12)
    ewma_halflives: tuple[float, ...] = (1.0, 3.0, 6.0)
    neighbour_rings: tuple[int, ...] = (1, 2)
    use_seasonality: bool = True
    use_trend: bool = True


@dataclass(frozen=True)
class BacktestConfig:
    """Rolling-origin evaluation.

    Each origin trains on everything strictly before month *t* and predicts
    month *t*. No future information crosses the boundary, which is the only
    honest way to score a forecaster that will be used month by month.
    """

    min_train_months: int = 12
    n_test_months: int = 12
    coverage_levels: tuple[float, ...] = (0.01, 0.05, 0.10, 0.20)
    headline_coverage: float = 0.05


@dataclass(frozen=True)
class ModelConfig:
    objective: str = "poisson"  # counts, not gaussian
    n_estimators: int = 400
    learning_rate: float = 0.05
    num_leaves: int = 63
    min_child_samples: int = 30
    subsample: float = 0.9
    colsample_bytree: float = 0.9
    torch_epochs: int = 60
    torch_hidden: int = 96
    torch_lr: float = 3e-3


@dataclass(frozen=True)
class Paths:
    root: Path = field(default_factory=lambda: Path(os.environ.get("CRIMECAST_HOME", "work")))

    @property
    def raw(self) -> Path:
        return self.root / "raw"

    @property
    def crimes(self) -> Path:
        return self.root / "crimes.parquet"

    @property
    def panel(self) -> Path:
        return self.root / "panel.parquet"

    @property
    def features(self) -> Path:
        return self.root / "features.parquet"

    @property
    def models(self) -> Path:
        return self.root / "models"

    @property
    def reports(self) -> Path:
        return self.root / "reports"

    def ensure(self) -> None:
        for p in (self.root, self.raw, self.models, self.reports):
            p.mkdir(parents=True, exist_ok=True)


GRID = GridConfig()
FEATURES = FeatureConfig()
BACKTEST = BacktestConfig()
MODEL = ModelConfig()
PATHS = Paths()
SEED = int(os.environ.get("CRIMECAST_SEED", "20261224"))

# The crime types police.uk publishes. Burglary is the headline target because
# it is the category hotspot policing is actually deployed against.
CRIME_TYPES = (
    "Burglary",
    "Vehicle crime",
    "Violence and sexual offences",
    "Anti-social behaviour",
    "Criminal damage and arson",
    "Other theft",
    "Shoplifting",
    "Robbery",
    "Bicycle theft",
    "Drugs",
    "Public order",
    "Theft from the person",
)
DEFAULT_TARGET = "Burglary"
