"""Map (lon, lat) to fixed-size square cells.

A local equirectangular projection is used rather than a full British National
Grid transform: over a single force area the distortion is a few metres, which
is far below the ~150 m anonymisation that police.uk already applies to every point.
Keeping it dependency-free means no pyproj/GDAL install to run the project.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import GRID, GridConfig

EARTH_R = 6_371_000.0


@dataclass(frozen=True)
class GridSpec:
    lon0: float
    lat0: float
    cell_m: float

    @property
    def m_per_deg_lat(self) -> float:
        return EARTH_R * math.pi / 180.0

    @property
    def m_per_deg_lon(self) -> float:
        return self.m_per_deg_lat * math.cos(math.radians(self.lat0))

    def to_xy(self, lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return ((lon - self.lon0) * self.m_per_deg_lon, (lat - self.lat0) * self.m_per_deg_lat)

    def to_lonlat(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return (self.lon0 + x / self.m_per_deg_lon, self.lat0 + y / self.m_per_deg_lat)

    def cell_index(self, lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x, y = self.to_xy(np.asarray(lon, float), np.asarray(lat, float))
        return (
            np.floor(x / self.cell_m).astype(np.int32),
            np.floor(y / self.cell_m).astype(np.int32),
        )

    def cell_centre(self, cx: np.ndarray, cy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.to_lonlat(
            (np.asarray(cx) + 0.5) * self.cell_m, (np.asarray(cy) + 0.5) * self.cell_m
        )

    def to_dict(self) -> dict:
        return {"lon0": self.lon0, "lat0": self.lat0, "cell_m": self.cell_m}

    @classmethod
    def from_dict(cls, d: dict) -> "GridSpec":
        return cls(float(d["lon0"]), float(d["lat0"]), float(d["cell_m"]))


def fit(df: pd.DataFrame, cfg: GridConfig = GRID) -> GridSpec:
    """Anchor the grid at the south-west corner of the data."""
    return GridSpec(
        lon0=float(df["longitude"].min()), lat0=float(df["latitude"].min()), cell_m=cfg.cell_metres
    )


def assign(df: pd.DataFrame, spec: GridSpec) -> pd.DataFrame:
    cx, cy = spec.cell_index(df["longitude"].to_numpy(), df["latitude"].to_numpy())
    out = df.copy()
    out["cx"], out["cy"] = cx, cy
    out["cell_id"] = [f"{a}_{b}" for a, b in zip(cx, cy, strict=True)]
    return out


def neighbours(cx: int, cy: int, ring: int = 1) -> list[tuple[int, int]]:
    """Cells exactly `ring` steps away (Chebyshev), excluding the centre."""
    out = []
    for dx in range(-ring, ring + 1):
        for dy in range(-ring, ring + 1):
            if max(abs(dx), abs(dy)) == ring:
                out.append((cx + dx, cy + dy))
    return out
