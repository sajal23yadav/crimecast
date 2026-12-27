"""Feature construction for the cell x month panel.

Everything is built from strictly past values. The single rule that governs
this file: a feature for month *t* may use data up to *t-1* and nothing else.
Any leak here invalidates the whole backtest, so the lag shift happens once,
in one place, and the tests assert it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from .config import FEATURES, FeatureConfig


def _neighbour_lag(panel: pd.DataFrame, rings: tuple[int, ...]) -> pd.DataFrame:
    """Sum of last month's counts in surrounding cells (spatial spillover).

    Implemented as a join on shifted coordinates rather than a loop over cells:
    at a few hundred thousand rows the loop version took minutes.
    """
    prev = panel[["cx", "cy", "t", "y"]].copy()
    prev["t"] = prev["t"] + 1  # last month's value, aligned to t
    out = panel[["cell_id", "cx", "cy", "t"]].copy()
    for ring in rings:
        offsets = [
            (dx, dy)
            for dx in range(-ring, ring + 1)
            for dy in range(-ring, ring + 1)
            if max(abs(dx), abs(dy)) == ring
        ]
        acc = np.zeros(len(out), dtype=np.float32)
        for dx, dy in offsets:
            shifted = prev.rename(columns={"y": "_y"}).copy()
            shifted["cx"] = shifted["cx"] + dx
            shifted["cy"] = shifted["cy"] + dy
            merged = out.merge(shifted[["cx", "cy", "t", "_y"]], on=["cx", "cy", "t"], how="left")
            acc += merged["_y"].fillna(0).to_numpy(dtype=np.float32)
        out[f"nbr{ring}_lag1"] = acc
    return out.drop(columns=["cx", "cy"])


def _kernel_features(
    panel: pd.DataFrame,
    kde_window: int = 3,
    kde_bw: float = 2.0,
    promap_window: int = 4,
    promap_bw: float = 1.5,
    promap_decay: float = 0.55,
) -> pd.DataFrame:
    """Spatially smoothed recent-risk surfaces, as features.

    The first version of this model lost to prospective hotspotting because it
    had no notion of "a lot happened 200 m away last month" - the lag features
    are per-cell, and crime does not respect cell borders. Feeding the
    incumbent's own surface in as a feature fixes that: the learned model can
    then only do better than the heuristic, never worse.

    Strictly causal: the surface for month t is built from months <= t-1.
    """
    x0, y0 = int(panel.cx.min()), int(panel.cy.min())
    w = int(panel.cx.max() - x0 + 1)
    h = int(panel.cy.max() - y0 + 1)
    months = sorted(panel["t"].unique())

    counts: dict[int, np.ndarray] = {}
    for t in months:
        m = panel[panel.t == t]
        grid = np.zeros((w, h), dtype=np.float32)
        np.add.at(
            grid, (m.cx.to_numpy() - x0, m.cy.to_numpy() - y0), m.y.to_numpy(dtype=np.float32)
        )
        counts[t] = grid
    blur_kde = {t: gaussian_filter(g, sigma=kde_bw, mode="constant") for t, g in counts.items()}
    blur_pro = {t: gaussian_filter(g, sigma=promap_bw, mode="constant") for t, g in counts.items()}

    kde_vals = np.zeros(len(panel), dtype=np.float32)
    pro_vals = np.zeros(len(panel), dtype=np.float32)
    idx_cx = panel.cx.to_numpy() - x0
    idx_cy = panel.cy.to_numpy() - y0
    t_arr = panel["t"].to_numpy()

    for t in months:
        rows = t_arr == t
        if not rows.any():
            continue
        kde_surface = np.zeros((w, h), dtype=np.float32)
        for back in range(1, kde_window + 1):
            if (t - back) in blur_kde:
                kde_surface += blur_kde[t - back]
        pro_surface = np.zeros((w, h), dtype=np.float32)
        for back in range(1, promap_window + 1):
            if (t - back) in blur_pro:
                pro_surface += (promap_decay ** (back - 1)) * blur_pro[t - back]
        kde_vals[rows] = kde_surface[idx_cx[rows], idx_cy[rows]]
        pro_vals[rows] = pro_surface[idx_cx[rows], idx_cy[rows]]

    out = panel[["cell_id", "t"]].copy()
    out["kde_lag"] = kde_vals
    out["promap_lag"] = pro_vals
    return out


def build(panel: pd.DataFrame, cfg: FeatureConfig = FEATURES) -> pd.DataFrame:
    df = panel.sort_values(["cell_id", "t"]).copy()
    g = df.groupby("cell_id", sort=False)["y"]

    for lag in cfg.lags:
        df[f"lag{lag}"] = g.shift(lag).fillna(0.0)
    df["lag_all1"] = df.groupby("cell_id", sort=False)["y_all"].shift(1).fillna(0.0)

    for hl in cfg.ewma_halflives:
        # shift(1) first: the EWMA at month t must not include month t.
        df[f"ewma{hl:g}"] = (
            df.groupby("cell_id", sort=False)["y"]
            .shift(1)
            .fillna(0.0)
            .groupby(df["cell_id"], sort=False)
            .transform(lambda s, h=hl: s.ewm(halflife=h, adjust=False).mean())
        )

    # Expanding mean over *observed* past months only. The shift happens before
    # the fill, so the month before a cell's first observation is absent rather
    # than counted as a zero - otherwise every cell's base rate is biased down
    # by one phantom quiet month.
    _shifted = df.groupby("cell_id", sort=False)["y"].shift(1)
    df["expanding_mean"] = (
        _shifted.groupby(df["cell_id"], sort=False)
        .transform(lambda s: s.expanding().mean())
        .fillna(0.0)
    )
    df["months_observed"] = df.groupby("cell_id", sort=False).cumcount()

    nbr = _neighbour_lag(df, cfg.neighbour_rings)
    df = df.merge(nbr, on=["cell_id", "t"], how="left")
    df = df.merge(_kernel_features(panel), on=["cell_id", "t"], how="left")

    if cfg.use_seasonality:
        mo = df["month"].str.slice(5, 7).astype(int)
        df["month_sin"] = np.sin(2 * np.pi * mo / 12.0)
        df["month_cos"] = np.cos(2 * np.pi * mo / 12.0)
    if cfg.use_trend:
        df["t_index"] = df["t"] - df["t"].min()

    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    drop = {"cell_id", "month", "y", "y_all", "unmapped", "t", "cx", "cy", "lon", "lat"}
    return [c for c in df.columns if c not in drop]
