"""Rolling-origin backtest.

For each test month t: fit on every row strictly before t, predict t, score.
Then refit for t+1. This is the only evaluation that matches how the system
would be used — a force retrains in January and uses it for February.

A single random train/test split would be meaningless here: crime is
autocorrelated in space and time, so a random split puts next-door cells from
the same month on both sides and reports a number nobody could reproduce in
deployment.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import pandas as pd

from .config import BACKTEST, BacktestConfig
from .features import feature_columns
from .metrics import evaluate
from .models.baselines import ALL as BASELINES
from .models.gbm import GbmForecaster
from .models.torch_net import TorchForecaster


@dataclass
class BacktestResult:
    per_month: pd.DataFrame
    summary: pd.DataFrame
    importances: pd.DataFrame | None = None
    meta: dict = field(default_factory=dict)


def _origins(panel: pd.DataFrame, cfg: BacktestConfig) -> list[int]:
    ts = sorted(panel["t"].unique())
    if len(ts) <= cfg.min_train_months:
        raise ValueError(f"need > {cfg.min_train_months} months, have {len(ts)}")
    test = ts[cfg.min_train_months :]
    return test[-cfg.n_test_months :] if cfg.n_test_months else test


def run(
    features: pd.DataFrame,
    cfg: BacktestConfig = BACKTEST,
    *,
    models: tuple[str, ...] = ("lightgbm", "torch"),
    verbose: bool = True,
) -> BacktestResult:
    cols = feature_columns(features)
    rows: list[dict] = []
    importances = None
    origins = _origins(features, cfg)
    if verbose:
        print(
            f"backtest: {len(origins)} monthly origins, {len(cols)} features, "
            f"{features.cell_id.nunique():,} cells"
        )

    for t0 in origins:
        train = features[features.t < t0]
        test = features[features.t == t0].sort_values("cell_id")
        month = test["month"].iloc[0]
        y = test["y"].to_numpy(dtype=float)
        if y.sum() == 0:
            continue
        missed = float(test["unmapped"].iloc[0]) if "unmapped" in test else 0.0

        for b in BASELINES:
            scores = b.predict(train, test)
            rows.append(
                {
                    "month": month,
                    "t": t0,
                    "model": b.name,
                    "fit_s": 0.0,
                    **evaluate(y, scores, cfg.coverage_levels, missed),
                }
            )

        if "lightgbm" in models:
            t1 = time.perf_counter()
            gbm = GbmForecaster().fit(train, cols)
            rows.append(
                {
                    "month": month,
                    "t": t0,
                    "model": gbm.name,
                    "fit_s": time.perf_counter() - t1,
                    **evaluate(y, gbm.predict(test), cfg.coverage_levels, missed),
                }
            )
            importances = gbm.importances()

        if "torch" in models:
            t1 = time.perf_counter()
            net = TorchForecaster().fit(train, cols)
            rows.append(
                {
                    "month": month,
                    "t": t0,
                    "model": net.name,
                    "fit_s": time.perf_counter() - t1,
                    **evaluate(y, net.predict(test), cfg.coverage_levels, missed),
                }
            )

        if verbose:
            tag = f"{cfg.headline_coverage:.0%}".replace("%", "pct")
            best = max((r for r in rows if r["t"] == t0), key=lambda r: r[f"hit_rate_{tag}"])
            print(
                f"  {month}  crimes={int(y.sum()):5d}  "
                f"best={best['model']} hit{cfg.headline_coverage:.0%}="
                f"{best[f'hit_rate_{tag}']:.3f}"
            )

    per_month = pd.DataFrame(rows)
    metric_cols = [
        c
        for c in per_month.columns
        if c.startswith(("hit_rate", "pai", "pei")) or c in ("spearman", "fit_s")
    ]
    summary = (
        per_month.groupby("model")[metric_cols]
        .mean()
        .sort_values(
            f"hit_rate_{f'{cfg.headline_coverage:.0%}'.replace('%', 'pct')}", ascending=False
        )
        .reset_index()
    )
    return BacktestResult(
        per_month,
        summary,
        importances,
        {"origins": len(origins), "features": len(cols), "cells": int(features.cell_id.nunique())},
    )


def format_summary(res: BacktestResult, cfg: BacktestConfig = BACKTEST) -> str:
    tag = f"{cfg.headline_coverage:.0%}".replace("%", "pct")
    lines = [
        f"{'model':<22}{'hit@1%':>9}{'hit@5%':>9}{'hit@10%':>9}{'PAI@5%':>9}"
        f"{'PEI@5%':>9}{'fit s':>8}"
    ]
    for _, r in res.summary.iterrows():
        lines.append(
            f"{r['model']:<22}{r['hit_rate_1pct']:>9.3f}{r['hit_rate_5pct']:>9.3f}"
            f"{r['hit_rate_10pct']:>9.3f}{r['pai_5pct']:>9.2f}{r['pei_5pct']:>9.3f}"
            f"{r['fit_s']:>8.1f}"
        )
    best = res.summary.iloc[0]
    base = res.summary[res.summary.model != best["model"]]
    if not base.empty:
        second = base.iloc[0]
        lift = (best[f"hit_rate_{tag}"] / second[f"hit_rate_{tag}"] - 1) * 100
        lines.append("")
        lines.append(
            f"best: {best['model']} at {best[f'hit_rate_{tag}']:.1%} of next-month "
            f"crime in {cfg.headline_coverage:.0%} of the map "
            f"({lift:+.1f}% vs {second['model']})"
        )
    return "\n".join(lines)
