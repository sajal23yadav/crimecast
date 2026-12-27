"""Gradient-boosted counts (LightGBM, Poisson objective).

Poisson rather than regression-on-counts because the target is a count with
variance tied to its mean, and because the model must not predict negative
risk. Early stopping uses the most recent months of the training window as a
validation split — a random split would leak the future.
"""

from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from ..config import MODEL, SEED, ModelConfig


class GbmForecaster:
    name = "lightgbm_poisson"

    def __init__(self, cfg: ModelConfig = MODEL):
        self.cfg = cfg
        self.model: lgb.LGBMRegressor | None = None
        self.columns: list[str] = []

    def fit(
        self, train: pd.DataFrame, columns: list[str], valid_months: int = 3
    ) -> "GbmForecaster":
        self.columns = columns
        cutoff = train["t"].max() - valid_months
        tr, va = train[train.t <= cutoff], train[train.t > cutoff]
        if va.empty or tr.empty:
            tr, va = train, None
        self.model = lgb.LGBMRegressor(
            objective=self.cfg.objective,
            n_estimators=self.cfg.n_estimators,
            learning_rate=self.cfg.learning_rate,
            num_leaves=self.cfg.num_leaves,
            min_child_samples=self.cfg.min_child_samples,
            subsample=self.cfg.subsample,
            subsample_freq=1,
            colsample_bytree=self.cfg.colsample_bytree,
            random_state=SEED,
            n_jobs=2,
            verbose=-1,
        )
        if va is not None:
            stop = [lgb.early_stopping(40, verbose=False)]
            import inspect

            has_eval_xy = "eval_X" in inspect.signature(self.model.fit).parameters
            if has_eval_xy:  # lightgbm >= 4.7 renamed eval_set -> eval_X/eval_y
                self.model.fit(
                    tr[columns],
                    tr["y"],
                    eval_X=va[columns],
                    eval_y=va["y"],
                    eval_metric="poisson",
                    callbacks=stop,
                )
            else:
                self.model.fit(
                    tr[columns],
                    tr["y"],
                    eval_set=[(va[columns], va["y"])],
                    eval_metric="poisson",
                    callbacks=stop,
                )
        else:
            self.model.fit(tr[columns], tr["y"])
        return self

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("model not fitted")
        return np.asarray(self.model.predict(rows[self.columns]), dtype=float)

    def importances(self, top: int = 15) -> pd.DataFrame:
        imp = pd.DataFrame(
            {"feature": self.columns, "gain": self.model.booster_.feature_importance("gain")}
        )
        return imp.sort_values("gain", ascending=False).head(top).reset_index(drop=True)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.model.booster_.save_model(str(path))
