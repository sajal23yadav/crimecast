import numpy as np
import pytest

from crimecast.backtest import run
from crimecast.config import BacktestConfig
from crimecast.features import feature_columns
from crimecast.models.baselines import ALL, Persistence
from crimecast.models.gbm import GbmForecaster
from crimecast.models.torch_net import TorchForecaster


def test_baselines_share_an_interface(prepared):
    _, feats, _ = prepared
    t_last = feats.t.max()
    hist, tgt = feats[feats.t < t_last], feats[feats.t == t_last].sort_values("cell_id")
    for b in ALL:
        s = b.predict(hist, tgt)
        assert len(s) == len(tgt)
        assert np.isfinite(s).all()
        assert (s >= 0).all()


def test_persistence_is_last_month(prepared):
    _, feats, _ = prepared
    t_last = feats.t.max()
    hist, tgt = feats[feats.t < t_last], feats[feats.t == t_last].sort_values("cell_id")
    prev = hist[hist.t == t_last - 1].set_index("cell_id")["y"]
    expected = tgt.cell_id.map(prev).fillna(0).to_numpy(dtype=float)
    assert np.array_equal(Persistence().predict(hist, tgt), expected)


def test_models_fit_and_predict_positive(prepared):
    _, feats, _ = prepared
    cols = feature_columns(feats)
    t_last = feats.t.max()
    train, test = feats[feats.t < t_last], feats[feats.t == t_last]
    for model in (GbmForecaster().fit(train, cols), TorchForecaster().fit(train, cols)):
        p = model.predict(test)
        assert len(p) == len(test)
        assert np.isfinite(p).all() and (p >= 0).all()


def test_backtest_beats_random_and_reports_every_model(prepared):
    _, feats, _ = prepared
    cfg = BacktestConfig(min_train_months=12, n_test_months=2)
    res = run(feats, cfg, models=("lightgbm",), verbose=False)
    names = set(res.summary.model)
    assert {
        "persistence",
        "historical_mean",
        "kde_3m",
        "prospective_hotspot",
        "lightgbm_poisson",
    } <= names
    # Every method must beat a random map (PAI 1.0) at 5% coverage.
    assert (res.summary["pai_5pct"] > 1.5).all()
    assert len(res.per_month) == len(names) * cfg.n_test_months


def test_backtest_refuses_short_history(prepared):
    _, feats, _ = prepared
    with pytest.raises(ValueError):
        run(feats, BacktestConfig(min_train_months=999), verbose=False)
