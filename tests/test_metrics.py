import numpy as np

from crimecast.metrics import evaluate, hit_rate, pai, pei


def test_hit_rate_bounds():
    y = np.array([10.0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    perfect = y.copy()
    worst = -y
    assert hit_rate(y, perfect, 0.1) == 1.0
    assert hit_rate(y, worst, 0.1) == 0.0


def test_pai_is_lift_over_random():
    y = np.zeros(100)
    y[:5] = 1.0
    assert pai(y, y, 0.05) == 20.0  # all crime in 5% of area
    assert abs(pei(y, y, 0.05) - 1.0) < 1e-9


def test_evaluate_returns_all_coverages():
    y = np.random.default_rng(0).poisson(0.3, 500).astype(float)
    m = evaluate(y, y + np.random.default_rng(1).normal(0, 0.1, 500))
    for tag in ("1pct", "5pct", "10pct", "20pct"):
        assert 0.0 <= m[f"hit_rate_{tag}"] <= 1.0
        assert m[f"pai_{tag}"] >= 0.0
    assert m["total_crimes"] == y.sum()


def test_empty_month_is_nan_not_crash():
    y = np.zeros(50)
    assert np.isnan(hit_rate(y, np.random.default_rng(0).random(50), 0.1))
