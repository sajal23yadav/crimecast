import numpy as np
import pandas as pd

from crimecast.features import build, feature_columns


def _toy() -> pd.DataFrame:
    # one cell, counts 0..5 over six months
    return pd.DataFrame(
        {
            "cell_id": ["a"] * 6,
            "cx": [0] * 6,
            "cy": [0] * 6,
            "month": [f"2021-0{i + 1}" for i in range(6)],
            "t": list(range(6)),
            "y": [0, 3, 1, 4, 2, 5],
            "y_all": [0, 3, 1, 4, 2, 5],
            "lon": [0.0] * 6,
            "lat": [0.0] * 6,
        }
    )


def test_lags_are_strictly_past():
    f = build(_toy())
    assert list(f["lag1"]) == [0, 0, 3, 1, 4, 2]
    assert list(f["lag2"]) == [0, 0, 0, 3, 1, 4]


def test_expanding_mean_excludes_current_month():
    f = build(_toy())
    # at t=3 the observed past is [0, 3, 1] -> mean 4/3
    assert abs(float(f.loc[f.t == 3, "expanding_mean"].iloc[0]) - 4 / 3) < 1e-9


def test_no_feature_correlates_perfectly_with_the_target():
    """A leak would show up as a feature identical to y."""
    f = build(_toy())
    for c in feature_columns(f):
        assert not np.allclose(f[c].to_numpy(dtype=float), f["y"].to_numpy(dtype=float)), c


def test_kernel_features_are_causal(prepared):
    _, feats, _ = prepared
    first_t = feats["t"].min()
    # No history before the first month, so both surfaces must be zero there.
    assert float(feats.loc[feats.t == first_t, "kde_lag"].abs().sum()) == 0.0
    assert float(feats.loc[feats.t == first_t, "promap_lag"].abs().sum()) == 0.0


def test_neighbour_feature_sees_neighbours_not_self():
    df = pd.DataFrame(
        {
            "cell_id": ["a", "a", "b", "b"],
            "cx": [0, 0, 1, 1],
            "cy": [0, 0, 0, 0],
            "month": ["2021-01", "2021-02"] * 2,
            "t": [0, 1, 0, 1],
            "y": [10, 0, 0, 0],
            "y_all": [10, 0, 0, 0],
            "lon": [0.0] * 4,
            "lat": [0.0] * 4,
        }
    )
    f = build(df)
    b_t1 = f[(f.cell_id == "b") & (f.t == 1)].iloc[0]
    assert b_t1["nbr1_lag1"] == 10.0  # a's 10 crimes last month, next door
    assert b_t1["lag1"] == 0.0  # but b itself had none
