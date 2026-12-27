import numpy as np
import pandas as pd

from crimecast.allocate import compare, dispersed, top_k
from crimecast.audit import concentration, feedback_simulation, gini, group_disparity


def _rows(n=100):
    return pd.DataFrame(
        {
            "cell_id": [f"c{i}" for i in range(n)],
            "cx": np.arange(n) % 10,
            "cy": np.arange(n) // 10,
            "lon": np.linspace(-1.9, -1.8, n),
            "lat": np.linspace(52.4, 52.5, n),
            "y": np.r_[np.full(10, 5), np.zeros(n - 10)].astype(int),
        }
    )


def test_top_k_picks_highest_scores():
    rows = _rows()
    scores = rows.y.to_numpy(dtype=float)
    plan = top_k(rows, scores, 10)
    assert len(plan.cells) == 10
    assert plan.realised(rows) == 1.0  # all crime captured
    assert plan.cells["rank"].tolist() == list(range(1, 11))


def test_dispersed_spreads_out():
    rows = _rows()
    scores = np.linspace(1, 0, len(rows))
    tight, spread = top_k(rows, scores, 8), dispersed(rows, scores, 8, 3)

    def blocks(p):
        return len({(c // 3, d // 3) for c, d in zip(p.cells.cx, p.cells.cy, strict=True)})

    assert blocks(spread) >= blocks(tight)
    assert spread.expected <= tight.expected  # the trade-off, made explicit


def test_plan_geojson_is_valid():
    g = top_k(_rows(), _rows().y.to_numpy(dtype=float), 3).to_geojson()
    assert g["type"] == "FeatureCollection" and len(g["features"]) == 3
    assert all(f["geometry"]["type"] == "Point" for f in g["features"])


def test_compare_returns_one_row_per_strategy():
    rows = _rows()
    out = compare(rows, rows.y.to_numpy(dtype=float), rows, 10)
    assert len(out) == 4 and set(out.columns) >= {"strategy", "realised_share"}


def test_gini_extremes():
    assert abs(gini(np.ones(100))) < 1e-6  # perfectly equal
    concentrated = np.r_[np.zeros(99), [100.0]]
    assert gini(concentrated) > 0.9


def test_concentration_report(prepared):
    _, feats, _ = prepared
    c = concentration(feats)
    assert 0 <= c["crime_share_top_5pct"] <= 1
    assert c["crime_share_top_5pct"] <= c["crime_share_top_20pct"]


def test_feedback_loop_concentrates_the_record(prepared):
    _, feats, _ = prepared
    sim = feedback_simulation(feats, rounds=5, coverage=0.05, detection_uplift=0.5, seed=1)
    assert len(sim) == 5
    # The recorded distribution gets more unequal even though latent crime is fixed.
    assert sim.gini_recorded.iloc[-1] >= sim.gini_recorded.iloc[0]


def test_group_disparity_needs_supplied_groups():
    rows = _rows()
    assert group_disparity(
        rows, pd.Series(rows.y), pd.DataFrame({"cell_id": [], "group": []})
    ).empty
    groups = pd.DataFrame({"cell_id": rows.cell_id, "group": ["A"] * 50 + ["B"] * 50})
    out = group_disparity(rows, pd.Series(rows.y.astype(float)), groups)
    assert set(out.group) == {"A", "B"}
