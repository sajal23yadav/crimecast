import numpy as np
import pandas as pd

from crimecast.grid import GridSpec, assign, neighbours
from crimecast.panel import build, month_index


def test_grid_roundtrip_is_metric():
    spec = GridSpec(lon0=-1.9, lat0=52.48, cell_m=150.0)
    x, y = spec.to_xy(np.array([-1.9]), np.array([52.48 + 150 / spec.m_per_deg_lat]))
    assert abs(float(y[0]) - 150.0) < 1e-6 and abs(float(x[0])) < 1e-9


def test_cells_are_stable_and_sized():
    spec = GridSpec(-1.9, 52.48, 150.0)
    df = pd.DataFrame({"longitude": [-1.9, -1.8999, -1.8], "latitude": [52.48, 52.4801, 52.49]})
    out = assign(df, spec)
    assert out.cell_id.iloc[0] == out.cell_id.iloc[1]  # 10 m apart -> same cell
    assert out.cell_id.iloc[2] != out.cell_id.iloc[0]


def test_neighbour_rings():
    assert len(neighbours(0, 0, 1)) == 8
    assert len(neighbours(0, 0, 2)) == 16
    assert (0, 0) not in neighbours(0, 0, 1)


def test_month_index_is_arithmetic():
    s = pd.Series(["2021-01", "2021-02", "2022-01"])
    idx = month_index(s)
    assert idx.iloc[1] - idx.iloc[0] == 1
    assert idx.iloc[2] - idx.iloc[0] == 12


def test_panel_keeps_zero_months(crimes):
    panel, _ = build(crimes)
    per_cell = panel.groupby("cell_id").size()
    assert per_cell.nunique() == 1  # every cell in every month
    assert (panel.y == 0).mean() > 0.5  # zeros retained
    assert panel.t.is_monotonic_increasing is False  # sorted by cell then t
    assert set(panel.columns) >= {"cell_id", "month", "y", "y_all", "t", "lon", "lat"}
