"""Real-data loading, against small zips laid out like the ones data.police.uk serves."""

import zipfile

import pandas as pd
import pytest

from crimecast.ingest.police_uk import archives_for, load_zips, missing_months
from crimecast.metrics import evaluate
from crimecast.panel import build

HEAD = (
    "Crime ID,Month,Reported by,Falls within,Longitude,Latitude,Location,LSOA code,LSOA name,"
    "Crime type,Last outcome category,Context\n"
)


def archive(path, files):
    """files: {(month, force): number of burglaries}"""
    with zipfile.ZipFile(path, "w") as z:
        for (month, force), n in files.items():
            row = f"id,{month},F,F,-1.9,52.5,On or near X,E01,Birmingham,Burglary,Under investigation,\n"
            blank = f"id,{month},F,F,,,No Location,,,Burglary,,\n"
            z.writestr(f"{month}/{month}-{force}-street.csv", HEAD + row * n + blank)
            z.writestr(f"{month}/{month}-{force}-outcomes.csv", "not,crimes\n")
    return path


def test_overlapping_archives_count_each_month_once_from_the_newest(tmp_path):
    old = archive(tmp_path / "old.zip", {("2024-01", "essex"): 9, ("2024-02", "essex"): 9})
    new = archive(tmp_path / "new.zip", {("2024-02", "essex"): 2, ("2024-03", "essex"): 3})
    df = load_zips([new, old])
    assert df.groupby("month").size().to_dict() == {"2024-01": 9, "2024-02": 2, "2024-03": 3}


def test_filters_by_exact_force_and_drops_rows_without_a_location(tmp_path):
    z = archive(
        tmp_path / "a.zip", {("2024-01", "west-midlands"): 4, ("2024-01", "west-mercia"): 5}
    )
    df = load_zips([z], ("west-midlands",))
    assert len(df) == 4 and set(df.force) == {"west-midlands"}
    with pytest.raises(ValueError, match="no street-level"):
        load_zips([z], ("midlands",))


def test_one_archive_covers_three_years():
    months = pd.period_range("2022-01", periods=36, freq="M").astype(str).tolist()
    assert archives_for(months) == ["2024-12"]
    assert archives_for(["2021-12"] + months) == ["2024-12", "2021-12"]


def test_a_month_the_force_never_sent_is_reported():
    assert missing_months(pd.DataFrame({"month": ["2024-01", "2024-02", "2024-04"]})) == ["2024-03"]


def crimes(rows):
    d = pd.DataFrame(rows, columns=["month", "longitude", "latitude"])
    return d.assign(crime_type="Burglary", outcome="", lsoa="", force="x")


def test_held_out_months_cannot_put_a_cell_on_the_map():
    past = [("2024-01", -1.90, 52.50)] * 3 + [("2024-02", -1.90, 52.50)]
    future = [("2024-03", -1.80, 52.60)] * 5 + [("2024-03", -1.90, 52.50)]
    strict, _ = build(crimes(past + future), holdout=1)
    leaky, _ = build(crimes(past + future), holdout=0)
    assert strict.cell_id.nunique() == 1 and leaky.cell_id.nunique() == 2
    assert strict[strict.month == "2024-03"].unmapped.iloc[0] == 5


def test_crime_outside_the_map_counts_as_a_miss():
    assert evaluate([1, 0, 0, 0], [9, 0, 0, 0], (0.25,))["hit_rate_25pct"] == 1.0
    assert evaluate([1, 0, 0, 0], [9, 0, 0, 0], (0.25,), missed=3)["hit_rate_25pct"] == 0.25
