"""Load street-level crime from data.police.uk.

Two ways to get the data, both under the Open Government Licence v3.0:

* **Custom download** (small, recommended): https://data.police.uk/data/ builds a
  zip for the forces and months you pick. Pass that file to ``crimecast load``.
* **Archive** (over 1 GB each): https://data.police.uk/data/archive/YYYY-MM.zip.
  Each archive is a *snapshot of about three years ending in that month*, for all
  forces. Consecutive archives overlap almost completely.

Both contain one CSV per force per month::

    2024-01/2024-01-west-midlands-street.csv

Because archives overlap, ``load_zips`` reads each force-month once, from the
newest file that holds it. Later snapshots also carry corrections by the force.
"""

from __future__ import annotations

import re
import time
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

BASE = "https://data.police.uk/data/archive"
ARCHIVE_SPAN = 36  # months in one archive
STREET = re.compile(r"(\d{4}-\d{2})-([a-z-]+)-street\.csv$")
USER_AGENT = "crimecast/0.1 (research project; +https://github.com/)"
COLUMNS = {
    "Longitude": "longitude",
    "Latitude": "latitude",
    "LSOA code": "lsoa",
    "Crime type": "crime_type",
    "Last outcome category": "outcome",
}


class SourceUnavailable(RuntimeError):
    """data.police.uk could not be reached. Message names the URL."""


def archives_for(months: list[str]) -> list[str]:
    """The fewest archives that together cover the wanted months, newest first."""
    left, out = sorted(set(months)), []
    while left:
        end = left[-1]
        out.append(end)
        y, m = int(end[:4]), int(end[5:7])
        first = y * 12 + (m - 1) - (ARCHIVE_SPAN - 1)
        left = [x for x in left if int(x[:4]) * 12 + int(x[5:7]) - 1 < first]
    return out


def download(dest: Path, months: list[str], timeout: float = 600.0) -> list[Path]:
    """Fetch the archives that cover ``months`` ('YYYY-MM')."""
    dest.mkdir(parents=True, exist_ok=True)
    out: list[Path] = []
    for name in archives_for(months):
        target, partial = dest / f"{name}.zip", dest / f"{name}.part"
        if not target.exists():
            url = f"{BASE}/{name}.zip"
            print(f"  downloading {url} (over 1 GB)", flush=True)
            try:
                req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
                with urllib.request.urlopen(req, timeout=timeout) as r, open(partial, "wb") as fh:
                    while chunk := r.read(1 << 20):
                        fh.write(chunk)
            except OSError as exc:
                partial.unlink(missing_ok=True)
                raise SourceUnavailable(f"could not fetch {url}: {exc}") from exc
            partial.rename(target)
            time.sleep(1.0)  # be polite to a public service
        out.append(target)
    return out


def load_zips(
    zips: list[Path], forces: tuple[str, ...] = (), months: list[str] | None = None
) -> pd.DataFrame:
    """Tidy table of located incidents, each force-month read exactly once."""
    source: dict[tuple[str, str], tuple[str, Path, str]] = {}
    for path in zips:
        with zipfile.ZipFile(path) as z:
            found = [(m.group(1), m.group(2), n) for n in z.namelist() if (m := STREET.search(n))]
        newest = max((month for month, _, _ in found), default="")
        for month, force, name in found:
            if (forces and force not in forces) or (months and month not in months):
                continue
            if (month, force) not in source or newest > source[month, force][0]:
                source[month, force] = (newest, path, name)
    if not source:
        raise ValueError("no street-level CSV matches those forces and months")
    frames = []
    for (month, force), (_, path, name) in sorted(source.items()):
        with zipfile.ZipFile(path) as z, z.open(name) as fh:
            d = pd.read_csv(fh, usecols=list(COLUMNS)).rename(columns=COLUMNS)
        frames.append(d.assign(month=month, force=force))
    df = pd.concat(frames, ignore_index=True)
    return df.dropna(subset=["longitude", "latitude", "crime_type"]).reset_index(drop=True)


def missing_months(df: pd.DataFrame) -> list[str]:
    """Months inside the range with no rows. Forces do sometimes fail to submit one."""
    span = pd.period_range(df.month.min(), df.month.max(), freq="M").astype(str)
    return sorted(set(span) - set(df.month))
