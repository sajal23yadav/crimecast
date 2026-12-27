"""Download and parse the police.uk open crime data.

data.police.uk publishes every recorded crime and anti-social behaviour
incident in England, Wales and Northern Ireland as monthly CSV archives at
predictable URLs:

    https://data.police.uk/data/archive/YYYY-MM.zip     one month, all forces
    https://data.police.uk/data/archive/latest.zip      everything published

Inside, one CSV per force per month::

    2024-01/2024-01-west-midlands-street.csv

Columns used here: Month, Longitude, Latitude, LSOA code, Crime type,
Last outcome category. Licensed under the Open Government Licence v3.0.

The archives are large (the full history is tens of GB), so ``download``
fetches a month at a time and ``parse_zip`` streams the CSVs without
unpacking the whole archive.
"""

from __future__ import annotations

import csv
import io
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

BASE = "https://data.police.uk/data/archive"
USER_AGENT = "crimecast/0.1 (research project; +https://github.com/)"
WANTED = (
    "Month",
    "Longitude",
    "Latitude",
    "LSOA code",
    "LSOA name",
    "Crime type",
    "Last outcome category",
    "Reported by",
)


class SourceUnavailable(RuntimeError):
    """data.police.uk could not be reached. Message names the URL."""


def month_url(year: int, month: int) -> str:
    return f"{BASE}/{year:04d}-{month:02d}.zip"


def download(dest: Path, months: list[tuple[int, int]], timeout: float = 600.0) -> list[Path]:
    """Fetch the monthly archives listed in ``months`` as (year, month)."""
    dest.mkdir(parents=True, exist_ok=True)
    out: list[Path] = []
    for year, month in months:
        target = dest / f"{year:04d}-{month:02d}.zip"
        if target.exists() and target.stat().st_size > 0:
            out.append(target)
            continue
        url = month_url(year, month)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as r, open(target, "wb") as fh:
                while chunk := r.read(1 << 20):
                    fh.write(chunk)
        except Exception as exc:  # noqa: BLE001
            target.unlink(missing_ok=True)
            raise SourceUnavailable(f"could not fetch {url}: {exc}") from exc
        print(f"  {target.name}  {target.stat().st_size / 1e6:.1f} MB", flush=True)
        out.append(target)
        time.sleep(1.0)  # be polite to a public service
    return out


def parse_zip(
    path: Path, forces: tuple[str, ...] = (), crime_types: tuple[str, ...] = ()
) -> pd.DataFrame:
    """Stream one monthly archive into a tidy DataFrame."""
    rows: list[dict] = []
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.endswith("-street.csv")]
        if forces:
            names = [n for n in names if any(f in n for f in forces)]
        for name in names:
            with z.open(name) as fh:
                reader = csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8-sig"))
                for row in reader:
                    if not row.get("Longitude") or not row.get("Latitude"):
                        continue  # ~2% of rows have no location
                    ctype = row.get("Crime type", "")
                    if crime_types and ctype not in crime_types:
                        continue
                    rows.append(
                        {
                            "month": row.get("Month", ""),
                            "longitude": float(row["Longitude"]),
                            "latitude": float(row["Latitude"]),
                            "lsoa": row.get("LSOA code", ""),
                            "crime_type": ctype,
                            "outcome": row.get("Last outcome category", ""),
                            "force": name.split("/")[-1].replace("-street.csv", "")[8:],
                        }
                    )
    return pd.DataFrame(rows)


def load_dir(
    raw: Path, forces: tuple[str, ...] = (), crime_types: tuple[str, ...] = ()
) -> pd.DataFrame:
    zips = sorted(Path(raw).glob("*.zip"))
    if not zips:
        raise FileNotFoundError(f"no monthly archives in {raw}")
    frames = [parse_zip(z, forces, crime_types) for z in zips]
    df = pd.concat(frames, ignore_index=True)
    return df.sort_values("month").reset_index(drop=True)
