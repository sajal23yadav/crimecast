"""Generate a realistic stand-in for police.uk data.

The point is not to invent crime statistics; it is to produce data with the
same *structure* the forecaster has to exploit, so the pipeline, the baselines
and the metrics can be exercised and tested without a 20 GB download.

Four properties are reproduced, each because a different part of the system
depends on it:

* **Persistent hotspots** — a few places generate most incidents, so the
  long-run mean is a strong baseline that a model must actually beat.
* **Seasonality** — burglary peaks in winter, violence in summer. Without it,
  month-of-year features are noise and the backtest can't show their value.
* **Trend** — slow drift, so a model leaning only on the historical mean decays.
* **Near-repeat victimisation** — an incident raises the risk of another one
  within a few hundred metres for a month or two. This is the real effect that
  makes prospective hotspotting work, and the reason a pure long-run average is
  beatable at all.
* **Emerging and decaying hotspots** — some locations switch on partway through
  the series and others fade out, which is what a long-run mean structurally
  cannot track and what recency features exist to catch.

Every generated record is marked ``synthetic=True``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import SEED

# A plausible UK city-sized bounding box (Birmingham). Coordinates only; no
# real crime figures are implied.
LON0, LON1 = -2.02, -1.78
LAT0, LAT1 = 52.40, 52.56

# Seasonal shape per crime type: multiplier by calendar month (Jan..Dec).
SEASONALITY = {
    "Burglary": [1.30, 1.20, 1.05, 0.90, 0.80, 0.75, 0.78, 0.85, 1.00, 1.15, 1.30, 1.40],
    "Vehicle crime": [1.15, 1.10, 1.00, 0.95, 0.92, 0.95, 1.00, 1.02, 1.00, 1.05, 1.12, 1.20],
    "Violence and sexual offences": [
        0.85,
        0.85,
        0.95,
        1.05,
        1.15,
        1.25,
        1.30,
        1.25,
        1.05,
        0.95,
        0.90,
        1.00,
    ],
    "Anti-social behaviour": [
        0.80,
        0.82,
        0.95,
        1.10,
        1.25,
        1.35,
        1.40,
        1.30,
        1.05,
        0.92,
        0.85,
        0.85,
    ],
    "Shoplifting": [0.95, 0.90, 0.95, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.05, 1.20, 1.30],
}
RATE = {  # relative volume
    "Burglary": 1.0,
    "Vehicle crime": 1.6,
    "Violence and sexual offences": 3.0,
    "Anti-social behaviour": 2.4,
    "Shoplifting": 1.2,
}


def _months(start: str, n: int) -> list[str]:
    y, m = (int(x) for x in start.split("-"))
    out = []
    for _ in range(n):
        out.append(f"{y:04d}-{m:02d}")
        m += 1
        if m == 13:
            y, m = y + 1, 1
    return out


def generate(
    n_months: int = 48,
    start: str = "2021-01",
    n_hotspots: int = 28,
    base_monthly_burglaries: int = 420,
    seed: int = SEED,
    near_repeat_rate: float = 0.22,
) -> pd.DataFrame:
    """Return a tidy frame of synthetic incidents."""
    rng = np.random.default_rng(seed)
    months = _months(start, n_months)

    # --- latent structure: a handful of attractors of varying size ---------
    hx = rng.uniform(LON0, LON1, n_hotspots)
    hy = rng.uniform(LAT0, LAT1, n_hotspots)
    # Heavy-tailed weights: one dominant centre, several medium, many small.
    weight = rng.pareto(1.4, n_hotspots) + 0.25
    weight /= weight.sum()
    sigma_lon = rng.uniform(0.004, 0.016, n_hotspots)
    sigma_lat = sigma_lon * 0.62  # degrees lat are ~1.6x longer here

    # Slow trend, different per hotspot: some areas improve, some worsen.
    drift = rng.normal(0.0, 0.22, n_hotspots)

    # A third of hotspots switch on or fade out partway through the series.
    # Logistic in time, centred at a random month, sign chosen per hotspot.
    n_switch = max(1, n_hotspots // 3)
    switch_idx = rng.choice(n_hotspots, n_switch, replace=False)
    switch_at = rng.uniform(0.25, 0.8, n_switch)
    switch_dir = rng.choice([1.0, -1.0], n_switch)
    switch_sharp = rng.uniform(6.0, 14.0, n_switch)

    records: list[dict] = []
    recent: list[tuple[float, float, int, str]] = []  # near-repeat parents

    for t, month in enumerate(months):
        mo = int(month.split("-")[1]) - 1
        for ctype, rel in RATE.items():
            season = SEASONALITY[ctype][mo]
            lam = base_monthly_burglaries * rel * season
            n = rng.poisson(lam)
            if n == 0:
                continue
            # choose hotspots with time-varying weights
            frac = t / max(len(months) - 1, 1)
            w = weight * np.exp(drift * frac)
            # emergence / decay
            gate = np.ones(n_hotspots)
            logistic = 1.0 / (1.0 + np.exp(-switch_sharp * (frac - switch_at)))
            gate[switch_idx] = np.where(
                switch_dir > 0, 0.15 + 2.6 * logistic, 2.75 - 2.6 * logistic
            )
            w = w * gate
            w = w / w.sum()
            idx = rng.choice(n_hotspots, size=n, p=w)
            lon = np.clip(rng.normal(hx[idx], sigma_lon[idx]), LON0, LON1)
            lat = np.clip(rng.normal(hy[idx], sigma_lat[idx]), LAT0, LAT1)
            # 8% diffuse background so the map is not only hotspots
            k = int(0.08 * n)
            if k:
                lon[:k] = rng.uniform(LON0, LON1, k)
                lat[:k] = rng.uniform(LAT0, LAT1, k)
            for a, b in zip(lon, lat, strict=True):
                records.append(
                    {
                        "month": month,
                        "longitude": float(a),
                        "latitude": float(b),
                        "crime_type": ctype,
                        "synthetic": True,
                    }
                )
            # remember a sample as potential near-repeat parents
            take = min(len(lon), 400)
            sel = rng.choice(len(lon), take, replace=False)
            recent.extend((float(lon[i]), float(lat[i]), t, ctype) for i in sel)

        # --- near repeats: offspring of incidents 1-2 months ago -----------
        parents = [p for p in recent if 1 <= t - p[2] <= 2]
        if parents:
            n_off = rng.poisson(near_repeat_rate * len(parents))
            if n_off:
                pick = rng.choice(len(parents), size=min(n_off, len(parents)), replace=False)
                for i in pick:
                    plon, plat, _, ctype = parents[i]
                    records.append(
                        {
                            "month": month,
                            "longitude": float(np.clip(plon + rng.normal(0, 0.0016), LON0, LON1)),
                            "latitude": float(np.clip(plat + rng.normal(0, 0.0010), LAT0, LAT1)),
                            "crime_type": ctype,
                            "synthetic": True,
                        }
                    )
        recent = [p for p in recent if t - p[2] <= 2]

    df = pd.DataFrame.from_records(records)
    df["lsoa"] = ""
    df["outcome"] = "Investigation complete; no suspect identified"
    df["force"] = "synthetic"
    return df.sort_values(["month", "crime_type"]).reset_index(drop=True)
