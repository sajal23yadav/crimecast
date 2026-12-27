# CrimeCast

[![tests](https://github.com/sajal23yadav/crimecast/actions/workflows/ci.yml/badge.svg)](https://github.com/sajal23yadav/crimecast/actions/workflows/ci.yml)

**If patrols can cover only 5% of a city, which 5%? And what happens to the data once they follow the answer?**

![Forecast risk beside the chosen cells and the burglaries that followed](docs/risk-map.png)

CrimeCast forecasts next month's burglary risk for each 150 m square, turns it into a patrol plan, then checks what that plan would do to the data it learns from.

## Results on real data

![Share of burglaries caught in 5% of the map, by method](docs/models.png)

Tested on **996,287 real incidents** published by West Midlands Police (Birmingham, Coventry and around), November 2023 to October 2026. For each of the last 12 months, the model trained on earlier months only.

- Its chosen 5% of cells held **21.5% of the next month's burglaries**, 4.3 times better than chance.
- That is **76% more** than reusing last month's map and **37% more** than prospective hotspotting.
- The closest rival is simple: each cell's long-run average gets 20.1%. The model beat it in 11 of 12 months, by 7% on average.

[Full log](results/west_midlands.txt). The map covers the 16,348 cells with at least three recorded incidents before the test year. Burglaries anywhere else count as misses.

## The part that matters most

![Recorded crime grows more concentrated while patrols cover less true crime](docs/feedback-loop.png)

Police data records where officers looked as well as where crime happened. Send patrols where the model points and they record more there, so the model points there harder. The audit simulates that loop, starting from the real map and holding true crime fixed. After six rounds the map looks more certain, while the share of true crime it covers drops from 25% to 18%.

## How it works

```mermaid
flowchart LR
  A[Incidents] --> B[150 m grid]
  B --> C[Cell by month table]
  C --> D[18 features from past months]
  D --> E[LightGBM or PyTorch Poisson]
  E --> F[Risk map]
  F --> G[Patrol plan]
  F --> H[Feedback audit]
```

- **No peeking.** Every forecast trains only on earlier months, and even the choice of cells ignores the test year. Tests fail if either leaks.
- **Real opponents.** Five standard methods are implemented properly, including prospective hotspotting.
- **Scores that match the decision.** 93% of cell-months have no burglary, so ordinary error rewards predicting nothing. It is scored on crime caught per area covered.

Design notes are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Run it

On real data: open [data.police.uk/data](https://data.police.uk/data/), pick 36 months and one force, tick "Include crime data" and download the zip. Then:

```bash
pip install -r requirements.txt
scripts/get_data.sh ~/Downloads/the-file.zip west-midlands
python -m crimecast --home work serve                  # map and API on http://127.0.0.1:8001
PYTHONPATH=. python scripts/figures.py work docs "West Midlands, police.uk data"   # these charts
```

Without a download, `make demo` runs everything on a generated city, and `make test` runs 34 tests.

## What real data taught me

I built this on a synthetic city first, where the model caught 47% of burglaries and tied with prospective hotspotting. Real burglary is far less concentrated, so the score fell by more than half. The ranking changed too: hotspotting dropped behind the plain long-run average, because the generator had made repeat burglaries nearby too common. [Made-up data](results/reproduce_synthetic.txt) proves the code runs. It proves nothing about crime.

Real data also exposed two mistakes, now fixed. The downloader assumed each police archive holds one month, when it holds three years. And the map was drawn using cells from the test year, which had flattered the synthetic score by about three points.

## Limits

- It forecasts *recorded* crime. Under-reported crime is under-forecast, and patrols that move crime elsewhere are not modelled.
- This is a study, not a tool to deploy. Predictive policing has well-documented harms, and measuring one of them does not make it safe.

---
Contains public sector information licensed under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/). The incident data itself is not stored here.

Built with AI assistance (Claude). Every number above comes from running the code in this repository.
