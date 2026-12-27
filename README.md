# CrimeCast

[![tests](https://github.com/sajal23yadav/crimecast/actions/workflows/ci.yml/badge.svg)](https://github.com/sajal23yadav/crimecast/actions/workflows/ci.yml)

**If patrols can cover only 5% of a city, which 5%? And what happens to the data once they follow the answer?**

![Forecast risk beside the chosen cells and the burglaries that followed](docs/risk-map.png)

CrimeCast forecasts next month's burglary risk for each 150 m square, turns it into a patrol plan, then checks what that plan would do to the data it learns from.

> **All results here use a synthetic city**, built to copy known patterns in real crime: lasting hotspots, seasons, slow drift and repeat victimisation. They test the method and say nothing about any real place. `scripts/get_data.sh` runs the same steps on open data from [data.police.uk](https://data.police.uk).

## Results

![Share of burglaries caught in 5% of the map, by method](docs/models.png)

Across 12 monthly forecasts over 7,639 cells, the best model catches **50.1% of burglaries in 5% of the map**. That is 28% more than reusing last month's map, which is the usual shortcut, but only 1% more than a well-built prospective hotspot map. [Full log](results/reproduce_synthetic.txt).

## The part that matters most

![Recorded crime grows more concentrated while patrols cover less real crime](docs/feedback-loop.png)

Police data records where officers looked as well as where crime happened. Send patrols where the model points and they record more there, so the model points there harder. The audit holds real crime fixed and replays that loop. After six rounds the map looks more certain, while the share of real crime it covers drops from 44% to 37%.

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

- **No peeking.** Every forecast trains only on earlier months, and tests fail if any feature leaks the month being predicted.
- **Real opponents.** Five standard methods are implemented properly, including prospective hotspotting.
- **Scores that match the decision.** 94% of cell-months have no burglary, so ordinary error rewards predicting nothing. It is scored on crime caught per area covered.

Design notes are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Run it

```bash
pip install -r requirements.txt
make demo                     # data, features, backtest, patrol plan and audit, offline
make serve                    # map and API on http://127.0.0.1:8001
make test                     # 28 tests
PYTHONPATH=. python scripts/figures.py work docs     # redraw the charts above
scripts/get_data.sh work 2022-01 36 west-midlands    # real police.uk data
```

## What went wrong first

The first learned model **lost** to prospective hotspotting. It saw each cell alone, so it could not represent "a lot happened 200 m away last month". Feeding it the hotspot map's own smoothed surface fixed that, and it is now the strongest feature.

## Limits

- It forecasts *recorded* crime. Under-reported crime is under-forecast, and patrols that move crime elsewhere are not modelled.
- This is a study, not a tool to deploy. Predictive policing has well-documented harms, and measuring one of them does not make it safe.

---
Built with AI assistance (Claude). Every number above comes from running the code in this repository.
