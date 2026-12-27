# CrimeCast architecture

## The decision this serves

A police force has more map than patrol hours. Someone has to choose where the
next month's patrols go. The incumbent method is a hotspot map drawn from last
month's crimes — which is persistence with colours on it, and it is beatable.

So the target is not "predict crime accurately". It is: **given that you can
cover k% of the map, how much of next month's crime is inside it?** Every
design decision below follows from that framing.

## Why the usual accuracy metrics are useless here

93% of cell-months contain no burglary. A model that predicts zero everywhere
achieves excellent RMSE and is worth nothing. The metrics that matter are
coverage metrics:

| metric | meaning |
|---|---|
| hit rate @ k% | share of next month's crime inside the top k% of cells |
| PAI | hit rate ÷ area share. PAI = 1 is random; PAI = 10 at 5% is ten times better |
| PEI | PAI ÷ the best achievable PAI that month — "how close to the perfect map" |

PEI matters because PAI's ceiling moves: in a month when crime happens to be
concentrated, every method's PAI rises. PEI divides that out.

## Spatial discretisation

150 m square cells, from a local equirectangular projection anchored at the
south-west corner of the data. Two decisions:

- **Why not finer?** police.uk snaps every crime to an anonymised map point
  rather than its true address. Below roughly 100–150 m you are modelling the
  anonymisation grid, not crime.
- **Why not British National Grid?** Over one force area the distortion of a
  local projection is a few metres — far below the snapping noise — and it
  avoids a pyproj/GDAL dependency for no measurable gain.

Cells are chosen once, using only the months before the test window, so future crime
cannot decide what is on the map. Burglaries outside it are scored as misses.
Filtering per month would leak the future into the training set.

## The panel, and why zeros stay

The panel is the full cartesian product of cells × months. Most rows are zero.
Dropping them would redefine the problem from "where is risk" to "where has
there already been crime", which is the question the incumbent hotspot map
already answers badly.

## Features, and the one rule

**A feature for month t may use data up to t−1 and nothing else.** The shift
happens once, in `features.py`, and `tests/test_features_causality.py` asserts
it — including that no feature is ever identical to the target and that the
smoothed surfaces are exactly zero in the first month, when no history exists.

| group | features |
|---|---|
| temporal | lags 1/2/3/6/12, EWMA at half-lives 1/3/6, expanding mean, months observed |
| spatial | ring-1 and ring-2 neighbour counts at lag 1 |
| kernel surfaces | KDE (3-month Gaussian) and ProMap (4-month, space + time decay), both lagged |
| calendar | month sin/cos, time index |
| cross-type | last month's all-crime count in the cell |

The expanding mean uses *observed* past months only: the shift happens before
the fill, so a cell's first month is absent rather than counted as a phantom
zero, which would bias every base rate down.

## Baselines, implemented properly

A new model is only interesting if it beats what is already on the wall, so the
incumbents get a fair implementation:

- **Persistence** — last month's count.
- **Historical mean** — long-run average per cell. Surprisingly strong.
- **EWMA** — persistence with memory.
- **KDE** — Gaussian-smoothed recent counts; the classic hotspot map.
- **Prospective hotspotting (ProMap)** — Bowers/Johnson-style: each recent
  incident raises nearby risk, decaying in space and time. This formalises
  near-repeat victimisation. It is the strongest standard method on the synthetic
  city, but on real West Midlands data the long-run average beats it.

ProMap is implemented as one Gaussian blur per month rather than a pairwise
event-distance loop — identical surface, orders of magnitude faster.

## The models

**LightGBM with a Poisson objective.** Counts, not continuous values; variance
tied to the mean; predictions cannot go negative. Early stopping validates on
the *most recent* months of the training window, never a random split.

**A PyTorch Poisson network.** Predicts log-rate, trained on the Poisson NLL
(`exp(log_rate) − y·log_rate`). It is here as an independent check that the
advantage comes from the features rather than from one library's inductive
bias, and as the hook for sequence models — the lag block is already a
fixed-length window, so swapping the MLP for a temporal CNN or GRU touches one
class.

### The result that shaped the design

The first version of the learned models **lost to prospective hotspotting.**
The reason was visible once the feature importances were printed: the models
had only per-cell lags, and crime does not respect cell borders — "a lot
happened 200 m away last month" was simply not representable. The fix was to
feed the incumbent heuristic's own surface in as a feature.

That lesson came from the synthetic city, where the two still finish almost level.
Real data told a different story: a cell's long-run burglary rate and its recent
crime of every kind matter most, and the model beats prospective hotspotting by a
third. **The synthetic generator had made near-repeat clustering stronger than it
is in the West Midlands**, which is why results on made-up data are not evidence.

## Backtest

Rolling origin: for each test month t, fit on everything strictly before t,
predict t, score, refit for t+1. This matches deployment — a force retrains in
January and uses the model for February.

A random train/test split would be meaningless: crime is autocorrelated in
space and time, so a random split puts neighbouring cells from the same month
on both sides and produces a number nobody could reproduce in the field.

## Allocation

Ranking by risk and taking the top k is the obvious move and it is
operationally poor: the top cells are usually adjacent, so the "plan" is one
officer in one block. `allocate.py` offers a dispersed variant with a minimum
separation and measures the trade-off on **realised** crime, not predicted.
On synthetic data the trade is steep — dispersion multiplies the number of
distinct blocks covered but cuts realised coverage sharply — which is a real
operational decision, not a bug.

## The audit, and why it is not optional

The model is trained on *recorded* crime, which is a product of crime and of
where police were looking. Deploy its output as patrol guidance and the second
term starts depending on the first.

`audit.py` measures that rather than hand-waving it:

1. **Concentration** — Lorenz curve and Gini over cells. High concentration is
   the condition under which feedback bites hardest.
2. **Feedback simulation** — run the loop forward with the *underlying crime
   process held fixed*, letting only recording probability rise in patrolled
   cells. Any drift is therefore caused by the loop itself. On synthetic data
   the Gini of recorded crime climbs steadily while the share of real crime
   covered falls: the map looks more confident and gets worse.
3. **Group disparity** — joins an area attribute table the user supplies (for
   example an IMD decile by LSOA) and reports targeting share by group. No
   demographic data is invented; with no table supplied, the step is skipped.

## What would change at scale

| scale | what breaks | fix |
|---|---|---|
| a full force, 10 years | pandas feature build in memory | DuckDB over partitioned parquet; the panel is already columnar |
| all 43 forces | single-process backtest | one process per force; the pipeline is force-independent |
| daily instead of monthly | monthly lag features | self-exciting (Hawkes) intensity, which is what ProMap approximates |
| live deployment | retraining by hand | scheduled monthly refit with the backtest as a gate |

## Deliberate omissions

- **No covariates.** Land use, licensed premises, transport nodes and
  deprivation are the obvious next lift and are all openly available.
- **No crime-type interaction.** Each target type is modelled separately apart
  from the all-crime lag.
- **No uncertainty intervals.** The Poisson rate is a point estimate; a force
  deciding between two near-identical cells should see the overlap.
