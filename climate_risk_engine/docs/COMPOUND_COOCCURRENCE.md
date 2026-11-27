# Do extremes arrive together? Same-day co-occurrence on ERA5 (27 Nov 2026)

**Question.** Before this study the engine had no measurement of whether two hazards occur on the same day more often than chance. Its only compound numbers were hand-typed (see "The engine's existing compound numbers" below). This study measures it on ten sites, 1950-2025.

**What it is not.** It is not a damage result. It says nothing about whether combined damage is larger than the sum of the parts (super-additivity); that needs loss data the engine does not have. It measures statistical dependence of reanalysis extremes at one grid cell.

## Method

Data: ERA5 daily maximum temperature, precipitation and 10 m wind gust via the Open-Meteo archive, 1950-2025 (27,759 days a site). Code: `src/cri/modellab/cooccurrence.py`, run with `scripts/compound_cooccurrence.py`, output `data/backtest/compound_cooccurrence.json`.

- An extreme is a day beyond the site's own threshold for that time of year (percentile of a +-15-day window around the calendar day). Heat, gust: above the 95th percentile. Heavy rain: above the 95th percentile of wet days (1 mm or more). Dry spell: 30-day rain at or below the 10th percentile. Wet week: the previous 7 days above the 75th percentile.
- R = joint days seen / joint days expected if the two extremes were independent within each calendar month. R = 1 means no dependence, above 1 they come together, below 1 they avoid each other.
- The 95 % interval resamples whole years (1,000 times), because extremes cluster in time.
- Negative control: shift one series by 4, 8, 12 and 16 years (calendar stays aligned, real weather does not). R must come back near 1.
- Tests (`tests/test_cooccurrence.py`) check the method on synthetic data: independent series give R of about 1, a shared season alone does not create dependence, a linked pair gives R above 2. An early version with one threshold per month failed the seasonal test (R about 1.2) and was replaced by the seasonal window.

## Result

| Pair | Median R over 10 sites | Sites with interval above 1 | Sites with interval below 1 | Negative control, mean R (range) |
|---|---|---|---|---|
| Heat extreme and dry spell | 2.36 | 9 | 0 | 1.09 (0.81 to 1.66) |
| Heavy rain and strong gust | 3.90 | 8 | 0 | 1.09 (0.97 to 1.22) |
| Heat extreme and heavy rain, same day | 0.11 | 0 | 7 | 1.01 (0.85 to 1.25) |
| Heavy rain after a wet week | 2.02 | 10 | 0 | 0.99 (0.93 to 1.05) |

Reading: R of 3.9 means the two extremes landed on the same day about four times as often as chance. The negative controls average 0.99 to 1.09, so differences of about 10 % from 1 are not evidence.

### Heat extreme and dry spell

Definition: tmax above its seasonal 95th percentile and 30-day rain at or below its seasonal 10th percentile.

| Site | R (95 % interval) | Joint days | Expected if independent | P(second extreme given first) vs base rate |
|---|---|---|---|---|
| Chennai | 2.79 (1.98 to 3.58) | 278 | 99.5 | 27.4 % vs 9.8 % |
| Houston | 3.49 (2.94 to 4.11) | 387 | 110.8 | 35.0 % vs 10.0 % |
| Rotterdam | 1.71 (1.41 to 2.00) | 212 | 123.8 | 17.2 % vs 10.0 % |
| Dubai | 2.08 (1.58 to 2.66) | 127 | 61.1 | 29.9 % vs 14.8 % |
| Mumbai | 2.16 (1.44 to 3.06) | 76 | 35.1 | 16.1 % vs 7.0 % |
| Jakarta | 0.73 (0.35 to 1.32) | 88 | 120.0 | 6.8 % vs 9.2 % |
| Lagos | 4.41 (3.32 to 5.89) | 460 | 104.3 | 39.2 % vs 8.8 % |
| Sao Paulo | 2.55 (2.10 to 2.97) | 308 | 120.6 | 24.3 % vs 9.5 % |
| Sydney | 1.92 (1.58 to 2.19) | 245 | 127.8 | 19.3 % vs 10.1 % |
| Delhi | 3.80 (3.04 to 4.47) | 311 | 81.9 | 36.8 % vs 10.7 % |

### Heavy rain and strong gust

Definition: daily rain above the 95th percentile of wet days and gust above its seasonal 95th percentile.

| Site | R (95 % interval) | Joint days | Expected if independent | P(second extreme given first) vs base rate |
|---|---|---|---|---|
| Chennai | 5.40 (4.02 to 7.28) | 112 | 20.7 | 24.7 % vs 4.6 % |
| Houston | 4.08 (3.29 to 4.83) | 95 | 23.3 | 19.3 % vs 4.8 % |
| Rotterdam | 4.43 (3.80 to 5.04) | 123 | 27.8 | 21.7 % vs 4.9 % |
| Dubai | 3.72 (1.32 to 6.07) | 7 | 1.9 | 17.9 % vs 4.9 % |
| Mumbai | 6.27 (5.14 to 7.68) | 140 | 22.3 | 29.8 % vs 4.5 % |
| Jakarta | 0.97 (0.64 to 1.29) | 46 | 47.5 | 4.6 % vs 4.8 % |
| Lagos | 1.18 (0.88 to 1.67) | 51 | 43.2 | 5.2 % vs 4.4 % |
| Sao Paulo | 2.29 (1.85 to 2.75) | 68 | 29.7 | 11.0 % vs 4.8 % |
| Sydney | 5.24 (4.37 to 6.17) | 99 | 18.9 | 25.6 % vs 4.9 % |
| Delhi | 3.63 (2.83 to 4.42) | 56 | 15.4 | 17.3 % vs 4.7 % |

### Heat extreme and heavy rain, same day

Definition: tmax above its seasonal 95th percentile and daily rain above the 95th percentile of wet days.

| Site | R (95 % interval) | Joint days | Expected if independent | P(second extreme given first) vs base rate |
|---|---|---|---|---|
| Chennai | 0.17 (0.00 to 0.42) | 3 | 17.6 | 0.3 % vs 1.6 % |
| Houston | 0 joint days (expected 20.1) | 0 | 20.1 | 0.0 % vs 1.8 % |
| Rotterdam | 1.24 (0.79 to 1.67) | 31 | 25.0 | 2.5 % vs 2.0 % |
| Dubai | 0.68 (0.00 to 2.36) | 1 | 1.5 | 0.2 % vs 0.3 % |
| Mumbai | 0 joint days (expected 14.4) | 0 | 14.4 | 0.0 % vs 2.7 % |
| Jakarta | 0.73 (0.42 to 1.04) | 34 | 46.8 | 2.6 % vs 3.6 % |
| Lagos | 0.24 (0.00 to 0.39) | 10 | 40.9 | 0.9 % vs 3.6 % |
| Sao Paulo | 0 joint days (expected 29.1) | 0 | 29.1 | 0.0 % vs 2.2 % |
| Sydney | 0.06 (0.00 to 0.18) | 1 | 18.0 | 0.1 % vs 1.4 % |
| Delhi | 0 joint days (expected 12.1) | 0 | 12.1 | 0.0 % vs 1.2 % |

### Heavy rain after a wet week

Definition: heavy-rain day after a wet previous 7 days (above the seasonal 75th percentile): partly mechanical, rain persists.

| Site | R (95 % interval) | Joint days | Expected if independent | P(second extreme given first) vs base rate |
|---|---|---|---|---|
| Chennai | 2.41 (2.12 to 2.67) | 271 | 112.5 | 59.8 % vs 24.6 % |
| Houston | 1.81 (1.61 to 1.97) | 223 | 123.5 | 45.3 % vs 25.0 % |
| Rotterdam | 1.53 (1.36 to 1.67) | 217 | 141.4 | 38.3 % vs 25.0 % |
| Dubai | 3.31 (2.67 to 3.86) | 32 | 9.7 | 82.0 % vs 24.9 % |
| Mumbai | 2.49 (2.26 to 2.69) | 287 | 115.3 | 61.1 % vs 23.2 % |
| Jakarta | 1.72 (1.57 to 1.89) | 428 | 248.7 | 42.8 % vs 24.8 % |
| Lagos | 1.95 (1.78 to 2.09) | 473 | 242.8 | 47.9 % vs 24.4 % |
| Sao Paulo | 1.61 (1.46 to 1.75) | 249 | 154.6 | 40.2 % vs 24.9 % |
| Sydney | 2.27 (2.05 to 2.47) | 220 | 97.1 | 56.9 % vs 25.0 % |
| Delhi | 2.08 (1.86 to 2.26) | 166 | 79.6 | 51.4 % vs 24.0 % |

Independent check: a separate plain-pandas calculation with different rules (calendar-month thresholds, 90th percentile for heat, gust and heavy rain, 20th percentile for the 30-day dry spell) at five sites gave the same signs everywhere. Rain and gust R 2.2 to 3.6, heat and dry spell 1.4 to 2.2, same-day heat and heavy rain 0.02 to 1.09 (Rotterdam highest). Sizes are smaller than in the table, as expected with less extreme thresholds; the conclusions do not depend on the exact threshold rule.

## In the engine (wired 27 Nov 2026)

The same estimator now runs for any coordinate:

- **Site profile** (`siteprofile.profile`): a `compound` block beside `hazards`, computed in parallel with them from the place's own 1950-2025 ERA5 series (about 25 s the first time, then cached). Each pair is `assessed` (ratio, 95 % range, joint days seen against expected, shifted-series control, plain-language reading) or `not_assessed` with the reason (for example a desert where heavy-rain days are too few to define a fair pair); a failed fetch gives `status: null` with the reason, never zero. It does not touch hazard counts or top severity.
- **Uncertainty ledger** (`uncertainty.compound_dependence`, used by `site_ledger` when a profile is supplied): one structural entry per pair, plus a standing "Joint damage when hazards coincide" not-assessed entry, because no joint damage function or loss data exists.
- **API**: `GET /hazards/compound?lat=&lon=`.
- **Old assumption**: the insurer-facing compound uplift in `climate/physical_risk.py` now states in its own result field (`compound_event_basis`) that it is a hand-typed assumption. It still acts on the number; it was not removed.

Tests: `tests/test_cooccurrence.py` covers the estimator, the not-assessed paths, the ledger entries and a failed fetch. Not done: the report and 3D viewer do not display the block yet; the loss path does not use it.

## What this supports

1. **Heavy rain and strong gusts come together.** Median R 3.9; the interval is above 1 at 8 of 10 sites (Chennai 5.4, Mumbai 6.3, Sydney 5.2, Rotterdam 4.4, Houston 4.1). Jakarta and Lagos show no dependence. This is the storm signature: for a site exposed to both flood and wind, adding the two independently understates how often they hit the same day.
2. **Heat extremes fall in dry spells.** Median R 2.4; above 1 at 9 of 10 sites (Lagos 4.4, Delhi 3.8, Houston 3.5, Chennai 2.8). Jakarta is the exception.
3. **Heat extremes and heavy rain almost never share a day.** Median R 0.11; the interval is below 1 at 7 of 10 sites, and four sites have no joint day at all (expected 12 to 29). Rotterdam, Jakarta and Dubai cannot be told apart from 1 (Dubai expects only 1.5 joint days). So same-day heat plus rain is not super-additive; if it matters it would be heat followed by rain, which this study did not test.
4. **Heavy rain after a wet week.** R of about 2 at all 10 sites, but this is partly mechanical (rain persists), so it is a measure of saturation, not an independent hazard.

## What it does not show

- **No damage statement.** Nothing here shows that joint damage exceeds the sum of single-hazard damage.
- **Not a warming-level result.** The early/late split (1950-1987 and 1988-2025) shows no consistent change in how strongly the pairs are tied (8 of 40 site-by-pair comparisons differ significantly between the halves, which is more than the 2 chance alone would give, but the signs are mixed: for heat and dry spell it falls at Mumbai, Jakarta and Sydney and rises at Delhi). Joint days a decade do rise at most sites for rain and gust (8 of 10), but that mixes a change in dependence with changes in the single hazards and with changes in what ERA5 assimilated before and after the satellite era (the Lagos heat and dry spell count goes from 2 to 119 days a decade, which I read as a data change, not climate). A proper test needs global-warming-level conditioning, which is not built.
- **Reanalysis, not observations.** ERA5 smooths rain and gust extremes. Dependence between a gridded rain and a gridded gust may differ from station data.
- **Ten sites, four pairs, same-day only.** No lagged pairs (heat then storm), no coastal surge, no river discharge, no wildfire.
- **Control bias.** Controls average slightly above 1 for heat and dry spell and for rain and gust (1.09), one site reaches 1.66; keep this in mind when reading small effects.

## The engine's existing compound numbers

`climate/physical_risk.py` carries a hand-typed matrix (`_COMPOUND_CO_OCCURRENCE`, for example heat and drought 0.42) and a fixed 12 % uplift per active pair (`_COMPOUND_SYNERGY_WEIGHT`). They are not derived from data, the comment's source (an IPCC AR6 table) does not contain them (`CONSTANTS_AUDIT_2026-10-28.md`), and they define a different quantity ("probability they co-occur given both are active", unspecified) from anything measured here. The study does not reproduce or validate them. Two direct conflicts: the matrix gives flood and heat 0.18 as positive co-occurrence, while same-day heat and heavy rain measured here is negative; and the uplift is the same 12 % whatever the pair, while measured dependence differs by more than an order of magnitude between pairs (median R 0.11 to 3.9). The matrix is now labelled as an assumption in the code. It has not been removed because results depend on it; the report already says unsourced judgement parameters act on the result.

## Next, in order

1. Lagged pairs (heat then heavy rain within 1 to 7 days; rain then wind).
2. Observed stations (GHCN-Daily) for rain and wind at the same ten sites, to check ERA5.
3. Warming-level conditioning instead of two halves.
4. Replace the typed matrix with measured dependence per site, with the interval, or withhold it.
5. A joint damage test: needs event loss data (`COMPETITOR_METHODS.md`, link 1).

## Reproduce

`cd climate_risk_engine && PYTHONPATH=src python scripts/compound_cooccurrence.py all` (a few minutes with the cache cold; data comes from the Open-Meteo archive and is cached locally).
