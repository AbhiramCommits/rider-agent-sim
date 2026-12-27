# rider-agent-sim

An LLM plays ride-hailing riders who accept or reject ride offers, so price and surge changes can be screened before a real A/B test.
The riders are built from real New York City trips, and the simulated choices are compared with what the trip data can tell.
Main result: the LLM reacts to price in the right direction, but it turns down 45% of the rides that people really took, so I would not use it to predict acceptance rates.

Hardware: `deepseek-flash` through its API, everything else on a laptop CPU.

## Results

80 riders, one real trip each, six versions of every offer, 480 decisions per setup, seed 7. Source: `reports/metrics_deepseek-flash.json` and `reports/metrics_offline.json`.

### How many offers are accepted?

| Offer | LLM rider | Fitted logit | Random | Fixed rule (offline) |
| --- | --- | --- | --- | --- |
| **Real trip, as taken (true answer: 100%)** | **55%** | **76%** | **24%** | **96%** |
| 20% cheaper | 80% | 80% | 29% | 96% |
| 25% dearer | 29% | 62% | 24% | 96% |
| 80% dearer | 11% | 21% | 30% | 96% |
| Surge doubled, same price | 45% | 45% | 30% | 49% |
| Surge doubled, 25% dearer | 23% | 41% | 28% | 49% |

Only the first row has a true answer, because the trip records contain no refusals. The 55% has a 95% interval of 44% to 65%. The logit was fitted on trips from the same data, which helps it in that row.

### Other checks

| Check | LLM rider | Fitted logit | Random | Fixed rule (offline) |
| --- | --- | --- | --- | --- |
| Surge elasticity (published: -0.6 to -0.4) | -0.53 (-1.07 to 0.00) | -1.63 (-2.86 to -1.11) | 0.26 (-0.14 to 0.83) | -0.90 (-1.13 to -0.67) |
| Matching distributions, of 4 | 2 | 3 | 3 | 2 |
| Classifier telling real from simulated (0.5 is best) | 0.999 | 0.999 | 1.000 | 0.991 |
| Cost per 1,000 decisions | $0.61 | none | none | none |
| Time per decision, p50 / p95 | 4.2 s / 5.1 s | 10 ms | under 1 ms | under 5 ms |

- The elasticity is in the published range, but its interval reaches zero, so 80 riders are too few to confirm it.
- The classifier always wins, for a simple reason: every real trip was accepted and every simulated rider also sees worse offers. The score says little about realism, and so does the hourly acceptance check, which no setup can pass.

### Which part of the agent matters?

| Setup | Accepts the real trip | Accepts 80% dearer | Surge elasticity | Cost per 1,000 |
| --- | --- | --- | --- | --- |
| Full agent | 55% | 11% | -0.53 | $0.61 |
| Second prompt version | 51% | 10% | -0.62 | $0.61 |
| No memory | 55% | 11% | -0.61 | $0.51 |
| Only basic rider facts | 54% | 9% | -0.45 | $0.60 |
| **No lookup tools** | 62% | **44%** | **-2.77** | $0.37 |

The lookup tools matter most. Without usual fares to compare with, the LLM hardly notices an 80% higher price and reacts to the surge number alone. Memory, rider traits and prompt wording change little.

### Screening

`reports/screening_deepseek-flash.md`: a 20% discount raises acceptance by 25 points (8 to 42) and is the only change that passes the rule. Against the real share of trips at high and low surge, the simulated drop has the right direction but is too small (-0.31 against -1.36). Those real shares also depend on driver supply, so they are not a clean target.

## Architecture

```mermaid
flowchart LR
    A[TLC HVFHV parquet + zones] --> B[DuckDB loader]
    B --> C[pseudo-rider panel<br/>2000 riders x 5-40 trips]
    C --> D[personas<br/>traits fit per rider]
    D --> E[LLM rider agent<br/>persona + memory + tools]
    F[counterfactual offers<br/>from real trips] --> E
    E --> G[trace store<br/>data/processed/traces/&lt;run&gt;/&lt;config&gt;.parquet]
    G --> H[fidelity eval<br/>discriminator, calibration,<br/>KS, mechanism, ablations]
    H --> I[fidelity gate<br/>metrics.json vs baseline]
    G --> J[product screening<br/>cells, CUPED, power]
    J --> K[back-test<br/>held-out surge response]
    H --> L[reports/fidelity_*.md]
    J --> M[reports/screening_*.md]
```

## Validated and not validated

- **Validated:** the pipeline on real January 2024 trips, 2,400 live LLM decisions (one reply could not be parsed), costs from the token counts the API returned, and an offline run of the whole pipeline in CI.
- **Not validated:** that the riders behave like real people. The trip records have no rider IDs and no refusals. Other models, cities and months are untested.

## How to run

```bash
uv sync
make fetch-data build personas     # downloads about 450 MB of public trip data
uv run python -m rider_sim evaluate --run-id offline --provider offline --n-riders 80 --offers-per-rider 1
uv run python -m rider_sim.gate    # the check CI runs, after an evaluation with --run-id gate
```

For a live run, copy `.env.example` to `.env` and fill in a key. The run above cost $1.29:

```bash
uv run python -m rider_sim evaluate --run-id deepseek-flash --provider openai --n-riders 80 --offers-per-rider 1
uv run python -m rider_sim screen --run-id deepseek-flash --backtest
```

The estimators are described in `docs/METHODS.md`.

## Limitations

- The riders are groups of similar real trips, not real people.
- The Brier score in the reports treats the 80% dearer offer as always refused. That is an assumption, so I left the score out of the tables.
- The LLM sees a posted price and a short description. It does not feel being late or having no other way home, which may be why it refuses too often.
- Weather is random and transit times are estimated from trip length.
- Published elasticity: Cohen et al. (2016), *Using Big Data to Estimate Consumer Surplus: The Case of Uber*, NBER Working Paper 22627.

## What I learned

- TODO
- TODO
- TODO
