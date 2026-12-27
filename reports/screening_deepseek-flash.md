# Product screening

- run_id: `deepseek-flash` (trace config: `full`)
- generated: 2026-12-27T11:32:12
- control accept rate (base cell): 0.550
- traffic assumption: real HVFHV trip volume for 2024-01 (computed from raw data)

## Decision rule

> Screen in iff the CUPED-adjusted accept-rate lift's lower 95% CI bound is > 0 (raw CI used when CUPED does not reduce variance), and -- for cells with a back-tested counterpart -- the back-test does not contradict the direction (verdict != FAIL).

## Ranked intervention cells (primary metric: accept-rate lift)

| rank | cell | lift (raw) | lift (CUPED) | CI (effective) | SE rider | SE model | var reduction | completed | fare ($) | abandonment | n/arm | days | recommendation |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | discount_20pct | 0.250 | 0.250 | [0.080, 0.420] | 0.054 | 0.068 | 0.00 | 0.250 | -3.44 | -0.250 | 54 | 0.000 | screen in |
| 2 | surge_2x | -0.100 | -0.100 | [-0.268, 0.068] | 0.052 | 0.068 | 0.00 | -0.100 | 0.00 | 0.100 | 392 | 0.000 | screen out |
| 3 | price_up_25pct | -0.263 | -0.263 | [-0.429, -0.096] | 0.050 | 0.069 | 0.00 | -0.263 | 4.25 | 0.263 | 55 | 0.000 | screen out |
| 4 | surge_2x_price_up | -0.325 | -0.325 | [-0.498, -0.152] | 0.055 | 0.069 | 0.00 | -0.325 | 4.09 | 0.325 | 35 | 0.000 | screen out |
| 5 | price_up_80pct | -0.438 | -0.438 | [-0.608, -0.267] | 0.055 | 0.067 | 0.00 | -0.438 | 12.43 | 0.438 | 17 | 0.000 | screen out |

CIs are lift +/- 1.96 x total SE; the effective CI is the CUPED-adjusted one when CUPED reduces variance, else the raw one. SE rider = population variance from a rider-level bootstrap; SE model = LLM sampling variance from a parametric Bernoulli(p_accept) bootstrap of the decision layer. The two variance components are reported separately so the reader can see how much noise is the population vs the model. `completed` and `abandonment` are complements of the accept metric (no post-accept churn is modeled); `fare` is the mean accepted fare, in dollars.

## Back-test (held-out real behavior)

Holdout specification (auditable, from `config.BACKTEST_HOLDOUT`):

```json
{
  "type": "surge_band_demand_ratio",
  "high_band": [
    2.0,
    3.0
  ],
  "low_band": [
    1.0,
    1.2
  ]
}
```

- real log demand ratio (high vs low surge band shares): -1.360 (shares 0.0478 vs 0.1864)
- simulated log accept-rate ratio: -0.310 (95% CI [-0.466, -0.182], n=162+224 offers)
- signed error (sim - real): 1.050
- directional agreement: True
- simulated CI covers real estimate: False
- verdict: **PARTIAL**

> The real ratio reflects the equilibrium allocation of rides (demand and supply together), not a controlled experiment; exact agreement is not expected -- the back-test is a directional sanity gate.

## Power (real A/B test, 80% power, alpha 0.05)

Sample sizes use the closed-form two-proportion formula on the screening lift vs the control accept rate; days assume a 50/50 split of the real daily trip volume.
