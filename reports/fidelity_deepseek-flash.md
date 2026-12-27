# Fidelity evaluation

- run_id: `deepseek-flash`
- provider: `openai`
- seed: 7
- offers generated: 480 across 80 riders
- labeled offers for calibration: 160

## Ablation table

| config | AUC | AUC CI | Brier | KS passed | elasticity | elast CI | elast verdict | $/1k decisions | n decisions |
|---|---|---|---|---|---|---|---|---|---|
| demographics_only | 0.999 | [0.996, 1.000] | 0.195 | 2/4 | -0.446 | [-0.976, 0.283] | PASS | 0.60 | 480 |
| full | 0.999 | [0.995, 1.000] | 0.189 | 2/4 | -0.527 | [-1.065, 0.001] | PASS | 0.61 | 480 |
| logit_baseline | 0.999 | [0.996, 1.000] | 0.117 | 3/4 | -1.626 | [-2.862, -1.110] | FAIL | 0.00 | 480 |
| no_memory | 0.999 | [0.996, 1.000] | 0.187 | 2/4 | -0.615 | [-1.356, 0.008] | PASS | 0.51 | 480 |
| no_tools | 0.999 | [0.998, 1.000] | 0.256 | 1/4 | -2.771 | [-3.739, -2.118] | FAIL | 0.37 | 480 |
| prompt_v2 | 0.999 | [0.996, 1.000] | 0.197 | 2/4 | -0.619 | [-1.209, -0.130] | PASS | 0.61 | 480 |
| random_baseline | 1.000 | [1.000, 1.000] | 0.312 | 3/4 | 0.257 | [-0.140, 0.829] | FAIL | 0.00 | 480 |

![figure](figures/deepseek-flash/ablations.png)

## Discriminator (real vs simulated sequences)

Grouped K-fold by rider_id; pooled OOF AUC with bootstrap 95% CI. AUC near 0.5: indistinguishable. AUC near 1.0: trivially separable.

Top features for the full config:

```json
{
  "run_accept_mean": 936.792296637781,
  "accept_rate": 75.72396153211594,
  "run_accept_max": 71.83357955701649,
  "surge_accepted_mean": 35.20935587983149,
  "wait_accepted_median": 12.44087864458561,
  "fare_pctl_accepted": 7.9581787451170385,
  "purpose_social": 4.828118909150362,
  "purpose_airport": 1.5420580096542835,
  "log_n_decisions": 0.8958529829978943,
  "purpose_commute": 0.49593119882047176,
  "surge_elasticity": 0.0,
  "action_entropy": 0.0
}
```

![figure](figures/deepseek-flash/importances.png)

## Calibration (Brier + reliability vs real revealed acceptance)

- overall Brier (full config): 0.189

![figure](figures/deepseek-flash/calibration.png)

## Distributions (KS vs real marginals, full config)

| marginal | statistic | p-value | Bonferroni alpha | verdict |
|---|---|---|---|---|
| accepted_fare | 0.206 | 0.000504 | 0.0125 | fail |
| accepted_wait | 0.103 | 0.254355 | 0.0125 | pass |
| accept_rate_by_hour | 1.000 | 0.000000 | 0.0125 | fail |
| purpose_mix | 0.098 | 0.310519 | 0.0125 | pass |

Purpose-mix KS is reported with the caveat that KS is not distribution-free for categorical data; the category order is computed from the real purpose frequencies.

![figure](figures/deepseek-flash/distributions.png)

## Mechanism: surge elasticity vs literature

- literature range: (-0.6, -0.4) (Cohen, Hahn, Hall, Levitt & Metcalfe (2016), 'Using Big Data to Estimate Consumer Surplus: The Case of Uber', NBER Working Paper 22627)
- full config elasticity: -0.527 (95% CI [-1.065, 0.001])
- sign PASS: True; magnitude PASS: True; verdict: **PASS**

![figure](figures/deepseek-flash/elasticity.png)

## Ablation significance (permutation p-values for AUC differences)

| | demographics_only | full | logit_baseline | no_memory | no_tools | prompt_v2 | random_baseline |
|---|---|---|---|---|---|---|---|
| demographics_only | - | 1.000 | 1.000 | 1.000 | 1.000 | 0.716 | 0.010 |
| full | 1.000 | - | 0.512 | 0.662 | 0.507 | 0.627 | 0.010 |
| logit_baseline | 1.000 | 0.512 | - | 0.692 | 0.821 | 0.970 | 0.045 |
| no_memory | 1.000 | 0.662 | 0.692 | - | 0.721 | 0.881 | 0.040 |
| no_tools | 1.000 | 0.507 | 0.821 | 0.721 | - | 0.716 | 0.448 |
| prompt_v2 | 0.716 | 0.627 | 0.970 | 0.881 | 0.716 | - | 0.065 |
| random_baseline | 0.010 | 0.010 | 0.045 | 0.040 | 0.448 | 0.065 | - |
