# Fidelity evaluation

- run_id: `offline`
- provider: `offline`
- seed: 7
- offers generated: 480 across 80 riders
- labeled offers for calibration: 160

## Ablation table

| config | AUC | AUC CI | Brier | KS passed | elasticity | elast CI | elast verdict | $/1k decisions | n decisions |
|---|---|---|---|---|---|---|---|---|---|
| demographics_only | 0.990 | [0.966, 1.000] | 0.389 | 1/4 | -0.965 | [-1.614, -0.576] | PASS | 0.00 | 480 |
| full | 0.991 | [0.969, 1.000] | 0.394 | 2/4 | -0.897 | [-1.125, -0.675] | FAIL | 0.00 | 480 |
| logit_baseline | 0.999 | [0.996, 1.000] | 0.117 | 3/4 | -1.626 | [-2.862, -1.110] | FAIL | 0.00 | 480 |
| no_memory | 0.991 | [0.969, 1.000] | 0.394 | 2/4 | -0.897 | [-1.125, -0.675] | FAIL | 0.00 | 480 |
| no_tools | 0.991 | [0.969, 1.000] | 0.394 | 2/4 | -0.897 | [-1.125, -0.675] | FAIL | 0.00 | 480 |
| prompt_v2 | 0.991 | [0.969, 1.000] | 0.394 | 2/4 | -0.897 | [-1.125, -0.675] | FAIL | 0.00 | 480 |
| random_baseline | 1.000 | [1.000, 1.000] | 0.312 | 3/4 | 0.257 | [-0.140, 0.829] | FAIL | 0.00 | 480 |

![figure](figures/offline/ablations.png)

## Discriminator (real vs simulated sequences)

Grouped K-fold by rider_id; pooled OOF AUC with bootstrap 95% CI. AUC near 0.5: indistinguishable. AUC near 1.0: trivially separable.

Top features for the full config:

```json
{
  "run_accept_mean": 950.1951133348048,
  "run_accept_max": 65.8053073734045,
  "surge_accepted_mean": 47.91824494674074,
  "fare_pctl_accepted": 28.288641626481876,
  "wait_accepted_median": 27.78745627432363,
  "action_entropy": 23.790450863540173,
  "surge_elasticity": 0.9099872186779976,
  "purpose_airport": 0.43760283136361977,
  "log_n_decisions": 0.3311319947242737,
  "purpose_social": 0.003941920062061399,
  "accept_rate": 0.0,
  "purpose_commute": 0.0
}
```

![figure](figures/offline/importances.png)

## Calibration (Brier + reliability vs real revealed acceptance)

- overall Brier (full config): 0.394

![figure](figures/offline/calibration.png)

## Distributions (KS vs real marginals, full config)

| marginal | statistic | p-value | Bonferroni alpha | verdict |
|---|---|---|---|---|
| accepted_fare | 0.148 | 0.000433 | 0.0125 | fail |
| accepted_wait | 0.091 | 0.083682 | 0.0125 | pass |
| accept_rate_by_hour | 0.810 | 0.000000 | 0.0125 | fail |
| purpose_mix | 0.044 | 0.848886 | 0.0125 | pass |

Purpose-mix KS is reported with the caveat that KS is not distribution-free for categorical data; the category order is computed from the real purpose frequencies.

![figure](figures/offline/distributions.png)

## Mechanism: surge elasticity vs literature

- literature range: (-0.6, -0.4) (Cohen, Hahn, Hall, Levitt & Metcalfe (2016), 'Using Big Data to Estimate Consumer Surplus: The Case of Uber', NBER Working Paper 22627)
- full config elasticity: -0.897 (95% CI [-1.125, -0.675])
- sign PASS: True; magnitude PASS: False; verdict: **FAIL**

![figure](figures/offline/elasticity.png)

## Ablation significance (permutation p-values for AUC differences)

| | demographics_only | full | logit_baseline | no_memory | no_tools | prompt_v2 | random_baseline |
|---|---|---|---|---|---|---|---|
| demographics_only | - | 0.030 | 0.005 | 0.030 | 0.030 | 0.030 | 0.005 |
| full | 0.030 | - | 0.005 | 1.000 | 1.000 | 1.000 | 0.005 |
| logit_baseline | 0.005 | 0.005 | - | 0.726 | 0.726 | 0.726 | 0.045 |
| no_memory | 0.030 | 1.000 | 0.726 | - | 1.000 | 1.000 | 0.005 |
| no_tools | 0.030 | 1.000 | 0.726 | 1.000 | - | 1.000 | 0.005 |
| prompt_v2 | 0.030 | 1.000 | 0.726 | 1.000 | 1.000 | - | 0.005 |
| random_baseline | 0.005 | 0.005 | 0.045 | 0.005 | 0.005 | 0.005 | - |
