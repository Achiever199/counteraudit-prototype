# Off-policy evaluation with a hidden confounder: prototype

Results are preliminary and come from synthetic data.

## How to run

```bash
pip install numpy pandas scikit-learn matplotlib
python prototype.py          # unit tests, then the full experiment (about 30 seconds on CPU)
python prototype.py --test   # unit tests only
```

The unit tests are plain `test_*` functions, so `pytest prototype.py` also works if pytest is installed.

## Files

- `prototype.py`: simulator, estimators, bootstrap intervals, MSM bounds, Gamma calibration, unit tests, experiment, tables and plots.
- `results.csv`: one row per (lam, estimator): mean estimate, std over seeds, mean true value, mean bias, RMSE, number of seeds.
- `coverage.csv`: one row per (lam, method): empirical coverage of the exact true value, Wilson 95% CI on that coverage, mean interval ends and width.
- `gamma_summary.csv`: per lam, mean calibrated Gamma, mean oracle Gamma (uses the hidden U; diagnostic only), and the fraction of runs where the calibrated Gamma is at least the oracle one.
- `plot.png`: mean estimate against lam, error bars = std over seeds, dashed line = true value.
- `plot_coverage.png`: interval coverage against lam with Wilson error bars and the nominal 95% line.

## Setup in brief

N = 5000 rounds, 5 actions, x ~ N(0, I5), hidden U ~ N(0, 1). The logging policy and reward both depend on U with matching sign patterns. Estimators see only logged (x, a, r). The true value is computed exactly from the noiseless mean rewards on the same (x, U) draws. Reward models are Ridge per action; propensities come from multinomial logistic regression on x only, clipped to [0.01, 1]. Reward and propensity models are 5-fold cross-fitted and shared by DM, IPW, SNIPW and DR. All structural parameters use a fixed seed, and each of the 50 runs per lam uses its own data seed.

## Choices to be aware of

- **Overlap (`LOG_SCALE = 0.35`).** With the original logging policy, about 28% of the target policy's mass sat on actions the logging policy takes with marginal probability below 0.01, so the propensity clip alone biased IPW and SNIPW even at lam = 0. The rule was fixed before looking at any estimator error: take the largest logging-policy scale from {1, 0.75, 0.5, 0.35, 0.25} whose overlap violation is at most 5% at every lam. Scaling the target policy did not help, so `TARGET_SCALE` stays at 1.0.
- **Bootstrap.** Rows are resampled (100 resamples, percentile intervals). Cross-fitted nuisance predictions are held fixed per row, so intervals capture the sampling noise of the final averaging step only, not nuisance re-estimation.
- **MSM bounds.** Extreme SNIPW values over the weight box are found by a sorted-threshold search and checked against brute force over all corners in a unit test. Bound endpoints are bootstrapped; the interval is the 2.5th percentile of the lower endpoint to the 97.5th percentile of the upper endpoint.
- **Gamma calibration.** Covariate benchmarking: refit the propensity model without each covariate, take the 95th percentile of the odds-ratio shift on logged actions, and use the largest. Models are fit in-sample on all rows, and odds use propensities clipped to [0.01, 0.99].
- **Oracle Gamma.** The 95th percentile of the true odds ratio between the simulator's logging propensity and the estimate. It is a diagnostic, not the Gamma that is guaranteed to be needed.
- **Coverage target.** Intervals are scored against each run's exact true value (same (x, U) draws), as in the point-estimate table.
- **Seeds.** 50 per lam (up from 30) to keep runtime near 30 seconds. Wilson intervals on coverage are still wide at this size.
