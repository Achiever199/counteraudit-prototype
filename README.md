# CounterAudit

Coverage-audited off-policy evaluation with calibrated confounding bounds under policy feedback loops.
Team NeuroNexus (MMMUT, Gorakhpur), Perceptron Hackathon 2026, Problem 3, Theme 2.

A system that retrains on its own logs cannot see what it never logged. CounterAudit asks one question: when a hidden confounder is present, do the usual off-policy estimates and their confidence intervals still hold, and do sensitivity bounds (marginal sensitivity model, Γ) catch what they miss? Every claim is scored against an exact truth, either a simulator where the truth is computed, or randomized real data where it is measured.

## Quick start

```bash
pip install -r requirements.txt
python prototype.py --test        # unit tests for estimators, bounds, calibration
python closedloop.py --test       # closed-loop simulator tests
open dashboard.html               # offline interactive dashboard, no server needed
```

## What each piece does

| File | Purpose |
|---|---|
| `prototype.py` | Estimators (naive, DM, IPW, SNIPW, cross-fitted DR), bootstrap intervals, MSM bounds, Γ calibration, `breakeven_gamma`, unit tests |
| `closedloop.py` | Simulator where the logging policy retrains on its own logs; linear and nonlinear worlds |
| `grid.py`, `sweep.py`, `ablate.py`, `robust.py` | Coverage grid (4,800 runs plus 3,200 with an epoch-aware propensity), ablations, robustness runs |
| `drbounds.py`, `drb_analyze.py` | Tighter DR-style bounds and calibration variants over 15 random structures |
| `nonlin.py`, `nonlin_analyze.py` | Nonlinear world with gradient-boosted nuisance models |
| `audit_report.py` | Effective-sample-size diagnostics and a warning when intervals should not be trusted |
| `obd_eval.py`, `obd_bts_audit.py`, `obd_hidden_confounder.py` | Open Bandit real-data audit and planted hidden factor |
| `hillstrom_audit.py` | Real randomized email data (Hillstrom) with a planted hidden confounder |
| `build_dashboard.py`, `dashboard_template.html` | Builds `dashboard.html` from the CSV results |
| `results/`, `*_runs/` | Raw outputs behind every number in the dashboard and report |
| `docs/` | Midway progress report |

## Data you need to download

The data is not in this repository.

- Open Bandit Dataset (ZOZOTOWN): https://research.zozo.com/data.html, then `python obd_bts_audit.py --obd <path to obd folder>`
- Hillstrom email experiment (MineThatData, 2008): `python hillstrom_audit.py --csv <path to csv> --lams 0 1 2 3 4 --R 40`

Long runs use `OMP_NUM_THREADS=1` to avoid thread oversubscription.

## Findings, including the unflattering ones

- Naive and doubly robust estimates stay biased under a hidden confounder, and their bootstrap intervals collapse (DR coverage 98% at λ=0, 0% at λ≥1 in the simulator).
- Γ bounds with covariate-benchmarked Γ cover the truth in every simulator cell, but they are wide (mean width 1.99 against a value of 0.29). The calibrated Γ reached the oracle Γ in only 2 of 24 cells, so we do not claim calibration is sound.
- Nonlinear world with gradient-boosted models: same picture. Bounds cover in 15 of 15 structures, the DR bootstrap holds the truth in 2% to 7% of runs.
- Hillstrom (randomized, 64,000 customers, hidden factor planted): the DR bootstrap held the truth in 15% to 18% of runs at the stronger settings, Γ bounds in 98% to 100%. The calibrated bound was about ten times wider than the real error, so the audit reports a break-even Γ* (1.1 to 1.2 here) instead of one Γ.
- Open Bandit, exact time-varying propensity: IPW intervals held the truth in 76% of resamples because the effective sample was 1.6% of rows. The audit now warns on low effective sample size.
- DR-style bounds are more than twice as narrow but cover far less. There is no free lunch.

## Limits

Hidden confounders are planted, not found, in real data. The simulator results come from synthetic structures. Criterion 1 in our plan (DR beats both naive baselines in at least 80% of cells) was met in 75%.
