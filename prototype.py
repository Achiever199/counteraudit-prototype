#!/usr/bin/env python3
"""Off-policy evaluation with a hidden confounder: synthetic sanity check.

Usage:
    python prototype.py          # unit tests, then the full experiment
    python prototype.py --test   # unit tests only (also pytest-compatible)

Outputs (current directory):
    results.csv        point-estimate bias/RMSE, one row per (lam, estimator)
    coverage.csv       95% interval coverage/width, one row per (lam, method)
    gamma_summary.csv  calibrated Gamma vs an oracle Gamma, one row per lam
    plot.png           mean estimate vs lam (error bars = std over seeds)
    plot_coverage.png  interval coverage vs lam (Wilson error bars)

Estimators only ever see logged (x, a, r); the hidden confounder U is used
only by the simulator (true value) and by the oracle-Gamma diagnostic.
"""
import sys
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold

# ----------------------------- configuration ------------------------------
N = 5000             # rounds per run
D = 5                # context dimension
K = 5                # number of actions
NOISE_SD = 0.5       # reward noise standard deviation
LAMS = [0.0, 1.0, 2.0]
N_SEEDS = 50         # independent datasets per lam
N_FOLDS = 5
CLIP_LO = 0.01       # propensities clipped to [CLIP_LO, 1]
STRUCT_SEED = 12345  # fixes w_a, c_a, beta_a, g_a and the target's v_a

# Overlap design choice. With the original scale 1.0 the logging policy gave
# ~28% of the target's mass to actions it takes with marginal probability
# <0.01, so the propensity clip alone biased IPW/SNIPW even at lam = 0.
# Rule fixed BEFORE looking at estimator errors: pick the largest logging-
# policy scale from {1, 0.75, 0.5, 0.35, 0.25} for which that overlap-violation
# mass is <= 5% at every lam in {0, 1, 2}. A scan (marginal propensity, Gauss-
# Hermite over U) gave max violation 0.277 / 0.159 / 0.069 / 0.025 / 0.005,
# so LOG_SCALE = 0.35. Target-policy scale was not the cause (violation
# stayed ~27% even for a near-uniform target), so it stays at 1.0.
LOG_SCALE = 0.35
TARGET_SCALE = 1.0

# Interval settings
B_BOOT = 100                 # bootstrap resamples (rows resampled; nuisance
                             # predictions held fixed, see README)
GAMMA_FIXED = [1.5, 2.0, 3.0]
GAMMA_PCTL = 95              # percentile used in covariate benchmarking
ODDS_CLIP = (0.01, 0.99)     # clip used when forming odds for Gamma

ESTIMATORS = ["Naive matched", "DM", "IPW", "SNIPW", "DR"]
BOOT_METHODS = ["DM", "IPW", "SNIPW", "DR"]


# ------------------------------- simulator --------------------------------
def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def make_structure(seed=STRUCT_SEED, nonlinear=False):
    """Fixed (seeded) policy and reward parameters shared by every run.

    c_a (logging-policy confounding loading) and g_a (reward loading on U)
    share the same sign pattern, so U genuinely confounds action and reward.
    """
    rng = np.random.default_rng(seed)
    sign = np.where(np.arange(K) % 2 == 0, 1.0, -1.0)
    S = {
        "w": LOG_SCALE * rng.normal(0.0, 1.0, (D, K)),     # logging policy
        "c": sign * np.abs(rng.normal(0.0, 1.0, K)),       # U -> action
        "beta": rng.normal(0.0, 1.0, (D, K)),              # reward, context part
        "g": sign * np.abs(rng.normal(0.0, 1.0, K)),       # U -> reward
        "v": TARGET_SCALE * rng.normal(0.0, 1.0, (D, K)),  # target policy
    }
    if nonlinear:  # extra draws come AFTER the linear ones, so linear structures are unchanged
        S.update({"nl": True,
                  "m": 0.7 * rng.normal(0.0, 1.0, (D, K)),    # logging: sin(x @ m)
                  "h": 0.7 * rng.normal(0.0, 1.0, (D, K)),    # reward: tanh(x @ h)
                  "a2": rng.normal(0.0, 1.0, K),              # amplitude of the tanh part
                  "c2": rng.normal(0.0, 0.6, K),              # x0 * x1 interaction
                  "tv": 0.7 * rng.normal(0.0, 1.0, (D, K))})  # target: tanh(x @ tv)
    return S


def simulate(lam, seed, S):
    """Return logged data plus the exact true value of the target policy.

    Also returns the TRUE logging propensity of each logged action (used only
    by the oracle-Gamma diagnostic, never by an estimator).
    """
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(N, D))
    u = rng.normal(size=N)  # hidden confounder, never given to estimators

    p_log = softmax(x @ S["w"] + lam * u[:, None] * S["c"][None, :])
    a = np.minimum((p_log.cumsum(axis=1) > rng.random((N, 1))).argmax(axis=1), K - 1)

    mu = x @ S["beta"] + u[:, None] * S["g"][None, :]  # noiseless mu_a(x, U)
    r = mu[np.arange(N), a] + rng.normal(0.0, NOISE_SD, N)

    pi_t = softmax(x @ S["v"])                         # target policy, x only
    true_value = float(np.mean((pi_t * mu).sum(axis=1)))
    e_true_logged = p_log[np.arange(N), a]
    return x, a, r, pi_t, true_value, e_true_logged


# ------------------------------- estimators -------------------------------
def ipw_value(pi_logged, e_logged, r):
    """IPW: mean of (pi(a|x) / e(a|x)) * r over logged rows."""
    return float(np.mean(pi_logged / e_logged * r))


def snipw_value(pi_logged, e_logged, r):
    """Self-normalised IPW."""
    w = pi_logged / e_logged
    return float(np.sum(w * r) / np.sum(w))


def fit_nuisances(x, a, r):
    """5-fold cross-fitted per-action reward model and propensity model.

    Reward model: Ridge per action. Propensity model: multinomial logistic
    regression on x only, clipped to [CLIP_LO, 1]. Returns (q_hat, e_hat),
    both of shape (N, K), each predicted on rows held out from fitting.
    """
    n = len(x)
    q = np.zeros((n, K))
    e = np.zeros((n, K))
    for tr, te in KFold(N_FOLDS, shuffle=True, random_state=0).split(x):
        for k in range(K):
            rows = tr[a[tr] == k]
            q[te, k] = Ridge(alpha=1.0).fit(x[rows], r[rows]).predict(x[te])
        clf = LogisticRegression(max_iter=1000).fit(x[tr], a[tr])
        e[np.ix_(te, clf.classes_)] = clf.predict_proba(x[te])
    return q, np.clip(e, CLIP_LO, 1.0)


def per_row_terms(a, r, pi_t, q, e):
    """Per-row quantities from which every point estimate is an average."""
    idx = np.arange(len(a))
    pi_logged = pi_t[idx, a]
    e_logged = e[idx, a]
    w = pi_logged / e_logged
    dm_term = (pi_t * q).sum(axis=1)
    return {"r": r, "pi_logged": pi_logged, "e_logged": e_logged, "w": w,
            "dm": dm_term, "dr": dm_term + w * (r - q[idx, a])}


def point_estimates(a, r, pi_t, T):
    greedy = pi_t.argmax(axis=1)
    matched = a == greedy
    return {
        "Naive matched": float(r[matched].mean()) if matched.any() else np.nan,
        "DM": float(T["dm"].mean()),
        "IPW": ipw_value(T["pi_logged"], T["e_logged"], r),
        "SNIPW": snipw_value(T["pi_logged"], T["e_logged"], r),
        "DR": float(T["dr"].mean()),
    }


# ---------------------------- bootstrap intervals -------------------------
def boot_intervals(T, idx):
    """Percentile 95% intervals (rows resampled) for DM, IPW, SNIPW, DR.

    idx has shape (B, n). Nuisance predictions are held fixed per row, so
    this captures sampling noise of the final averaging step only.
    """
    r, w = T["r"], T["w"]
    wr = w * r
    stats = {
        "DM": T["dm"][idx].mean(axis=1),
        "IPW": wr[idx].mean(axis=1),
        "SNIPW": wr[idx].sum(axis=1) / w[idx].sum(axis=1),
        "DR": T["dr"][idx].mean(axis=1),
    }
    return {k: tuple(np.percentile(v, [2.5, 97.5])) for k, v in stats.items()}


# ------------------------- MSM bounds on SNIPW ----------------------------
def _msm_sorted(r_s, pi_s, inv_s, gamma):
    """MSM extremes for rows already sorted by r (ascending), last axis = rows.

    With lo/hi the weight-box ends, giving the first k rows one end and the
    rest the other makes the SNIPW ratio depend on k only through two cumulative
    sums of (lo - hi) and (lo - hi) * r, so every threshold is scored at once.
    """
    lo = pi_s * (1.0 + inv_s / gamma)
    hi = pi_s * (1.0 + inv_s * gamma)
    d = lo - hi
    cd = np.cumsum(d, axis=-1)
    cdr = np.cumsum(d * r_s, axis=-1)
    t_hi, t_hi_r = hi.sum(-1, keepdims=True), (hi * r_s).sum(-1, keepdims=True)
    t_lo, t_lo_r = lo.sum(-1, keepdims=True), (lo * r_s).sum(-1, keepdims=True)
    # upper: first k (smallest r) get low weights, rest high  (k = 0 is all high)
    up = np.maximum(((cdr + t_hi_r) / (cd + t_hi)).max(axis=-1),
                    (t_hi_r / t_hi)[..., 0])
    # lower: first k (smallest r) get high weights, rest low  (k = 0 is all low)
    dn = np.minimum(((t_lo_r - cdr) / (t_lo - cd)).min(axis=-1),
                    (t_lo_r / t_lo)[..., 0])
    return dn, up


def msm_bounds(r, pi_logged, e_logged, gamma, order=None):
    """Extreme SNIPW values under the marginal sensitivity model.

    The odds of the true propensity differ from the estimate by at most a
    factor gamma, so 1/e_true lies in [1 + (1/e - 1)/gamma, 1 + (1/e - 1)*gamma]
    and each weight pi/e_true lies in a box. The max (min) of the ratio
    sum(w r)/sum(w) over that box is attained by giving the low-r rows one end
    of the box and the rest the other; we search every sorted threshold.
    Arrays may be 1-D (n,) or batched (B, n); returns (v_lo, v_hi).
    """
    if order is None:
        order = np.argsort(r, axis=-1)
    r_s = np.take_along_axis(r, order, -1)
    pi_s = np.take_along_axis(pi_logged, order, -1)
    inv_s = np.take_along_axis(1.0 / e_logged - 1.0, order, -1)
    return _msm_sorted(r_s, pi_s, inv_s, gamma)


def sort_bootstrap(T, idx):
    """Resample rows and sort each resample by r once (shared across Gammas)."""
    rb = T["r"][idx]
    order = np.argsort(rb, axis=-1)
    return (np.take_along_axis(rb, order, -1),
            np.take_along_axis(T["pi_logged"][idx], order, -1),
            np.take_along_axis(1.0 / T["e_logged"][idx] - 1.0, order, -1))


def msm_boot_interval(sorted_boot, gamma):
    """Percentile interval over bootstrapped bound endpoints."""
    v_lo, v_hi = _msm_sorted(*sorted_boot, gamma)
    return float(np.percentile(v_lo, 2.5)), float(np.percentile(v_hi, 97.5))


# --------------------------- Gamma calibration ----------------------------
def _logged_odds(X, a):
    n = len(a)
    clf = LogisticRegression(max_iter=1000).fit(X, a)
    p = np.zeros((n, K))
    p[:, clf.classes_] = clf.predict_proba(X)
    p = np.clip(p[np.arange(n), a], *ODDS_CLIP)
    return p / (1.0 - p)


def calibrate_gamma(x, a):
    """Covariate benchmarking: Gamma_cal = max_j P95 of odds-ratio shifts.

    For each observed covariate j, refit the propensity model without j and
    take, for every logged action, the ratio of full to reduced propensity
    odds (>= 1, inverting where needed). Models are fit in-sample on all rows.
    """
    full = _logged_odds(x, a)
    gammas = []
    for j in range(x.shape[1]):
        red = _logged_odds(np.delete(x, j, axis=1), a)
        ratio = np.maximum(full / red, red / full)
        gammas.append(float(np.percentile(ratio, GAMMA_PCTL)))
    return max(gammas)


def oracle_gamma(e_true_logged, e_hat_logged):
    """Diagnostic only: P95 of the TRUE odds ratio between the true logging
    propensity and the estimate. Needs the simulator's hidden information."""
    lo, hi = ODDS_CLIP
    o_t = np.clip(e_true_logged, lo, hi)
    o_h = np.clip(e_hat_logged, lo, hi)
    o_t, o_h = o_t / (1 - o_t), o_h / (1 - o_h)
    return float(np.percentile(np.maximum(o_t / o_h, o_h / o_t), GAMMA_PCTL))



def breakeven_gamma(sb, threshold, gmax=20.0, side="lower"):
    """Smallest Gamma at which the bootstrap bound interval reaches `threshold`
    (lower end <= threshold if side="lower"). Returns gmax if never reached,
    1.0 if even Gamma=1 already reaches it. Needs no truth and no calibration."""
    f = (lambda g: msm_boot_interval(sb, g)[0] <= threshold) if side == "lower" else (lambda g: msm_boot_interval(sb, g)[1] >= threshold)
    if f(1.0): return 1.0
    if not f(gmax): return gmax
    lo, hi = 1.0, gmax
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        if f(mid): hi = mid
        else: lo = mid
    return hi


def wilson(k, n, z=1.959964):
    p = k / n
    den = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


# -------------------------------- unit tests ------------------------------
def _closed_form_case():
    """2 actions, no context, known propensities, noiseless rewards.

    Logging propensities e = (0.3, 0.7); mean rewards mu = (1, 3); target
    pi = (0.5, 0.5). True value = 0.5*1 + 0.5*3 = 2. The log holds exactly
    3000 / 7000 rows of each action, matching the propensities.
    """
    a = np.array([0] * 3000 + [1] * 7000)
    e = np.array([0.3, 0.7])[a]
    pi = np.array([0.5, 0.5])[a]
    r = np.array([1.0, 3.0])[a]
    return pi, e, r, 2.0


def test_ipw_recovers_closed_form_value():
    pi, e, r, truth = _closed_form_case()
    assert abs(ipw_value(pi, e, r) - truth) < 1e-12


def test_snipw_recovers_closed_form_value():
    pi, e, r, truth = _closed_form_case()
    assert abs(snipw_value(pi, e, r) - truth) < 1e-12


def _small_problem(seed=0, n=10):
    rng = np.random.default_rng(seed)
    return rng.normal(size=n), rng.uniform(0.1, 1.0, n), rng.uniform(0.1, 0.9, n)


def test_msm_gamma_one_equals_snipw():
    r, pi, e = _small_problem()
    lo, hi = msm_bounds(r, pi, e, 1.0)
    assert abs(lo - snipw_value(pi, e, r)) < 1e-12
    assert abs(hi - snipw_value(pi, e, r)) < 1e-12


def test_msm_bounds_match_bruteforce_corners():
    """Extremes over all 2^n corners of the weight box must equal msm_bounds."""
    r, pi, e = _small_problem(seed=1, n=10)
    gamma = 2.0
    inv = 1.0 / e - 1.0
    lo_w, hi_w = pi * (1 + inv / gamma), pi * (1 + inv * gamma)
    vals = []
    for mask in range(2 ** len(r)):
        pick = np.array([(mask >> i) & 1 for i in range(len(r))], dtype=bool)
        w = np.where(pick, hi_w, lo_w)
        vals.append(np.sum(w * r) / np.sum(w))
    lo, hi = msm_bounds(r, pi, e, gamma)
    assert abs(lo - min(vals)) < 1e-10 and abs(hi - max(vals)) < 1e-10


def test_msm_bounds_nest_in_gamma():
    r, pi, e = _small_problem(seed=2)
    lo1, hi1 = msm_bounds(r, pi, e, 1.5)
    lo2, hi2 = msm_bounds(r, pi, e, 3.0)
    assert lo2 <= lo1 <= hi1 <= hi2


def test_wilson_known_value():
    lo, hi = wilson(50, 100)
    assert abs(lo - 0.4038) < 1e-3 and abs(hi - 0.5962) < 1e-3


def run_tests():
    test_ipw_recovers_closed_form_value()
    test_snipw_recovers_closed_form_value()
    test_msm_gamma_one_equals_snipw()
    test_msm_bounds_match_bruteforce_corners()
    test_msm_bounds_nest_in_gamma()
    test_wilson_known_value()
    print("Unit tests passed: IPW/SNIPW closed form (=2.0), MSM bounds vs "
          "brute force, Gamma=1 equals SNIPW, nesting in Gamma, Wilson interval.")


# -------------------------------- experiment ------------------------------
def run_experiment():
    S = make_structure()
    point_rows, interval_rows, gamma_rows = [], [], []
    for lam in LAMS:
        for seed in range(N_SEEDS):
            x, a, r, pi_t, truth, e_true = simulate(lam, seed, S)
            q, e = fit_nuisances(x, a, r)
            T = per_row_terms(a, r, pi_t, q, e)

            for name, est in point_estimates(a, r, pi_t, T).items():
                point_rows.append({"lam": lam, "seed": seed, "estimator": name,
                                   "estimate": est, "true_value": truth})

            boot_rng = np.random.default_rng(10_000 + seed)
            idx = boot_rng.integers(0, N, size=(B_BOOT, N))
            intervals = {f"{k} boot": v for k, v in boot_intervals(T, idx).items()}

            g_cal = calibrate_gamma(x, a)
            g_orc = oracle_gamma(e_true, T["e_logged"])
            gamma_rows.append({"lam": lam, "seed": seed,
                               "gamma_cal": g_cal, "gamma_oracle_p95": g_orc})

            sb = sort_bootstrap(T, idx)  # sorted once, shared across Gammas
            for g in GAMMA_FIXED:
                intervals[f"SNIPW MSM G={g:g}"] = msm_boot_interval(sb, g)
            intervals["SNIPW MSM Gcal"] = msm_boot_interval(sb, g_cal)

            for method, (lo, hi) in intervals.items():
                interval_rows.append({"lam": lam, "seed": seed, "method": method,
                                      "lo": lo, "hi": hi, "true_value": truth,
                                      "covered": lo <= truth <= hi,
                                      "width": hi - lo})

    # --- point estimates (bias / RMSE vs exact per-seed truth)
    raw = pd.DataFrame(point_rows)
    raw["err"] = raw["estimate"] - raw["true_value"]
    res = (raw.groupby(["lam", "estimator"])
              .agg(mean_estimate=("estimate", "mean"),
                   std_estimate=("estimate", "std"),
                   mean_true_value=("true_value", "mean"),
                   mean_bias=("err", "mean"),
                   rmse=("err", lambda e: float(np.sqrt(np.mean(e ** 2)))),
                   n_seeds=("seed", "nunique"))
              .reset_index())
    res["estimator"] = pd.Categorical(res["estimator"], ESTIMATORS, ordered=True)
    res = res.sort_values(["lam", "estimator"]).reset_index(drop=True)
    res["estimator"] = res["estimator"].astype(str)

    # --- interval coverage
    iv = pd.DataFrame(interval_rows)
    methods = ([f"{m} boot" for m in BOOT_METHODS]
               + [f"SNIPW MSM G={g:g}" for g in GAMMA_FIXED] + ["SNIPW MSM Gcal"])
    cov = (iv.groupby(["lam", "method"])
             .agg(coverage=("covered", "mean"), n_covered=("covered", "sum"),
                  mean_lo=("lo", "mean"), mean_hi=("hi", "mean"),
                  mean_width=("width", "mean"), n_seeds=("seed", "nunique"))
             .reset_index())
    ci = [wilson(int(k), int(n)) for k, n in zip(cov["n_covered"], cov["n_seeds"])]
    cov["wilson_lo"] = [c[0] for c in ci]
    cov["wilson_hi"] = [c[1] for c in ci]
    cov["method"] = pd.Categorical(cov["method"], methods, ordered=True)
    cov = cov.sort_values(["lam", "method"]).reset_index(drop=True)
    cov["method"] = cov["method"].astype(str)
    cov["n_covered"] = cov["n_covered"].astype(int)

    # --- Gamma summary
    gm = pd.DataFrame(gamma_rows)
    gsum = (gm.groupby("lam")
              .agg(mean_gamma_cal=("gamma_cal", "mean"),
                   mean_gamma_oracle_p95=("gamma_oracle_p95", "mean"))
              .reset_index())
    gsum["frac_gamma_cal_ge_oracle"] = (
        gm.assign(ok=gm["gamma_cal"] >= gm["gamma_oracle_p95"])
          .groupby("lam")["ok"].mean().values)
    return res, cov, gsum, methods


def make_plot(res, path="plot.png"):
    fig, ax = plt.subplots(figsize=(7.5, 5))
    offsets = np.linspace(-0.04, 0.04, len(ESTIMATORS))
    for off, name in zip(offsets, ESTIMATORS):
        d = res[res["estimator"] == name]
        ax.errorbar(d["lam"] + off, d["mean_estimate"], yerr=d["std_estimate"],
                    marker="o", capsize=3, label=name)
    truth = res[res["estimator"] == ESTIMATORS[0]]
    ax.plot(truth["lam"], truth["mean_true_value"], "k--", marker="s",
            label="True value (mean over seeds)")
    ax.set_xlabel("Confounding strength (lam)")
    ax.set_ylabel("Mean estimated policy value")
    ax.set_xticks(LAMS)
    ax.set_title("Preliminary sanity check (synthetic data)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def make_coverage_plot(cov, methods, path="plot_coverage.png"):
    fig, ax = plt.subplots(figsize=(8, 5.2))
    offsets = np.linspace(-0.07, 0.07, len(methods))
    for off, m in zip(offsets, methods):
        d = cov[cov["method"] == m]
        yerr = [np.clip(d["coverage"] - d["wilson_lo"], 0, None),
                np.clip(d["wilson_hi"] - d["coverage"], 0, None)]
        ax.errorbar(d["lam"] + off, d["coverage"], yerr=yerr, marker="o",
                    capsize=3, label=m)
    ax.axhline(0.95, color="k", linestyle="--", label="Nominal 95%")
    ax.set_xlabel("Confounding strength (lam)")
    ax.set_ylabel("Empirical coverage of true value")
    ax.set_xticks(LAMS)
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("Preliminary coverage check (synthetic data)")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    warnings.filterwarnings("ignore")
    run_tests()
    if "--test" in sys.argv:
        return
    t0 = time.time()
    res, cov, gsum, methods = run_experiment()
    res.to_csv("results.csv", index=False)
    cov.to_csv("coverage.csv", index=False)
    gsum.to_csv("gamma_summary.csv", index=False)
    make_plot(res)
    make_coverage_plot(cov, methods)

    fmt = lambda v: f"{v:.4f}"
    print(f"\nN={N}, {N_SEEDS} seeds per lam, LOG_SCALE={LOG_SCALE}, "
          f"TARGET_SCALE={TARGET_SCALE}, clip=[{CLIP_LO}, 1].")
    print("\nPoint estimates (bias/RMSE vs exact per-seed true value):\n")
    print(res.to_string(index=False, float_format=fmt))
    print(f"\n95% interval coverage of the exact true value "
          f"({B_BOOT} bootstrap resamples; Wilson 95% CI on coverage):\n")
    print(cov.drop(columns=["n_covered"]).to_string(index=False, float_format=fmt))
    print("\nGamma: calibrated (covariate benchmarking) vs oracle P95 "
          "(uses hidden U; diagnostic only):\n")
    print(gsum.to_string(index=False, float_format=fmt))
    print(f"\nSaved results.csv, coverage.csv, gamma_summary.csv, plot.png, "
          f"plot_coverage.png  (runtime {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()