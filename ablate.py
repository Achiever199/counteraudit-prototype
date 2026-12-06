"""Ablations promised in the abstract (N=20k): no cross-fitting, propensity floor
(weight clipping), and a propensity model that sees epoch x covariate interactions.

variants: base | nocross | floor05 | floor10 | epoch_int
"""
import argparse, itertools, os, time
import numpy as np, pandas as pd
from multiprocessing import Pool
from sklearn.linear_model import Ridge, LogisticRegression
import prototype as P
import closedloop as C

VARIANTS = ["base", "nocross", "floor05", "floor10", "epoch_int"]


def nuisances(variant, x, a, r, epoch, cyc):
    n = len(x)
    if variant == "nocross":
        q = np.zeros((n, P.K)); e = np.zeros((n, P.K))
        for k in range(P.K):
            q[:, k] = Ridge(alpha=1.0).fit(x[a == k], r[a == k]).predict(x)
        clf = LogisticRegression(max_iter=1000).fit(x, a)
        e[:, clf.classes_] = clf.predict_proba(x)
        return q, np.clip(e, P.CLIP_LO, 1.0), x
    if variant == "epoch_int" and cyc > 0:
        oh = np.eye(cyc + 1)[epoch][:, 1:]
        xp = np.hstack([x, oh] + [x * oh[:, [j]] for j in range(oh.shape[1])])
        from sklearn.model_selection import KFold
        q = np.zeros((n, P.K)); e = np.zeros((n, P.K))
        for tr, te in KFold(P.N_FOLDS, shuffle=True, random_state=0).split(x):
            for k in range(P.K):
                rows = tr[a[tr] == k]
                q[te, k] = Ridge(alpha=1.0).fit(x[rows], r[rows]).predict(x[te])
            clf = LogisticRegression(max_iter=2000).fit(xp[tr], a[tr])
            e[np.ix_(te, clf.classes_)] = clf.predict_proba(xp[te])
        return q, np.clip(e, P.CLIP_LO, 1.0), xp
    q, e = P.fit_nuisances(x, a, r)
    if variant == "floor05": e = np.clip(e, 0.05, 1.0)
    if variant == "floor10": e = np.clip(e, 0.10, 1.0)
    return q, e, x


def one(args):
    lam, cyc, seed, variant = args
    n = 20000
    S = P.make_structure()
    x, a, r, pi_t, truth, e_true, epoch = C.simulate_closed_loop(lam, cyc, seed, S, n=n)
    q, e, xp = nuisances(variant, x, a, r, epoch, cyc)
    T = P.per_row_terms(a, r, pi_t, q, e)
    est = P.point_estimates(a, r, pi_t, T)
    rng = np.random.default_rng(10_000 + seed)
    idx = rng.integers(0, n, size=(P.B_BOOT, n))
    boot = P.boot_intervals(T, idx)
    sb = P.sort_bootstrap(T, idx)
    g_cal = P.calibrate_gamma(xp, a)
    g_orc = P.oracle_gamma(e_true, T["e_logged"])
    out = {"variant": variant, "lam": lam, "cycles": cyc, "seed": seed, "truth": truth,
           "dr_err": est["DR"] - truth, "ipw_err": est["IPW"] - truth,
           "gamma_cal": g_cal, "gamma_oracle": g_orc,
           "ess": float(T["w"].sum() ** 2 / (T["w"] ** 2).sum())}
    for name in ("DR", "IPW"):
        lo, hi = boot[name]; out[f"{name}_boot_cov"] = lo <= truth <= hi
    for g, tag in ((1.5, "g15"), (2, "g2"), (3, "g3"), (g_cal, "gcal")):
        lo, hi = P.msm_boot_interval(sb, g)
        out[f"msm_{tag}_cov"] = lo <= truth <= hi; out[f"msm_{tag}_w"] = hi - lo
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=60)
    a = ap.parse_args()
    jobs = list(itertools.product([0.0, 1.0], [3, 10], range(a.seeds), VARIANTS))
    rows, t0 = [], time.time()
    with Pool(2) as p:
        for i, o in enumerate(p.imap(one, jobs, chunksize=4)):
            rows.append(o)
            if (i + 1) % 100 == 0: print(f"{i + 1}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    os.makedirs("ablation_runs", exist_ok=True)
    pd.DataFrame(rows).to_csv("ablation_runs/ablations.csv", index=False)
    print("done")
