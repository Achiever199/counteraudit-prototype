"""Does it still work when the simulator is NOT logit-linear?

Same pipeline, same sensitivity analysis, run on two kinds of simulator for each random structure:
  linear    : reward, logging policy and target policy are linear in the context
  nonlinear : tanh and sin terms, an x0*x1 interaction, a U x context interaction and a U^2 term
and two kinds of nuisance model:
  base      : Ridge reward model + logistic propensity (misspecified on nonlinear data)
  flex      : gradient-boosted reward model + gradient-boosted propensity (cross-fitted)
Outputs nonlin_runs/nonlin.csv
"""
import argparse, itertools, os, time
import numpy as np, pandas as pd
from multiprocessing import Pool
from sklearn.ensemble import HistGradientBoostingClassifier as HGC, HistGradientBoostingRegressor as HGR
from sklearn.model_selection import KFold
import prototype as P
import closedloop as C
import warnings; warnings.filterwarnings("ignore")


def flex_nuisances(x, a, r):
    n = len(x); q = np.zeros((n, P.K)); e = np.zeros((n, P.K))
    for tr, te in KFold(P.N_FOLDS, shuffle=True, random_state=0).split(x):
        for k in range(P.K):
            rows = tr[a[tr] == k]
            q[te, k] = HGR(max_iter=80, learning_rate=0.1, max_leaf_nodes=8, min_samples_leaf=40).fit(x[rows], r[rows]).predict(x[te])
        clf = HGC(max_iter=60, learning_rate=0.1, max_leaf_nodes=8, min_samples_leaf=40).fit(x[tr], a[tr])
        e[np.ix_(te, clf.classes_)] = clf.predict_proba(x[te])
    return q, np.clip(e, P.CLIP_LO, 1.0)


def one(args):
    sseed, nl, lam, cyc, seed, variant, n = args
    S = P.make_structure(sseed, nonlinear=nl)
    x, a, r, pi_t, truth, e_true, epoch = C.simulate_closed_loop(lam, cyc, seed, S, n=n)
    q, e = (flex_nuisances(x, a, r) if variant == "flex" else P.fit_nuisances(x, a, r))
    T = P.per_row_terms(a, r, pi_t, q, e)
    est = P.point_estimates(a, r, pi_t, T)
    rng = np.random.default_rng(10_000 + seed)
    idx = rng.integers(0, n, size=(P.B_BOOT, n))
    boot = P.boot_intervals(T, idx); sb = P.sort_bootstrap(T, idx)
    g_cal = P.calibrate_gamma(x, a); g_orc = P.oracle_gamma(e_true, T["e_logged"])
    out = {"sseed": sseed, "nonlinear": nl, "lam": lam, "cycles": cyc, "seed": seed, "variant": variant, "truth": truth,
           "naive_err": est["Naive matched"] - truth, "dr_err": est["DR"] - truth, "dm_err": est["DM"] - truth,
           "gamma_cal": g_cal, "gamma_oracle": g_orc, "ess": float(T["w"].sum() ** 2 / (T["w"] ** 2).sum()) / n}
    lo, hi = boot["DR"]; out["dr_boot_cov"] = lo <= truth <= hi; out["dr_boot_w"] = hi - lo
    for g, tag in ((1.5, "g15"), (2, "g2"), (3, "g3"), (g_cal, "gcal"), (g_orc, "orc")):
        lo, hi = P.msm_boot_interval(sb, g); out[f"msm_{tag}_cov"] = lo <= truth <= hi; out[f"msm_{tag}_w"] = hi - lo
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--structs", type=int, default=8); ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--n", type=int, default=10000); ap.add_argument("--out", default="nonlin_runs"); ap.add_argument("--probe", action="store_true")
    a = ap.parse_args()
    jobs = [(s, nl, lam, cyc, sd, v, a.n) for s, nl, lam, cyc, sd, v in itertools.product(
        range(2000, 2000 + a.structs), [False, True], [0.0, 1.0], [0, 3], range(a.seeds), ["base", "flex"])]
    if a.probe:
        for j in [(2000, True, 1.0, 3, 0, "base", a.n), (2000, True, 1.0, 3, 0, "flex", a.n)]:
            t0 = time.time(); o = one(j); print(j[-2], round(time.time() - t0, 1), "s", {k: o[k] for k in ("truth", "naive_err", "dr_err", "gamma_cal", "gamma_oracle", "ess")})
        raise SystemExit
    print(len(jobs), "runs", flush=True); os.makedirs(a.out, exist_ok=True); rows, t0 = [], time.time()
    with Pool(2) as p:
        for i, o in enumerate(p.imap(one, jobs, chunksize=2)):
            rows.append(o)
            if (i + 1) % 20 == 0:
                print(f"{i+1}/{len(jobs)} {time.time()-t0:.0f}s", flush=True); pd.DataFrame(rows).to_csv(f"{a.out}/nonlin.csv", index=False)
    pd.DataFrame(rows).to_csv(f"{a.out}/nonlin.csv", index=False); print("done")
