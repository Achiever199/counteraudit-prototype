"""Full evaluation grid: lam x cycles x N x seeds. Resumable, 2 processes.

Usage: python grid.py --seeds 200 --out grid_runs   (writes CSV shards)
       python grid.py --pilot                        (tiny timing run)
"""
import argparse, os, time, itertools
import numpy as np, pandas as pd
from multiprocessing import Pool
import prototype as P
import closedloop as C

LAMS = [0.0, 0.5, 1.0, 2.0]
CYCLES = [0, 3, 10]
NS = [2000, 20000]


def fit_nuisances_ep(x, x_prop, a, r):
    """Like P.fit_nuisances but the propensity model also sees x_prop."""
    from sklearn.linear_model import Ridge, LogisticRegression
    from sklearn.model_selection import KFold
    n = len(x); q = np.zeros((n, P.K)); e = np.zeros((n, P.K))
    for tr, te in KFold(P.N_FOLDS, shuffle=True, random_state=0).split(x):
        for k in range(P.K):
            rows = tr[a[tr] == k]
            q[te, k] = Ridge(alpha=1.0).fit(x[rows], r[rows]).predict(x[te])
        clf = LogisticRegression(max_iter=1000).fit(x_prop[tr], a[tr])
        e[np.ix_(te, clf.classes_)] = clf.predict_proba(x_prop[te])
    return q, np.clip(e, P.CLIP_LO, 1.0)


def one_run(args):
    lam, cyc, n, seed = args[:4]
    variant = args[4] if len(args) > 4 else "pooled"
    S = P.make_structure()
    x, a, r, pi_t, truth, e_true, epoch = C.simulate_closed_loop(lam, cyc, seed, S, n=n)
    if variant == "epoch":
        x_prop = np.hstack([x, np.eye(cyc + 1)[epoch][:, 1:]])   # epoch is observed
        q, e = fit_nuisances_ep(x, x_prop, a, r)
    else:
        x_prop = x
        q, e = P.fit_nuisances(x, a, r)
    T = P.per_row_terms(a, r, pi_t, q, e)
    est = P.point_estimates(a, r, pi_t, T)
    last = epoch == epoch.max()
    est["Post-period mean"] = float(r[last].mean())   # naive pre/post baseline
    rng = np.random.default_rng(10_000 + seed)
    idx = rng.integers(0, n, size=(P.B_BOOT, n))
    iv = {f"{k} boot": v for k, v in P.boot_intervals(T, idx).items()}
    g_cal = P.calibrate_gamma(x_prop, a)
    g_orc = P.oracle_gamma(e_true, T["e_logged"])
    sb = P.sort_bootstrap(T, idx)
    for g in P.GAMMA_FIXED:
        iv[f"SNIPW MSM G={g:g}"] = P.msm_boot_interval(sb, g)
    iv["SNIPW MSM Gcal"] = P.msm_boot_interval(sb, g_cal)
    ess = float(T["w"].sum() ** 2 / (T["w"] ** 2).sum())
    base = {"variant": variant, "lam": lam, "cycles": cyc, "n": n, "seed": seed, "truth": truth}
    pts = [{**base, "estimator": k, "estimate": v} for k, v in est.items()]
    ivs = [{**base, "method": k, "lo": lo, "hi": hi, "covered": lo <= truth <= hi,
            "width": hi - lo} for k, (lo, hi) in iv.items()]
    gm = [{**base, "gamma_cal": g_cal, "gamma_oracle_p95": g_orc, "ess": ess}]
    return pts, ivs, gm


def run(seeds, out, procs=2, variant="pooled"):
    os.makedirs(out, exist_ok=True)
    cyc = CYCLES if variant == "pooled" else [3, 10]
    jobs = [(l, c, n, s, variant) for l, c, n, s in itertools.product(LAMS, cyc, NS, range(seeds))]
    done_f = os.path.join(out, "done.txt")
    done = set(open(done_f).read().split("\n")) if os.path.exists(done_f) else set()
    jobs = [j for j in jobs if str(j) not in done]
    print(len(jobs), "runs to do", flush=True)
    chunk = 40
    t0 = time.time()
    with Pool(procs) as pool:
        for i in range(0, len(jobs), chunk):
            batch = jobs[i:i + chunk]
            res = pool.map(one_run, batch)
            for name, k in (("points", 0), ("intervals", 1), ("gammas", 2)):
                df = pd.DataFrame([row for r_ in res for row in r_[k]])
                fp = os.path.join(out, f"{name}.csv")
                df.to_csv(fp, mode="a", header=not os.path.exists(fp), index=False)
            with open(done_f, "a") as f:
                f.write("\n".join(str(j) for j in batch) + "\n")
            print(f"{i + len(batch)}/{len(jobs)}  {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=200)
    ap.add_argument("--out", default="grid_runs")
    ap.add_argument("--variant", default="pooled")
    ap.add_argument("--pilot", action="store_true")
    a = ap.parse_args()
    if a.pilot:
        for n in (2000, 20000):
            t = time.time(); one_run((1.0, 3, n, 0)); print("n", n, f"{time.time()-t:.1f}s")
    else:
        run(a.seeds, a.out, variant=a.variant)
