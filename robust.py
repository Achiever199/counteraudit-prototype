"""Robustness: do the headline findings hold across many random simulator structures?

Each structure seed draws new logging, reward and target parameters (w, c, beta, g, v).
For each: lam in {0, 1}, cycles in {0, 3}, N=20k, several data seeds, and two propensity
models (pooled vs epoch x covariate). Reports bias, bootstrap coverage, MSM coverage/width,
whether Gamma_cal >= oracle Gamma, deploy-decision accuracy, and an overlap diagnostic.
"""
import itertools, os, time, argparse
import numpy as np, pandas as pd
from multiprocessing import Pool
import prototype as P
import closedloop as C
import ablate as A

N = 20000


def one(args):
    sseed, lam, cyc, seed, variant = args
    S = P.make_structure(sseed)
    x, a, r, pi_t, truth, e_true, epoch, ex = C.simulate_closed_loop(lam, cyc, seed, S, n=N, extra=True)
    q, e, xp = A.nuisances(variant, x, a, r, epoch, cyc)
    T = P.per_row_terms(a, r, pi_t, q, e)
    est = P.point_estimates(a, r, pi_t, T)
    rng = np.random.default_rng(10_000 + seed)
    idx = rng.integers(0, N, size=(P.B_BOOT, N))
    boot = P.boot_intervals(T, idx); sb = P.sort_bootstrap(T, idx)
    g_cal = P.calibrate_gamma(xp, a); g_orc = P.oracle_gamma(e_true, T["e_logged"])
    freq = np.bincount(a, minlength=P.K) / N
    out = {"sseed": sseed, "lam": lam, "cycles": cyc, "seed": seed, "variant": variant, "truth": truth,
           "dr_err": est["DR"] - truth, "matched_err": est["Naive matched"] - truth,
           "dr_boot_cov": boot["DR"][0] <= truth <= boot["DR"][1],
           "gamma_cal": g_cal, "gamma_oracle": g_orc, "cal_ge_oracle": g_cal >= g_orc,
           "overlap_viol": float((pi_t * (freq < 0.01)).sum(axis=1).mean()),
           "true_deploy": truth > ex["truth_log"], "dr_deploy": est["DR"] > r.mean(),
           "matched_deploy": est["Naive matched"] > r.mean()}
    for g, tag in ((1.5, "g15"), (g_cal, "gcal")):
        lo, hi = P.msm_boot_interval(sb, g)
        out[f"msm_{tag}_cov"] = lo <= truth <= hi; out[f"msm_{tag}_w"] = hi - lo
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--structs", type=int, default=15); ap.add_argument("--seeds", type=int, default=20)
    a = ap.parse_args()
    jobs = []
    for s, lam, cyc, seed in itertools.product(range(1000, 1000 + a.structs), [0.0, 1.0], [0, 3], range(a.seeds)):
        jobs.append((s, lam, cyc, seed, "base"))
        if cyc > 0: jobs.append((s, lam, cyc, seed, "epoch_int"))
    print(len(jobs), "runs", flush=True)
    rows, t0 = [], time.time()
    with Pool(2) as p:
        for i, o in enumerate(p.imap(one, jobs, chunksize=6)):
            rows.append(o)
            if (i + 1) % 200 == 0: print(f"{i+1}/{len(jobs)} {time.time()-t0:.0f}s", flush=True)
    os.makedirs("robust_runs", exist_ok=True)
    pd.DataFrame(rows).to_csv("robust_runs/robust.csv", index=False); print("done")
