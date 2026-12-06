"""Gamma sweep + break-even Gamma (decision robustness).

For every run: (1) coverage/width of the SNIPW MSM interval over a Gamma grid,
(2) the break-even Gamma: the smallest Gamma at which the MSM bounds on
V(target) - V(logging) include 0, i.e. where the 'deploy' decision could flip.
V(logging) is estimated by the mean logged reward (unbiased for the logging policy).
"""
import argparse, os, itertools, time
import numpy as np, pandas as pd
from multiprocessing import Pool
import prototype as P
import closedloop as C

GAMMAS = [1.0, 1.1, 1.25, 1.5, 2, 3, 5, 10, 20, 50]
LAMS = [0.0, 0.5, 1.0, 2.0]
CYCLES = [0, 3, 10]
FINE = np.exp(np.linspace(0, np.log(200), 80))


def break_even(r, pi_l, e_l, base):
    """Smallest Gamma where MSM bounds on SNIPW cross `base` (= mean logged reward)."""
    order = np.argsort(r)
    est = P.snipw_value(pi_l, e_l, r)
    deploy = est > base
    for g in FINE:
        lo, hi = P.msm_bounds(r, pi_l, e_l, g, order=order)
        if (deploy and lo <= base) or ((not deploy) and hi >= base):
            return float(g), bool(deploy)
    return float(FINE[-1]), bool(deploy)


def one(args):
    lam, cyc, n, seed = args
    S = P.make_structure()
    x, a, r, pi_t, truth, e_true, epoch, ex = C.simulate_closed_loop(lam, cyc, seed, S, n=n, extra=True)
    q, e = P.fit_nuisances(x, a, r)
    T = P.per_row_terms(a, r, pi_t, q, e)
    est = P.point_estimates(a, r, pi_t, T)
    rng = np.random.default_rng(10_000 + seed)
    idx = rng.integers(0, n, size=(P.B_BOOT, n))
    sb = P.sort_bootstrap(T, idx)
    base = {"lam": lam, "cycles": cyc, "n": n, "seed": seed}
    sweep = []
    for g in GAMMAS:
        lo, hi = P.msm_boot_interval(sb, g)
        sweep.append({**base, "gamma": g, "covered": lo <= truth <= hi, "width": hi - lo})
    v_log_hat = float(r.mean())
    g_star, deploy_dr = break_even(r, T["pi_logged"], T["e_logged"], v_log_hat)
    true_deploy = truth > ex["truth_log"]
    g_cal = P.calibrate_gamma(x, a)
    dec = {**base, "truth": truth, "truth_log": ex["truth_log"], "true_deploy": true_deploy,
           "dr_deploy": est["DR"] > v_log_hat, "snipw_deploy": deploy_dr,
           "matched_deploy": est["Naive matched"] > v_log_hat,
           "gamma_star": g_star, "gamma_cal": g_cal}
    return sweep, dec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--out", default="sweep_runs")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = list(itertools.product(LAMS, CYCLES, [a.n], range(a.seeds)))
    sw, dc, t0 = [], [], time.time()
    with Pool(2) as pool:
        for i, (s, d) in enumerate(pool.imap(one, jobs, chunksize=8)):
            sw += s; dc.append(d)
            if (i + 1) % 100 == 0:
                print(f"{i + 1}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(sw).to_csv(f"{a.out}/sweep.csv", index=False)
    pd.DataFrame(dc).to_csv(f"{a.out}/decisions.csv", index=False)
    print("done")
