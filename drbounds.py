"""Tighter sensitivity bounds + calibration variants, tested over random simulator structures.

Plain bound  : MSM extremes of SNIPW(r)                      (what we had)
DR bound     : mean(DM term) + MSM extremes of the weighted mean of the RESIDUAL r - q(x,a).
   Identity: V = E[w_true r] = E[DM] + E[w_true (r - q)], valid for any q because E[w_true q] = E[DM].
   Only the residual term depends on the unknown propensity, so the bound is tight when q is good.
Gamma calibration variants: percentile {90,95,99} x aggregate {max, median} over covariates.
Outputs drbounds_runs/drbounds.csv
"""
import itertools, os, time, argparse
import numpy as np, pandas as pd
from multiprocessing import Pool
import prototype as P
import closedloop as C
import ablate as A

N = 20000
PCTLS, AGGS = (90, 95, 99), ("max", "med")


def calib_variants(x, a):
    full = P._logged_odds(x, a)
    ratios = []
    for j in range(x.shape[1]):
        red = P._logged_odds(np.delete(x, j, axis=1), a)
        ratios.append(np.maximum(full / red, red / full))
    out = {}
    for p in PCTLS:
        v = [np.percentile(r_, p) for r_ in ratios]
        out[f"cal_p{p}_max"], out[f"cal_p{p}_med"] = float(max(v)), float(np.median(v))
    return out


def dr_interval(T, idx, gamma, dm_b, res_sorted):
    v_lo, v_hi = P._msm_sorted(*res_sorted, gamma)
    return float(np.percentile(dm_b + v_lo, 2.5)), float(np.percentile(dm_b + v_hi, 97.5))


def one(args):
    sseed, lam, cyc, seed, variant = args
    S = P.make_structure(sseed)
    x, a, r, pi_t, truth, e_true, epoch = C.simulate_closed_loop(lam, cyc, seed, S, n=N)
    q, e, xp = A.nuisances(variant, x, a, r, epoch, cyc)
    T = P.per_row_terms(a, r, pi_t, q, e)
    res = r - q[np.arange(N), a]
    rng = np.random.default_rng(10_000 + seed)
    idx = rng.integers(0, N, size=(P.B_BOOT, N))
    sb = P.sort_bootstrap(T, idx)
    # residual version: sort each resample by residual, keep pi and odds
    rb = res[idx]; order = np.argsort(rb, axis=-1)
    rs = (np.take_along_axis(rb, order, -1), np.take_along_axis(T["pi_logged"][idx], order, -1),
          np.take_along_axis(1.0 / T["e_logged"][idx] - 1.0, order, -1))
    dm_b = T["dm"][idx].mean(axis=1)
    w = T["w"]
    out = {"sseed": sseed, "lam": lam, "cycles": cyc, "seed": seed, "variant": variant, "truth": truth,
           "ess": float(w.sum() ** 2 / (w ** 2).sum()) / N, "max_w_share": float(w.max() / w.sum()),
           "top1pct_share": float(np.sort(w)[-N // 100:].sum() / w.sum()),
           "gamma_oracle": P.oracle_gamma(e_true, T["e_logged"]), "res_sd": float(res.std()), "r_sd": float(r.std())}
    out.update(calib_variants(xp, a))
    gs = {"1.25": 1.25, "1.5": 1.5, "2": 2.0, "orc": out["gamma_oracle"]}
    for k in out.copy():
        if k.startswith("cal_"): gs[k] = out[k]
    for tag, g in gs.items():
        lo, hi = P.msm_boot_interval(sb, g); out[f"plain_{tag}_cov"] = lo <= truth <= hi; out[f"plain_{tag}_w"] = hi - lo
        lo, hi = dr_interval(T, idx, g, dm_b, rs); out[f"dr_{tag}_cov"] = lo <= truth <= hi; out[f"dr_{tag}_w"] = hi - lo
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--structs", type=int, default=15); ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--out", default="drbounds_runs")
    a = ap.parse_args()
    jobs = []
    for s, lam, cyc, seed in itertools.product(range(1000, 1000 + a.structs), [0.0, 1.0], [0, 3], range(a.seeds)):
        jobs.append((s, lam, cyc, seed, "base"))
        if cyc > 0: jobs.append((s, lam, cyc, seed, "epoch_int"))
    print(len(jobs), "runs", flush=True)
    rows, t0 = [], time.time()
    os.makedirs(a.out, exist_ok=True)
    with Pool(2) as p:
        for i, o in enumerate(p.imap(one, jobs, chunksize=2)):
            rows.append(o)
            if (i + 1) % 20 == 0:
                print(f"{i+1}/{len(jobs)} {time.time()-t0:.0f}s", flush=True)
                pd.DataFrame(rows).to_csv(f"{a.out}/drbounds.csv", index=False)
    pd.DataFrame(rows).to_csv(f"{a.out}/drbounds.csv", index=False); print("done")
