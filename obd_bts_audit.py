"""Real-data coverage audit on Open Bandit.

Logs: the bts (Bernoulli Thompson Sampling) file, which has the TRUE logging propensity of
every row. Target: the uniform-random policy, whose value is measured accurately from the
random-policy logs (reweighted to the bts position mix). So the exact answer is known.

Two propensity choices:
  true   : the logged propensity_score          (IPW / SNIPW with known propensities)
  naive  : item frequency within each position  (ignores that Thompson Sampling drifts
           over time -> a real, unobserved, time-varying source of confounding)
For the naive propensity we also build MSM bounds over a range of Gamma and report the
oracle Gamma (95th percentile of the true-vs-naive odds ratio).

Usage: python obd_bts_audit.py --obd "<folder>" --m 100000 --R 50 --B 100
"""
import argparse, os, time
import numpy as np, pandas as pd
import prototype as P

ap = argparse.ArgumentParser()
ap.add_argument("--obd", default="../zr-obp/obd"); ap.add_argument("--campaign", default="all")
ap.add_argument("--m", type=int, default=100_000); ap.add_argument("--R", type=int, default=50)
ap.add_argument("--B", type=int, default=100); ap.add_argument("--Bmsm", type=int, default=60)
args = ap.parse_args()
K, L = 80, 3


def path(policy):
    p = f"{args.obd}/{policy}/{args.campaign}/{args.campaign}.csv"
    return p if os.path.exists(p) else f"{args.obd}/{policy}/{args.campaign}.csv"

bts = pd.read_csv(path("bts"), usecols=["item_id", "position", "click", "propensity_score"])
rnd = pd.read_csv(path("random"), usecols=["position", "click"])
item, pos = bts["item_id"].to_numpy(), bts["position"].to_numpy() - 1
click, p_true = bts["click"].to_numpy().astype(float), bts["propensity_score"].to_numpy()
N = len(bts)
ctr_pos = rnd.groupby("position")["click"].mean().to_numpy()
mix = np.bincount(pos, minlength=L) / N
truth = float((mix * ctr_pos).sum())
se = float(np.sqrt(((mix ** 2) * ctr_pos * (1 - ctr_pos) / (rnd.groupby("position").size().to_numpy())).sum()))
print(f"bts rows {N:,}; truth (uniform-random policy) = {truth:.5f} +/- {1.96 * se:.5f}", flush=True)
print(f"true propensity: min {p_true.min():.2e}, median {np.median(p_true):.4f}, "
      f"weights (1/80)/p: max {((1/K)/np.maximum(p_true,1e-12)).max():.1f}", flush=True)

GAMMAS = [1.0, 1.5, 2, 3, 5, 10, 20, 50]
rng = np.random.default_rng(0)
rows, t0 = [], time.time()
for rep in range(args.R):
    ix = rng.choice(N, args.m, replace=False)
    a, ps, r, pt = item[ix], pos[ix], click[ix], np.maximum(p_true[ix], 1e-12)
    cnt = np.zeros((L, K))
    np.add.at(cnt, (ps, a), 1)
    e_naive = np.maximum((cnt / cnt.sum(axis=1, keepdims=True))[ps, a], 1e-6)
    pi = np.full(args.m, 1.0 / K)
    out = {"rep": rep}
    idx = rng.integers(0, args.m, size=(args.B, args.m))
    for tag, e in (("true", pt), ("naive", e_naive)):
        w = pi / e
        ipw = np.mean(w * r); sn = np.sum(w * r) / np.sum(w)
        bi = np.array([np.mean(w[i] * r[i]) for i in idx]); bs = np.array([np.sum(w[i] * r[i]) / np.sum(w[i]) for i in idx])
        for name, est, b in (("IPW", ipw, bi), ("SNIPW", sn, bs)):
            lo, hi = np.percentile(b, [2.5, 97.5])
            out[f"{name}_{tag}_est"] = est; out[f"{name}_{tag}_cov"] = lo <= truth <= hi; out[f"{name}_{tag}_w"] = hi - lo
        out[f"ess_{tag}"] = float(w.sum() ** 2 / (w ** 2).sum())
    ratio = np.maximum(p_true[ix] / e_naive, e_naive / np.maximum(p_true[ix], 1e-12))
    out["oracle_gamma_p95"] = float(np.percentile(ratio, 95))
    for g in GAMMAS:
        los, his = [], []
        for i in idx[: args.Bmsm]:
            lo_, hi_ = P.msm_bounds(r[i], pi[i], e_naive[i], g)
            los.append(lo_); his.append(hi_)
        lo, hi = np.percentile(los, 2.5), np.percentile(his, 97.5)
        out[f"msm_g{g:g}_cov"] = lo <= truth <= hi; out[f"msm_g{g:g}_w"] = hi - lo
    rows.append(out)
    if (rep + 1) % 5 == 0: print(f"{rep + 1}/{args.R} {time.time() - t0:.0f}s", flush=True)

d = pd.DataFrame(rows); d.to_csv("obd_bts_audit_runs.csv", index=False)
print(f"\nTruth {truth:.5f}. Over {args.R} subsamples of {args.m:,} bts rows:")
for name in ("IPW", "SNIPW"):
    for tag in ("true", "naive"):
        print(f"  {name:6s} {tag:6s} propensity: mean est {d[f'{name}_{tag}_est'].mean():.5f}  "
              f"bias {d[f'{name}_{tag}_est'].mean() - truth:+.5f}  95% bootstrap coverage {d[f'{name}_{tag}_cov'].mean():.0%}")
print(f"  effective sample size: true {d.ess_true.mean():.0f}, naive {d.ess_naive.mean():.0f} of {args.m:,}")
print(f"  oracle Gamma (95th pct of true vs naive odds ratio): {d.oracle_gamma_p95.mean():.1f}")
print("  MSM bounds around the naive propensity:")
for g in GAMMAS:
    print(f"    Gamma={g:<4g} coverage {d[f'msm_g{g:g}_cov'].mean():.0%}  mean width {d[f'msm_g{g:g}_w'].mean():.5f}")
