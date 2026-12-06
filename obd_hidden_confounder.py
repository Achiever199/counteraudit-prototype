"""Real-data test with a planted hidden confounder (Open Bandit, random logs).

Random-policy logs are a true randomized experiment: every item shown with prob 1/80.
We turn them into CONFOUNDED logs by keeping each row with a probability that depends on a
hidden user score u(x) (built from real user features, fitted on a separate half of the data
to predict clicks) times an item sign s(a):   keep(x,a) = min(1, exp(lam * u(x) * s(a) - c)).
Result: users with high u see "positive" items more often. The logging propensity
e(a|x) = keep(x,a) / sum_a' keep(x,a') is known exactly.

The analyst never sees u. Truth = mean click of ALL evaluation rows (uniform policy).
Compared: IPW/SNIPW with the TRUE propensity (should be unbiased) and with the naive
item-frequency propensity (blind to u). Then bootstrap coverage, oracle Gamma and MSM-bound
coverage over Gamma. lam=0 is a control (no confounding).

Usage: python obd_hidden_confounder.py --obd "<folder>" --lams 0 0.5 1 2 --R 30
"""
import argparse, os, time
import numpy as np, pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
import prototype as P

ap = argparse.ArgumentParser()
ap.add_argument("--obd", default="../zr-obp/obd"); ap.add_argument("--campaign", default="all")
ap.add_argument("--lams", type=float, nargs="+", default=[0, 0.5, 1, 2])
ap.add_argument("--R", type=int, default=30); ap.add_argument("--B", type=int, default=100)
ap.add_argument("--Bmsm", type=int, default=60); ap.add_argument("--shift", type=float, default=0.5)
ap.add_argument("--maxrows", type=int, default=0)
args = ap.parse_args()
K, L = 80, 3
UF = [f"user_feature_{i}" for i in range(4)]
GAMMAS = [1.0, 1.5, 2, 3, 5, 10, 20]

p = f"{args.obd}/random/{args.campaign}/{args.campaign}.csv"
if not os.path.exists(p): p = f"{args.obd}/random/{args.campaign}.csv"
d = pd.read_csv(p, usecols=["item_id", "position", "click"] + UF)
if args.maxrows: d = d.iloc[: args.maxrows]
rs = np.random.default_rng(1)
half = rs.random(len(d)) < 0.5                      # half A fits u, half B is evaluated
A, B = d[half].reset_index(drop=True), d[~half].reset_index(drop=True)

# hidden user score u(x): click model on user features only, fitted on half A
cats = {c: {v: i for i, v in enumerate(sorted(d[c].unique()))} for c in UF}
off = np.cumsum([0] + [len(cats[c]) for c in UF])
def onehot(df):
    cols = np.stack([df[c].map(cats[c]).to_numpy() + off[i] for i, c in enumerate(UF)], axis=1)
    n = len(df)
    return sparse.csr_matrix((np.ones(n * 4), (np.repeat(np.arange(n), 4), cols.ravel())), shape=(n, off[-1]))
lr = LogisticRegression(C=0.5, max_iter=500).fit(onehot(A), A["click"])
uB = onehot(B) @ lr.coef_.ravel()
uB = (uB - uB.mean()) / (uB.std() + 1e-9)
# item sign from half A: item click rate above/below the median
ir = A.groupby("item_id")["click"].mean().reindex(range(K)).fillna(0).to_numpy()
s = np.where(ir >= np.median(ir), 1.0, -1.0)
print(f"eval rows {len(B):,}; clicks {int(B.click.sum()):,}; users' score u has sd 1; "
      f"corr(u, click) = {np.corrcoef(uB, B.click)[0, 1]:.4f}", flush=True)

item, pos, r_all = B["item_id"].to_numpy(), B["position"].to_numpy() - 1, B["click"].to_numpy().astype(float)
truth = float(r_all.mean())
se = float(r_all.std() / np.sqrt(len(r_all)))
print(f"truth (uniform policy, all eval rows) = {truth:.5f} +/- {1.96 * se:.5f}\n", flush=True)

rng, rows = np.random.default_rng(0), []
for lam in args.lams:
    t0 = time.time()
    kfun = lambda u, sa: np.minimum(1.0, np.exp(lam * u * sa - args.shift * lam))
    k_obs = kfun(uB, s[item])
    for rep in range(args.R):
        keep = rng.random(len(B)) < k_obs
        a, ps, r, u = item[keep], pos[keep], r_all[keep], uB[keep]
        n = len(a)
        km = kfun(u[:, None], s[None, :])                # n x 80
        e_true = np.maximum(km[np.arange(n), a] / km.sum(axis=1), 1e-9)
        cnt = np.zeros((L, K)); np.add.at(cnt, (ps, a), 1)
        e_naive = np.maximum((cnt / cnt.sum(axis=1, keepdims=True))[ps, a], 1e-6)
        pi = np.full(n, 1.0 / K)
        o = {"lam": lam, "rep": rep, "n": n}
        idx = rng.integers(0, n, size=(args.B, n))
        for tag, e in (("true", e_true), ("naive", e_naive)):
            w = pi / e
            ipw, sn = np.mean(w * r), np.sum(w * r) / np.sum(w)
            bs = np.array([np.sum(w[i] * r[i]) / np.sum(w[i]) for i in idx])
            lo, hi = np.percentile(bs, [2.5, 97.5])
            o[f"ipw_{tag}"], o[f"snipw_{tag}"] = ipw, sn
            o[f"cov_{tag}"], o[f"w_{tag}"] = lo <= truth <= hi, hi - lo
            o[f"ess_{tag}"] = float(w.sum() ** 2 / (w ** 2).sum())
        ratio = np.maximum(e_true / e_naive, e_naive / e_true)
        o["oracle_gamma"] = float(np.percentile(ratio, 95))
        for g in GAMMAS:
            los, his = [], []
            for i in idx[: args.Bmsm]:
                l_, h_ = P.msm_bounds(r[i], pi[i], e_naive[i], g); los.append(l_); his.append(h_)
            lo, hi = np.percentile(los, 2.5), np.percentile(his, 97.5)
            o[f"msm{g:g}_cov"], o[f"msm{g:g}_w"] = lo <= truth <= hi, hi - lo
        rows.append(o)
    print(f"lam={lam} done in {time.time() - t0:.0f}s", flush=True)

D = pd.DataFrame(rows); D.to_csv("obd_hidden_confounder_runs.csv", index=False)
print(f"\nTruth {truth:.5f}. R={args.R} confounded re-draws per lam.")
for lam, g in D.groupby("lam"):
    print(f"\nlam={lam:g}  kept rows ~{g.n.mean():,.0f}")
    for tag in ("true", "naive"):
        print(f"  SNIPW {tag:5s}: mean {g[f'snipw_{tag}'].mean():.5f} (bias {g[f'snipw_{tag}'].mean() - truth:+.5f}), "
              f"bootstrap coverage {g[f'cov_{tag}'].mean():.0%}, ESS {g[f'ess_{tag}'].mean():.0f}")
    print(f"  oracle Gamma (95th pct) {g.oracle_gamma.mean():.2f}")
    print("  MSM coverage / width: " + "  ".join(f"G{x:g}: {g[f'msm{x:g}_cov'].mean():.0%}/{g[f'msm{x:g}_w'].mean():.4f}" for x in GAMMAS))
