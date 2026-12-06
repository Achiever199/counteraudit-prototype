"""Open Bandit Dataset check: evaluate Bernoulli Thompson Sampling (BTS) from
RANDOM-policy logs, compare with the observed on-policy value of the BTS logs.

Random logs have uniform propensities (1/80), so this validates the ESTIMATORS,
not the sensitivity bounds. Uses the sample shipped with zr-obp
(10,000 rows per policy), read directly (no torch needed). Pass a different
data directory to use the full dataset.

Usage: python obd_eval.py --obd ../zr-obp/obd
"""
import argparse, yaml
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold

ap = argparse.ArgumentParser()
ap.add_argument("--obd", default="../zr-obp/obd")
ap.add_argument("--prior", default="../zr-obp/obp/policy/conf/prior_bts.yaml")
ap.add_argument("--campaign", default="all")
ap.add_argument("--boot", type=int, default=1000)
args = ap.parse_args()

K, L = 80, 3
def path(policy):
    import os
    p = f"{args.obd}/{policy}/{args.campaign}/{args.campaign}.csv"      # repo sample layout
    return p if os.path.exists(p) else f"{args.obd}/{policy}/{args.campaign}.csv"  # full-zip layout

# read only the columns we need (the full files are large)
rnd = pd.read_csv(path("random"), usecols=["item_id", "position", "click", "propensity_score"])
bts = pd.read_csv(path("bts"), usecols=["click"])
prior = yaml.safe_load(open(args.prior))[args.campaign]
alpha, beta = np.array(prior["alpha"], float), np.array(prior["beta"], float)
assert len(alpha) == K and np.allclose(rnd["propensity_score"], 1 / K)
print('loaded', len(rnd), 'random rows and', len(bts), 'bts rows', flush=True)

# BTS action distribution by Monte Carlo (as in obp BernoulliTS.compute_batch_action_dist)
rng = np.random.default_rng(0)
n_sim = 100_000
draws = rng.beta(alpha, beta, size=(n_sim, K))
top = np.argsort(-draws, axis=1)[:, :L]
dist = np.zeros((K, L))
for pos in range(L):
    dist[:, pos] = np.bincount(top[:, pos], minlength=K) / n_sim

a, pos, r = rnd["item_id"].to_numpy(), rnd["position"].to_numpy() - 1, rnd["click"].to_numpy().astype(float)
n = len(r)
pi_logged = dist[a, pos]
w = pi_logged / rnd["propensity_score"].to_numpy()

# reward model: logistic regression on item one-hot + position one-hot (cross-fitted)
import scipy.sparse as sp
def feats(item, p):          # sparse one-hot (the full data has >1M rows)
    n_ = len(item)
    rows = np.arange(n_)
    return sp.hstack([sp.csr_matrix((np.ones(n_), (rows, item)), shape=(n_, K)),
                      sp.csr_matrix((np.ones(n_), (rows, p)), shape=(n_, L))]).tocsr()
q = np.zeros((n, K, L))      # q[i, k, p]
q_logged = np.zeros(n)
for tr, te in KFold(5, shuffle=True, random_state=0).split(a):
    m = LogisticRegression(C=1.0, max_iter=2000).fit(feats(a[tr], pos[tr]), r[tr])
    allk, allp = np.meshgrid(np.arange(K), np.arange(L), indexing="ij")
    grid = m.predict_proba(feats(allk.ravel(), allp.ravel()))[:, 1].reshape(K, L)
    q[te] = grid[None]
    q_logged[te] = grid[a[te], pos[te]]
# value of the row's own slot: sum over actions at the row's position only
dm_term = (dist[:, pos].T * q[np.arange(n), :, pos]).sum(axis=1)

def stats(idx):
    ww, rr = w[idx], r[idx]
    return {"IPW": np.mean(ww * rr), "SNIPW": np.sum(ww * rr) / np.sum(ww),
            "DM": dm_term[idx].mean(),
            "DR": np.mean(dm_term[idx] + ww * (rr - q_logged[idx]))}

point = stats(np.arange(n))
truth = bts["click"].mean()
bs = pd.DataFrame([stats(rng.integers(0, n, n)) for _ in range(args.boot)])
n_b = len(bts)
se_truth = np.sqrt(truth * (1 - truth) / n_b)
print(f"rows: random={n}, bts={n_b}; BTS on-policy value (observed click rate) = {truth:.5f} "
      f"(+/- {1.96 * se_truth:.5f}, {int(bts['click'].sum())} clicks)")
print(f"random-policy logs: click rate {r.mean():.5f}, effective sample size of weights "
      f"{w.sum() ** 2 / (w ** 2).sum():.0f}")
rows = []
for k, v in point.items():
    lo, hi = np.percentile(bs[k], [2.5, 97.5])
    rows.append({"estimator": k, "estimate": v, "ci_lo": lo, "ci_hi": hi,
                 "rel_err_vs_onpolicy": (v - truth) / truth,
                 "truth_in_ci": lo <= truth <= hi})
print(pd.DataFrame(rows).round(5).to_string(index=False))
pd.DataFrame(rows).to_csv("obd_results.csv", index=False)
