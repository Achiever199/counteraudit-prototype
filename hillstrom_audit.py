"""Real-data hidden-confounder test on the Hillstrom email experiment (randomized, 3 arms, 64,000 customers).

The emails were assigned uniformly at random, so the logging propensity is exactly 1/3 and the value of
any policy can be measured without bias on the full data. We turn the experiment into CONFOUNDED logs:
  * hidden score u = how likely a customer is to visit, built from recency and purchase history only
    (fitted on a separate half of the data; the analyst never sees recency or history)
  * a row (customer, email arm) is kept with probability min(1, exp(lam * (u * s_arm - 0.5 * |s_arm|)))
    with s = (0, +1, -1) for (no email, men's email, women's email)
    -> likely visitors are over-represented among men's-email rows, unlikely visitors among women's-email rows
  * the true logging propensity of every kept row is known exactly
The analyst sees only mens, womens, newbie, zip code and channel. Target policy: softmax over a visit
model fitted on those same variables (half A); truth: doubly robust with the known 1/3 propensity on all of half B.
Each replicate re-draws the A/B split and the selection. lam = 0 is the control (no confounding).

Usage: python hillstrom_audit.py --csv Kevin_Hillstrom_....csv --lams 0 1 2 3 --R 50
"""
import argparse, itertools, os, time, warnings
import numpy as np, pandas as pd
from multiprocessing import Pool
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
import prototype as P
warnings.filterwarnings("ignore")
K = 3
ARM = {"No E-Mail": 0, "Mens E-Mail": 1, "Womens E-Mail": 2}
S_ARM = np.array([0.0, 1.0, -1.0])
TAU = 0.05
GAMMAS = [1.0, 1.05, 1.1, 1.15, 1.2, 1.25, 1.5, 2, 3, 5]
G = {}


def load(path):
    d = pd.read_csv(path)
    a = d["segment"].map(ARM).to_numpy()
    r = d["visit"].to_numpy().astype(float)
    obs = pd.concat([d[["mens", "womens", "newbie"]].astype(float),
                     pd.get_dummies(d["zip_code"], prefix="z", dtype=float).iloc[:, 1:],
                     pd.get_dummies(d["channel"], prefix="c", dtype=float).iloc[:, 1:]], axis=1)
    hid = np.column_stack([d["recency"], d["recency"] ** 2 / 10, np.log1p(d["history"])])
    groups = [[0], [1], [2], [3, 4], [5, 6]]   # mens, womens, newbie, zip, channel
    return a, r, obs.to_numpy(), hid, groups


def softmax(z):
    z = z - z.max(axis=1, keepdims=True); e = np.exp(z); return e / e.sum(axis=1, keepdims=True)


def arm_models(X, a, r, Xp, folds=None):
    """Per-arm logistic visit model; if folds is given, cross-fitted predictions on X."""
    q = np.zeros((len(X), K))
    if folds is None:
        for k in range(K):
            q[:, k] = LogisticRegression(max_iter=500).fit(X[a == k], r[a == k]).predict_proba(Xp)[:, 1]
        return q
    for tr, te in KFold(5, shuffle=True, random_state=0).split(X):
        for k in range(K):
            rows = tr[a[tr] == k]
            q[te, k] = LogisticRegression(max_iter=500).fit(X[rows], r[rows]).predict_proba(X[te])[:, 1]
    return q


def prop_model(X, a):
    e = np.zeros((len(X), K))
    for tr, te in KFold(5, shuffle=True, random_state=0).split(X):
        clf = LogisticRegression(max_iter=1000).fit(X[tr], a[tr]); e[np.ix_(te, clf.classes_)] = clf.predict_proba(X[te])
    return np.clip(e, P.CLIP_LO, 1.0)


def calibrate_groups(X, a, groups):
    full = P._logged_odds(X, a); gs = []
    for g in groups:
        red = P._logged_odds(np.delete(X, g, axis=1), a)
        gs.append(float(np.percentile(np.maximum(full / red, red / full), P.GAMMA_PCTL)))
    return max(gs)


def one(args):
    lam, rep = args
    a, r, X, H, groups = G["data"]
    n = len(a); rng = np.random.default_rng(1000 * rep + int(lam * 10))
    perm = rng.permutation(n); A, B = perm[: n // 2], perm[n // 2:]
    # hidden score (analyst never sees it), target policy (observed variables only)
    u_model = LogisticRegression(max_iter=500).fit(H[A], r[A])
    u = u_model.decision_function(H[B]); u = (u - u.mean()) / u.std()
    qA = arm_models(X[A], a[A], r[A], X[B])
    pi = softmax(qA / TAU)
    # truth on all of half B: doubly robust with the known 1/3 propensity, outcome model sees everything
    XF = np.hstack([X, H])
    qF = arm_models(XF[B], a[B], r[B], None, folds=True)
    idx = np.arange(len(B)); aB, rB = a[B], r[B]
    dr_terms = (pi * qF).sum(1) + pi[idx, aB] / (1 / 3) * (rB - qF[idx, aB])
    truth, truth_se = float(dr_terms.mean()), float(dr_terms.std() / np.sqrt(len(B)))
    # confounded logs
    kf = lambda uu, ss: np.minimum(1.0, np.exp(lam * (uu * ss - 0.5 * np.abs(ss))))
    keep = rng.random(len(B)) < kf(u, S_ARM[aB])
    ka, kr, kpi, ku, kX, kXF = aB[keep], rB[keep], pi[keep], u[keep], X[B][keep], XF[B][keep]
    m = len(ka); ii = np.arange(m)
    km = kf(ku[:, None], S_ARM[None, :]); e_true = km[ii, ka] / km.sum(1)
    out = {"lam": lam, "rep": rep, "n_kept": m, "truth": truth, "truth_se": truth_se}
    # analyst with observed variables only
    q = arm_models(kX, ka, kr, None, folds=True); e = prop_model(kX, ka)
    T = P.per_row_terms(ka, kr, kpi, q, e); est = P.point_estimates(ka, kr, kpi, T)
    # same estimator if the analyst could also see recency and history
    qf = arm_models(kXF, ka, kr, None, folds=True); ef = prop_model(kXF, ka)
    Tf = P.per_row_terms(ka, kr, kpi, qf, ef)
    for k_, v in est.items(): out[f"err_{k_}"] = v - truth
    out["err_DR_fullvis"] = float(Tf["dr"].mean()) - truth
    B_ = 60; bi = rng.integers(0, m, size=(B_, m)); bo = P.boot_intervals(T, bi); sb = P.sort_bootstrap(T, bi)
    out["boot_DR_cov"] = bo["DR"][0] <= truth <= bo["DR"][1]; out["boot_DR_w"] = bo["DR"][1] - bo["DR"][0]
    gcal = calibrate_groups(kX, ka, groups); gorc = P.oracle_gamma(e_true, T["e_logged"])
    out.update({"gamma_cal": gcal, "gamma_oracle": gorc, "ess": float(T["w"].sum() ** 2 / (T["w"] ** 2).sum()) / m})
    for g, tag in [(x, f"{x:g}") for x in GAMMAS] + [(gcal, "cal"), (gorc, "orc")]:
        lo, hi = P.msm_boot_interval(sb, g); out[f"msm_{tag}_cov"] = lo <= truth <= hi; out[f"msm_{tag}_w"] = hi - lo
    # break-even Gamma: how much hidden confounding before "policy beats the logged average" stops being supported
    base = float(kr.mean()); base_true = float(rB.mean())
    out.update({"base_logged": base, "base_true": base_true, "est_dr": est["DR"],
                "gstar": P.breakeven_gamma(sb, base), "truly_better": truth > base_true})
    return out


def init(path): G["data"] = load(path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True); ap.add_argument("--lams", type=float, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--R", type=int, default=50); ap.add_argument("--out", default="hillstrom_runs"); ap.add_argument("--procs", type=int, default=2)
    a = ap.parse_args()
    jobs = list(itertools.product(a.lams, range(a.R))); os.makedirs(a.out, exist_ok=True); rows, t0 = [], time.time()
    with Pool(a.procs, initializer=init, initargs=(a.csv,)) as p:
        for i, o in enumerate(p.imap(one, jobs)):
            rows.append(o)
            if (i + 1) % 10 == 0: print(f"{i+1}/{len(jobs)} {time.time()-t0:.0f}s", flush=True); pd.DataFrame(rows).to_csv(f"{a.out}/hillstrom.csv", index=False)
    D = pd.DataFrame(rows); D.to_csv(f"{a.out}/hillstrom.csv", index=False)
    print(f"\nHillstrom, R={a.R} per lam. Visit rate is the reward.")
    for lam, g in D.groupby("lam"):
        print(f"\nlam={lam:g}: kept rows ~{g.n_kept.mean():,.0f}, truth {g.truth.mean():.4f} (se {g.truth_se.mean():.4f})")
        print("  mean error: " + "  ".join(f"{k} {g['err_'+k].mean():+.4f}" for k in ["Naive matched", "DM", "IPW", "SNIPW", "DR", "DR_fullvis"]))
        print(f"  DR bootstrap coverage {g.boot_DR_cov.mean():.0%}, width {g.boot_DR_w.mean():.4f}; ESS {g.ess.mean():.0%}")
        print(f"  Gamma calibrated {g.gamma_cal.median():.2f} vs oracle {g.gamma_oracle.median():.2f}")
        print("  MSM coverage/width: " + "  ".join(f"G{t}: {g['msm_'+t+'_cov'].mean():.0%}/{g['msm_'+t+'_w'].mean():.3f}" for t in [f"{x:g}" for x in GAMMAS] + ["cal", "orc"]))
