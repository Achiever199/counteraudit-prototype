"""Summaries and success-criteria check for the grid runs."""
import sys
import numpy as np, pandas as pd
from prototype import wilson

d = sys.argv[1] if len(sys.argv) > 1 else "grid_runs"
pts = pd.read_csv(f"{d}/points.csv")
iv = pd.read_csv(f"{d}/intervals.csv")
gm = pd.read_csv(f"{d}/gammas.csv")
cell = ["lam", "cycles", "n"]

pts["err"] = pts["estimate"] - pts["truth"]
res = (pts.groupby(cell + ["estimator"]).agg(
    bias=("err", "mean"), rmse=("err", lambda e: float(np.sqrt(np.mean(e ** 2)))),
    runs=("seed", "nunique")).reset_index())
res.to_csv(f"{d}/summary_point.csv", index=False)

cov = (iv.groupby(cell + ["method"]).agg(
    coverage=("covered", "mean"), k=("covered", "sum"), runs=("seed", "nunique"),
    width=("width", "mean")).reset_index())
w = [wilson(int(k), int(n)) for k, n in zip(cov["k"], cov["runs"])]
cov["wilson_lo"], cov["wilson_hi"] = [a for a, _ in w], [b for _, b in w]
cov.to_csv(f"{d}/summary_coverage.csv", index=False)

g = (gm.assign(ok=gm["gamma_cal"] >= gm["gamma_oracle_p95"])
       .groupby(cell).agg(gamma_cal=("gamma_cal", "mean"),
                          gamma_oracle=("gamma_oracle_p95", "mean"),
                          frac_cal_ge_oracle=("ok", "mean"),
                          ess=("ess", "mean")).reset_index())
g["in_assumption"] = g["frac_cal_ge_oracle"] >= 0.5   # proxy for "U no stronger than strongest covariate"
g.to_csv(f"{d}/summary_gamma.csv", index=False)

# ---- success criteria (fixed in the abstract)
piv = res.pivot_table(index=cell, columns="estimator", values="rmse")
c1 = ((piv["DR"] < piv["Naive matched"]) & (piv["DR"] < piv["Post-period mean"]))
print(f"C1  DR beats both naive baselines in RMSE: {c1.mean():.0%} of cells (target >= 80%)")

boot = cov[cov["method"].isin(["IPW boot", "DR boot"])]
hi = boot[boot["lam"] >= 1.0].groupby(cell)["coverage"].min()
print(f"C2  worst IPW/DR bootstrap coverage in lam>=1 cells: "
      f"{(hi < 0.85).mean():.0%} of cells below 85% (target: baseline falls below 85%)")

gc = cov[cov["method"] == "SNIPW MSM Gcal"].merge(g[cell + ["in_assumption"]], on=cell)
ina = gc[gc["in_assumption"]]
if len(ina):
    print(f"C3  Gamma_cal coverage in in-assumption cells: min {ina['coverage'].min():.1%}, "
          f"{(ina['coverage'] >= 0.93).mean():.0%} of {len(ina)} cells >= 93%")
else:
    print("C3  no in-assumption cells (Gamma_cal never >= oracle)")
out = gc[~gc["in_assumption"]]
print(f"    out-of-assumption cells: {len(out)}; mean Gamma_cal coverage {out['coverage'].mean():.1%}"
      if len(out) else "    no out-of-assumption cells")
