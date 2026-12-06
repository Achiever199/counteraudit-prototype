import pandas as pd, numpy as np, sys
d = pd.read_csv("drbounds_runs/drbounds.csv")
print(len(d), "runs;", d.sseed.nunique(), "structures")
tags = ["1.25", "1.5", "2", "orc"] + [c[:-4] for c in d.columns if c.startswith("cal_") and c.endswith("_max") is False and False]
tags = ["1.25", "1.5", "2", "orc"] + [f"cal_p{p}_{g}" for p in (90, 95, 99) for g in ("max", "med")]
def block(sub, name):
    print(f"\n=== {name} (n={len(sub)}) ===")
    rows = []
    for t in tags:
        per = sub.groupby("sseed")[[f"plain_{t}_cov", f"dr_{t}_cov"]].mean()
        rows.append({"gamma": t, "mean": sub[t].mean() if t in sub else (sub[f"gamma_oracle"].mean() if t == "orc" else float(t)),
            "plain cov": sub[f"plain_{t}_cov"].mean(), "DR cov": sub[f"dr_{t}_cov"].mean(),
            "DR structs>=90%": f"{(per[f'dr_{t}_cov']>=.9).sum()}/{len(per)}",
            "plain width": sub[f"plain_{t}_w"].median(), "DR width": sub[f"dr_{t}_w"].median()})
    print(pd.DataFrame(rows).round(3).to_string(index=False))
block(d, "ALL")
block(d[(d.variant == "epoch_int") | (d.cycles == 0)], "epoch-aware propensity (or no loop)")
print("\nweight diagnostics (share of total weight): ESS/N median %.2f, top-1%% share median %.2f, max single %.3f" % (d.ess.median(), d.top1pct_share.median(), d.max_w_share.median()))
print("residual sd / reward sd:", round((d.res_sd / d.r_sd).median(), 2))
