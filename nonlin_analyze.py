import pandas as pd, numpy as np
d = pd.read_csv("nonlin_runs/nonlin.csv")
print(len(d), "runs;", d.sseed.nunique(), "structures")
def agg(g):
    per = lambda c: g.groupby("sseed")[c].mean()
    return pd.Series({
        "n": len(g), "truth": g.truth.mean(),
        "naive err": g.naive_err.mean(), "DR err": g.dr_err.mean(), "DM err": g.dm_err.mean(),
        "DR boot cov": g.dr_boot_cov.mean(),
        "cov G=1.5": g.msm_g15_cov.mean(), "cov G=2": g.msm_g2_cov.mean(), "cov Gcal": g.msm_gcal_cov.mean(),
        "Gcal structs>=90%": f"{(per('msm_gcal_cov')>=.9).sum()}/{g.sseed.nunique()}",
        "cov oracle": g.msm_orc_cov.mean(), "Gcal": g.gamma_cal.median(), "Gorc": g.gamma_oracle.median(),
        "Gcal>=Gorc": (g.gamma_cal >= g.gamma_oracle).mean(), "width Gcal": g.msm_gcal_w.median(), "ESS/N": g.ess.median()})
for lam in (0.0, 1.0):
    print(f"\n===== hidden factor lam={lam:g}, all cycles =====")
    print(d[d.lam == lam].groupby(["nonlinear", "variant"]).apply(agg, include_groups=False).round(3).T.to_string())
print("\n===== by cycles (lam=1) =====")
print(d[d.lam == 1].groupby(["nonlinear", "cycles"]).apply(agg, include_groups=False).round(3)[["naive err","DR err","DR boot cov","cov Gcal","cov G=1.5","cov G=2","Gcal","Gorc"]].to_string())
