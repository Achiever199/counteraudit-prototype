"""Builds dashboard.html (single file, works offline) from the grid + sweep CSVs."""
import json
import numpy as np, pandas as pd

pts = pd.read_csv("grid_runs/points.csv")
cov = pd.read_csv("grid_runs/summary_coverage.csv")
gam = pd.read_csv("grid_runs/summary_gamma.csv")
sw = pd.read_csv("sweep_runs/sweep.csv")
dec = pd.read_csv("sweep_runs/decisions.csv")
cell = ["lam", "cycles", "n"]
key = lambda l, c, n: f"{l:g}|{c}|{n}"

data = {"cells": {}, "sweep": {}, "decision": {}}
for (l, c, n), g in pts.groupby(cell):
    est = {k: {"mean": float(v.estimate.mean()), "sd": float(v.estimate.std())}
           for k, v in g.groupby("estimator")}
    data["cells"][key(l, c, n)] = {"truth": float(g.truth.mean()), "est": est}
for _, r in cov.iterrows():
    data["cells"][key(r.lam, r.cycles, r.n)].setdefault("cov", {})[r.method] = {
        "cov": r.coverage, "lo": r.wilson_lo, "hi": r.wilson_hi, "w": r.width}
for _, r in gam.iterrows():
    data["cells"][key(r.lam, r.cycles, r.n)]["gamma"] = {
        "cal": r.gamma_cal, "oracle": r.gamma_oracle, "ge": r.frac_cal_ge_oracle}
for (l, c), g in sw.groupby(["lam", "cycles"]):
    gg = g.groupby("gamma").agg(cov=("covered", "mean"), w=("width", "mean")).reset_index()
    data["sweep"][f"{l:g}|{c}"] = gg.round(4).to_dict("list")
for (l, c), g in dec.groupby(["lam", "cycles"]):
    data["decision"][f"{l:g}|{c}"] = {
        "true_deploy": float(g.true_deploy.mean()),
        "dr_ok": float((g.dr_deploy == g.true_deploy).mean()),
        "naive_ok": float((g.matched_deploy == g.true_deploy).mean()),
        "gstar": float(g.gamma_star.median()), "gcal": float(g.gamma_cal.median()), "runs": int(len(g))}

ab = pd.read_csv("ablation_runs/ablations.csv"); ab["ok"] = ab.gamma_cal >= ab.gamma_oracle
A = ab.groupby(["lam", "variant"]).agg(bias=("dr_err", "mean"), dr_boot=("DR_boot_cov", "mean"),
    gcal_cov=("msm_gcal_cov", "mean"), wcal=("msm_gcal_w", "mean"), g15=("msm_g15_cov", "mean"),
    gcal=("gamma_cal", "mean"), gorc=("gamma_oracle", "mean"), ok=("ok", "mean")).reset_index()
data["abl"] = A.round(3).to_dict("records")
data["obd"] = {"truth": 0.00495, "n_rand": 1374327, "n_bts": 12357200, "clicks": 61208,
    "est": {"IPW": [0.00469, 0.00434, 0.00499], "SNIPW": [0.00469, 0.00436, 0.00500],
            "DR": [0.00469, 0.00435, 0.00500], "DM": [0.00358, None, None]}}

db = pd.read_csv("drbounds_runs/drbounds.csv")
LAB = {"1.5": "Γ=1.5", "2": "Γ=2", "cal_p90_max": "cal P90", "cal_p95_max": "cal P95", "cal_p99_max": "cal P99"}
rows = []
for k, lab in LAB.items():
    row = {"lab": lab, "g": float(k) if k[0].isdigit() else float(db[k].mean()), "show": True}
    for m in ("plain", "dr"):
        per = db.groupby("sseed")[f"{m}_{k}_cov"].mean()
        row.update({f"{m}_cov": float(db[f"{m}_{k}_cov"].mean()), f"{m}_w": float(db[f"{m}_{k}_w"].median()), f"{m}_ok": int((per >= .9).sum())})
    rows.append(row)
data["db"] = rows
data["ess"] = [{"frac": "28%", "n": "Simulator (median)", "v": "OK"}, {"frac": "20%", "n": "Open Bandit, naive propensity", "v": "OK"},
               {"frac": "1.6%", "n": "Open Bandit, true propensity", "v": "DO NOT TRUST INTERVALS"},
               {"frac": "0.1%", "n": "Planted confounder λ=8, true propensity", "v": "DO NOT TRUST INTERVALS"}]
data["real"] = {"a": {"truth": "0.00347", "rows": [["IPW, true propensity", "-0.00009", "76%", "1,551"], ["SNIPW, true propensity", "-0.00019", "74%", "1,551"],
        ["IPW, naive propensity", "+0.00003", "92%", "20,023"], ["SNIPW, naive propensity", "+0.00003", "92%", "20,023"]],
        "msm": "width 0.0013 at Γ=1 (92% coverage), 0.008 at Γ=1.5, 0.016 at Γ=2, 0.035 at Γ=3, against a value of 0.0035; all covered from Γ=1.5."},
    "b": {"truth": "0.00344", "rows": [["0 (control)", "+0.00000", "100%", "+0.00000", "100%", "686,990"], ["2", "+0.00004", "100%", "+0.00002", "97%", "42,433"],
        ["4", "-0.00001", "100%", "+0.00068", "70%", "730"], ["8", "-0.00001", "100%", "-0.00057", "13%", "258"]]}}

nlr = pd.read_csv("nonlin_runs/nonlin.csv")
rows = []
for lam in (0.0, 1.0):
    for nl in (False, True):
        for var in ("base", "flex"):
            g = nlr[(nlr.lam == lam) & (nlr.nonlinear == nl) & (nlr.variant == var)]
            per = g.groupby("sseed")["msm_gcal_cov"].mean()
            rows.append({"lam": lam, "world": "Nonlinear" if nl else "Linear", "model": "Gradient-boosted" if var == "flex" else "Ridge + logistic",
                         "naive": float(g.naive_err.mean()), "dr": float(g.dr_err.mean()), "boot": float(g.dr_boot_cov.mean()),
                         "gcal": float(g.msm_gcal_cov.mean()), "ok": int((per >= .9).sum()), "ns": int(g.sseed.nunique()), "w": float(g.msm_gcal_w.median())})
data["nl"] = rows

html = open("dashboard_template.html").read().replace("/*DATA*/null", json.dumps(data, separators=(",", ":")))
open("dashboard.html", "w").write(html)
print("dashboard.html", len(html) // 1024, "KB")
