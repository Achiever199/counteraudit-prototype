"""Overlap / heavy-weight diagnostics for an OPE audit.  Evidence: on Open Bandit with the TRUE
logging propensity, ESS was ~1.6% of N and bootstrap coverage fell to 13-76%.
Rule of thumb from our runs: ESS/N >= 0.10 fine; 0.02-0.10 warn; < 0.02 do not trust intervals."""
import numpy as np


def weight_diagnostics(pi, e):
    w = np.asarray(pi, float) / np.asarray(e, float)
    n = len(w)
    ess = float(w.sum() ** 2 / (w ** 2).sum())
    top = float(np.sort(w)[-max(1, n // 100):].sum() / w.sum())
    frac = ess / n
    level = "OK" if frac >= 0.10 else ("WARN" if frac >= 0.02 else "DO NOT TRUST INTERVALS")
    return {"n": n, "ess": ess, "ess_frac": frac, "top1pct_weight_share": top,
            "max_weight_share": float(w.max() / w.sum()), "verdict": level}


def test_flags():
    rng = np.random.default_rng(0)
    assert weight_diagnostics(np.ones(1000), np.full(1000, .5))["verdict"] == "OK"
    e = np.concatenate([np.full(990, .5), np.full(10, 1e-4)])
    assert weight_diagnostics(np.ones(1000), e)["verdict"] != "OK"


if __name__ == "__main__":
    test_flags(); print("ok")
