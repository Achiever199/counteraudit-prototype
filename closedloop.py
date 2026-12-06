"""Closed-loop extension of prototype.py.

The logging policy is retrained `cycles` times on its own logs (x only), so
later epochs are driven by a reward model fitted on earlier, confounded data.
cycles = 0 reproduces prototype.simulate() exactly (same RNG draws).

Epoch t logits:  x @ W_t + b_t + lam * U * c
After epoch t the reward model q_hat is refit on ALL logs so far (Ridge per
action, x only) and the policy moves part of the way to the greedy logits:
    logits_{t+1} = (1 - ETA) * logits_t + ETA * TAU * (q_hat - mean_a q_hat)
"""
import numpy as np
from sklearn.linear_model import Ridge
import prototype as P

ETA = 0.5   # how far one retraining moves the policy
TAU = 0.35  # scale of the learned logits (same as LOG_SCALE, for overlap)


def reward_mu(x, u, S):
    """Noiseless expected reward of every action, shape (n, K)."""
    mu = x @ S["beta"] + u[:, None] * S["g"][None, :]
    if S.get("nl"):
        mu = (0.6 * x @ S["beta"] + S["a2"][None, :] * np.tanh(x @ S["h"])
              + S["c2"][None, :] * (x[:, [0]] * x[:, [1]])
              + u[:, None] * S["g"][None, :] * (1.0 + 0.5 * np.sin(x[:, [2]]))
              + 0.3 * S["g"][None, :] * (u[:, None] ** 2 - 1.0))
    return mu


def log_extra(x, u, lam, S):
    """Part of the logging logits beyond the learned linear part."""
    if S.get("nl"):
        return (0.5 * np.sin(x @ S["m"])
                + lam * u[:, None] * S["c"][None, :] * (1.0 + 0.4 * np.tanh(x[:, [0]])))
    return lam * u[:, None] * S["c"][None, :]


def simulate_closed_loop(lam, cycles, seed, S, n=P.N, drift=0.0, extra=False):
    """Return x, a, r, pi_t, truth, e_true_logged, epoch (each length n)."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, P.D))
    u = rng.normal(size=n)
    rand = rng.random((n, 1))
    noise = rng.normal(0.0, P.NOISE_SD, n)

    n_ep = cycles + 1
    epoch = np.minimum((np.arange(n) * n_ep) // n, n_ep - 1)
    if drift:  # slow context drift along a fixed direction
        d = np.ones(P.D) / np.sqrt(P.D)
        x = x + drift * (epoch[:, None] / max(cycles, 1)) * d[None, :]

    mu = reward_mu(x, u, S)
    W, b = S["w"].copy(), np.zeros(P.K)
    a = np.zeros(n, dtype=int)
    p_log = np.zeros((n, P.K))
    r = np.zeros(n)
    for t in range(n_ep):
        rows = np.where(epoch == t)[0]
        p = P.softmax(x[rows] @ W + b + log_extra(x[rows], u[rows], lam, S))
        p_log[rows] = p
        a[rows] = np.minimum((p.cumsum(axis=1) > rand[rows]).argmax(axis=1), P.K - 1)
        r[rows] = mu[rows, a[rows]] + noise[rows]
        if t < n_ep - 1:  # retrain on everything logged so far, x only
            seen = np.where(epoch <= t)[0]
            qW, qb = np.zeros((P.D, P.K)), np.zeros(P.K)
            for k in range(P.K):
                rk = seen[a[seen] == k]
                if len(rk) < 20:      # action barely seen: leave its q flat
                    continue
                m = Ridge(alpha=1.0).fit(x[rk], r[rk])
                qW[:, k], qb[k] = m.coef_, m.intercept_
            # centre across actions so only relative values move the policy
            qW -= qW.mean(axis=1, keepdims=True)
            qb -= qb.mean()
            W = (1 - ETA) * W + ETA * TAU * qW
            b = (1 - ETA) * b + ETA * TAU * qb

    pi_t = P.softmax(x @ S["v"] + (0.8 * np.tanh(x @ S["tv"]) if S.get("nl") else 0.0))
    truth = float(np.mean((pi_t * mu).sum(axis=1)))
    e_true = p_log[np.arange(n), a]
    if extra:  # exact expected reward of the logging policy itself
        return (x, a, r, pi_t, truth, e_true, epoch,
                {"truth_log": float(np.mean((p_log * mu).sum(axis=1)))})
    return x, a, r, pi_t, truth, e_true, epoch


def overlap_violation(p_hat_marginal, pi_t, floor=0.01):
    """Share of the target's mass on actions the logs take < floor of the time."""
    return float((pi_t * (p_hat_marginal < floor)).sum(axis=1).mean())


# ---------------------------------- tests ----------------------------------
def test_cycles_zero_matches_prototype():
    S = P.make_structure()
    for lam in (0.0, 1.0):
        old = P.simulate(lam, 3, S)
        new = simulate_closed_loop(lam, 0, 3, S)
        for o, n_ in zip(old, new[:6]):
            assert np.allclose(o, n_), "cycles=0 must equal prototype.simulate"


def test_feedback_changes_later_epochs():
    S = P.make_structure()
    out = simulate_closed_loop(1.0, 3, 5, S)
    a, epoch = out[1], out[6]
    first = np.bincount(a[epoch == 0], minlength=P.K) / (epoch == 0).sum()
    last = np.bincount(a[epoch == 3], minlength=P.K) / (epoch == 3).sum()
    assert np.abs(first - last).max() > 0.02, "retraining must shift behaviour"


def test_valid_propensities():
    S = P.make_structure()
    x, a, r, pi_t, truth, e_true, epoch = simulate_closed_loop(2.0, 10, 1, S)
    assert np.all(e_true > 0) and np.all(e_true <= 1) and np.isfinite(truth)


def test_nonlinear_structure_runs():
    S = P.make_structure(7, nonlinear=True)
    x, a, r, pi_t, truth, e_true, epoch = simulate_closed_loop(1.0, 3, 2, S, n=3000)
    assert np.all(e_true > 0) and np.isfinite(truth) and np.isfinite(r).all()
    S0 = P.make_structure(7)
    S1 = P.make_structure(7, nonlinear=True)
    for k in ("w", "c", "beta", "g", "v"):
        assert np.allclose(S0[k], S1[k]), "nonlinear option must not change the linear draws"


def run_tests():
    test_nonlinear_structure_runs()
    test_cycles_zero_matches_prototype()
    test_feedback_changes_later_epochs()
    test_valid_propensities()
    print("closedloop tests passed")


if __name__ == "__main__":
    run_tests()
