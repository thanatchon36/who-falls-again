"""Signal-detection model of scam susceptibility and warnings.

Convention (equal-variance Gaussian SDT):
    legitimate message:  x ~ N(+d/2, 1)
    scam message:        x ~ N(-d/2, 1)
    the recipient acts (clicks, replies, transfers) iff x > c.

    miss  m(c,d) = P(act | scam)       = Phi(-c - d/2)   (susceptibility)
    false alarm f(c,d) = P(not act | legit) = Phi(c - d/2)

Per-message expected payoff, scam share pi, loss L, benefit of acting on a
legitimate message B:
    U(c,d) = (1-pi) B (1 - f) - pi L m
Optimal criterion: c* = ln(pi L / ((1-pi) B)) / d.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

Phi = norm.cdf
phi = norm.pdf
z = norm.ppf


def miss(c, d):
    return Phi(-c - d / 2.0)


def false_alarm(c, d):
    return Phi(c - d / 2.0)


def act_legit(c, d):
    return 1.0 - false_alarm(c, d)


def payoff(c, d, pi, L, B):
    return (1 - pi) * B * act_legit(c, d) - pi * L * miss(c, d)


def c_star(d, pi, L, B):
    return np.log(pi * L / ((1 - pi) * B)) / d


def dU_dc(c, d, pi, L, B):
    return pi * L * phi(c + d / 2) - (1 - pi) * B * phi(c - d / 2)


def dU_dd(c, d, pi, L, B):
    return 0.5 * ((1 - pi) * B * phi(c - d / 2) + pi * L * phi(c + d / 2))


def rates_to_sdt(p_act_scam, p_act_legit, n_scam=None, n_legit=None):
    """(d', c) from action rates. With trial counts, apply the log-linear
    correction of Hautus (1995): add 0.5 to counts and 1 to trials."""
    a_s = np.asarray(p_act_scam, float)
    a_l = np.asarray(p_act_legit, float)
    if n_scam is not None:
        a_s = (a_s * n_scam + 0.5) / (n_scam + 1.0)
        a_l = (a_l * n_legit + 0.5) / (n_legit + 1.0)
    zl, zs = z(a_l), z(a_s)
    d = zl - zs
    c = -(zl + zs) / 2.0
    return d, c


# --------------------------------------------------------------------------- targeting
def targeting_welfare(tau, score, share, cost=0.0):
    """Welfare per capita of treating the top `share` by `score`."""
    k = np.quantile(score, 1 - share)
    g = score >= k
    return float(np.mean((tau - cost) * g))


# --------------------------------------------------------------------------- flag vs boost
def simulate_repeat_panel(n, weeks, base_rate, frailty_k, boost, decay, rng, burn_in=156):
    """Discrete-time self-exciting process with gamma frailty (flag) and an
    additive, decaying boost after each event.

    hazard_it = base_rate * eta_i + boost * sum_{s<t, event at s} exp(-decay (t-s))
    The branching ratio boost/(1-exp(-decay)) is < 1, so the process is
    stationary; a burn-in period is discarded. Returns an (n, weeks) 0/1 matrix.
    """
    eta = rng.gamma(frailty_k, 1.0 / frailty_k, n) if frailty_k else np.ones(n)
    excite = np.zeros(n)
    ev = np.zeros((n, weeks), dtype=np.int8)
    a = np.exp(-decay)
    for t in range(weeks + burn_in):
        h = base_rate * eta + boost * excite
        e = rng.random(n) < np.minimum(h, 1.0)
        if t >= burn_in:
            ev[:, t - burn_in] = e
        excite = a * (excite + e)
    return ev


def rvr_by_lag(ev, window, max_lag):
    """Repeat-victimisation ratio RVR(l) = E[N_l | N_0 >= 1] / E[N_l].

    N_0 is the count in the reference window [s, s+window), N_l the count in the
    window starting `l` windows later. Reference windows are pooled over
    admissible starting points to use the whole panel.
    """
    n, T = ev.shape
    cs = np.concatenate([np.zeros((n, 1)), np.cumsum(ev, axis=1)], axis=1)

    def count(start):
        return cs[:, start + window] - cs[:, start]

    out = []
    for lag in range(1, max_lag + 1):
        num, den, cnt_all, cnt_ref = 0.0, 0.0, 0.0, 0.0
        for s in range(0, T - (lag + 1) * window + 1, window):
            n0 = count(s)
            nl = count(s + lag * window)
            sel = n0 >= 1
            num += nl[sel].sum()
            cnt_ref += sel.sum()
            den += nl.sum()
            cnt_all += n
        out.append((num / max(cnt_ref, 1)) / (den / cnt_all))
    return np.array(out)


def flag_boost_decomposition(rvr):
    """RVR(l) = flag + boost(l); the long-lag plateau estimates the flag component."""
    tail = rvr[-max(3, len(rvr) // 4):]
    flag = float(np.mean(tail))
    boost_short = float(rvr[0] - flag)
    return flag, boost_short


# --------------------------------------------------------------------------- timing
def warning_value(t0, h0, b, delta, eff, w):
    """Expected events averted by a warning of efficacy `eff` lasting `w` weeks,
    delivered t0 weeks after a first victimisation, hazard h0 + b exp(-delta t)."""
    return eff * (h0 * w + (b / delta) * np.exp(-delta * t0) * (1 - np.exp(-delta * w)))


# --------------------------------------------------------------------------- checks
def run_checks(seed=20261116):
    rng = np.random.default_rng(seed)
    res = {}
    # P1: sign of dU/dc equals sign of (c* - c) on a dense grid
    ok = 0
    tot = 0
    worst = 0.0
    for _ in range(20000):
        d = rng.uniform(0.2, 4.0)
        pi = rng.uniform(0.01, 0.6)
        L = np.exp(rng.uniform(np.log(1), np.log(1e4)))
        B = np.exp(rng.uniform(np.log(1), np.log(1e3)))
        c = rng.uniform(-3, 3)
        cs = c_star(d, pi, L, B)
        g = dU_dc(c, d, pi, L, B)
        if abs(c - cs) < 1e-6:
            continue
        tot += 1
        ok += (np.sign(g) == np.sign(cs - c))
    res["P1_sign_agreement"] = ok / tot
    # P1 finite shift: vigilance hurts whenever c >= c*
    neg = 0
    cnt = 0
    for _ in range(20000):
        d = rng.uniform(0.2, 4.0)
        pi = rng.uniform(0.01, 0.6)
        L = np.exp(rng.uniform(0, np.log(1e4)))
        B = np.exp(rng.uniform(0, np.log(1e3)))
        cs = c_star(d, pi, L, B)
        c = cs + rng.uniform(0, 2)
        dl = rng.uniform(0.01, 1.0)
        u0, u1 = payoff(c, d, pi, L, B), payoff(c + dl, d, pi, L, B)
        if abs(u1 - u0) <= 1e-12 * max(1.0, abs(u0)):
            continue  # numerically flat tail (both rates saturated)
        cnt += 1
        neg += u1 < u0
    res["P1_overvigilant_harm_share"] = neg / cnt
    # P2: dU/dd > 0 and both m and f fall in d
    pos = 0
    mono = 0
    n2 = 20000
    for _ in range(n2):
        d = rng.uniform(0.2, 4.0)
        pi = rng.uniform(0.01, 0.6)
        L = np.exp(rng.uniform(0, np.log(1e4)))
        B = np.exp(rng.uniform(0, np.log(1e3)))
        c = rng.uniform(-3, 3)
        pos += dU_dd(c, d, pi, L, B) > 0
        mono += (miss(c, d + 0.1) < miss(c, d)) and (false_alarm(c, d + 0.1) < false_alarm(c, d))
    res["P2_dUdd_positive_share"] = pos / n2
    res["P2_m_and_f_fall_share"] = mono / n2
    # P2 corollary: |dm/dd| maximised at c = -d/2
    d0 = 2.0
    cg = np.linspace(-3, 3, 6001)
    dm = 0.5 * phi(cg + d0 / 2)
    res["P2_argmax_c"] = float(cg[np.argmax(dm)])
    res["P2_argmax_theory"] = -d0 / 2
    # SDT round trip
    d_true, c_true = 1.7, 0.3
    d_hat, c_hat = rates_to_sdt(miss(c_true, d_true), act_legit(c_true, d_true))
    res["SDT_roundtrip_err"] = float(abs(d_hat - d_true) + abs(c_hat - c_true))
    # worked example used in the introduction (hypothetical numbers)
    d_b, c_b = rates_to_sdt(0.30, 0.90)
    d_a, c_a = rates_to_sdt(0.20, 0.75)
    res["example"] = {"before": [float(d_b), float(c_b)], "after": [float(d_a), float(c_a)]}
    # P3: flag-only gives flat RVR(l); boost gives decaying RVR(l)
    n, T, win = 60000, 208, 8
    flag = simulate_repeat_panel(n, T, 0.0015, 1.0, 0.0, 0.0, rng)
    boost = simulate_repeat_panel(n, T, 0.0015, 0.0, 0.05, 0.15, rng)
    both = simulate_repeat_panel(n, T, 0.0015, 1.0, 0.05, 0.15, rng)
    r_flag = rvr_by_lag(flag, win, 20)
    r_boost = rvr_by_lag(boost, win, 20)
    r_both = rvr_by_lag(both, win, 20)
    res["P3"] = {"rvr_flag": r_flag.tolist(), "rvr_boost": r_boost.tolist(),
                 "rvr_both": r_both.tolist(), "window_weeks": win,
                 "flag_slope": float(np.polyfit(np.arange(20), r_flag, 1)[0]),
                 "boost_first_last": [float(r_boost[0]), float(r_boost[-1])],
                 "decomp_both": flag_boost_decomposition(r_both),
                 "theory_flag_level_gamma_k1": None}
    # theory for gamma frailty, k=1: E[eta | N0>=1]/E[eta] with rate lam = base*window
    # (flag-only process, so the gamma-Poisson algebra applies exactly)
    lam = 0.0015 * win
    k = 1.0
    # E[eta 1{N0>=1}] / P(N0>=1); eta~Gamma(k,1/k)
    p0 = (k / (k + lam)) ** k
    e_eta_n0zero = (k / (k + lam)) ** (k + 1)  # E[eta e^{-lam eta}]
    res["P3"]["theory_flag_level_gamma_k1"] = float((1 - e_eta_n0zero) / (1 - p0))
    # P5: value of a warning decreasing in delivery delay
    t = np.linspace(0, 52, 521)
    v = warning_value(t, 0.001, 0.02, 0.15, 0.4, 8)
    res["P5_monotone_decreasing"] = bool(np.all(np.diff(v) < 0))
    res["P5_halflife_weeks"] = float(np.log(2) / 0.15)
    return res


if __name__ == "__main__":
    import json
    import os
    out = run_checks()
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    with open(os.path.join(root, "results", "theory_checks.json"), "w") as f:
        json.dump(out, f, indent=1)
    summary = {k: v for k, v in out.items() if k != "P3"}
    summary["P3_flag_slope"] = out["P3"]["flag_slope"]
    summary["P3_boost_first_last"] = out["P3"]["boost_first_last"]
    summary["P3_decomp_both"] = out["P3"]["decomp_both"]
    summary["P3_flag_rvr_mean"] = float(np.mean(out["P3"]["rvr_flag"]))
    summary["P3_theory_flag"] = out["P3"]["theory_flag_level_gamma_k1"]
    print(json.dumps(summary, indent=1))
