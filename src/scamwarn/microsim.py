"""Calibrated microsimulation of scam exposure, susceptibility, warnings and
repeat victimisation for Thai adults.

What is real and what is assumed
--------------------------------
* Thai adult age structure: UN WPP 2024 (2023 estimates) -- real.
* Age gradients of (i) reports per capita, (ii) share of reports with a loss and
  (iii) loss per loss-report: ACCC Scamwatch 2020-2025 -- real, but Australian;
  transporting them to Thailand is an assumption.
* Levels (incidence, mean loss, reporting ratio, completion probability,
  benefit of legitimate messages, policy effect sizes, costs): assumptions,
  listed in ASSUMPTIONS with ranges and varied in the sensitivity analysis.
* SDT decomposition of susceptibility into discernment d and criterion c is
  not identified by complaint data; three observationally equivalent
  scenarios (S1, S2, S3) bracket it.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

from .data import AGE_BOUNDS, PROC, ROOT
from .sdt import Phi, z

RES = os.path.join(ROOT, "results")
AGES = list(AGE_BOUNDS.keys())

ASSUMPTIONS = {
    # name: (central, low, high, description)
    "incidence": (0.04, 0.0065, 0.10, "annual scam-loss events per adult (Thailand); range from "
                  "police cases per adult (2025) to GASA share who lost money"),
    "mean_loss": (66239.0, 30000.0, 100000.0, "mean loss per event, THB; central = police damage "
                  "/ cases, 2025"),
    "q": (0.35, 0.20, 0.50, "P(loss | complied with a scam approach)"),
    "r": (8.0, 4.0, 16.0, "reporting ratio, victims vs non-victim encounters"),
    "legit_ref": (0.90, 0.80, 0.95, "P(act | legit) in reference age group 35-44"),
    "B": (100.0, 30.0, 300.0, "value of acting on a legitimate message, THB"),
    "nu": (3.0, 1.0, 6.0, "legitimate actionable messages per week"),
    "sigma_d": (0.25, 0.10, 0.40, "within-age dispersion of log d"),
    "sigma_c": (0.35, 0.15, 0.60, "within-age dispersion of c"),
    "frailty_k": (1.5, 0.75, 3.0, "gamma shape of exposure frailty"),
    "dc_V": (0.30, 0.10, 0.50, "criterion shift from a vigilance warning"),
    "dd_T": (0.40, 0.15, 0.70, "discernment gain from training"),
    "jit": (0.30, 0.10, 0.50, "reduction in completion from transfer-time friction"),
    "jit_cost": (2.0, 0.5, 5.0, "friction cost per legitimate transfer, THB"),
    "boost": (0.30, 0.0, 1.0, "extra scam approaches per week right after an event"),
    "boost_decay": (0.15, 0.05, 0.40, "weekly decay rate of the boost"),
    "learn_d": (0.20, 0.0, 0.5, "post-victimisation gain in d"),
    "learn_c": (0.20, 0.0, 0.5, "post-victimisation shift in c"),
    "cost_V": (5.0, 1.0, 20.0, "cost per vigilance warning delivered, THB"),
    "cost_T": (60.0, 20.0, 150.0, "cost per training delivered, THB"),
    "cost_R": (300.0, 100.0, 800.0, "cost per rapid post-victim contact, THB"),
}
CENTRAL = {k: v[0] for k, v in ASSUMPTIONS.items()}
# robustness: the previous, Australia-only calibration (no Thai data)
CENTRAL_AU = dict(CENTRAL, mean_loss=30000.0)
SCENARIOS = {  # c = c_ref - wc*theta ; d = d_ref - wd*theta (theta raises susceptibility)
    "S1": {"wc": 0.0, "wd": 2.0, "label": "Discernment gradient"},
    "S2": {"wc": 1.0, "wd": 0.0, "label": "Vigilance gradient"},
    "S3": {"wc": 0.5, "wd": 1.0, "label": "Mixed"},
}
V_HALFLIFE, V_CYCLE = 6.0, 13      # weeks
T_HALFLIFE, T_CYCLE = 26.0, 52


def mean_decay(halflife, cycle):
    t = np.arange(cycle)
    return float(np.mean(np.exp(-np.log(2) * t / halflife)))


# --------------------------------------------------------------------------- targets
def au_targets(p=CENTRAL, thai=True) -> pd.DataFrame:
    au = pd.read_csv(os.path.join(RES, "au_decomposition.csv"), index_col=0)
    t = pd.DataFrame(index=AGES)
    t["share"] = au["share"]
    t["reports_pc"] = au["reports_pc"]
    t["sev_rel"] = np.exp(au["log_rel_severity"])
    # decision-stage susceptibility m_a implied by the report mix
    s, q, r = t["share"], p["q"], p["r"]
    t["m"] = s / (q * (r * (1 - s) + s))
    t["expo_rel"] = t.reports_pc / (r * q * t.m + 1 - q * t.m)
    if thai:
        # Thai adjustment: exposure scales with the Thai internet-use share by age
        # (NSO ICT survey 2024 Q3); assumes near-universal use at all ages in Australia
        from .thai import internet_by_group
        t["internet_th"] = internet_by_group().reindex(AGES)
        t["expo_rel"] = t.expo_rel * t.internet_th
    t["expo_rel"] /= t.expo_rel.mean()
    return t


# --------------------------------------------------------------------------- population
def thai_population(n, rng) -> pd.DataFrame:
    w = pd.read_csv(os.path.join(PROC, "wpp2024_th_au_2023.csv"))
    w = w[(w.country_code == 764) & (w.age >= 18)]
    pr = w["pop"].values / w["pop"].sum()
    age = rng.choice(w.age.values, size=n, p=pr) + rng.random(n)
    fem_share = np.interp(age.astype(int), w.age.values, (w.popF / w["pop"]).values)
    pop = pd.DataFrame({"age": age})
    pop["female"] = (rng.random(n) < fem_share).astype(int)
    pop["age_group"] = pd.cut(age, [17.9, 24.99, 34.99, 44.99, 54.99, 64.99, 200], labels=AGES)
    az = (age - age.mean()) / age.std()
    e = rng.standard_normal((n, 7))
    pop["edu_z"] = -0.45 * az + np.sqrt(1 - 0.45 ** 2) * e[:, 0]
    pop["digital_z"] = -0.50 * az + 0.30 * pop.edu_z + 0.80 * e[:, 1]
    pop["finlit_z"] = 0.40 * pop.edu_z + 0.92 * e[:, 2]
    pop["crt_z"] = 0.45 * pop.edu_z + 0.89 * e[:, 3]
    pop["trust_z"] = 0.20 * az + 0.98 * e[:, 4]
    pop["lonely_z"] = 0.25 * az + 0.97 * e[:, 5]
    pop["urban"] = (rng.random(n) < 0.53).astype(int)
    for c in ["digital_z", "finlit_z", "crt_z", "trust_z", "lonely_z"]:
        pop[c] = (pop[c] - pop[c].mean()) / pop[c].std()
    # latent indices for SDT dispersion (unit variance)
    ud = 0.45 * pop.digital_z + 0.30 * pop.crt_z + 0.25 * pop.finlit_z + 0.70 * e[:, 6]
    pop["u_d"] = (ud - ud.mean()) / ud.std()
    uc = -0.45 * pop.trust_z - 0.30 * pop.lonely_z + 0.84 * rng.standard_normal(n)
    pop["u_c"] = (uc - uc.mean()) / uc.std()
    # make the SDT dispersion indices orthogonal to age group, so that age
    # gradients in d and c come only from the scenario (S1/S2/S3)
    for col in ["u_d", "u_c"]:
        pop[col] = pop[col] - pop.groupby("age_group", observed=True)[col].transform("mean")
        pop[col] = pop[col] / pop[col].std()
    pop["frailty_u"] = rng.random(n)
    pop["loss_u"] = rng.standard_normal(n)
    return pop


# --------------------------------------------------------------------------- calibration
def calibrate(pop, scenario, p=CENTRAL, targets=None, thai=True):
    """Assign d_i, c_i, lambda_i, L_i so that age-group means match targets."""
    t = au_targets(p, thai=thai) if targets is None else targets
    sc = SCENARIOS[scenario]
    pop = pop.copy()
    ref = "35-44"
    # reference anchors: mean m_ref and P(act|legit)_ref
    m_ref = t.loc[ref, "m"]
    zl, zs = z(p["legit_ref"]), z(m_ref)
    d_ref0, c_ref0 = zl - zs, -(zl + zs) / 2
    sd, scc = p["sigma_d"], p["sigma_c"]

    def mean_miss(idx, theta):
        d = np.maximum(d_ref0 - sc["wd"] * theta, 0.05) * np.exp(sd * pop.u_d.values[idx]
                                                               - sd ** 2 / 2)
        c = c_ref0 - sc["wc"] * theta + scc * pop.u_c.values[idx]
        return float(np.mean(Phi(-c - d / 2))), d, c

    d_all = np.zeros(len(pop))
    c_all = np.zeros(len(pop))
    thetas = {}
    for a in AGES:
        idx = np.where(pop.age_group.values == a)[0]
        f = lambda th: mean_miss(idx, th)[0] - t.loc[a, "m"]
        th = brentq(f, -4, 4)
        _, d, c = mean_miss(idx, th)
        d_all[idx], c_all[idx] = d, c
        thetas[a] = th
    pop["d"], pop["c"] = d_all, c_all
    pop["m"] = Phi(-pop.c - pop.d / 2)
    pop["act_legit"] = Phi(pop.d / 2 - pop.c)
    # exposure: lambda_a proportional to expo_rel, level fixed by incidence
    k = p["frailty_k"]
    from scipy.stats import gamma
    eta = gamma.ppf(pop.frailty_u.clip(1e-9, 1 - 1e-9), a=k, scale=1 / k)
    pop["eta"] = eta
    rel = pop.age_group.map(t.expo_rel).astype(float).values
    base = rel * eta
    ev_per_unit = 52 * base * pop.m.values * p["q"]
    lam0 = p["incidence"] / ev_per_unit.mean()
    pop["lam"] = lam0 * base                       # scam approaches per week
    # loss severity: lognormal around age-relative means, scaled to the mean loss
    sev = pop.age_group.map(t.sev_rel).astype(float).values
    sig = 1.2
    L = sev * np.exp(sig * pop.loss_u.values - sig ** 2 / 2)
    w = pop.lam.values * pop.m.values
    pop["L"] = L * p["mean_loss"] / (np.sum(w * L) / np.sum(w))
    pop.attrs["thetas"] = thetas
    pop.attrs["lam0"] = lam0
    pop.attrs["anchors"] = (d_ref0, c_ref0)
    return pop


# --------------------------------------------------------------------------- analytic engine
def annual_outcomes(pop, p=CENTRAL, dc=0.0, dd=0.0, jit=0.0):
    """Expected annual outcomes per agent in steady state (no boost dynamics)."""
    d = pop.d.values + dd
    c = pop.c.values + dc
    m = Phi(-c - d / 2)
    al = Phi(d / 2 - c)
    q = p["q"] * (1 - jit)
    loss = 52 * pop.lam.values * m * q * pop.L.values
    benefit = 52 * p["nu"] * p["B"] * al
    fric = 52 * p["nu"] * 0.5 * p["jit_cost"] * (jit > 0)
    return {"loss": loss, "benefit": benefit, "friction": fric * np.ones(len(pop)),
            "events": 52 * pop.lam.values * m * q, "act_legit": al, "miss": m}


def policy_gains(pop, p=CENTRAL):
    """Per-agent annual welfare gains (THB) of each instrument, net of cost."""
    base = annual_outcomes(pop, p)
    fV = mean_decay(V_HALFLIFE, V_CYCLE)
    fT = mean_decay(T_HALFLIFE, T_CYCLE)
    V = annual_outcomes(pop, p, dc=p["dc_V"] * fV)
    T = annual_outcomes(pop, p, dd=p["dd_T"] * fT)
    J = annual_outcomes(pop, p, jit=p["jit"])
    costV = p["cost_V"] * 52 / V_CYCLE
    costT = p["cost_T"] * 52 / T_CYCLE

    def parts(o, cost):
        averted = base["loss"] - o["loss"]
        fa_cost = base["benefit"] - o["benefit"] + o["friction"]
        return averted, fa_cost, averted - fa_cost - cost

    out = {}
    for name, o, cost in [("V", V, costV), ("T", T, costT), ("J", J, 0.0)]:
        a, f, g = parts(o, cost)
        out[name] = {"averted": a, "fa_cost": f, "net": g, "cost": cost}
    out["base"] = base
    return out


TARGET_SHARE = 0.20


def evaluate_policies(pop, p=CENTRAL) -> pd.DataFrame:
    g = policy_gains(pop, p)
    n = len(pop)
    rows = []

    def add(name, mask_V, mask_T, jit=False, family=""):
        av = g["V"]["averted"] * mask_V + g["T"]["averted"] * mask_T
        fa = g["V"]["fa_cost"] * mask_V + g["T"]["fa_cost"] * mask_T
        cost = g["V"]["cost"] * mask_V + g["T"]["cost"] * mask_T
        if jit:
            av = av + g["J"]["averted"]
            fa = fa + g["J"]["fa_cost"]
        rows.append({"policy": name, "family": family, "coverage": float(np.mean(
            np.maximum(mask_V, mask_T))), "averted": float(av.mean()),
            "fa_cost": float(fa.mean()), "cost": float(cost.mean()),
            "net": float((av - fa - cost).mean())})

    one = np.ones(n)
    zero = np.zeros(n)
    add("Universal vigilance", one, zero, family="universal")
    add("Universal training", zero, one, family="universal")
    add("Transfer-time friction", zero, zero, jit=True, family="universal")
    k = int(TARGET_SHARE * n)
    old = np.zeros(n)
    old[np.argsort(-pop.age.values)[:k]] = 1
    risk = np.zeros(n)
    risk[np.argsort(-g["base"]["loss"])[:k]] = 1
    add("Oldest 20%: vigilance", old, zero, family="age")
    add("Oldest 20%: training", zero, old, family="age")
    add("Highest-risk 20%: vigilance", risk, zero, family="risk")
    add("Highest-risk 20%: training", zero, risk, family="risk")
    best = np.maximum(g["V"]["net"], g["T"]["net"])
    top = np.zeros(n)
    top[np.argsort(-best)[:k]] = 1
    useV = (g["V"]["net"] >= g["T"]["net"]).astype(float)
    add("Oracle CATE 20%", top * useV, top * (1 - useV), family="cate")
    pos = (best > 0).astype(float)
    add("Oracle CATE, all with gain > 0", pos * useV, pos * (1 - useV), family="cate")
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- stochastic engine
def simulate_panel(pop, p=CENTRAL, weeks=156, burn_in=52, seed=1, rapid=False, rng=None):
    """Weekly simulation with boost (repeat targeting) and post-victim learning.
    If rapid=True, every victim receives training + warning in the week after an
    event (rapid post-victim contact). Returns event matrix and summary."""
    rng = np.random.default_rng(seed) if rng is None else rng
    n = len(pop)
    d = pop.d.values.copy()
    c = pop.c.values.copy()
    lam = pop.lam.values
    L = pop.L.values
    q = p["q"]
    a = np.exp(-p["boost_decay"])
    excite = np.zeros(n)
    rapid_V = np.zeros(n)   # remaining warning effect (decays)
    rapid_T = np.zeros(n)
    fV = np.exp(-np.log(2) / V_HALFLIFE)
    fT = np.exp(-np.log(2) / T_HALFLIFE)
    ev = np.zeros((n, weeks), dtype=np.int8)
    loss = np.zeros(n)
    n_contacts = 0
    for t in range(weeks + burn_in):
        rate = lam + p["boost"] * excite           # boost: extra approaches after an event
        k = rng.poisson(rate)
        has = k > 0
        e = np.zeros(n, dtype=bool)
        if has.any():
            idx = np.where(has)[0]
            m = Phi(-(c[idx] + rapid_V[idx]) - (d[idx] + rapid_T[idx]) / 2)
            p_loss = 1 - (1 - m * q) ** k[idx]
            e[idx] = rng.random(len(idx)) < p_loss
        if t >= burn_in:
            ev[:, t - burn_in] = e
            loss[e] += L[e]
        # learning after an event
        d[e] += p["learn_d"]
        c[e] += p["learn_c"]
        excite = a * (excite + e)
        rapid_V *= fV
        rapid_T *= fT
        if rapid and t >= burn_in:
            rapid_V[e] = p["dc_V"]
            rapid_T[e] = p["dd_T"]
            n_contacts += int(e.sum())
    return ev, loss, n_contacts


def repeat_stats(ev):
    cnt = ev.sum(axis=1)
    victims = cnt >= 1
    rep = cnt >= 2
    return {"victim_share": float(victims.mean()),
            "repeat_share_of_victims": float(rep.sum() / max(victims.sum(), 1)),
            "events_by_repeat_victims_share": float(cnt[rep].sum() / max(cnt.sum(), 1)),
            "events_per_adult_year": float(cnt.mean() / (ev.shape[1] / 52))}


def simulated_report_moments(pop, p=CENTRAL, rng=None, weeks=52):
    """Simulate approaches, losses and reports to check the calibration."""
    rng = np.random.default_rng(7) if rng is None else rng
    k = rng.poisson(pop.lam.values * weeks)
    m = pop.m.values
    loss_events = rng.binomial(k, m * p["q"])
    nonloss = k - loss_events
    rho_A = 0.05
    rep_loss = rng.binomial(loss_events, min(rho_A * p["r"], 1))
    rep_non = rng.binomial(nonloss, rho_A)
    df = pd.DataFrame({"age_group": pop.age_group.values, "rep_loss": rep_loss,
                       "rep_non": rep_non, "loss": loss_events * pop.L.values})
    g = df.groupby("age_group", observed=True)
    out = pd.DataFrame({"share": g.rep_loss.sum() / (g.rep_loss.sum() + g.rep_non.sum()),
                        "reports_pc": (g.rep_loss.sum() + g.rep_non.sum()) / g.size()})
    out["reports_pc_rel"] = out.reports_pc / out.reports_pc.mean()
    sev = g.loss.sum() / np.maximum(g.apply(lambda x: (x.loss > 0).sum()), 1)
    out["sev_rel"] = sev / (df.loss.sum() / max((df.loss > 0).sum(), 1))
    return out.reindex(AGES)


def thai_validation(pop, p=CENTRAL):
    """Model-implied moments compared with Thai data (out of sample)."""
    from .thai import thai_facts
    f = thai_facts()
    ev = 52 * pop.lam.values * pop.m.values * p["q"]
    a = pop.age.values
    return {"share_events_31_40_model": float(ev[(a >= 31) & (a < 41)].sum() / ev.sum()),
            "share_events_31_40_police": f["police_share_31_40"],
            "share_pop_31_40": float(np.mean((a >= 31) & (a < 41))),
            "implied_police_reporting_rate": float(
                f["police_cases_2025"] / 58.45e6 / p["incidence"]),
            "share_events_60plus_model": float(ev[a >= 60].sum() / ev.sum()),
            "share_pop_60plus": float(np.mean(a >= 60))}


def run(n=150_000, seed=20261116, calib="th") -> dict:
    os.makedirs(RES, exist_ok=True)
    thai = calib == "th"
    P = CENTRAL if thai else CENTRAL_AU
    sfx = "" if thai else "_au"
    rng = np.random.default_rng(seed)
    pop0 = thai_population(n, rng)
    t = au_targets(P, thai=thai)
    res = {"targets": t.round(5).to_dict(), "assumptions": ASSUMPTIONS, "scenarios": {}}
    pol_all = []
    for s in ["S1", "S2", "S3"]:
        pop = calibrate(pop0, s, p=P, thai=thai)
        # calibration check: simulated reports vs targets
        sim = simulated_report_moments(pop, p=P, rng=np.random.default_rng(seed + 1))
        rq = P["r"] * P["q"]
        tgt = t.expo_rel * (rq * t.m + 1 - P["q"] * t.m)
        tgt_rep = tgt / tgt.mean()
        chk = pd.DataFrame({"share_target": t.share, "share_sim": sim.share,
                            "rep_target": tgt_rep, "rep_sim": sim.reports_pc_rel,
                            "sev_target": t.sev_rel / (t.sev_rel.mean()),
                            "sev_sim": sim.sev_rel / sim.sev_rel.mean()})
        chk.to_csv(os.path.join(RES, f"calib_check_{s}{sfx}.csv"))
        byage = pop.groupby("age_group", observed=True).agg(
            d=("d", "mean"), c=("c", "mean"), m=("m", "mean"), act_legit=("act_legit", "mean"),
            lam=("lam", "mean"))
        base = annual_outcomes(pop)
        pop["loss_y"] = base["loss"]
        byage["loss_pc"] = pop.groupby("age_group", observed=True).loss_y.mean()
        byage.to_csv(os.path.join(RES, f"sdt_by_age_{s}{sfx}.csv"))
        pol = evaluate_policies(pop, p=P)
        pol["scenario"] = s
        pol_all.append(pol)
        g = policy_gains(pop, p=P)
        share_neg_V = float(np.mean(g["V"]["net"] < 0))
        share_overvig = float(np.mean(pop.c.values > np.log(
            (pop.lam / (pop.lam + P["nu"])) * pop.L * P["q"]
            / ((1 - pop.lam / (pop.lam + P["nu"])) * P["B"])) / pop.d.values))
        # rank correlation between baseline risk and gains
        from scipy.stats import spearmanr
        rho_V = spearmanr(base["loss"], g["V"]["net"]).statistic
        rho_T = spearmanr(base["loss"], g["T"]["net"]).statistic
        res["scenarios"][s] = {
            "thetas": pop.attrs["thetas"], "lam0": pop.attrs["lam0"],
            "anchors": pop.attrs["anchors"], "share_V_negative": share_neg_V,
            "share_overvigilant": share_overvig, "rho_risk_gainV": float(rho_V),
            "rho_risk_gainT": float(rho_T),
            "mean_loss_pc": float(base["loss"].mean()),
            "calib_max_abs_err_share": float((chk.share_sim - chk.share_target).abs().max()),
            "calib_max_abs_err_rep": float((chk.rep_sim - chk.rep_target).abs().max())}
    pol = pd.concat(pol_all)
    pol.to_csv(os.path.join(RES, f"policies{sfx}.csv"), index=False)
    if not thai:
        with open(os.path.join(RES, "microsim_au.json"), "w") as f:
            json.dump(res, f, indent=1, default=float)
        return res
    # stochastic engine (S3): repeat victimisation, flag vs boost, rapid contact
    pop = calibrate(pop0, "S3")
    res["validation"] = thai_validation(pop)
    sub = pop.sample(100_000, random_state=1).reset_index(drop=True)
    from .sdt import flag_boost_decomposition, rvr_by_lag
    ev, loss, _ = simulate_panel(sub, seed=11)
    rv = rvr_by_lag(ev, 4, 30)
    ev_r, loss_r, ncont = simulate_panel(sub, seed=11, rapid=True)
    p_nb = dict(CENTRAL, boost=0.0)
    ev_nb, _, _ = simulate_panel(sub, p=p_nb, seed=11)
    rv_nb = rvr_by_lag(ev_nb, 4, 30)
    st, st_r, st_nb = repeat_stats(ev), repeat_stats(ev_r), repeat_stats(ev_nb)
    years = ev.shape[1] / 52
    res["repeat"] = {
        "rvr": rv.tolist(), "rvr_no_boost": rv_nb.tolist(), "window_weeks": 4,
        "decomp": flag_boost_decomposition(rv), "decomp_no_boost": flag_boost_decomposition(rv_nb),
        "stats": st, "stats_rapid": st_r, "stats_no_boost": st_nb,
        "rapid_loss_averted_pc_year": float((loss.sum() - loss_r.sum()) / len(sub) / years),
        "rapid_cost_pc_year": float(ncont * CENTRAL["cost_R"] / len(sub) / years),
        "rapid_events_cut": float(1 - ev_r.sum() / ev.sum()),
        "loss_pc_year": float(loss.sum() / len(sub) / years)}
    # high-repeat scenario: top of the boost range and strong frailty heterogeneity
    p_hr = dict(CENTRAL, boost=ASSUMPTIONS["boost"][2], frailty_k=0.5)
    pop_hr = calibrate(pop0, "S3", p=p_hr).sample(100_000, random_state=1).reset_index(drop=True)
    ev_hr, loss_hr, _ = simulate_panel(pop_hr, p=p_hr, seed=11)
    ev_hr_r, loss_hr_r, nc_hr = simulate_panel(pop_hr, p=p_hr, seed=11, rapid=True)
    res["repeat"]["stats_high_repeat"] = repeat_stats(ev_hr)
    res["repeat"]["stats_high_repeat_rapid"] = repeat_stats(ev_hr_r)
    res["repeat"]["high_repeat_rapid_averted_pc_year"] = float(
        (loss_hr.sum() - loss_hr_r.sum()) / len(pop_hr) / years)
    res["repeat"]["high_repeat_rapid_cost_pc_year"] = float(
        nc_hr * CENTRAL["cost_R"] / len(pop_hr) / years)
    with open(os.path.join(RES, "microsim.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    return res


if __name__ == "__main__":
    run(calib="au")
    r = run()
    for s, v in r["scenarios"].items():
        print(s, {k: (round(x, 4) if isinstance(x, float) else x) for k, x in v.items()
                  if k not in ("thetas",)})
    print(pd.read_csv(os.path.join(RES, "policies.csv")).round(1).to_string())
    print(json.dumps({k: v for k, v in r["repeat"].items() if not k.startswith("rvr")},
                     indent=1, default=float))
    for s in SCENARIOS:
        print(s, pd.read_csv(os.path.join(RES, f"sdt_by_age_{s}.csv"), index_col=0).round(3))
