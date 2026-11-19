"""Pre-registered experiment design: randomisation, a simulated data-generating
process (DGP) drawn from the calibrated microsimulation, and the exact
pre-specified analysis code. Every number produced here is SIMULATED.
"""
from __future__ import annotations

import json
import warnings
warnings.filterwarnings("ignore")
import os

import numpy as np
import pandas as pd

from . import microsim as ms
from .sdt import rates_to_sdt

RES = ms.RES
COVARS = ["age", "female", "edu_z", "digital_z", "finlit_z", "crt_z", "trust_z", "lonely_z",
          "urban", "prior_victim"]
BLOCKS = {"baseline": (4, 4), "test": (8, 8), "followup": (8, 8)}   # (scam, legit)
TRUTH = {"V_c": 0.30, "V_c_trust": 0.12, "T_d": 0.45, "T_d_digital": -0.20,
         "T_d_age": -0.10, "T_d_crt": 0.08, "J_c": 0.20, "decay_V": 0.35, "decay_T": 0.60,
         "attrition": 0.25}


def message_bank(rng, n_per_block=None):
    n_per_block = BLOCKS if n_per_block is None else n_per_block
    rows = []
    j = 0
    for blk, (ns, nl) in n_per_block.items():
        for typ, k in [("scam", ns), ("legit", nl)]:
            for i in range(k):
                rows.append({"msg": j, "block": blk, "type": typ, "transfer": int(i % 2 == 0),
                             "difficulty": rng.normal(0, 0.35)})
                j += 1
    return pd.DataFrame(rows)


def sample_participants(pop, n, rng, oversample_60=1.5):
    w = np.where(pop.age.values >= 60, oversample_60, 1.0)
    idx = rng.choice(len(pop), size=n, replace=False, p=w / w.sum())
    s = pop.iloc[idx].reset_index(drop=True).copy()
    s["design_w"] = 1.0 / np.where(s.age.values >= 60, oversample_60, 1.0)
    s["design_w"] /= s.design_w.mean()
    # prior victimisation (past three years), from each person's simulated risk
    p_prior = 1 - np.exp(-3 * 52 * s.lam.values * s.m.values * ms.CENTRAL["q"])
    s["prior_victim"] = (rng.random(n) < p_prior).astype(int)
    return s


def randomise(s, rng):
    """Complete randomisation to the 2x2 factorial within strata (age group x urban)."""
    s = s.copy()
    s["stratum"] = s.age_group.astype(str) + "|" + s.urban.astype(str)
    arm = np.empty(len(s), dtype=int)
    for _, g in s.groupby("stratum").groups.items():
        g = np.array(list(g))
        a = np.resize(np.arange(4), len(g))
        rng.shuffle(a)
        arm[g] = a
    s["arm"] = arm
    s["V"] = (arm // 2).astype(int)
    s["T"] = (arm % 2).astype(int)
    return s


def true_effects(s, truth=TRUTH):
    az = (s.age.values - 45.0) / 15.0
    dc = np.maximum(truth["V_c"] + truth["V_c_trust"] * s.trust_z.values, 0.05)
    dd = np.maximum(truth["T_d"] + truth["T_d_digital"] * s.digital_z.values
                    + truth["T_d_age"] * az + truth["T_d_crt"] * s.crt_z.values, 0.05)
    return dc, dd


def respond(s, msgs, rng, truth=TRUTH):
    """Simulate act/no-act decisions for every participant x message."""
    dc, dd = true_effects(s, truth)
    n = len(s)
    out = {}
    jit = rng.random((n, len(msgs))) < 0.5            # within-person JIT randomisation
    for blk in BLOCKS:
        mb = msgs[msgs.block == blk]
        post = blk != "baseline"
        fv = 1.0 if blk == "test" else truth["decay_V"]
        ft = 1.0 if blk == "test" else truth["decay_T"]
        d = s.d.values[:, None] + (post * ft * dd * s["T"].values)[:, None]
        c = s.c.values[:, None] + (post * fv * dc * s["V"].values)[:, None]
        isscam = (mb.type.values == "scam")[None, :]
        mu = np.where(isscam, -d / 2 + mb.difficulty.values[None, :],
                      d / 2 - mb.difficulty.values[None, :])
        jj = jit[:, mb.msg.values] & (mb.transfer.values[None, :] == 1) & post
        x = mu + rng.standard_normal((n, len(mb)))
        act = x > c + truth["J_c"] * jj
        out[blk] = {"act": act, "isscam": np.repeat(isscam, n, 0), "jit": jj,
                    "transfer": np.repeat((mb.transfer.values == 1)[None, :], n, 0)}
    return out


def person_outcomes(s, resp, rng, truth=TRUTH):
    s = s.copy()
    for blk, (ns, nl) in BLOCKS.items():
        r = resp[blk]
        a_s = (r["act"] & r["isscam"]).sum(1) / ns
        a_l = (r["act"] & ~r["isscam"]).sum(1) / nl
        d, c = rates_to_sdt(a_s, a_l, ns, nl)
        s[f"{blk}_act_scam"], s[f"{blk}_act_legit"] = a_s, a_l
        s[f"{blk}_dprime"], s[f"{blk}_crit"] = d, c
    # attrition at follow-up: higher for the young, slightly lower with training
    az = (s.age.values - 45) / 15
    lo = np.log(truth["attrition"] / (1 - truth["attrition"])) - 0.30 * az - 0.15 * s["T"].values
    s["attrit"] = (rng.random(len(s)) < 1 / (1 + np.exp(-lo))).astype(int)
    for k in ["act_scam", "act_legit", "dprime", "crit"]:
        s.loc[s.attrit == 1, f"followup_{k}"] = np.nan
    return s


def simulate_experiment(n=4000, seed=0, scenario="S3", truth=TRUTH, pop=None):
    rng = np.random.default_rng(seed)
    if pop is None:
        pop = ms.calibrate(ms.thai_population(max(60_000, 4 * n), rng), scenario, p=ms.CENTRAL_AU, thai=False)
    s = sample_participants(pop, n, rng)
    s = randomise(s, rng)
    msgs = message_bank(np.random.default_rng(12345))
    resp = respond(s, msgs, rng, truth)
    s = person_outcomes(s, resp, rng, truth)
    dc, dd = true_effects(s, truth)
    s["tau_c_true"], s["tau_d_true"] = dc, dd
    return s, resp


# --------------------------------------------------------------------------- analysis
def _ols(y, X, cluster=None):
    XtX = np.linalg.pinv(X.T @ X)
    b = XtX @ X.T @ y
    e = y - X @ b
    n, k = X.shape
    meat = (X * e[:, None]).T @ (X * e[:, None]) * n / (n - k)  # HC1
    V = XtX @ meat @ XtX
    return b, np.sqrt(np.diag(V)), e


def design_matrix(s, outcome, interaction=False):
    strata = pd.get_dummies(s.stratum, drop_first=True, dtype=float).values
    base_col = outcome.replace("test_", "baseline_").replace("followup_", "baseline_")
    cols = [np.ones(len(s)), s["V"].values, s["T"].values]
    if interaction:
        cols.append((s["V"] * s["T"]).values)
    cols.append(s[base_col].values)
    return np.column_stack(cols + [strata])


PRIMARY = ["test_act_scam", "test_act_legit", "test_dprime", "test_crit"]


def ancova(s, outcome, interaction=False):
    ok = s[outcome].notna().values
    X = design_matrix(s[ok], outcome, interaction)
    b, se, _ = _ols(s.loc[ok, outcome].values, X)
    names = ["const", "V", "T"] + (["VxT"] if interaction else [])
    return {nm: (float(b[i]), float(se[i])) for i, nm in enumerate(names)}


def romano_wolf(s, outcomes=PRIMARY, B=300, seed=0):
    rng = np.random.default_rng(seed)
    t_obs, keys, est = [], [], {}
    for o in outcomes:
        r = ancova(s, o)
        for tr in ["V", "T"]:
            keys.append(f"{o}|{tr}")
            t_obs.append(r[tr][0] / r[tr][1])
            est[f"{o}|{tr}"] = r[tr]
    t_obs = np.abs(np.array(t_obs))
    tb = np.zeros((B, len(keys)))
    n = len(s)
    for bidx in range(B):
        idx = rng.integers(0, n, n)
        sb = s.iloc[idx]
        j = 0
        for o in outcomes:
            r = ancova(sb, o)
            for tr in ["V", "T"]:
                tb[bidx, j] = (r[tr][0] - est[f"{o}|{tr}"][0]) / r[tr][1]
                j += 1
    tb = np.abs(tb)
    order = np.argsort(-t_obs)
    p_adj = np.zeros(len(keys))
    prev = 0.0
    for rank, j in enumerate(order):
        remaining = order[rank:]
        maxdist = tb[:, remaining].max(axis=1)
        p = float(np.mean(maxdist >= t_obs[j]))
        prev = max(prev, p)
        p_adj[j] = prev
    return {k: {"b": est[k][0], "se": est[k][1], "p_rw": float(p_adj[i])}
            for i, k in enumerate(keys)}


def jit_effect(resp):
    r = resp["test"]
    sel = r["isscam"] & r["transfer"]
    a = r["act"].astype(float)
    with_j = np.where(sel & r["jit"], a, np.nan)
    without = np.where(sel & ~r["jit"], a, np.nan)
    m1 = np.nanmean(with_j, 1)
    m0 = np.nanmean(without, 1)
    dif = (m1 - m0)[~np.isnan(m1 - m0)]
    # legit transfers: friction cost in terms of abandoned legitimate actions
    sel_l = (~r["isscam"]) & r["transfer"]
    l1 = np.nanmean(np.where(sel_l & r["jit"], a, np.nan), 1)
    l0 = np.nanmean(np.where(sel_l & ~r["jit"], a, np.nan), 1)
    dl = (l1 - l0)[~np.isnan(l1 - l0)]
    return {"scam": (float(dif.mean()), float(dif.std(ddof=1) / np.sqrt(len(dif)))),
            "legit": (float(dl.mean()), float(dl.std(ddof=1) / np.sqrt(len(dl))))}


def lee_bounds(s, outcome="followup_dprime", treat="T"):
    """Lee (2009) bounds for the effect of `treat` on a follow-up outcome."""
    obs = s[outcome].notna()
    p1 = obs[s[treat] == 1].mean()
    p0 = obs[s[treat] == 0].mean()
    y1 = s.loc[(s[treat] == 1) & obs, outcome].values
    y0 = s.loc[(s[treat] == 0) & obs, outcome].values
    if p1 >= p0:
        trim = (p1 - p0) / p1
        lo = np.mean(np.sort(y1)[: int(np.ceil(len(y1) * (1 - trim)))]) - y0.mean()
        hi = np.mean(np.sort(y1)[int(np.floor(len(y1) * trim)):]) - y0.mean()
    else:
        trim = (p0 - p1) / p0
        lo = y1.mean() - np.mean(np.sort(y0)[int(np.floor(len(y0) * trim)):])
        hi = y1.mean() - np.mean(np.sort(y0)[: int(np.ceil(len(y0) * (1 - trim)))])
    return {"lower": float(lo), "upper": float(hi), "trim": float(trim),
            "resp_T1": float(p1), "resp_T0": float(p0)}


def power_curve(ns=(1000, 2000, 3000, 4000, 6000, 8000), reps=150, seed=5):
    rng = np.random.default_rng(seed)
    pop = ms.calibrate(ms.thai_population(80_000, rng), "S3", p=ms.CENTRAL_AU, thai=False)
    rows = []
    for n in ns:
        for r in range(reps):
            s, _ = simulate_experiment(n, seed=10_000 * n + r, pop=pop)
            res_main = {o: ancova(s, o) for o in ["test_dprime", "test_act_scam",
                                                  "test_act_legit", "test_crit"]}
            inter = ancova(s, "test_dprime", interaction=True)
            row = {"n": n, "rep": r}
            for o, v in res_main.items():
                for tr in ["V", "T"]:
                    row[f"{o}|{tr}|b"], row[f"{o}|{tr}|se"] = v[tr]
            row["VxT|b"], row["VxT|se"] = inter["VxT"]
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "power_reps.csv"), index=False)
    summ = []
    for n, g in df.groupby("n"):
        rec = {"n": n}
        for col in [c for c in df.columns if c.endswith("|b")]:
            key = col[:-2]
            b, se = g[col].values, g[key + "|se"].values
            rec[key + "|power"] = float(np.mean(np.abs(b / se) > 1.96))
            rec[key + "|mde"] = float(2.8 * np.median(se))
            rec[key + "|mean_b"] = float(np.mean(b))
        summ.append(rec)
    out = pd.DataFrame(summ)
    out.to_csv(os.path.join(RES, "power_summary.csv"), index=False)
    return out


def truth_summary(s):
    """Population-average true effects in the sample (for checking estimators)."""
    return {"tau_d_mean": float(s.tau_d_true.mean()), "tau_c_mean": float(s.tau_c_true.mean())}


if __name__ == "__main__":
    out = power_curve()
    cols = ["n"] + [c for c in out.columns if c.endswith("power") or c.endswith("mde")]
    print(out[cols].round(3).T.to_string())


# --------------------------------------------------------------------------- SDT probit
def sdt_probit(s, resp, block="test", controls=True):
    """Message-level probit SDT estimator (pre-registered primary estimator for
    the d/c decomposition).

    P(act_ij) = Phi(alpha_j + b_V V_i + b_T T_i + g_V V_i s_j + g_T T_i s_j + controls)
    with s_j = +1 (legitimate) / -1 (scam) and message fixed effects alpha_j.
    Criterion effects: dc_k = -b_k ; discernment effects: dd_k = 2 g_k.
    Baseline person rates (and their interaction with s_j) absorb person
    heterogeneity. SEs are clustered by person.
    """
    import statsmodels.api as sm
    r = resp[block]
    n, k = r["act"].shape
    y = r["act"].ravel().astype(float)
    sgn = np.where(r["isscam"], -1.0, 1.0).ravel()
    pid = np.repeat(np.arange(n), k)
    msg = np.tile(np.arange(k), n)
    V = s["V"].values[pid].astype(float)
    T = s["T"].values[pid].astype(float)
    cols = {"V": V, "T": T, "V_s": V * sgn, "T_s": T * sgn}
    if controls:
        for c in ["baseline_act_scam", "baseline_act_legit"]:
            x = s[c].values[pid]
            x = (x - x.mean()) / x.std()
            cols[c] = x
            cols[c + "_s"] = x * sgn
    X = pd.DataFrame(cols)
    md = pd.get_dummies(pd.Series(msg), prefix="m", dtype=float)
    X = pd.concat([X, md], axis=1)
    fit = sm.Probit(y, X).fit(disp=0, cov_type="cluster", cov_kwds={"groups": pid})
    b, se = fit.params, fit.bse
    return {"dc_V": (float(-b["V"]), float(se["V"])), "dc_T": (float(-b["T"]), float(se["T"])),
            "dd_V": (float(2 * b["V_s"]), float(2 * se["V_s"])),
            "dd_T": (float(2 * b["T_s"]), float(2 * se["T_s"]))}


def probit_mc(reps=40, n=4000, seed=77):
    rng = np.random.default_rng(seed)
    pop = ms.calibrate(ms.thai_population(80_000, rng), "S3", p=ms.CENTRAL_AU, thai=False)
    rows = []
    for r in range(reps):
        s, resp = simulate_experiment(n, seed=seed * 1000 + r, pop=pop)
        p = sdt_probit(s, resp)
        hd = ancova(s, "test_dprime")
        row = {"rep": r}
        for kk, (b, se) in p.items():
            row[f"{kk}_b"], row[f"{kk}_se"] = b, se
        row["hautus_dV_b"], row["hautus_dV_se"] = hd["V"]
        row["hautus_dT_b"], row["hautus_dT_se"] = hd["T"]
        row["tau_d_mean"], row["tau_c_mean"] = s.tau_d_true.mean(), s.tau_c_true.mean()
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "probit_mc.csv"), index=False)
    summ = {}
    for kk in ["dc_V", "dc_T", "dd_V", "dd_T", "hautus_dV", "hautus_dT"]:
        b, se = df[f"{kk}_b"], df[f"{kk}_se"]
        summ[kk] = {"mean_b": float(b.mean()), "sd_b": float(b.std()),
                    "mean_se": float(se.mean()), "reject": float(np.mean(np.abs(b / se) > 1.96))}
    summ["tau_d_mean"] = float(df.tau_d_mean.mean())
    summ["tau_c_mean"] = float(df.tau_c_mean.mean())
    with open(os.path.join(RES, "probit_mc.json"), "w") as f:
        json.dump(summ, f, indent=1)
    return summ
