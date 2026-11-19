"""Evidence from complaint data (Australia: ACCC Scamwatch; United States: FTC CSN).

All quantities are *reports*, not prevalence.
"""
from __future__ import annotations

import json
import os
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr

from .data import PROC, ROOT, adult_age_groups

warnings.filterwarnings("ignore")
RES = os.path.join(ROOT, "results")

SMS_CODE = pd.Timestamp("2022-07-01")   # industry code extended to SMS (to be verified)
NASC = pd.Timestamp("2023-07-01")       # National Anti-Scam Centre (to be verified)
TREATED = ["Text message"]
CONTROLS = ["Email", "Social media/Online forums", "Internet", "Mobile apps"]
AGES = ["18-24", "25-34", "35-44", "45-54", "55-64", "65+"]


def frequency_severity() -> dict:
    au = pd.read_csv(os.path.join(PROC, "scamwatch_age_profile.csv"), index_col=0)
    ftc = pd.read_csv(os.path.join(ROOT, "data", "raw", "ftc", "age_impact.csv"))
    out = {"au": {}, "us": {}}
    r = np.arange(len(au))
    out["au"]["rho_share_n1"] = spearmanr(r, au.share_n1).statistic
    out["au"]["rho_share_lb"] = spearmanr(r, au.share_lb).statistic
    out["au"]["rho_severity_lb"] = spearmanr(r, au.loss_per_lossreport_lb).statistic
    out["au"]["share_n1"] = au.share_n1.round(4).to_dict()
    out["au"]["share_lb"] = au.share_lb.round(4).to_dict()
    out["au"]["share_ub"] = au.share_ub.round(4).to_dict()
    out["au"]["loss_per_report"] = au.loss_per_report.round(1).to_dict()
    yrs = {}
    for y, g in ftc.groupby("year"):
        g = g.sort_values("age_order")
        yrs[int(y)] = {
            "rho_share": float(spearmanr(g.age_order, g.share_reporting_loss).statistic),
            "rho_median": float(spearmanr(g.age_order, g.median_reported_loss_usd).statistic),
            "share_young": float(g.share_reporting_loss.iloc[0]),
            "share_old": float(g.share_reporting_loss.iloc[-1]),
            "median_young": float(g.median_reported_loss_usd.iloc[0]),
            "median_old": float(g.median_reported_loss_usd.iloc[-1])}
    out["us"]["by_year"] = yrs
    out["us"]["all_years_inversion"] = all(v["rho_share"] < 0 and v["rho_median"] > 0
                                            for v in yrs.values())
    return out


def decomposition() -> pd.DataFrame:
    """Loss per capita = reports per capita x share with loss x loss per loss-report."""
    au = pd.read_csv(os.path.join(PROC, "scamwatch_age_profile.csv"), index_col=0)
    wpp = pd.read_csv(os.path.join(PROC, "wpp2024_th_au_2023.csv"))
    pop = adult_age_groups(wpp, 36)
    years = 64 / 12.0
    d = pd.DataFrame(index=AGES)
    d["pop"] = pop.reindex(AGES)
    d["reports_pc"] = au.reports / d["pop"] / years * 1e5           # per 100k adults per year
    d["share"] = au.share_n1                                        # exact on n = 1 cells
    d["severity"] = au.loss_total / (au.reports * au.share_n1)      # AUD per loss-report
    d["loss_pc"] = au.loss_total / d["pop"] / years                 # AUD per adult per year
    tot_pc = d.loss_pc.mul(d["pop"]).sum() / d["pop"].sum()
    rep_pc = (au.reports.sum() / d["pop"].sum() / years) * 1e5
    sh = (au.share_n1 * au.reports).sum() / au.reports.sum()
    sev = au.loss_total.sum() / (au.share_n1 * au.reports).sum()
    d["log_rel_loss"] = np.log(d.loss_pc / tot_pc)
    d["log_rel_exposure"] = np.log(d.reports_pc / rep_pc)
    d["log_rel_share"] = np.log(d.share / sh)
    d["log_rel_severity"] = np.log(d.severity / sev)
    d["check"] = d.log_rel_exposure + d.log_rel_share + d.log_rel_severity - d.log_rel_loss
    d.to_csv(os.path.join(RES, "au_decomposition.csv"))
    return d


def channel_age_table() -> pd.DataFrame:
    ch = pd.read_csv(os.path.join(PROC, "scamwatch_age_channel.csv"))
    keep = ["Phone call", "Text message", "Email", "Social media/Online forums", "Internet",
            "Mobile apps"]
    ch = ch[ch.channel.isin(keep)].copy()
    ch["loss_per_report"] = ch.loss / ch.reports
    ch["share_lb"] = ch.pos_cells / ch.reports
    ch.to_csv(os.path.join(RES, "au_channel_age.csv"), index=False)
    return ch


def _event_design(p, outcome, treated, controls, q_lo=-8, q_hi=8):
    d = p[p.channel.isin(treated + controls)].copy()
    d["treat"] = d.channel.isin(treated).astype(int)
    d["unit"] = d.channel + "|" + d.age
    q = ((d.month.dt.year - SMS_CODE.year) * 12 + (d.month.dt.month - SMS_CODE.month)) // 3
    d["q"] = q.clip(q_lo, q_hi)
    ev_cols = []
    for k in range(q_lo, q_hi + 1):
        if k == -1:
            continue
        c = f"ev_{k}"
        d[c] = ((d.q == k) & (d.treat == 1)).astype(float)
        ev_cols.append(c)
    # Fixed effects: age x month (full set, no constant) and channel x age for all
    # channels except a base channel within each age. This spans unit FE and
    # age-specific time FE without redundancy, so the Hessian is invertible.
    base = controls[0]
    u = pd.get_dummies(d.unit, prefix="u", dtype=float)
    u = u[[c for c in u.columns if not c.startswith(f"u_{base}|")]]
    am = pd.get_dummies(d.age + "|" + d.month.dt.strftime("%Y%m"), prefix="am", dtype=float)
    X = pd.concat([d[ev_cols], u, am], axis=1)
    return d, X, ev_cols


def event_study(outcome="reports", treated=TREATED, controls=CONTROLS) -> dict:
    p = pd.read_csv(os.path.join(PROC, "scamwatch_panel.csv.gz"), parse_dates=["month"])
    d, X, ev = _event_design(p, outcome, treated, controls)
    y = d[outcome].values.astype(float)
    y = y / y.mean()  # PPML slopes are invariant to rescaling the outcome
    m = sm.GLM(y, X, family=sm.families.Poisson()).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(d.unit)[0]}, maxiter=200)
    est = pd.DataFrame({"k": [int(c.split("_")[1]) for c in ev],
                        "b": m.params[ev].values, "se": m.bse[ev].values})
    est = pd.concat([est, pd.DataFrame({"k": [-1], "b": [0.0], "se": [0.0]})]).sort_values("k")
    # pooled post effect (DiD) and by age
    d["post_t"] = ((d.month >= SMS_CODE) & (d.treat == 1)).astype(float)
    Xd = pd.concat([d[["post_t"]], X.drop(columns=ev)], axis=1)
    md = sm.GLM(y, Xd, family=sm.families.Poisson()).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(d.unit)[0]}, maxiter=200)
    # pre-trend test: joint Wald on pre-period leads
    pre = [c for c in ev if int(c.split("_")[1]) < -1]
    R = np.zeros((len(pre), len(m.params)))
    for i, c in enumerate(pre):
        R[i, list(m.params.index).index(c)] = 1
    wald = m.wald_test(R, scalar=True)
    # robustness: unit-specific linear trends
    t = ((d.month.dt.year - 2020) * 12 + d.month.dt.month - 1) / 12.0
    tr = pd.get_dummies(d.unit, prefix="tr", dtype=float).mul(t.values, axis=0)
    tr = tr[[c for c in tr.columns if not c.startswith(f"tr_{controls[0]}|")]]
    Xt = pd.concat([Xd, tr], axis=1)
    mt = sm.GLM(y, Xt, family=sm.families.Poisson()).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(d.unit)[0]}, maxiter=300)
    by_age = {}
    for a in AGES:
        d[f"pa_{a}"] = d.post_t * (d.age == a)
    Xa = pd.concat([d[[f"pa_{a}" for a in AGES]], X.drop(columns=ev)], axis=1)
    ma = sm.GLM(y, Xa, family=sm.families.Poisson()).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(d.unit)[0]}, maxiter=200)
    for a in AGES:
        by_age[a] = {"b": float(ma.params[f"pa_{a}"]), "se": float(ma.bse[f"pa_{a}"])}
    return {"event": est.to_dict(orient="list"),
            "did": {"b": float(md.params["post_t"]), "se": float(md.bse["post_t"])},
            "did_trends": {"b": float(mt.params["post_t"]), "se": float(mt.bse["post_t"])},
            "pretrend_wald_p": float(wald.pvalue), "by_age": by_age,
            "n_obs": int(len(d)), "n_units": int(d.unit.nunique())}


def placebo_channels(outcome="reports") -> dict:
    out = {}
    for c in CONTROLS:
        rest = [x for x in CONTROLS if x != c]
        r = event_study(outcome, treated=[c], controls=rest)
        out[c] = r["did"]
    return out


def channel_shares() -> pd.DataFrame:
    p = pd.read_csv(os.path.join(PROC, "scamwatch_panel.csv.gz"), parse_dates=["month"])
    q = p.groupby([p.month.dt.to_period("Q"), "channel"]).reports.sum().unstack().fillna(0)
    sh = q.div(q.sum(axis=1), axis=0)
    sh.index = sh.index.astype(str)
    sh.to_csv(os.path.join(RES, "au_channel_shares.csv"))
    return sh


def run() -> dict:
    os.makedirs(RES, exist_ok=True)
    res = {"freq_sev": frequency_severity()}
    dec = decomposition()
    res["decomposition"] = dec.round(4).to_dict()
    channel_age_table()
    channel_shares()
    res["es_reports"] = event_study("reports")
    res["es_loss"] = event_study("loss")
    res["es_reports_text_phone"] = event_study("reports", treated=["Text message", "Phone call"])
    res["placebo_reports"] = placebo_channels("reports")
    with open(os.path.join(RES, "empirics.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    return res


if __name__ == "__main__":
    r = run()
    print(json.dumps({"freq_sev_au": {k: v for k, v in r["freq_sev"]["au"].items()
                                      if k.startswith("rho")},
                      "us_inversion_all_years": r["freq_sev"]["us"]["all_years_inversion"],
                      "did_reports": r["es_reports"]["did"],
                      "did_loss": r["es_loss"]["did"],
                      "did_trends_reports": r["es_reports"]["did_trends"],
                      "did_trends_loss": r["es_loss"]["did_trends"],
                      "pretrend_p": r["es_reports"]["pretrend_wald_p"],
                      "pretrend_p_loss": r["es_loss"]["pretrend_wald_p"],
                      "by_age": r["es_reports"]["by_age"],
                      "did_text_phone": r["es_reports_text_phone"]["did"],
                      "placebo": r["placebo_reports"]}, indent=1, default=float))
    print(pd.DataFrame(r["decomposition"]).round(3))
