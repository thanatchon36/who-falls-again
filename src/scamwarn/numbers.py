"""Numbers ledger: writes paper/numbers.tex (LaTeX macros) and results/numbers_ledger.csv.
Every macro records its provenance: real data, simulated, or assumption."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, "results")
PROC = os.path.join(ROOT, "data", "processed")
rows = []


def J(n):
    with open(os.path.join(RES, n)) as f:
        return json.load(f)


def fmt(x, d=0, comma=True):
    if isinstance(x, str):
        return x
    s = f"{x:,.{d}f}" if comma else f"{x:.{d}f}"
    return s.replace(",", "{,}").replace("-", "$-$") if s.startswith("-") else s.replace(",", "{,}")


def M(name, value, prov, d=0):
    v = fmt(value, d) if not isinstance(value, str) else value
    rows.append((name, v, prov))


def build():
    di = json.load(open(os.path.join(PROC, "data_info.json")))
    M("nReports", di["scamwatch_reports"], "real")
    M("lossAUDbn", di["scamwatch_loss_aud"] / 1e9, "real", 2)
    M("nMonths", di["scamwatch_n_months"], "real")
    M("knownAgeShare", 100 * di["scamwatch_known_age_share"], "real", 1)
    M("nOneShare", 100 * di["scamwatch_cells_n1_share"], "real", 1)
    M("nRows", di["scamwatch_rows"], "real")
    M("nThaiSMS", di["thai_sms_scam_n"], "real")
    au = pd.read_csv(os.path.join(PROC, "scamwatch_age_profile.csv"), index_col=0)
    M("auShareYoung", 100 * au.share_n1.iloc[0], "real", 1)
    M("auShareOld", 100 * au.share_n1.iloc[-1], "real", 1)
    M("auLbOld", 100 * au.share_lb.iloc[-1], "real", 1)
    M("auUbOld", 100 * au.share_ub.iloc[-1], "real", 1)
    dec = pd.read_csv(os.path.join(RES, "au_decomposition.csv"), index_col=0)
    M("auSevRatio", float(dec.severity.iloc[-1] / dec.severity.iloc[0]), "real", 1)
    M("auRepRatio", float(dec.reports_pc.iloc[-1] / dec.reports_pc.iloc[0]), "real", 1)
    M("auLossPcRatio", float(dec.loss_pc.iloc[-1] / dec.loss_pc.iloc[0]), "real", 1)
    M("auLossPcOld", float(dec.loss_pc.iloc[-1]), "real", 0)
    M("auLossPcYoung", float(dec.loss_pc.iloc[0]), "real", 0)
    us = pd.read_csv(os.path.join(ROOT, "data", "raw", "ftc", "age_impact.csv"))
    u24 = us[us.year == 2024].sort_values("age_order")
    M("usShareYoung", 100 * u24.share_reporting_loss.iloc[0], "real", 0)
    M("usShareOld", 100 * u24.share_reporting_loss.iloc[-1], "real", 0)
    M("usMedYoung", u24.median_reported_loss_usd.iloc[0], "real", 0)
    M("usMedOld", u24.median_reported_loss_usd.iloc[-1], "real", 0)
    e = J("empirics.json")
    for k, key in [("Rep", "es_reports"), ("Loss", "es_loss")]:
        M(f"did{k}", e[key]["did"]["b"], "real", 2)
        M(f"did{k}Se", e[key]["did"]["se"], "real", 2)
        M(f"didTr{k}", e[key]["did_trends"]["b"], "real", 2)
        M(f"didTr{k}Se", e[key]["did_trends"]["se"], "real", 2)
    M("didTP", e["es_reports_text_phone"]["did"]["b"], "real", 2)
    M("didTPSe", e["es_reports_text_phone"]["did"]["se"], "real", 2)
    pl = e["placebo_reports"]
    M("placeboMin", min(v["b"] for v in pl.values()), "real", 2)
    M("placeboMax", max(v["b"] for v in pl.values()), "real", 2)
    M("esObs", e["es_reports"]["n_obs"], "real")
    M("esUnits", e["es_reports"]["n_units"], "real")
    t = J("theory_checks.json")
    M("rvrFlag", float(np.mean(t["P3"]["rvr_flag"])), "simulated", 2)
    M("rvrFlagTheory", t["P3"]["theory_flag_level_gamma_k1"], "theory", 2)
    M("rvrBoostFirst", t["P3"]["boost_first_last"][0], "simulated", 1)
    M("rvrBoostLast", t["P3"]["boost_first_last"][1], "simulated", 2)
    M("exDb", t["example"]["before"][0], "hypothetical", 2)
    M("exCb", t["example"]["before"][1], "hypothetical", 2)
    M("exDa", t["example"]["after"][0], "hypothetical", 2)
    M("exCa", t["example"]["after"][1], "hypothetical", 2)
    m = J("microsim.json")
    pol = pd.read_csv(os.path.join(RES, "policies.csv"))
    g = lambda p, s, c="net": float(pol[(pol.policy == p) & (pol.scenario == s)][c].iloc[0])
    SN = {"S1": "Sone", "S2": "Stwo", "S3": "Sthree"}
    for s in ["S1", "S2", "S3"]:
        sn = SN[s]
        M(f"netV{sn}", g("Universal vigilance", s), "simulated")
        M(f"netT{sn}", g("Universal training", s), "simulated")
        M(f"netCate{sn}", g("Oracle CATE 20%", s), "simulated")
        M(f"netRiskT{sn}", g("Highest-risk 20%: training", s), "simulated")
        M(f"netRiskV{sn}", g("Highest-risk 20%: vigilance", s), "simulated")
        M(f"netOldV{sn}", g("Oldest 20%: vigilance", s), "simulated")
        M(f"netOldT{sn}", g("Oldest 20%: training", s), "simulated")
        M(f"shareVneg{sn}", 100 * m["scenarios"][s]["share_V_negative"], "simulated", 0)
        M(f"rhoRiskT{sn}", m["scenarios"][s]["rho_risk_gainT"], "simulated", 2)
    M("netJ", g("Transfer-time friction", "S3"), "simulated")
    M("avertedVSthree", g("Universal vigilance", "S3", "averted"), "simulated")
    M("facostVSthree", g("Universal vigilance", "S3", "fa_cost"), "simulated")
    M("lossPc", m["scenarios"]["S3"]["mean_loss_pc"], "simulated")
    M("calibErr", 100 * max(m["scenarios"][s]["calib_max_abs_err_share"] for s in m["scenarios"]),
      "simulated", 1)
    r = m["repeat"]
    M("victimShare", 100 * r["stats"]["victim_share"], "simulated", 1)
    M("repShare", 100 * r["stats"]["repeat_share_of_victims"], "simulated", 1)
    M("repShareNB", 100 * r["stats_no_boost"]["repeat_share_of_victims"], "simulated", 1)
    M("repEvShare", 100 * r["stats"]["events_by_repeat_victims_share"], "simulated", 0)
    M("rapidCut", 100 * r["rapid_events_cut"], "simulated", 1)
    M("rapidAverted", r["rapid_loss_averted_pc_year"], "simulated")
    M("rapidCost", r["rapid_cost_pc_year"], "simulated")
    M("rapidRepShare", 100 * r["stats_rapid"]["repeat_share_of_victims"], "simulated", 1)
    M("rvrMicroFirst", r["rvr"][0], "simulated", 1)
    M("rvrMicroFlag", r["decomp"][0], "simulated", 2)
    # Thai data (data/raw/thai_sources)
    from .thai import thai_facts, internet_by_group
    f = thai_facts()
    M("thPoliceCases", f["police_cases_2025"], "real (secondary)")
    M("thPoliceDamageBn", f["police_damage_2025"] / 1e9, "real (secondary)", 1)
    M("thMeanLoss", f["police_mean_loss"], "real (secondary)")
    M("thShareThirty", 100 * f["police_share_31_40"], "real (secondary)", 1)
    M("thGasaEncounter", 100 * f["gasa_encounter"], "real (secondary)")
    M("thGasaLost", 100 * f["gasa_lost"], "real (secondary)")
    M("thGasaEngaged", 100 * f["gasa_engaged"], "real (secondary)")
    M("thGasaReported", 100 * f["gasa_reported"], "real (secondary)")
    M("thGasaRepeat", 100 * f["gasa_repeat"], "real (secondary)")
    M("thAocCalls", f["aoc_calls"] / 1e6, "real (secondary)", 1)
    M("thAocAccounts", f["aoc_accounts"], "real (secondary)")
    M("thPierN", f["pier_n2"], "real")
    M("thPierClosed", 100 * f["pier_closed"] / f["pier_n2"], "real", 1)
    M("thPierDisclosed", 100 * f["pier_disclosed_share"], "real", 1)
    net = internet_by_group(f)
    M("thNetYoung", 100 * f["nso_internet"]["15-24 ปี"], "real")
    M("thNetOld", 100 * f["nso_internet"]["60 ปีขึ้นไป"], "real", 1)
    M("thPoliceRate", 100 * f["police_cases_2025"] / 58.45e6, "real (secondary)", 2)
    va = m["validation"]
    M("valThirtyModel", 100 * va["share_events_31_40_model"], "simulated", 1)
    M("valThirtyPop", 100 * va["share_pop_31_40"], "real", 1)
    M("valReportRate", 100 * va["implied_police_reporting_rate"], "simulated", 0)
    M("valSixtyModel", 100 * va["share_events_60plus_model"], "simulated", 0)
    M("valSixtyPop", 100 * va["share_pop_60plus"], "real", 0)
    M("repShareHigh", 100 * r["stats_high_repeat"]["repeat_share_of_victims"], "simulated", 1)
    M("rapidAvertedHigh", r["high_repeat_rapid_averted_pc_year"], "simulated")
    au = pd.read_csv(os.path.join(RES, "policies_au.csv"))
    ga = lambda p_, s_: float(au[(au.policy == p_) & (au.scenario == s_)]["net"].iloc[0])
    M("auNetVSthree", ga("Universal vigilance", "S3"), "simulated")
    M("auNetTSthree", ga("Universal training", "S3"), "simulated")
    M("auNetVmin", min(ga("Universal vigilance", s_) for s_ in ["S1", "S2", "S3"]), "simulated")
    M("auNetVmax", max(ga("Universal vigilance", s_) for s_ in ["S1", "S2", "S3"]), "simulated")
    sv = J("sensitivity.json")
    M("breakevenB", sv["breakeven_B_vigilance"], "simulated")
    M("breakevenBSone", sv["breakeven_by_omega"]["0.0"], "simulated")
    M("breakevenBStwo", sv["breakeven_by_omega"]["1.0"], "simulated")
    M("sharePosV", 100 * sv["share_positive"]["net_V"], "simulated", 0)
    M("sharePosT", 100 * sv["share_positive"]["net_T"], "simulated", 1)
    M("sharePosJ", 100 * sv["share_positive"]["net_J"], "simulated", 0)
    M("sobolBT", sv["sobol"]["net_T"]["ST"]["B"], "simulated", 2)
    M("sobolDdT", sv["sobol"]["net_T"]["ST"]["dd_T"], "simulated", 2)
    M("sobolIncV", sv["sobol"]["net_V"]["ST"]["incidence"], "simulated", 2)
    M("sobolBV", sv["sobol"]["net_V"]["ST"]["B"], "simulated", 2)
    M("sobolNuV", sv["sobol"]["net_V"]["ST"]["nu"], "simulated", 2)
    M("nSobol", sv["n_evals"], "simulated")
    ps = pd.read_csv(os.path.join(RES, "power_summary.csv")).set_index("n")
    M("mdeScam", 100 * ps.loc[4000, "test_act_scam|V|mde"], "simulated", 1)
    M("mdeLegit", 100 * ps.loc[4000, "test_act_legit|V|mde"], "simulated", 1)
    M("powVdHautus", 100 * ps.loc[4000, "test_dprime|V|power"], "simulated", 0)
    pm = J("probit_mc.json")
    M("pmHautusV", 100 * pm["hautus_dV"]["reject"], "simulated", 1)
    M("pmProbitV", 100 * pm["dd_V"]["reject"], "simulated", 1)
    M("pmProbitTc", 100 * pm["dc_T"]["reject"], "simulated", 1)
    M("pmDcV", pm["dc_V"]["mean_b"], "simulated", 2)
    M("pmDdT", pm["dd_T"]["mean_b"], "simulated", 2)
    M("pmTrueC", pm["tau_c_mean"], "simulated", 2)
    M("pmTrueD", pm["tau_d_mean"], "simulated", 2)
    M("pmHautusT", pm["hautus_dT"]["mean_b"], "simulated", 2)
    dr = J("dry_run.json")
    pr = dr["sdt_probit"]
    M("drDcV", pr["dc_V"][0], "simulated", 2)
    M("drDcVse", pr["dc_V"][1], "simulated", 2)
    M("drDdT", pr["dd_T"][0], "simulated", 2)
    M("drDdTse", pr["dd_T"][1], "simulated", 2)
    M("drDdV", pr["dd_V"][0], "simulated", 2)
    M("drDdVse", pr["dd_V"][1], "simulated", 2)
    M("drDcT", pr["dc_T"][0], "simulated", 2)
    M("drDcTse", pr["dc_T"][1], "simulated", 2)
    a = dr["ancova"]
    M("drScamV", 100 * a["test_act_scam"]["V"][0], "simulated", 1)
    M("drScamT", 100 * a["test_act_scam"]["T"][0], "simulated", 1)
    M("drLegitV", 100 * a["test_act_legit"]["V"][0], "simulated", 1)
    M("drLegitT", 100 * a["test_act_legit"]["T"][0], "simulated", 1)
    M("drHautusV", a["test_dprime"]["V"][0], "simulated", 2)
    M("drJitScam", 100 * dr["jit"]["scam"][0], "simulated", 1)
    M("drJitLegit", 100 * dr["jit"]["legit"][0], "simulated", 1)
    M("drLeeLo", dr["lee"]["lower"], "simulated", 2)
    M("drLeeHi", dr["lee"]["upper"], "simulated", 2)
    M("drAttr", 100 * dr["attrition"], "simulated", 1)
    M("drFupT", dr["followup"]["followup_dprime"]["T"][0], "simulated", 2)
    M("drTestT", a["test_dprime"]["T"][0], "simulated", 2)
    h = dr["hte"]
    M("drBetaTwo", h["blp"]["beta2"][0], "simulated", 2)
    M("drBetaTwoSe", h["blp"]["beta2"][1], "simulated", 2)
    M("drCorr", h["corr_true_est"], "simulated", 2)
    M("drBal", max(abs(v["diff_T"]) / v["sd"] for v in dr["balance"].values()), "simulated", 3)
    mc = pd.read_csv(os.path.join(RES, "hte_mc.csv"))
    gm = mc.groupby(["n", "n_test_msgs"]).mean(numeric_only=True)
    M("mcRejA", 100 * gm.loc[(4000, 16), "reject_het"], "simulated", 0)
    M("mcRejB", 100 * gm.loc[(4000, 32), "reject_het"], "simulated", 0)
    M("mcRejC", 100 * gm.loc[(8000, 16), "reject_het"], "simulated", 0)
    M("mcRejD", 100 * gm.loc[(8000, 32), "reject_het"], "simulated", 0)
    M("mcCorrA", gm.loc[(4000, 16), "corr"], "simulated", 2)
    M("mcCorrD", gm.loc[(8000, 32), "corr"], "simulated", 2)
    M("mcRhoRisk", gm["rho_risk_tau"].mean(), "simulated", 2)
    for lab, key in [("A", (4000, 16)), ("B", (4000, 32)), ("C", (8000, 16))]:
        M(f"mcTree{lab}", gm.loc[key, "val_tree"], "simulated", 3)
        M(f"mcOracle{lab}", gm.loc[key, "val_oracle"], "simulated", 3)
        M(f"mcLowDig{lab}", gm.loc[key, "val_low_digital"], "simulated", 3)
        M(f"mcAge{lab}", gm.loc[key, "val_age60"], "simulated", 3)
    M("mcReps", int(mc.groupby(["n", "n_test_msgs"]).size().iloc[0]), "simulated")
    with open(os.path.join(ROOT, "paper", "numbers.tex"), "w") as f:
        f.write("% Auto-generated by src/scamwarn/numbers.py -- do not edit by hand.\n")
        for n, v, p in rows:
            f.write(f"\\newcommand{{\\{n}}}{{{v}}} % {p}\n")
    pd.DataFrame(rows, columns=["macro", "value", "provenance"]).to_csv(
        os.path.join(RES, "numbers_ledger.csv"), index=False)
    return rows


if __name__ == "__main__":
    for r in build():
        print(r)
