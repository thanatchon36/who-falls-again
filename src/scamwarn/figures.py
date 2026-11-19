"""All figures for the paper. Run: python -m scamwarn.figures"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from . import style as st
from .sdt import Phi, act_legit, miss, rates_to_sdt

st.setup()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = st.ROOT
RES = os.path.join(ROOT, "results")
PROC = os.path.join(ROOT, "data", "processed")
AGES = ["18-24", "25-34", "35-44", "45-54", "55-64", "65+"]
W = st.TEXTW


def J(name):
    with open(os.path.join(RES, name)) as f:
        return json.load(f)


# --------------------------------------------------------------------------- F2
def fig_sdt():
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.35), sharey=True)
    x = np.linspace(-4.5, 4.5, 600)
    pdf = lambda m: np.exp(-0.5 * (x - m) ** 2) / np.sqrt(2 * np.pi)
    d = 2.0
    for ax, mode in zip(axes, ["V", "T"]):
        if mode == "V":
            d0, d1, c0, c1 = d, d, 0.0, 0.7
        else:
            d0, d1, c0, c1 = d, 2.9, 0.0, 0.0
        ax.plot(x, pdf(-d0 / 2), color=st.OI["vermillion"], lw=1.2)
        ax.plot(x, pdf(d0 / 2), color=st.OI["blue"], lw=1.2)
        if mode == "T":
            ax.plot(x, pdf(-d1 / 2), color=st.OI["vermillion"], lw=1.0, ls="--")
            ax.plot(x, pdf(d1 / 2), color=st.OI["blue"], lw=1.0, ls="--")
        dd, cc = d1, c1
        ax.fill_between(x, 0, pdf(-dd / 2), where=x > cc, color=st.OI["vermillion"],
                        alpha=0.30, lw=0)
        ax.fill_between(x, 0, pdf(dd / 2), where=x < cc, color=st.OI["blue"], alpha=0.22, lw=0)
        ax.axvline(c0, color="0.25", lw=0.9)
        wb = dict(fc="white", ec="none", pad=0.6)
        if c1 != c0:
            ax.axvline(c1, color="0.25", lw=0.9, ls="--")
            ax.annotate("", xy=(c1, 0.45), xytext=(c0, 0.45),
                        arrowprops=dict(arrowstyle="->", lw=0.8, color="0.25"))
            ax.text((c0 + c1) / 2, 0.475, "c rises", ha="center", va="bottom", fontsize=7.5,
                    bbox=wb)
        else:
            ax.annotate("", xy=(-d1 / 2, 0.43), xytext=(-d0 / 2, 0.43),
                        arrowprops=dict(arrowstyle="->", lw=0.8, color=st.OI["vermillion"]))
            ax.annotate("", xy=(d1 / 2, 0.43), xytext=(d0 / 2, 0.43),
                        arrowprops=dict(arrowstyle="->", lw=0.8, color=st.OI["blue"]))
            ax.text(0, 0.475, "d rises", ha="center", va="bottom", fontsize=7.5, bbox=wb)
        ax.text(-3.45, 0.2, "Scam\nmessages", color=st.OI["vermillion"], ha="center",
                fontsize=7.5)
        ax.text(3.45, 0.2, "Genuine\nmessages", color=st.OI["blue"], ha="center", fontsize=7.5)
        m, f = miss(cc, dd), 1 - act_legit(cc, dd)
        ax.text(0.99, 0.985, f"after: act on scam {m:.2f}\nignore genuine {f:.2f}",
                transform=ax.transAxes, ha="right", va="top", fontsize=7.5)
        ax.text(0.01, 0.985, f"before: act on scam {miss(c0, d0):.2f}\n"
                f"ignore genuine {1 - act_legit(c0, d0):.2f}", transform=ax.transAxes,
                ha="left", va="top", fontsize=7.5, color="0.35")
        ax.set_xlim(-4.5, 4.5)
        ax.set_ylim(0, 0.64)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("Perceived legitimacy of a message, $x$")
    axes[0].set_title("(a) Vigilance warning: criterion $c$ shifts right")
    axes[1].set_title("(b) Discernment training: distributions separate")
    fig.subplots_adjust(left=0.02, right=0.99, top=0.88, bottom=0.18, wspace=0.08)
    st.save(fig, "fig02_sdt")


# --------------------------------------------------------------------------- F3
def fig_roc():
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.9))
    ax = axes[0]
    cgrid = np.linspace(-4, 4, 400)
    for d, ls in [(1.0, ":"), (2.0, "-"), (3.0, "--")]:
        ax.plot(miss(cgrid, d), act_legit(cgrid, d), color="0.45", lw=0.9, ls=ls)
    ax.text(0.42, 0.70, "$d=1$", fontsize=7.5, color="0.35")
    ax.text(0.30, 0.86, "$d=2$", fontsize=7.5, color="0.35")
    ax.text(0.03, 0.97, "$d=3$", fontsize=7.5, color="0.35", va="top")
    p0 = (miss(0, 2), act_legit(0, 2))
    pV = (miss(0.5, 2), act_legit(0.5, 2))
    pT = (miss(0, 2.6), act_legit(0, 2.6))
    ax.annotate("", xy=pV, xytext=p0, arrowprops=dict(arrowstyle="->", color=st.OI["vermillion"],
                                                     lw=1.2))
    ax.annotate("", xy=pT, xytext=p0, arrowprops=dict(arrowstyle="->", color=st.OI["green"],
                                                     lw=1.2))
    ax.plot(*p0, "o", color="k", ms=4.5, zorder=5)
    ax.plot(*pV, "s", color=st.OI["vermillion"], ms=4.5)
    ax.plot(*pT, "D", color=st.OI["green"], ms=4.5)
    h = [Line2D([], [], marker="o", ls="", color="k", ms=4.5, label="baseline"),
         Line2D([], [], marker="s", ls="", color=st.OI["vermillion"], ms=4.5,
                label="vigilance: along the curve"),
         Line2D([], [], marker="D", ls="", color=st.OI["green"], ms=4.5,
                label="training: to a higher curve")]
    ax.legend(handles=h, loc="lower right", handletextpad=0.3)
    ax.set_xlim(0, 0.55)
    ax.set_ylim(0.45, 1.0)
    ax.set_xlabel("Act on scam messages, $P(\\mathrm{act}\\mid\\mathrm{scam})$")
    ax.set_ylabel("Act on genuine messages, $P(\\mathrm{act}\\mid\\mathrm{genuine})$")
    ax.set_title("(a) Two ways to cut scam compliance")
    ax = axes[1]
    eb = J("theory_checks.json")["example"]
    (db, cb), (da, ca) = eb["before"], eb["after"]
    for d, col, lab in [(db, "0.2", f"before, $d={db:.2f}$"),
                        (da, st.OI["vermillion"], f"after, $d={da:.2f}$")]:
        ax.plot(miss(cgrid, d), act_legit(cgrid, d), color=col, lw=1.1, label=lab)
    ax.plot(0.30, 0.90, "o", color="0.2", ms=5)
    ax.plot(0.20, 0.75, "s", color=st.OI["vermillion"], ms=5)
    ax.annotate("", xy=(0.205, 0.758), xytext=(0.295, 0.892),
                arrowprops=dict(arrowstyle="->", lw=1.0, color="0.3"))
    ax.annotate("(0.30, 0.90)", xy=(0.30, 0.90), xytext=(0.36, 0.80), fontsize=7.5,
                va="center", arrowprops=dict(arrowstyle="-", lw=0.6, color="0.4"))
    ax.text(0.21, 0.735, "(0.20, 0.75)", fontsize=7.5, va="top")
    ax.text(0.545, 0.47, "Scam compliance falls by a third,\nyet discernment $d$ falls too:\n"
            "the warning bought suspicion,\nnot judgement.", fontsize=7.5, va="bottom",
            ha="right")
    ax.legend(loc="upper left", handlelength=1.5)
    ax.set_xlim(0, 0.55)
    ax.set_ylim(0.45, 1.0)
    ax.set_xlabel("Act on scam messages")
    ax.set_title("(b) A hypothetical evaluation, rescored")
    fig.subplots_adjust(left=0.09, right=0.99, top=0.9, bottom=0.15, wspace=0.22)
    st.save(fig, "fig03_roc")


# --------------------------------------------------------------------------- F4
def fig_welfare_map():
    from . import microsim as ms
    from .sdt import c_star
    p = ms.CENTRAL
    lam = 0.02
    nu = p["nu"]
    pi = lam / (lam + nu)
    qL = p["q"] * p["mean_loss"]
    B = p["B"]
    dg = np.linspace(0.6, 4.0, 220)
    cg = np.linspace(-1.2, 1.6, 220)
    Dg, Cg = np.meshgrid(dg, cg)
    U = lambda c, d: (1 - pi) * B * act_legit(c, d) - pi * qL * miss(c, d)
    dU = 52 * (lam + nu) * (U(Cg + 0.3, Dg) - U(Cg, Dg))
    fig, ax = plt.subplots(figsize=(W * 0.62, 2.9))
    vmax = np.nanpercentile(np.abs(dU), 98)
    im = ax.pcolormesh(Dg, Cg, dU, cmap="RdBu", norm=TwoSlopeNorm(0, -vmax, vmax),
                       shading="auto", rasterized=True)
    ax.plot(dg, c_star(dg, pi, qL, B), color="k", lw=1.2)
    ax.contour(Dg, Cg, dU, levels=[0], colors="k", linewidths=0.8, linestyles="--")
    rng = np.random.default_rng(0)
    pop = ms.calibrate(ms.thai_population(6000, rng), "S3")
    ax.scatter(pop.d, pop.c, s=1.2, color="0.15", alpha=0.25, lw=0, rasterized=True)
    ax.set_xlim(dg[0], dg[-1])
    ax.set_ylim(cg[0], cg[-1])
    ax.set_xlabel("Discernment $d$")
    ax.set_ylabel("Criterion $c$")
    ax.text(3.92, -1.08, "warning helps\n(under-vigilant)", ha="right", va="bottom",
            fontsize=7.5, color="#08306b")
    ax.text(0.68, 1.52, "warning hurts\n(over-vigilant)", ha="left", va="top", fontsize=7.5,
            color="#67000d")
    ax.text(3.92, 1.52, "dots: simulated Thai adults (S3)", ha="right", va="top",
            fontsize=7.5)
    from .sdt import c_star as _cs
    ax.text(3.35, float(_cs(3.35, pi, qL, B)) + 0.2, "optimal $c^*(d)$", fontsize=7.5,
            ha="center",
            bbox=dict(fc="white", ec="none", alpha=0.75, pad=0.5))
    cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.05)
    cb.set_label("Annual welfare change, THB")
    cb.ax.tick_params(labelsize=7.5)
    fig.subplots_adjust(left=0.13, right=0.86, top=0.97, bottom=0.15)
    st.save(fig, "fig04_welfare_map")


# --------------------------------------------------------------------------- F5
def fig_channel_age():
    ch = pd.read_csv(os.path.join(RES, "au_channel_age.csv"))
    order = ["Phone call", "Text message", "Email", "Social media/Online forums", "Internet",
             "Mobile apps"]
    short = {"Social media/Online forums": "Social media", "Phone call": "Phone call",
             "Text message": "Text message", "Email": "Email", "Internet": "Internet",
             "Mobile apps": "Mobile apps"}
    rep = ch.pivot(index="channel", columns="age", values="reports").reindex(order)[AGES]
    lpr = ch.pivot(index="channel", columns="age", values="loss_per_report").reindex(order)[AGES]
    share = rep / rep.sum(axis=0)
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.6))
    for ax, mat, cmap, fmt, title in [
            (axes[0], share * 100, "Blues", "{:.0f}", "(a) Channel mix of reports, % of age group"),
            (axes[1], lpr, "Oranges", "{:,.0f}", "(b) Reported loss per report, AUD")]:
        im = ax.imshow(mat.values, cmap=cmap, aspect="auto")
        vmax = np.nanmax(mat.values)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                v = mat.values[i, j]
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=7,
                        color="white" if v > 0.6 * vmax else "black")
        ax.set_xticks(range(6))
        ax.set_xticklabels(AGES)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([short[o] for o in order] if ax is axes[0] else [])
        ax.set_title(title)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xlabel("Age group")
    fig.subplots_adjust(left=0.13, right=0.99, top=0.9, bottom=0.17, wspace=0.05)
    st.save(fig, "fig05_channel_age")


# --------------------------------------------------------------------------- F6
def fig_freq_sev():
    au = pd.read_csv(os.path.join(PROC, "scamwatch_age_profile.csv"), index_col=0)
    us = pd.read_csv(os.path.join(ROOT, "data", "raw", "ftc", "age_impact.csv"))
    mid_au = np.array([21, 29.5, 39.5, 49.5, 59.5, 72])
    mid_us = np.array([17, 24.5, 34.5, 44.5, 54.5, 64.5, 74.5, 84])
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.7))
    ax = axes[0]
    for y, g in us.groupby("year"):
        g = g.sort_values("age_order")
        ax.plot(mid_us, g.share_reporting_loss * 100, color=st.OI["orange"],
                lw=1.6 if y == 2024 else 0.7, alpha=1 if y == 2024 else 0.45)
    ax.plot(mid_au, au.share_n1 * 100, "o-", color=st.OI["blue"], ms=3.5, lw=1.4)
    ax.text(87, 55, "United States\n(FTC, 2020-2024; 2024 bold)", color=st.OI["orange"],
            fontsize=7.5, ha="right", va="top")
    ax.text(73, au.share_n1.iloc[-1] * 100 - 3.5, "Australia\n(Scamwatch,\n2020-2025)",
            color=st.OI["blue"], fontsize=7.5, ha="right", va="top")
    ax.set_ylim(0, 56)
    ax.set_xlim(12, 88)
    ax.set_xlabel("Age (group midpoint)")
    ax.set_ylabel("Reports involving a loss, %")
    ax.set_title("(a) Older adults report a loss less often...")
    ax = axes[1]
    sev_au = au.loss_total / (au.reports * au.share_n1)
    ax.plot(mid_au, sev_au / sev_au.iloc[0], "o-", color=st.OI["blue"], ms=3.5, lw=1.4)
    for y, g in us.groupby("year"):
        g = g.sort_values("age_order")
        m = g.median_reported_loss_usd.values
        ax.plot(mid_us, m / m[0], color=st.OI["orange"], lw=1.6 if y == 2024 else 0.7,
                alpha=1 if y == 2024 else 0.45)
    ax.set_yscale("log")
    from matplotlib.ticker import NullFormatter, NullLocator
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks([1, 2, 4, 8])
    ax.set_yticklabels(["1", "2", "4", "8"])
    ax.set_xlim(12, 88)
    ax.set_xlabel("Age (group midpoint)")
    ax.set_ylabel("Loss per loss-report, youngest = 1")
    ax.text(15, 6.6, "US: median loss\nAustralia: mean loss", fontsize=7.5, va="top")
    ax.set_title("(b) ...but lose more when they do")
    fig.subplots_adjust(left=0.08, right=0.99, top=0.9, bottom=0.16, wspace=0.27)
    st.save(fig, "fig06_freq_sev")


# --------------------------------------------------------------------------- F7
def fig_decomp():
    d = pd.read_csv(os.path.join(RES, "au_decomposition.csv"), index_col=0).reindex(AGES)
    fig, ax = plt.subplots(figsize=(W * 0.62, 2.6))
    x = np.arange(len(AGES))
    w = 0.24
    comps = [("log_rel_exposure", "Reports per adult", st.OI["sky"]),
             ("log_rel_share", "Share with a loss", st.OI["blue"]),
             ("log_rel_severity", "Loss per loss-report", st.OI["orange"])]
    for k, (col, lab, c) in enumerate(comps):
        ax.bar(x + (k - 1) * w, d[col], w, color=c, label=lab)
    ax.plot(x, d.log_rel_loss, "D", color="k", ms=4.5, label="Loss per adult (sum)")
    ax.axhline(0, color="0.3", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(AGES)
    ax.set_xlabel("Age group")
    ax.set_ylabel("Log deviation from all-age mean")
    ax.set_ylim(-1.45, 0.75)
    ax.legend(loc="lower right", ncol=2, columnspacing=1.0, handlelength=1.2)
    fig.subplots_adjust(left=0.13, right=0.99, top=0.97, bottom=0.17)
    st.save(fig, "fig07_decomp")


# --------------------------------------------------------------------------- F8
def fig_event():
    e = J("empirics.json")
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.5), sharey=False)
    for ax, key, title in [(axes[0], "es_reports", "(a) Reports"),
                           (axes[1], "es_loss", "(b) Reported losses")]:
        ev = pd.DataFrame(e[key]["event"])
        ax.axhline(0, color="0.4", lw=0.6)
        ax.axvline(-0.5, color="0.4", lw=0.6, ls=":")
        ax.axvspan(-8.6, -0.5, color="0.92", lw=0)
        ax.errorbar(ev.k, ev.b, yerr=1.96 * ev.se, fmt="o", ms=3, color=st.OI["blue"],
                    ecolor=st.OI["blue"], elinewidth=0.8, capsize=0)
        p = e[key]["pretrend_wald_p"]
        ptxt = "< 0.001" if p < 0.001 else f"= {p:.3f}"
        ax.set_xlabel("Quarters relative to July 2022 (endpoints binned)")
        ax.set_title(f"{title}; pre-trend test p {ptxt}")
        ax.set_xlim(-8.6, 8.6)
        ax.set_xticks(range(-8, 9, 2))
    axes[0].set_ylabel("PPML coefficient, text vs online")
    fig.subplots_adjust(left=0.09, right=0.99, top=0.9, bottom=0.18, wspace=0.18)
    st.save(fig, "fig08_event")


# --------------------------------------------------------------------------- F9
def fig_calibration():
    fig, axes = plt.subplots(2, 2, figsize=(W, 4.9))
    x = np.arange(len(AGES))
    c = {sc: pd.read_csv(os.path.join(RES, f"calib_check_{sc}.csv"), index_col=0).reindex(AGES)
         for sc in ["S1", "S2", "S3"]}
    mk = {"S1": "o", "S2": "s", "S3": "D"}
    off = {"S1": -0.2, "S2": 0.0, "S3": 0.2}
    panels = [(axes[0, 0], "share", 100, "Reports involving a loss, %",
               "(a) Share of reports with a loss"),
              (axes[0, 1], "rep", 1, "Relative to the all-age mean",
               "(b) Reports per adult (Thai-adjusted)"),
              (axes[1, 0], "sev", 1, "Relative to the all-age mean",
               "(c) Loss per loss-report")]
    for ax, k, sc_, ylab, title in panels:
        tg = c["S3"][f"{k}_target"] * sc_
        ax.bar(x, tg, 0.72, color="0.85", label="target (Scamwatch, real)")
        for s_ in ["S1", "S2", "S3"]:
            ax.plot(x + off[s_], c[s_][f"{k}_sim"] * sc_, mk[s_], color=st.SCEN_COL[s_],
                    ms=4, ls="", label=f"simulated, {s_}")
        ax.set_xticks(x)
        ax.set_xticklabels(AGES)
        ax.set_ylabel(ylab)
        ax.set_title(title)
        top = max(tg.max(), max(c[s_][f"{k}_sim"].max() * sc_ for s_ in c))
        ax.set_ylim(0, top * 1.45)
    axes[0, 0].legend(loc="upper right", ncol=2, fontsize=7, columnspacing=0.8,
                      handletextpad=0.3)
    ax = axes[1, 1]
    for s_, lab in [("S1", "S1 discernment gradient"), ("S2", "S2 vigilance gradient"),
                    ("S3", "S3 mixed")]:
        b_ = pd.read_csv(os.path.join(RES, f"sdt_by_age_{s_}.csv"), index_col=0).reindex(AGES)
        ax.plot(x, b_.act_legit * 100, mk[s_] + "-", color=st.SCEN_COL[s_], ms=3.5,
                label=f"{lab}: genuine")
    b_ = pd.read_csv(os.path.join(RES, "sdt_by_age_S3.csv"), index_col=0).reindex(AGES)
    ax.plot(x, b_.m * 100, "k--", lw=1.0, label="all scenarios: scam")
    ax.set_xticks(x)
    ax.set_xticklabels(AGES)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Implied action rate, %")
    ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.43), fontsize=7, handlelength=1.6)
    ax.set_title("(d) Same data, different SDT stories")
    for a_ in axes[1]:
        a_.set_xlabel("Age group")
    fig.subplots_adjust(left=0.08, right=0.99, top=0.95, bottom=0.09, wspace=0.25, hspace=0.42)
    st.save(fig, "fig09_calibration")


# --------------------------------------------------------------------------- F10
def _logticks(ax, ticks):
    from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_yticklabels([f"{t:g}" for t in ticks])


def fig_repeat():
    t = J("theory_checks.json")["P3"]
    m = J("microsim.json")["repeat"]
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.6))
    ax = axes[0]
    lag = np.arange(1, len(t["rvr_flag"]) + 1) * t["window_weeks"]
    for key, lab, c in [("rvr_flag", "flag only (frailty)", st.OI["blue"]),
                        ("rvr_boost", "boost only", st.OI["vermillion"]),
                        ("rvr_both", "flag + boost", "k")]:
        ax.plot(lag, t[key], "o-", ms=2.5, lw=1.1, color=c, label=lab)
    ax.axhline(t["theory_flag_level_gamma_k1"], color=st.OI["blue"], ls=":", lw=0.9,
               label="flag level (theory)")
    ax.set_yscale("log")
    ax.set_xlabel("Weeks after the reference window")
    ax.set_ylabel("Repeat-victimisation ratio")
    _logticks(ax, [0.5, 1, 2, 5, 10, 20])
    ax.set_ylim(0.5, 20)
    ax.set_title("(a) Proposition 4: flag is flat, boost decays")
    ax.legend(loc="upper right")
    ax = axes[1]
    lag = np.arange(1, len(m["rvr"]) + 1) * m["window_weeks"]
    ax.plot(lag, m["rvr"], "o-", ms=2.5, color="k", label="with boost (central)")
    ax.plot(lag, m["rvr_no_boost"], "o-", ms=2.5, color=st.OI["blue"], label="boost switched off")
    ax.axhline(m["decomp"][0], color="0.4", ls=":", lw=0.9, label="long-lag plateau (flag)")
    ax.set_yscale("log")
    ax.set_xlabel("Weeks after the reference window")
    _logticks(ax, [0.5, 1, 2, 5, 10, 20])
    ax.set_ylim(0.5, 20)
    ax.set_title("(b) Thai microsimulation (S3)")
    ax.legend(loc="upper right")
    fig.subplots_adjust(left=0.09, right=0.99, top=0.9, bottom=0.16, wspace=0.2)
    st.save(fig, "fig10_repeat")


# --------------------------------------------------------------------------- F11
def fig_policy():
    p = pd.read_csv(os.path.join(RES, "policies.csv"))
    piv = p.pivot(index="policy", columns="scenario", values="net")
    fam = p.drop_duplicates("policy").set_index("policy")["family"]
    order = piv["S3"].sort_values().index.tolist()
    fig, axes = plt.subplots(1, 2, figsize=(W, 3.3), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    y = np.arange(len(order))
    for i, pol in enumerate(order):
        v = piv.loc[pol]
        ax.plot([v.min(), v.max()], [i, i], color=st.POL_COL[fam[pol]], lw=2.2, alpha=0.5,
                solid_capstyle="round")
        for s, mk in [("S1", "o"), ("S2", "s"), ("S3", "D")]:
            ax.plot(v[s], i, mk, color=st.POL_COL[fam[pol]], ms=3.8,
                    mfc="white" if s == "S2" else st.POL_COL[fam[pol]])
    ax.axvline(0, color="0.3", lw=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels(order)
    ax.set_xlabel("Net welfare, THB per adult per year")
    ax.set_title("(a) Net welfare by policy and scenario")
    h = [Line2D([], [], marker=mk, ls="", color="0.3", ms=4, mfc=("white" if s == "S2" else "0.3"),
                label=s) for s, mk in [("S1", "o"), ("S2", "s"), ("S3", "D")]]
    ax.legend(handles=h, loc="lower right", ncol=3, columnspacing=0.8, handletextpad=0.2)
    ax = axes[1]
    s3 = p[p.scenario == "S3"].set_index("policy").reindex(order)
    ax.barh(y, s3.averted, color=st.OI["green"], height=0.6, label="losses averted")
    ax.barh(y, -s3.fa_cost.clip(lower=0), color=st.OI["vermillion"], height=0.6,
            label="genuine messages lost")
    ax.barh(y, s3.fa_cost.clip(upper=0).abs(), left=s3.averted, color=st.OI["sky"], height=0.6,
            label="genuine messages gained")
    neg = -s3.fa_cost.clip(lower=0)
    ax.barh(y, -s3.cost, left=neg, color="0.6", height=0.6, label="delivery cost")
    ax.plot(s3.net, y, "D", color="k", ms=3.5, label="net")
    ax.axvline(0, color="0.3", lw=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels([])
    ax.set_xlabel("THB per adult per year (S3)")
    ax.set_title("(b) Components, scenario S3")
    hh, ll = ax.get_legend_handles_labels()
    fig.legend(hh, ll, loc="lower center", ncol=5, fontsize=7.5, handlelength=1.0,
               columnspacing=1.0, bbox_to_anchor=(0.62, 0.0))
    lo = min(-s3.fa_cost.clip(lower=0).max() - s3.cost.max(), s3.net.min()) * 1.15
    hi = (s3.averted + s3.fa_cost.clip(upper=0).abs()).max() * 1.08
    ax.set_xlim(min(lo, -100), hi)
    fig.subplots_adjust(left=0.27, right=0.98, top=0.91, bottom=0.22, wspace=0.05)
    st.save(fig, "fig11_policy")


# --------------------------------------------------------------------------- F12
def fig_sensitivity():
    from . import microsim as ms
    from . import sensitivity as se
    s = J("sensitivity.json")
    names = {"incidence": "Incidence", "mean_loss": "Mean loss", "q": "Completion $q$",
             "r": "Reporting ratio $r$", "legit_ref": "Genuine-action anchor",
             "B": "Value of genuine msg $B$", "nu": "Genuine msgs per week $\\nu$",
             "sigma_c": "Dispersion of $c$", "dc_V": "Warning effect $\\Delta c$",
             "dd_T": "Training effect $\\Delta d$", "cost_T": "Training cost",
             "omega": "Decomposition weight $\\omega$"}
    stV = pd.Series(s["sobol"]["net_V"]["ST"])
    stT = pd.Series(s["sobol"]["net_T"]["ST"])
    order = (stV + stT).sort_values().index
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.9), gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axes[0]
    y = np.arange(len(order))
    ax.barh(y + 0.2, stV[order].clip(lower=0), 0.38, color=st.OI["vermillion"],
            label="universal vigilance")
    ax.barh(y - 0.2, stT[order].clip(lower=0), 0.38, color=st.OI["green"],
            label="universal training")
    ax.set_yticks(y)
    ax.set_yticklabels([names[o] for o in order])
    ax.set_xlabel("Sobol total-order index")
    ax.legend(loc="lower right")
    ax.set_title("(a) What drives net welfare")
    ax = axes[1]
    rng = np.random.default_rng(3)
    pop0 = ms.thai_population(12_000, rng)
    Bs = np.linspace(10, 200, 20)
    for om, c, lab in [(0.0, st.SCEN_COL["S1"], "$\\omega=0$ (S1)"),
                       (0.5, st.SCEN_COL["S3"], "$\\omega=0.5$ (S3)"),
                       (1.0, st.SCEN_COL["S2"], "$\\omega=1$ (S2)")]:
        v = []
        for B in Bs:
            p = dict(ms.CENTRAL)
            p["B"] = B
            v.append(se.outputs(pop0, p, om)["net_V"])
        ax.plot(Bs, v, color=c, label=lab)
    ax.axhline(0, color="0.3", lw=0.6)
    be = s["breakeven_B_vigilance"]
    ax.axvline(be, color="0.5", lw=0.7, ls=":")
    yl = ax.get_ylim()
    ax.text(be + 6, yl[1] - 0.03 * (yl[1] - yl[0]), f"break-even\n$B$ = {be:.0f} THB",
            fontsize=7.5, va="top", ha="left")
    ax.axvline(ms.CENTRAL["B"], color="0.5", lw=0.7, ls="--")
    ax.text(ms.CENTRAL["B"] - 6, yl[1] - 0.03 * (yl[1] - yl[0]), "central $B$", fontsize=7.5,
            va="top", ha="right")
    ax.set_xlabel("Value of a genuine message $B$, THB")
    ax.set_ylabel("Net welfare of universal vigilance")
    ax.legend(loc="lower left", fontsize=7, handlelength=1.4)
    ax.set_title("(b) The vigilance tax depends on $B$")
    fig.subplots_adjust(left=0.24, right=0.99, top=0.91, bottom=0.15, wspace=0.35)
    st.save(fig, "fig12_sensitivity")


# --------------------------------------------------------------------------- F13
def fig_power():
    ps = pd.read_csv(os.path.join(RES, "power_summary.csv"))
    pm = J("probit_mc.json")
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.6), gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axes[0]
    for col, lab, c, ls in [("test_act_scam|V|mde", "act on scam", st.OI["vermillion"], "-"),
                            ("test_act_legit|V|mde", "act on genuine", st.OI["blue"], "-")]:
        ax.plot(ps.n, ps[col] * 100, "o", ls=ls, color=c, ms=3.5, label=lab)
    ax.axvline(4000, color="0.5", lw=0.7, ls=":")
    ax.text(4150, 2.55, "design\nN = 4,000", fontsize=7.5, va="top")
    ax.set_xlabel("Respondents, N")
    ax.set_ylabel("MDE, percentage points")
    ax.set_ylim(0, 3.0)
    ax.legend(loc="upper right")
    ax.set_title("(a) Minimum detectable effects")
    ax = axes[1]
    labs = ["V on $d$\n(true: none)", "T on $d$\n(true: +)", "V on $c$\n(true: +)",
            "T on $c$\n(true: none)"]
    hau = [pm["hautus_dV"]["reject"], pm["hautus_dT"]["reject"], np.nan, np.nan]
    prb = [pm["dd_V"]["reject"], pm["dd_T"]["reject"], pm["dc_V"]["reject"],
           pm["dc_T"]["reject"]]
    x = np.arange(4)
    ax.bar(x - 0.19, np.nan_to_num(hau), 0.36, color="0.6", label="person-level $d'$ (Hautus)")
    ax.bar(x + 0.19, prb, 0.36, color=st.OI["green"], label="message-level probit")
    ax.axhline(0.05, color="k", lw=0.7, ls=":", label="5% nominal size")
    ax.text(2 - 0.19, 0.09, "n/a", fontsize=7, ha="center", color="0.4")
    ax.text(3 - 0.19, 0.09, "n/a", fontsize=7, ha="center", color="0.4")
    for i, v in enumerate(hau):
        if not np.isnan(v):
            ax.text(i - 0.19, v + 0.02, f"{v:.2f}", ha="center", fontsize=7)
    for i, v in enumerate(prb):
        ax.text(i + 0.19, v + 0.02, f"{v:.2f}", ha="center", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(labs)
    ax.set_ylim(0, 1.28)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel("Rejection rate (40 runs)")
    ax.legend(loc="upper center", ncol=2, fontsize=7, columnspacing=0.6, handlelength=1.2)
    ax.set_ylim(0, 1.45)
    ax.set_title("(b) Separating $c$ from $d$")
    fig.subplots_adjust(left=0.08, right=0.99, top=0.9, bottom=0.2, wspace=0.27)
    st.save(fig, "fig13_power")


# --------------------------------------------------------------------------- F14
def fig_hte():
    dr = pd.read_csv(os.path.join(RES, "dry_run_cate.csv"))
    d = J("dry_run.json")
    mc = pd.read_csv(os.path.join(RES, "hte_mc.csv"))
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.45), gridspec_kw={"width_ratios": [1, 1, 1.25]})
    ax = axes[0]
    ax.scatter(dr.tau_true, dr.S, s=2, alpha=0.25, color=st.OI["blue"], lw=0, rasterized=True)
    ax.set_xlabel("True effect on latent $d$")
    ax.set_ylabel("Forest estimate (measured $d'$)")
    r = d["hte"]["corr_true_est"]
    ax.text(0.04, 0.96, f"r = {r:.2f}", transform=ax.transAxes, va="top", fontsize=7.5)
    ax.set_title("(a) Dry run: CATE recovery")
    ax = axes[1]
    g = np.array(d["hte"]["rate"]["grid"])
    ax.plot(g * 100, d["hte"]["rate"]["toc"], color=st.OI["blue"], label="estimated")
    att = d["hte"]["attenuation"]
    ax.plot(g * 100, np.array(d["hte"]["toc_true"]) * att, color="k", ls="--",
            label="true (scaled)")
    ax.axhline(0, color="0.4", lw=0.6)
    ax.set_xlabel("Share treated, ranked by forest (%)")
    ax.set_ylabel("Gain over average effect")
    ax.legend(loc="upper right")
    ax.set_title("(b) Targeting operator curve")
    ax = axes[2]
    designs = [(4000, 16), (4000, 32), (8000, 16), (8000, 32)]
    rules = [("val_oracle", "oracle", "k"), ("val_tree", "policy tree", st.OI["green"]),
             ("val_low_digital", "low digital literacy", st.OI["sky"]),
             ("val_all", "train all", "0.6"), ("val_age60", "age 60+", st.OI["orange"])]
    x = np.arange(len(designs))
    w = 0.16
    for k, (col, lab, c) in enumerate(rules):
        v = [mc[(mc.n == n) & (mc.n_test_msgs == m)][col].mean() for n, m in designs]
        ax.bar(x + (k - 2) * w, v, w, color=c, label=lab)
    ax.set_xticks(x)
    ax.set_xticklabels([f"N={n//1000}k\n{m} msgs" for n, m in designs])
    ax.set_ylabel("Policy value (measured $d'$ units)")
    ax.axhline(0, color="0.4", lw=0.6)
    ax.legend(loc="upper left", fontsize=7, ncol=2, columnspacing=0.6, handlelength=1.0)
    ax.set_ylim(0, 0.17)
    ax.set_title("(c) Who to train: 20 runs per design")
    fig.subplots_adjust(left=0.07, right=0.99, top=0.89, bottom=0.21, wspace=0.42)
    st.save(fig, "fig14_hte")


# --------------------------------------------------------------------------- F15 (appendix)
def fig_lures():
    lt = pd.read_csv(os.path.join(PROC, "thai_sms_lures.csv"))
    lt = lt.sort_values("share")
    fig, ax = plt.subplots(figsize=(W * 0.62, 2.4))
    y = np.arange(len(lt))
    ax.barh(y, lt.share * 100, color=st.OI["blue"], height=0.6)
    for i, (s, l) in enumerate(zip(lt.share, lt.link_share)):
        ax.text(s * 100 + 0.6, i, f"{s*100:.0f}%  (link in {l*100:.0f}%)", va="center",
                fontsize=7)
    ax.set_yticks(y)
    ax.set_yticklabels(lt.lure)
    ax.set_xlim(0, 52)
    ax.set_xlabel("Share of scam SMS in the Thai corpus, %")
    fig.subplots_adjust(left=0.34, right=0.98, top=0.97, bottom=0.18)
    st.save(fig, "fig15_lures")


def fig_thai():
    from . import microsim as ms
    from .thai import internet_by_group, thai_facts
    f = thai_facts()
    m = J("microsim.json")
    v, r = m["validation"], m["repeat"]
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.7), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    x = np.arange(len(AGES))
    au = ms.au_targets(ms.CENTRAL_AU, thai=False).expo_rel.reindex(AGES)
    th = ms.au_targets(ms.CENTRAL, thai=True).expo_rel.reindex(AGES)
    net = internet_by_group(f).reindex(AGES)
    ax.bar(x, net * 100, 0.6, color="0.85", label="Thai internet use, % (NSO)")
    ax2 = ax.twinx()
    ax2.plot(x, au, "o--", color=st.OI["blue"], ms=3.5, label="Australian gradient")
    ax2.plot(x, th, "s-", color=st.OI["vermillion"], ms=3.5, label="Thai-adjusted")
    ax2.set_ylim(0, 2.15)
    ax2.set_ylabel("Relative exposure (mean = 1)")
    ax2.spines["right"].set_visible(True)
    ax.set_ylim(0, 160)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Internet use, %")
    ax.set_xticks(x)
    ax.set_xticklabels(AGES)
    ax.set_xlabel("Age group")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7)
    ax.set_title("(a) Exposure: Thai adjustment")
    ax = axes[1]
    rows = [("Victims aged\n31-40", 100 * v["share_events_31_40_model"], None,
             100 * f["police_share_31_40"], "police 2025"),
            ("Repeat\nvictims", 100 * r["stats"]["repeat_share_of_victims"],
             100 * r["stats_high_repeat"]["repeat_share_of_victims"], 100 * f["gasa_repeat"],
             "GASA survey"),
            ("Adults losing\nmoney a year", 100 * ms.CENTRAL["incidence"], None,
             100 * f["gasa_lost"], "GASA survey")]
    y = np.arange(len(rows))[::-1]
    for yi, (lab, mod, hi, dat, src) in zip(y, rows):
        if hi is not None:
            ax.plot([mod, hi], [yi, yi], color="0.6", lw=2.0, solid_capstyle="round")
            ax.plot(hi, yi, "D", color="0.6", ms=4.5, mfc="white")
        ax.plot(mod, yi, "D", color="k", ms=4.5)
        ax.plot(dat, yi, "o", color=st.OI["orange"], ms=5.5)
        ax.text(dat, yi + 0.2, src, fontsize=7, ha="center", va="bottom", color=st.OI["orange"])
    lo = 100 * f["police_cases_2025"] / 58.45e6
    ax.plot(lo, y[2], "o", color=st.OI["orange"], ms=5.5, mfc="white")
    ax.text(lo + 1.2, y[2] - 0.22, "police cases per adult", fontsize=7, ha="left", va="top",
            color=st.OI["orange"])
    ax.set_yticks(y)
    ax.set_yticklabels([rw[0] for rw in rows])
    ax.set_xlim(0, 68)
    ax.set_ylim(-0.75, 2.6)
    ax.set_xlabel("% of victims (rows 1-2) or of adults (row 3)")
    hh = [Line2D([], [], marker="D", ls="", color="k", ms=4.5, label="model (central)"),
          Line2D([], [], marker="D", ls="", color="0.6", mfc="white", ms=4.5,
                 label="model (high repeat)"),
          Line2D([], [], marker="o", ls="", color=st.OI["orange"], ms=5.5, label="Thai data")]
    ax.legend(handles=hh, loc="lower right", fontsize=7)
    ax.set_title("(b) Model against Thai data")
    fig.subplots_adjust(left=0.07, right=0.99, top=0.9, bottom=0.17, wspace=0.55)
    st.save(fig, "fig17_thai")


ALL = [fig_sdt, fig_roc, fig_welfare_map, fig_channel_age, fig_freq_sev, fig_decomp, fig_event,
       fig_calibration, fig_repeat, fig_policy, fig_sensitivity, fig_power, fig_hte, fig_lures, fig_thai]

if __name__ == "__main__":
    import sys
    sel = sys.argv[1:]
    fails = []
    for f in ALL:
        if sel and f.__name__ not in sel:
            continue
        try:
            f()
            print("ok", f.__name__)
        except AssertionError as e:
            fails.append(str(e))
            print("AUDIT FAIL", e)
    if fails:
        raise SystemExit(1)
