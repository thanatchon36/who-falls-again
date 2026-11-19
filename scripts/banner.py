"""Dark README banner built from the welfare map. Run: PYTHONPATH=src python3 scripts/banner.py"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

from scamwarn import microsim as ms  # noqa: E402
from scamwarn.sdt import act_legit, c_star, miss  # noqa: E402

BG, AMBER, RED, CREAM = "#0b1020", "#f5a623", "#b0560f", "#ffe8a3"
OUT = os.path.join(os.path.dirname(__file__), "..", "docs", "assets", "banner.png")

p = ms.CENTRAL
lam, nu = 0.02, p["nu"]
pi = lam / (lam + nu)
qL, B = p["q"] * p["mean_loss"], p["B"]
dg = np.linspace(0.6, 4.0, 400)
cg = np.linspace(-1.2, 2.8, 200)
Dg, Cg = np.meshgrid(dg, cg)
U = lambda c, d: (1 - pi) * B * act_legit(c, d) - pi * qL * miss(c, d)
dU = 52 * (lam + nu) * (U(Cg + 0.3, Dg) - U(Cg, Dg))
vmax = np.nanpercentile(np.abs(dU), 98)

# hurts -> rust, neutral -> background, helps -> amber
cmap = LinearSegmentedColormap.from_list("night", [RED, BG, AMBER])
fig = plt.figure(figsize=(12, 3.6), facecolor=BG)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_facecolor(BG)
ax.pcolormesh(Dg, Cg, dU, cmap=cmap, norm=TwoSlopeNorm(0, -vmax, vmax), shading="auto", alpha=0.55)
ax.plot(dg, c_star(dg, pi, qL, B), color=CREAM, lw=1.4, alpha=0.8)
ax.contour(Dg, Cg, dU, levels=[0], colors=[CREAM], linewidths=0.8, linestyles="--", alpha=0.6)
pop = ms.calibrate(ms.thai_population(6000, np.random.default_rng(0)), "S3")
ax.scatter(pop.d, pop.c, s=1.5, color=CREAM, alpha=0.35, lw=0)
ax.set_xlim(dg[0], dg[-1])
ax.set_ylim(cg[0], cg[-1])
ax.axis("off")
fig.text(0.04, 0.62, "Who Falls, and Who Falls Again?", color=CREAM, fontsize=30, weight="bold")
fig.text(0.04, 0.48, "Vigilance, discernment and the targeting of scam warnings",
         color=AMBER, fontsize=16)
fig.text(0.04, 0.08, "dots: simulated Thai adults · line: optimal criterion c*(d)",
         color=CREAM, fontsize=9, alpha=0.6)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, dpi=150, facecolor=BG)
print(OUT)
