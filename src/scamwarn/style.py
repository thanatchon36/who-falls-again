"""House style and automated figure audit.

Every figure is saved through `save()`, which (1) draws the figure at its final
printed size, (2) collects the bounding box of every visible text artist, and
(3) fails if any two texts overlap, any text leaves the canvas, or any font is
smaller than MIN_PT. Results are appended to figures/figure_audit.json.
"""
from __future__ import annotations

import itertools
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.text import Text  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FIG = os.path.join(ROOT, "paper", "figures")
MIN_PT = 7.0
TEXTW = 6.5          # inches, arXiv style text width (US letter, 1in margins)

# Okabe-Ito colour-blind-safe palette
OI = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
      "yellow": "#F0E442", "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7",
      "grey": "#7F7F7F"}
AGE_COL = {"18-24": "#9ecae1", "25-34": "#6baed6", "35-44": "#4292c6", "45-54": "#2171b5",
           "55-64": "#08519c", "65+": "#08306b"}
SCEN_COL = {"S1": OI["blue"], "S2": OI["vermillion"], "S3": OI["green"]}
POL_COL = {"universal": OI["grey"], "age": OI["orange"], "risk": OI["sky"],
           "cate": OI["green"]}


def setup():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "lines.linewidth": 1.3, "axes.grid": False, "legend.frameon": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
        "axes.titlepad": 6, "axes.titleweight": "normal", "axes.titlelocation": "left",
    })


def panel_label(ax, s, x=-0.02, y=1.02):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9, fontweight="bold",
            va="bottom", ha="right")


def _hidden_ticklabels(fig):
    """Tick labels whose tick lies outside the view interval are never drawn."""
    hidden = set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            span = hi - lo
            for tk in axis.get_major_ticks() + axis.get_minor_ticks():
                loc = tk.get_loc()
                if loc is None or loc < lo - 1e-9 * span or loc > hi + 1e-9 * span:
                    hidden.add(id(tk.label1))
                    hidden.add(id(tk.label2))
    return hidden


def _texts(fig):
    out = []
    hidden = _hidden_ticklabels(fig)
    for t in fig.findobj(Text):
        if id(t) in hidden:
            continue
        if not t.get_visible() or not t.get_text().strip():
            continue
        if t.get_alpha() == 0:
            continue
        out.append(t)
    return out


def audit(fig, name, allow=()):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    W, H = fig.bbox.width, fig.bbox.height
    items = []
    problems = []
    for t in _texts(fig):
        bb = t.get_window_extent(r)
        if bb.width == 0 or bb.height == 0:
            continue
        items.append((t, bb))
        if t.get_fontsize() < MIN_PT - 1e-6:
            problems.append(f"small font {t.get_fontsize():.1f}pt: '{t.get_text()[:30]}'")
        tol = 1.0
        if bb.x0 < -tol or bb.y0 < -tol or bb.x1 > W + tol or bb.y1 > H + tol:
            problems.append(f"outside canvas: '{t.get_text()[:30]}'")
    for (t1, b1), (t2, b2) in itertools.combinations(items, 2):
        shrink = 0.5
        if (b1.x0 + shrink < b2.x1 - shrink and b2.x0 + shrink < b1.x1 - shrink
                and b1.y0 + shrink < b2.y1 - shrink and b2.y0 + shrink < b1.y1 - shrink):
            pair = (t1.get_text()[:25], t2.get_text()[:25])
            if any(a in pair[0] or a in pair[1] for a in allow):
                continue
            problems.append(f"overlap: '{pair[0]}' x '{pair[1]}'")
    return {"figure": name, "n_texts": len(items), "problems": problems}


def _data_points(ax, r):
    """Display-space points of the data drawn in an axes: lines (densified),
    error bars, markers and bars. Large scatter clouds and images are treated
    as background and skipped."""
    import numpy as np
    from matplotlib.collections import LineCollection, PathCollection, QuadMesh
    from matplotlib.patches import Rectangle
    pts = []
    clip = ax.get_window_extent(r)

    def add_path(xy):
        xy = np.asarray(xy, float)
        if len(xy) == 0:
            return
        if len(xy) == 1:
            pts.append(xy)
            return
        for a, b in zip(xy[:-1], xy[1:]):
            if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
                continue
            n = int(max(2, np.hypot(*(b - a)) / 1.5))
            t = np.linspace(0, 1, n)[:, None]
            pts.append(a + t * (b - a))

    for ln in ax.lines:
        if not ln.get_visible():
            continue
        xy = ln.get_transform().transform(np.column_stack(ln.get_data()).astype(float))
        if ln.get_linestyle() not in ("None", "", " ") and ln.get_linewidth() > 0:
            add_path(xy)
        else:
            pts.append(xy)
    for col in ax.collections:
        if not col.get_visible() or isinstance(col, QuadMesh):
            continue
        if isinstance(col, PathCollection):
            off = col.get_offsets()
            if len(off) > 300:
                continue
            pts.append(col.get_offset_transform().transform(np.asarray(off, float)))
        elif isinstance(col, LineCollection):
            for path in col.get_paths():
                add_path(col.get_transform().transform(path.vertices))
    for pa in ax.patches:
        if isinstance(pa, Rectangle) and pa.get_visible() and pa.get_alpha() != 0:
            bb = pa.get_window_extent(r)
            if bb.width > 0 and bb.height > 0 and pa.get_facecolor()[3] > 0.5 \
                    and bb.width < clip.width * 0.95:
                xs = np.linspace(bb.x0, bb.x1, max(2, int(bb.width / 2)))
                ys = np.linspace(bb.y0, bb.y1, max(2, int(bb.height / 2)))
                X, Y = np.meshgrid(xs, ys)
                pts.append(np.column_stack([X.ravel(), Y.ravel()]))
    if not pts:
        return np.zeros((0, 2))
    P = np.vstack(pts)
    inside = ((P[:, 0] >= clip.x0) & (P[:, 0] <= clip.x1)
              & (P[:, 1] >= clip.y0) & (P[:, 1] <= clip.y1))
    return P[inside]


def audit_data(fig, allow=()):
    """Text and legends must not sit on top of plotted data."""
    import numpy as np
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    problems = []
    for ax in fig.axes:
        P = _data_points(ax, r)
        if len(P) == 0:
            continue
        boxes = []
        for t in ax.texts:
            if t.get_visible() and t.get_text().strip() and t.get_bbox_patch() is None:
                # text box only (an Annotation's extent would include its leader line)
                boxes.append((t.get_text()[:30], Text.get_window_extent(t, r)))
        lg = ax.get_legend()
        if lg is not None and lg.get_visible():
            boxes.append(("legend", lg.get_window_extent(r)))
        for lab, bb in boxes:
            if any(a in lab for a in allow):
                continue
            m = 1.0
            hit = ((P[:, 0] > bb.x0 + m) & (P[:, 0] < bb.x1 - m)
                   & (P[:, 1] > bb.y0 + m) & (P[:, 1] < bb.y1 - m))
            if hit.any():
                problems.append(f"'{lab}' sits on data ({int(hit.sum())} pts)")
    return problems


def save(fig, name, allow=()):
    os.makedirs(FIG, exist_ok=True)
    rep = audit(fig, name, allow)
    rep["problems"] += audit_data(fig, allow)
    path = os.path.join(FIG, name + ".pdf")
    fig.savefig(path, bbox_inches=None)
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=200, bbox_inches=None)
    plt.close(fig)
    log = os.path.join(FIG, "figure_audit.json")
    data = {}
    if os.path.exists(log):
        with open(log) as f:
            data = json.load(f)
    data[name] = rep
    with open(log, "w") as f:
        json.dump(data, f, indent=1)
    if rep["problems"]:
        raise AssertionError(f"{name}: " + "; ".join(rep["problems"]))
    return rep
