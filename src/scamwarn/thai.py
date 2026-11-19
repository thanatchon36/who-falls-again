"""Thai data collected from official and secondary sources (data/raw/thai_sources).

Used for (i) Thai calibration targets that replace assumptions, and (ii) out-of-sample
validation moments. Every value is read from sources.csv; provenance is recorded.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .data import RAW

SRC = os.path.join(RAW, "thai_sources")


def sources():
    return pd.read_csv(os.path.join(SRC, "sources.csv"))


def _val(s, item, contains, **kw):
    d = s[(s.item_code == item) & s.indicator_en.str.contains(contains, regex=False)]
    for k, v in kw.items():
        d = d[d[k].astype(str) == str(v)]
    if len(d) != 1:
        raise ValueError(f"{item}/{contains}: {len(d)} rows")
    return float(d.value.iloc[0])


def thai_facts():
    s = sources()
    f = {}
    f["police_cases_2025"] = _val(s, "A1", "complaints filed")
    f["police_damage_2025"] = _val(s, "A1", "Total reported damage")
    f["police_mean_loss"] = f["police_damage_2025"] / f["police_cases_2025"]
    f["police_share_31_40"] = _val(s, "A1", "aged 31-40") / 100
    f["gasa_encounter"] = _val(s, "A4", "encountering a scam in past year", period_start="2025-01-01") / 100
    f["gasa_lost"] = _val(s, "A4", "lost money") / 100
    f["gasa_engaged"] = _val(s, "A4", "interacted") / 100
    f["gasa_reported"] = _val(s, "A4", "reported a scam") / 100
    f["gasa_repeat"] = _val(s, "A3", "more than once") / 100
    f["aoc_calls"] = _val(s, "A2", "Calls to AOC 1441 hotline (cumulative)")
    f["aoc_accounts"] = _val(s, "A2", "Bank accounts suspended by AOC 1441 (cumulative)")
    net = s[(s.item_code == "A5") & s.indicator_en.str.contains("internet")]
    f["nso_internet"] = dict(zip(net.breakdown_value, net.value / 100))
    pier = s[s.item_code == "C1"]
    f["pier_n2"] = float(pier[pier.indicator_en.str.contains("phase 2")].value.iloc[0])
    f["pier_closed"] = float(pier[pier.indicator_en.str.contains("closed")].value.iloc[0])
    f["pier_opened"] = float(pier[pier.indicator_en.str.contains("opened")].value.iloc[0])
    f["pier_disclosed_share"] = 1 - (f["pier_closed"] + f["pier_opened"]) / f["pier_n2"]
    return f


def internet_by_group(f=None):
    """Map NSO age groups (15-24, 25-39, 40-59, 60+) to the paper's six groups by
    weighting with single-year ages (uniform within each NSO band)."""
    f = thai_facts() if f is None else f
    net = f["nso_internet"]
    band = lambda a: (net["15-24 ปี"] if a <= 24 else net["25-39 ปี"] if a <= 39
                      else net["40-59 ปี"] if a <= 59 else net["60 ปีขึ้นไป"])
    groups = {"18-24": range(18, 25), "25-34": range(25, 35), "35-44": range(35, 45),
              "45-54": range(45, 55), "55-64": range(55, 65), "65+": range(65, 91)}
    return pd.Series({g: float(np.mean([band(a) for a in r])) for g, r in groups.items()})
