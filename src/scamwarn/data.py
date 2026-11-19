"""Data loading, provenance manifest and processed tables.

Every raw file is hashed (SHA256) into data/manifest.csv so that each number in
the paper can be traced to a specific file.
"""
from __future__ import annotations

import glob
import hashlib
import io
import json
import os
import zipfile

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(ROOT, "data", "raw")
PROC = os.path.join(ROOT, "data", "processed")

SOURCES = {
    "scamwatch": ("ACCC Scamwatch report data (copy in github.com/naychithanshwe/"
                  "ScamWatchDataAnalysisProject, raw_data/)", "ACCC; repo copy has no licence file"),
    "ftc": ("FTC Consumer Sentinel Network Data Books 2020-2024 (copy in github.com/"
            "dastanhuzaifa/The-Unequal-Cost-of-Fraud)", "US federal government work; repo MIT"),
    "wpp": ("UN World Population Prospects 2024 (github.com/PPgp/wpp2024, popAge1dt; 2023 estimates)",
            "CC BY 3.0 IGO"),
    "latex": ("arXiv preprint style (github.com/kourgeorge/arxiv-style)", "MIT"),
    "thai_sms": ("Thai SMS scam/spam/OTP corpus (github.com/0-Mini-Peak-1/"
                 "Thai-SMS-Scam-Spam-OTP-Dataset)", "no licence: aggregate statistics only, "
                 "not redistributed"),
}

AGE_ORDER = ["18 - 24", "25 - 34", "35 - 44", "45 - 54", "55 - 64", "65 and over"]
AGE_LABEL = {"18 - 24": "18-24", "25 - 34": "25-34", "35 - 44": "35-44",
             "45 - 54": "45-54", "55 - 64": "55-64", "65 and over": "65+"}
AGE_BOUNDS = {"18-24": (18, 24), "25-34": (25, 34), "35-44": (35, 44),
              "45-54": (45, 54), "55-64": (55, 64), "65+": (65, 100)}


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_manifest() -> pd.DataFrame:
    rows = []
    for path in sorted(glob.glob(os.path.join(RAW, "**", "*"), recursive=True)):
        if os.path.isdir(path):
            continue
        rel = os.path.relpath(path, RAW)
        group = rel.split(os.sep)[0]
        src, lic = SOURCES.get(group, ("", ""))
        rows.append({"file": rel, "bytes": os.path.getsize(path), "sha256": sha256(path),
                     "source": src, "licence": lic})
    m = pd.DataFrame(rows)
    m.to_csv(os.path.join(ROOT, "data", "manifest.csv"), index=False)
    return m


# --------------------------------------------------------------------------- Scamwatch
def load_scamwatch() -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(RAW, "scamwatch", "ScamWatchReport*.csv")))
    df = pd.concat([pd.read_csv(f, encoding="utf-8-sig") for f in files], ignore_index=True)
    df = df.rename(columns={"StartOfMonth": "month", "Address_State": "state",
                            "Scam___Contact_Mode": "channel", "Complainant_Age": "age",
                            "Complainant_Gender": "gender", "Category_Level_2": "cat2",
                            "Category_Level_3": "cat3", "Number_of_reports": "reports"})
    df["loss"] = (df["Amount_lost"].astype(str).str.replace(r"[\$,]", "", regex=True)
                  .astype(float))
    df = df.drop(columns=["Amount_lost"])
    df["month"] = pd.to_datetime(df["month"])
    df["pos"] = df["loss"] > 0
    return df


def scamwatch_age_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Bounds on the share of reports involving a loss, by age.

    A row is a cell (month x state x channel x age x gender x category) with a
    total loss and a report count. If loss > 0, between 1 and n reports in the
    cell involved a loss, which gives sharp bounds; cells with n = 1 are exact.
    """
    d = df[df.age.isin(AGE_ORDER)].copy()
    g = d.groupby("age")
    out = pd.DataFrame({
        "reports": g.reports.sum(),
        "loss_total": g.loss.sum(),
        "share_lb": g.apply(lambda x: x.pos.sum() / x.reports.sum()),
        "share_ub": g.apply(lambda x: x.loc[x.pos, "reports"].sum() / x.reports.sum()),
        "share_n1": g.apply(lambda x: x.loc[x.reports == 1, "pos"].mean()),
    }).reindex(AGE_ORDER)
    out["share_mid"] = 0.5 * (out.share_lb + out.share_ub)
    out["loss_per_report"] = out.loss_total / out.reports
    out["loss_per_lossreport_lb"] = out.loss_total / (out.share_ub * out.reports)
    out["loss_per_lossreport_ub"] = out.loss_total / (out.share_lb * out.reports)
    out.index = [AGE_LABEL[a] for a in out.index]
    return out


def scamwatch_panel(df: pd.DataFrame) -> pd.DataFrame:
    """Monthly channel x age panel (known ages only) for the event study."""
    d = df[df.age.isin(AGE_ORDER)]
    p = (d.groupby(["month", "channel", "age"]).agg(reports=("reports", "sum"),
                                                     loss=("loss", "sum")).reset_index())
    p["age"] = p.age.map(AGE_LABEL)
    return p


# --------------------------------------------------------------------------- FTC
def load_ftc_age() -> pd.DataFrame:
    a = pd.read_csv(os.path.join(RAW, "ftc", "age_impact.csv"))
    return a


def verify_ftc_against_raw() -> dict:
    """Re-read the official FTC CSVs inside each zip and compare with processed tables."""
    a = load_ftc_age()
    checks = {}
    for y in range(2020, 2025):
        z = zipfile.ZipFile(os.path.join(RAW, "ftc", f"ftc_consumer_sentinel_{y}.zip"))
        name = [n for n in z.namelist() if "Losses_by_Age" in n][0]
        txt = z.read(name).decode("utf-8", "ignore")
        raw = pd.read_csv(io.StringIO(txt), skiprows=2).dropna(subset=["Age Range"])
        raw = raw[raw["Age Range"].astype(str).str.contains(r"\d")]
        col = [c for c in raw.columns if "Reports" in c][0]
        n_raw = pd.to_numeric(raw[col].astype(str).str.replace(",", ""), errors="coerce")
        n_raw = n_raw.dropna().astype(int).values
        n_proc = a[a.year == y].sort_values("age_order").reports.values
        checks[str(y)] = bool(len(n_raw) == len(n_proc) and np.all(n_raw == n_proc))
    return checks


# --------------------------------------------------------------------------- WPP
def load_wpp(country_codes=(764, 36), year=2023) -> pd.DataFrame:
    import pyreadr
    r = pyreadr.read_r(os.path.join(RAW, "wpp", "popAge1dt.rda"))
    p = list(r.values())[0]
    p = p[(p.country_code.isin(country_codes)) & (p.year == year)].copy()
    p["age"] = p["age"].astype(int)
    p["country"] = p.country_code.map({764: "Thailand", 36: "Australia"})
    return p[["country_code", "country", "year", "age", "popM", "popF", "pop"]]


def adult_age_groups(wpp: pd.DataFrame, code: int) -> pd.Series:
    p = wpp[wpp.country_code == code]
    out = {}
    for lab, (lo, hi) in AGE_BOUNDS.items():
        out[lab] = p[(p.age >= lo) & (p.age <= hi)]["pop"].sum() * 1000.0
    return pd.Series(out)


# --------------------------------------------------------------------------- Thai SMS
LURES = {
    "Gambling/online casino": ["บาคาร่า", "สล็อต", "คาสิโน", "แทงบอล", "เว็บตรง", "ฝากถอน", "เครดิตฟรี",
                               "ยูฟ่า", "pg", "slot", "casino"],
    "Loan/credit": ["สินเชื่อ", "เงินกู้", "กู้", "อนุมัติ", "วงเงิน", "ผ่อน", "ดอกเบี้ย"],
    "Job/task": ["งาน", "รายได้", "สมัคร", "รับสมัคร", "ทำงาน", "ค่าคอม", "คอมมิชชั่น", "ไลค์"],
    "Prize/refund/benefit": ["รางวัล", "โชค", "คืนเงิน", "เงินคืน", "ได้รับสิทธิ์", "สิทธิ", "ภาษี", "เยียวยา",
                             "ของขวัญ", "ฟรี"],
    "Account/security alert": ["บัญชี", "ระงับ", "ยืนยันตัวตน", "อายัด", "ผิดปกติ", "ล็อก", "รหัส",
                               "อัปเดต", "อัพเดท", "ปลดล็อก"],
    "Parcel/delivery": ["พัสดุ", "ขนส่ง", "จัดส่ง", "ไปรษณีย์", "kerry", "flash", "ศุลกากร"],
    "Investment": ["ลงทุน", "หุ้น", "กำไร", "ปันผล", "คริปโต", "crypto", "เทรด", "forex"],
    "Utility/government": ["ค่าไฟ", "การไฟฟ้า", "ประปา", "กรม", "ตำรวจ", "หมายศาล", "ประกันสังคม"],
}


def thai_sms_lures() -> pd.DataFrame:
    """Aggregate lure taxonomy for the Thai scam SMS corpus (no message text is kept)."""
    import re
    rows = []
    for label in ["scam", "spam", "ok", "otp"]:
        with open(os.path.join(RAW, "thai_sms", f"{label}.txt"), encoding="utf-8",
                  errors="ignore") as f:
            msgs = [m.strip() for m in f.read().split("\n") if m.strip()]
        for m in msgs:
            low = m.lower()
            lure = "Other/unclassified"
            for k, words in LURES.items():
                if any(w.lower() in low for w in words):
                    lure = k
                    break
            rows.append({"corpus": label, "lure": lure,
                         "has_link": bool(re.search(r"(https?://|www\.|\.\w{2,3}/|bit\.ly|line\.me)",
                                                    low)),
                         "has_line_id": "line" in low or "ไลน์" in m or "แอด" in m})
    return pd.DataFrame(rows)


def build_all() -> dict:
    os.makedirs(PROC, exist_ok=True)
    man = build_manifest()
    sw = load_scamwatch()
    prof = scamwatch_age_profile(sw)
    prof.to_csv(os.path.join(PROC, "scamwatch_age_profile.csv"))
    panel = scamwatch_panel(sw)
    panel.to_csv(os.path.join(PROC, "scamwatch_panel.csv.gz"), index=False)
    yearly = sw.groupby(sw.month.dt.year).agg(reports=("reports", "sum"),
                                              loss=("loss", "sum"),
                                              months=("month", "nunique"))
    yearly.to_csv(os.path.join(PROC, "scamwatch_yearly.csv"))
    ch = (sw[sw.age.isin(AGE_ORDER)].groupby(["age", "channel"])
          .agg(reports=("reports", "sum"), loss=("loss", "sum"),
               pos_cells=("pos", "sum")).reset_index())
    ch["age"] = ch.age.map(AGE_LABEL)
    ch.to_csv(os.path.join(PROC, "scamwatch_age_channel.csv"), index=False)
    wpp = load_wpp()
    wpp.to_csv(os.path.join(PROC, "wpp2024_th_au_2023.csv"), index=False)
    lures = thai_sms_lures()
    lure_tab = (lures[lures.corpus == "scam"].groupby("lure")
                .agg(n=("lure", "size"), link_share=("has_link", "mean"),
                     line_share=("has_line_id", "mean")))
    lure_tab["share"] = lure_tab.n / lure_tab.n.sum()
    lure_tab.sort_values("n", ascending=False).to_csv(os.path.join(PROC, "thai_sms_lures.csv"))
    corp = lures.groupby("corpus").agg(n=("lure", "size"), link_share=("has_link", "mean"))
    corp.to_csv(os.path.join(PROC, "thai_sms_corpus_summary.csv"))
    # 2024 cross-check against the independent six-state copy
    c = pd.read_csv(os.path.join(RAW, "scamwatch", "crosscheck_scam-reports-2024.csv"),
                    encoding="utf-8-sig")
    six = c.Address_State.unique().tolist()
    a24 = sw[(sw.month.dt.year == 2024) & (sw.state.isin(six))]
    xchk = {"copyB_reports": int(c.Number_of_reports.sum()),
            "copyA_same_states_reports": int(a24.reports.sum()),
            "match": bool(int(c.Number_of_reports.sum()) == int(a24.reports.sum()))}
    info = {"manifest_files": int(len(man)),
            "scamwatch_rows": int(len(sw)),
            "scamwatch_reports": int(sw.reports.sum()),
            "scamwatch_loss_aud": float(sw.loss.sum()),
            "scamwatch_first_month": str(sw.month.min().date()),
            "scamwatch_last_month": str(sw.month.max().date()),
            "scamwatch_n_months": int(sw.month.nunique()),
            "scamwatch_missing_months": [str(m.date()) for m in
                                         pd.date_range(sw.month.min(), sw.month.max(), freq="MS")
                                         if m not in set(sw.month)],
            "scamwatch_known_age_share": float(sw[sw.age.isin(AGE_ORDER)].reports.sum()
                                               / sw.reports.sum()),
            "scamwatch_cells_n1_share": float((sw.reports == 1).mean()),
            "crosscheck_2024": xchk,
            "ftc_raw_match": verify_ftc_against_raw(),
            "thai_sms_scam_n": int((lures.corpus == "scam").sum())}
    with open(os.path.join(PROC, "data_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    return info


if __name__ == "__main__":
    print(json.dumps(build_all(), indent=2))
