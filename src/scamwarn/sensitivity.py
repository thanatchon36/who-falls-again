"""Global (Sobol) and one-at-a-time sensitivity of the policy results."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from . import microsim as ms

RES = ms.RES
SOBOL_PARAMS = ["incidence", "mean_loss", "q", "r", "legit_ref", "B", "nu", "sigma_c",
                "dc_V", "dd_T", "cost_T", "omega"]
OMEGA = (0.5, 0.0, 1.0, "share of the age gradient carried by the criterion (0=S1, 1=S2)")


def outputs(pop0, params, omega):
    ms.SCENARIOS["X"] = {"wc": omega, "wd": 2.0 * (1 - omega), "label": "mix"}
    pop = ms.calibrate(pop0, "X", p=params)
    pol = ms.evaluate_policies(pop, p=params).set_index("policy")
    best_simple = max(pol.loc["Highest-risk 20%: vigilance", "net"],
                      pol.loc["Highest-risk 20%: training", "net"],
                      pol.loc["Oldest 20%: vigilance", "net"],
                      pol.loc["Oldest 20%: training", "net"])
    return {"net_V": pol.loc["Universal vigilance", "net"],
            "net_T": pol.loc["Universal training", "net"],
            "net_J": pol.loc["Transfer-time friction", "net"],
            "cate_gain": pol.loc["Oracle CATE 20%", "net"] - best_simple}


def run(n_pop=12_000, n_sobol=128, seed=3):
    from SALib.analyze import sobol
    from SALib.sample import sobol as sobol_sample
    rng = np.random.default_rng(seed)
    pop0 = ms.thai_population(n_pop, rng)
    bounds = []
    for k in SOBOL_PARAMS:
        lo, hi = (OMEGA[1], OMEGA[2]) if k == "omega" else ms.ASSUMPTIONS[k][1:3]
        bounds.append([lo, hi])
    prob = {"num_vars": len(SOBOL_PARAMS), "names": SOBOL_PARAMS, "bounds": bounds}
    X = sobol_sample.sample(prob, n_sobol, calc_second_order=False, seed=seed)
    Y = {k: np.zeros(len(X)) for k in ["net_V", "net_T", "net_J", "cate_gain"]}
    for i, x in enumerate(X):
        p = dict(ms.CENTRAL)
        omega = 0.5
        for name, v in zip(SOBOL_PARAMS, x):
            if name == "omega":
                omega = v
            else:
                p[name] = v
        o = outputs(pop0, p, omega)
        for k in Y:
            Y[k][i] = o[k]
    res = {"n_evals": int(len(X)), "sobol": {}, "share_positive": {}}
    for k, y in Y.items():
        si = sobol.analyze(prob, y, calc_second_order=False, seed=seed)
        res["sobol"][k] = {"S1": dict(zip(SOBOL_PARAMS, si["S1"].tolist())),
                           "ST": dict(zip(SOBOL_PARAMS, si["ST"].tolist())),
                           "ST_conf": dict(zip(SOBOL_PARAMS, si["ST_conf"].tolist()))}
        res["share_positive"][k] = float(np.mean(y > 0))
        res.setdefault("quantiles", {})[k] = np.quantile(y, [0.05, 0.5, 0.95]).tolist()
    # one-at-a-time tornado on all assumptions (central scenario S3 weights)
    base = outputs(pop0, dict(ms.CENTRAL), 0.5)
    tor = []
    for k, (c, lo, hi, desc) in ms.ASSUMPTIONS.items():
        row = {"param": k, "desc": desc, "lo": lo, "hi": hi}
        for lab, v in [("lo", lo), ("hi", hi)]:
            p = dict(ms.CENTRAL)
            p[k] = v
            o = outputs(pop0, p, 0.5)
            row[f"V_{lab}"] = o["net_V"]
            row[f"T_{lab}"] = o["net_T"]
        tor.append(row)
    for lab, v in [("lo", 0.0), ("hi", 1.0)]:
        o = outputs(pop0, dict(ms.CENTRAL), v)
        tor_row = tor_row if lab == "hi" else {"param": "omega", "desc": OMEGA[3], "lo": 0.0,
                                                "hi": 1.0}
        tor_row[f"V_{lab}"] = o["net_V"]
        tor_row[f"T_{lab}"] = o["net_T"]
    tor.append(tor_row)
    tdf = pd.DataFrame(tor)
    tdf.to_csv(os.path.join(RES, "tornado.csv"), index=False)
    res["base"] = base

    # break-even benefit B* at which universal vigilance has zero net welfare
    def f(B):
        p = dict(ms.CENTRAL)
        p["B"] = B
        return outputs(pop0, p, 0.5)["net_V"]

    try:
        res["breakeven_B_vigilance"] = float(brentq(f, 0.5, 300.0))
    except ValueError:
        res["breakeven_B_vigilance"] = None
    res["breakeven_by_omega"] = {}
    for om in [0.0, 0.5, 1.0]:
        def g(B, om=om):
            p = dict(ms.CENTRAL)
            p["B"] = B
            return outputs(pop0, p, om)["net_V"]
        try:
            res["breakeven_by_omega"][str(om)] = float(brentq(g, 0.5, 300.0))
        except ValueError:
            res["breakeven_by_omega"][str(om)] = None
    with open(os.path.join(RES, "sensitivity.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    return res


if __name__ == "__main__":
    r = run()
    print(json.dumps({k: v for k, v in r.items() if k != "sobol"}, indent=1, default=float))
    for k, v in r["sobol"].items():
        st = sorted(v["ST"].items(), key=lambda x: -x[1])[:5]
        print(k, [(a, round(b, 3)) for a, b in st])
