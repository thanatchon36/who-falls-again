"""Heterogeneous treatment effects for the training arm (pre-specified).

Pipeline (two-fold cross-fitting throughout):
  1. nuisance outcome models mu_0, mu_1 (LightGBM) -> doubly robust scores Gamma_i
     (propensity is known: 0.5);
  2. causal forest (econml CausalForestDML) fitted on one fold, CATE predicted on
     the other -> out-of-fold proxy S_i;
  3. BLP: Gamma_i on (1, S_i - mean S) -> beta_1 (ATE), beta_2 (heterogeneity);
  4. GATES by quintile of S; RATE (AUTOC) with bootstrap SE;
  5. depth-2 policy tree on interpretable covariates, evaluated against the
     simulated truth (regret) and against simple rules.
"""
from __future__ import annotations

import json
import os
import time
import warnings

import numpy as np
import pandas as pd

from . import experiment as ex
from . import microsim as ms

warnings.filterwarnings("ignore")
RES = ms.RES
X_COLS = ex.COVARS + ["baseline_dprime", "baseline_crit"]
TREE_COLS = ["age", "digital_z", "edu_z", "finlit_z", "crt_z", "trust_z", "urban"]
COST = 0.25   # treat if the expected gain in measured d' exceeds this threshold


def _lgbm():
    from lightgbm import LGBMRegressor
    return LGBMRegressor(n_estimators=150, learning_rate=0.05, num_leaves=15,
                         min_child_samples=40, subsample=0.8, subsample_freq=1,
                         colsample_bytree=0.8, verbose=-1, n_jobs=1)


def dr_scores(X, T, Y, folds, e=0.5):
    g = np.zeros(len(Y))
    for k in np.unique(folds):
        tr, te = folds != k, folds == k
        m1 = _lgbm().fit(X[tr & (T == 1)], Y[tr & (T == 1)])
        m0 = _lgbm().fit(X[tr & (T == 0)], Y[tr & (T == 0)])
        mu1, mu0 = m1.predict(X[te]), m0.predict(X[te])
        g[te] = mu1 - mu0 + T[te] * (Y[te] - mu1) / e - (1 - T[te]) * (Y[te] - mu0) / (1 - e)
    return g


def forest_cate(X, T, Y, folds, n_estimators=300, seed=0):
    from econml.dml import CausalForestDML
    from sklearn.dummy import DummyClassifier
    s = np.zeros(len(Y))
    for k in np.unique(folds):
        tr, te = folds != k, folds == k
        cf = CausalForestDML(model_y=_lgbm(), model_t=DummyClassifier(strategy="prior"),
                             discrete_treatment=True, n_estimators=n_estimators,
                             min_samples_leaf=25, max_samples=0.45, honest=True, cv=2,
                             random_state=seed, n_jobs=1)
        cf.fit(Y[tr], T[tr], X=X[tr])
        s[te] = cf.effect(X[te]).ravel()
    return s


def blp(gamma, S):
    Sc = S - S.mean()
    X = np.column_stack([np.ones(len(S)), Sc])
    b, se, _ = ex._ols(gamma, X)
    return {"beta1": (float(b[0]), float(se[0])), "beta2": (float(b[1]), float(se[1]))}


def gates(gamma, S, q=5):
    cut = pd.qcut(S, q, labels=False, duplicates="drop")
    out = []
    for g in range(int(cut.max()) + 1):
        v = gamma[cut == g]
        out.append((float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))))
    return out


def toc_curve(gamma, S, grid=np.linspace(0.05, 1.0, 20)):
    order = np.argsort(-S)
    gs = gamma[order]
    ate = gamma.mean()
    return np.array([gs[: max(1, int(u * len(gs)))].mean() - ate for u in grid])


def autoc(gamma, S, B=200, seed=0):
    rng = np.random.default_rng(seed)
    grid = np.linspace(0.05, 1.0, 20)
    toc = toc_curve(gamma, S, grid)
    val = float(np.trapezoid(toc, grid))
    bs = []
    n = len(gamma)
    for _ in range(B):
        i = rng.integers(0, n, n)
        bs.append(np.trapezoid(toc_curve(gamma[i], S[i], grid), grid))
    return {"autoc": val, "se": float(np.std(bs, ddof=1)), "toc": toc.tolist(),
            "grid": grid.tolist()}


def policy_tree(Xtree, gamma, cost=COST, depth=2):
    from econml.policy import PolicyTree
    rewards = np.column_stack([np.zeros(len(gamma)), gamma - cost])
    pt = PolicyTree(max_depth=depth, min_samples_leaf=200, random_state=0)
    pt.fit(Xtree, rewards)
    return pt


def describe_tree(pt, names):
    t = pt.tree_
    lines = []

    def rec(node, depth):
        if t.children_left[node] == -1:
            act = int(np.argmax(t.value[node].ravel()))
            lines.append("  " * depth + ("TRAIN" if act == 1 else "do not train"))
            return
        f, thr = names[t.feature[node]], t.threshold[node]
        lines.append("  " * depth + f"if {f} <= {thr:.2f}:")
        rec(t.children_left[node], depth + 1)
        lines.append("  " * depth + "else:")
        rec(t.children_right[node], depth + 1)

    rec(0, 0)
    return "\n".join(lines)


def analyse(s, seed=0, n_estimators=300, with_tree=True):
    rng = np.random.default_rng(seed)
    X = s[X_COLS].values.astype(float)
    T = s["T"].values.astype(int)
    Y = s["test_dprime"].values.astype(float)
    folds = rng.integers(0, 2, len(s))
    gamma = dr_scores(X, T, Y, folds)
    S = forest_cate(X, T, Y, folds, n_estimators=n_estimators, seed=seed)
    tau = s.tau_d_true.values
    out = {"ate_dr": (float(gamma.mean()), float(gamma.std(ddof=1) / np.sqrt(len(gamma)))),
           "blp": blp(gamma, S), "gates": gates(gamma, S),
           "corr_true_est": float(np.corrcoef(tau, S)[0, 1]),
           "rank_corr_true_est": float(pd.Series(tau).corr(pd.Series(S), method="spearman"))}
    out["rate"] = autoc(gamma, S, B=100, seed=seed)
    # oracle TOC in latent units, for the figure
    out["toc_true"] = toc_curve(tau, S).tolist()
    # risk vs responsiveness in the sample: baseline scam-action vs true gain
    out["rho_risk_tau"] = float(pd.Series(s.baseline_act_scam).corr(pd.Series(tau),
                                                                    method="spearman"))
    if with_tree:
        Xt = s[TREE_COLS].values.astype(float)
        pt = policy_tree(Xt, gamma)
        treat = pt.predict(Xt).astype(int)
        # welfare in latent units, scaled to measured units by the attenuation ratio
        att = out["ate_dr"][0] / tau.mean()
        val = lambda g: float(np.mean((att * tau - COST) * g))
        oracle = (att * tau > COST).astype(int)
        rules = {"tree": treat, "oracle": oracle, "all": np.ones(len(s), int),
                 "none": np.zeros(len(s), int),
                 "age60": (s.age.values >= 60).astype(int),
                 "low_digital": (s.digital_z.values < 0).astype(int)}
        out["policy_values"] = {k: val(g) for k, g in rules.items()}
        out["policy_share_treated"] = {k: float(g.mean()) for k, g in rules.items()}
        out["tree_text"] = describe_tree(pt, TREE_COLS)
        out["attenuation"] = float(att)
    out["S"] = S
    out["gamma"] = gamma
    return out


def monte_carlo(reps=30, n=4000, seed=100, n_test=8, tag=""):
    rng = np.random.default_rng(seed)
    pop = ms.calibrate(ms.thai_population(80_000, rng), "S3", p=ms.CENTRAL_AU, thai=False)
    rows = []
    t0 = time.time()
    old_blocks = dict(ex.BLOCKS)
    ex.BLOCKS["test"] = (n_test, n_test)
    for r in range(reps):
        s, _ = ex.simulate_experiment(n, seed=seed + r, pop=pop)
        a = analyse(s, seed=r, n_estimators=200)
        b2, se2 = a["blp"]["beta2"]
        rows.append({"rep": r, "ate": a["ate_dr"][0], "ate_se": a["ate_dr"][1],
                     "beta2": b2, "beta2_se": se2, "reject_het": int(b2 / se2 > 1.645),
                     "corr": a["corr_true_est"], "rank_corr": a["rank_corr_true_est"],
                     "autoc": a["rate"]["autoc"], "autoc_se": a["rate"]["se"],
                     "rho_risk_tau": a["rho_risk_tau"],
                     **{f"val_{k}": v for k, v in a["policy_values"].items()},
                     **{f"share_{k}": v for k, v in a["policy_share_treated"].items()}})
        print(f"{tag} rep {r} done {time.time() - t0:.0f}s", flush=True)
    ex.BLOCKS.clear()
    ex.BLOCKS.update(old_blocks)
    df = pd.DataFrame(rows)
    df["n"], df["n_test_msgs"] = n, 2 * n_test
    return df


def mc_variants(reps=20):
    out = []
    for n, nt in [(4000, 8), (4000, 16), (8000, 8), (8000, 16)]:
        out.append(monte_carlo(reps=reps, n=n, n_test=nt, tag=f"N={n},msgs={2*nt}"))
        pd.concat(out).to_csv(os.path.join(RES, "hte_mc.csv"), index=False)
    return pd.concat(out)


def dry_run(n=4000, seed=2026):
    """One full simulated realisation of the pre-registered analysis."""
    s, resp = ex.simulate_experiment(n, seed=seed)
    out = {"n": n, "truth": ex.truth_summary(s)}
    out["ancova"] = {o: ex.ancova(s, o) for o in ex.PRIMARY}
    out["ancova_interaction"] = ex.ancova(s, "test_dprime", interaction=True)
    out["romano_wolf"] = ex.romano_wolf(s, B=300)
    out["sdt_probit"] = ex.sdt_probit(s, resp)
    out["jit"] = ex.jit_effect(resp)
    out["followup"] = {o: ex.ancova(s, o) for o in ["followup_dprime", "followup_act_scam"]}
    out["lee"] = ex.lee_bounds(s)
    out["attrition"] = float(s.attrit.mean())
    out["balance"] = {c: {"diff_T": float(s.loc[s["T"] == 1, c].mean()
                                          - s.loc[s["T"] == 0, c].mean()),
                          "sd": float(s[c].std())} for c in ex.COVARS + ["baseline_dprime"]}
    out["means"] = s[["baseline_act_scam", "baseline_act_legit", "test_act_scam",
                      "test_act_legit", "baseline_dprime", "test_dprime"]].mean().to_dict()
    a = analyse(s, seed=1, n_estimators=400)
    S, gamma = a.pop("S"), a.pop("gamma")
    out["hte"] = a
    pd.DataFrame({"tau_true": s.tau_d_true, "S": S, "gamma": gamma, "age": s.age,
                  "digital_z": s.digital_z}).to_csv(os.path.join(RES, "dry_run_cate.csv"),
                                                    index=False)
    with open(os.path.join(RES, "dry_run.json"), "w") as f:
        json.dump(out, f, indent=1, default=float)
    return out


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "mc":
        df = mc_variants(reps=int(sys.argv[2]) if len(sys.argv) > 2 else 20)
        print(df.groupby(["n", "n_test_msgs"]).mean().round(3).T.to_string())
    else:
        o = dry_run()
        print(json.dumps({k: v for k, v in o.items() if k not in ("balance",)}, indent=1,
                         default=float)[:6000])
