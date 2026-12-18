"""Extensions of study_a.py that answer the two obvious reviewer questions.

  E1  Second data set: the whole pipeline (leakage check, 5x2 CV benchmark with calibration and over-sampling,
      cost-based decisions, fairness audit with cost-optimal fair thresholding) on the Statlog German Credit data
      (UCI 144). Its documentation prescribes the cost matrix k = 5, our main setting.
  E2  Hyperparameter tuning: nested random search for LR, RF, GB, LGBM, XGB and EBM on both data sets. Inside each
      outer training half, 20 random candidates (all 10 for LR) are scored by the log-loss of 3-fold inner
      out-of-fold predictions; the best candidate is then refitted exactly as in study_a (inner OOF predictions for
      calibration and thresholds, refit on the training half, one prediction of the test half). Test folds are
      never used for any choice.

  E3  Noise floor of the equalized-odds difference on test folds (group labels shuffled), both data sets.

Run:   cd src && ../.venv/bin/python study_ext.py [--recompute] [german] [tune] [noise]   (about 30-40 min, 16 cores)
Out:   results/E1_german.json, results/E2_tuning.json, results/E3_eod_noise_floor.json, figures/E2_tuning.{png,pdf},
       caches results/E_cv_german.joblib and results/E_tune_{taiwan,german}.joblib (git-ignored)
"""
import sys
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import (ParameterSampler, RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict,
                                     train_test_split)

import decide as D
from common import N_JOBS, RES, SEED, plt_setup, save_json, savefig
from datasets import load
from engine import ALL, PAPER_MODELS, SHOW, fold_job, make, ros, score
from study_a import OS_MODELS, PAPER_THR, _Pass, eval_split, holm, ms, pmetrics, t52

warnings.filterwarnings("ignore")
T0 = time.time()
KS = [1, 2, 3, 5, 10]
K = 5
name = lambda m: SHOW.get(m, m)  # noqa: E731
log = lambda *a: print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)  # noqa: E731


def make_folds(d):
    return list(RepeatedStratifiedKFold(n_splits=2, n_repeats=5, random_state=SEED).split(d["X"], d["y"]))


# ============================================================================ E1. German Credit, full pipeline
def leakage(d):
    X, y = d["X"], d["y"]
    out, jobs = {}, []
    for sd in [42, 1, 2, 3, 4]:
        Xo, yo = ros(X, y, sd)
        a1, b1, ya1, yb1 = train_test_split(Xo, yo, test_size=0.25, random_state=sd)
        a2, b2, ya2, yb2 = train_test_split(X, y, test_size=0.25, stratify=y, random_state=sd)
        a2o, ya2o = ros(a2, ya2, sd)
        for m in PAPER_MODELS:
            jobs += [("as_described", sd, m, a1, ya1, b1, yb1), ("split_then_oversample", sd, m, a2o, ya2o, b2, yb2),
                     ("no_oversampling", sd, m, a2, ya2, b2, yb2)]
        if sd == 42:
            tr_keys = set(map(tuple, np.column_stack([a1.values, ya1])))
            te_rows = np.column_stack([b1.values, yb1])
            out["leak_share_test_rows_copied_in_train"] = float(np.mean([tuple(r) in tr_keys for r in te_rows]))
            out["leak_share_test_defaulters_copied_in_train"] = float(
                np.mean([tuple(r) in tr_keys for r in te_rows[yb1 == 1]]))
    res = Parallel(n_jobs=N_JOBS)(delayed(eval_split)(m, a, ya_, b, yb_, sd) for _, sd, m, a, ya_, b, yb_ in jobs)
    agg = {}
    for (pr, sd, m, *_), r in zip(jobs, res):
        agg.setdefault(pr, {}).setdefault(name(m), []).append(r)
    out["results"] = {pr: {m: {k: ms([r[k] for r in rr]) for k in rr[0]} for m, rr in dd.items()}
                      for pr, dd in agg.items()}
    log("E1 leakage done")
    return out


def run_cv(d, F, recompute):
    cache = RES / f"E_cv_{d['name']}.joblib"
    if cache.exists() and not recompute:
        log("loading cached CV predictions", cache.name)
        return joblib.load(cache)
    X, y, feat = d["X"], d["y"], d["features"]
    nodemo = [c for c in feat if c not in d["demo"]]
    jobs = ([(f, m, False, feat) for f in range(len(F)) for m in ALL]
            + [(f, m, True, feat) for f in range(len(F)) for m in OS_MODELS]
            + [(f, "GB", False, nodemo) for f in range(len(F))])
    jobs.sort(key=lambda j: j[1] not in ("EBM", "GB", "MLP"))
    outs = Parallel(n_jobs=N_JOBS)(delayed(fold_job)(f, m, X.iloc[F[f][0]], y[F[f][0]], X.iloc[F[f][1]], fe, os_)
                                   for f, m, os_, fe in jobs)
    P = {}
    for (f, m, os_, fe), (_, _, te, oo) in zip(jobs, outs):
        P[(f, name(m) + ("+ROS" if os_ else "") + ("-nodemo" if fe is nodemo else ""))] = (te, oo)
    joblib.dump(P, cache)
    log("CV done", d["name"])
    return P


def benchmark(d, P, F):
    y = d["y"]
    keys = sorted({k for _, k in P})
    R = {k: {c: [pmetrics(y[F[f][1]], P[(f, k)][0][c]) for f in range(len(F))] for c in ("raw", "isotonic")}
         for k in keys}
    V = lambda k, c, met: np.array([r[met] for r in R[k][c]])  # noqa: E731
    table = {k: {c: {met: ms(V(k, c, met)) for met in R[k][c][0]} for c in R[k]} for k in keys}
    plain = [name(m) for m in ALL]
    rank = sorted(plain, key=lambda k: -table[k]["raw"]["AUC"]["mean"])
    best, others = rank[0], [k for k in rank[1:]]
    mat = np.column_stack([V(k, "raw", "AUC") for k in plain])
    return {
        "table": table, "ranking_auc": rank, "best_auc": best,
        "avg_rank_auc": dict(zip(plain, stats.rankdata(-mat, axis=1).mean(0).astype(float))),
        "friedman_auc_p": float(stats.friedmanchisquare(*mat.T).pvalue),
        "wilcoxon_holm_best_vs_others_auc": dict(zip(others, map(float, holm(
            [stats.wilcoxon(V(best, "raw", "AUC"), V(k, "raw", "AUC")).pvalue for k in others])))),
        "t52_best_vs_others_auc": {k: t52(V(best, "raw", "AUC"), V(k, "raw", "AUC")) for k in others},
        "t52_EBM_vs_GB_auc": t52(V("EBM", "raw", "AUC"), V("GB", "raw", "AUC")),
        "EBM_beats_GB_folds": int(np.sum(V("EBM", "raw", "AUC") > V("GB", "raw", "AUC"))),
        "oversampling_effect": {name(m): {
            "AUC": [table[name(m)]["raw"]["AUC"]["mean"], table[name(m) + "+ROS"]["raw"]["AUC"]["mean"]],
            "mean_PD": [table[name(m)]["raw"]["mean_PD"]["mean"], table[name(m) + "+ROS"]["raw"]["mean_PD"]["mean"]],
            "Brier": [table[name(m)]["raw"]["Brier"]["mean"], table[name(m) + "+ROS"]["raw"]["Brier"]["mean"]],
            "Brier_ROS_then_isotonic": table[name(m) + "+ROS"]["isotonic"]["Brier"]["mean"],
            "p_auc": float(stats.wilcoxon(V(name(m), "raw", "AUC"), V(name(m) + "+ROS", "raw", "AUC")).pvalue)}
            for m in OS_MODELS},
        "true_default_rate": float(y.mean()),
    }


def cost_rules(P, F, y, m, k, paper_thr=None):
    """Cost of each decision rule for model key m at cost ratio k, per test fold."""
    r = {}
    for f, (tr, te) in enumerate(F):
        te_raw, oo_raw = P[(f, m)][0]["raw"], P[(f, m)][1]["raw"]
        te_iso, oo_iso = P[(f, m)][0]["isotonic"], P[(f, m)][1]["isotonic"]
        rules = {"thr_0.5": (te_raw, 0.5), "F1_threshold_from_train": (te_raw, D.f1_threshold(oo_raw, y[tr])),
                 "bayes_1/(1+k)_on_raw": (te_raw, D.bayes_threshold(k)),
                 "bayes_1/(1+k)_on_platt": (P[(f, m)][0]["sigmoid"], D.bayes_threshold(k)),
                 "bayes_1/(1+k)_on_isotonic": (te_iso, D.bayes_threshold(k)),
                 "refuse_all": (te_raw, -1.0)}
        if paper_thr is not None:
            rules["paper_threshold"] = (te_raw, paper_thr)
        if (f, m + "+ROS") in P:
            rules["ROS_then_bayes_1/(1+k)"] = (P[(f, m + "+ROS")][0]["raw"], D.bayes_threshold(k))
            rules["ROS_isotonic_then_bayes"] = (P[(f, m + "+ROS")][0]["isotonic"], D.bayes_threshold(k))
        for rn, (p, t) in rules.items():
            st = D.decision_stats(p, y[te], t, k)
            for kk, v in st.items():
                r.setdefault(rn, {}).setdefault(kk, []).append(float(v))
    base = np.array(r["bayes_1/(1+k)_on_isotonic"]["cost_per_1000"])
    out = {rn: {kk: ms(v) for kk, v in dd.items()} for rn, dd in r.items()}
    out["wilcoxon_p_vs_bayes_isotonic"] = {
        rn: float(stats.wilcoxon(np.array(dd["cost_per_1000"]) - base).pvalue)
        if np.any(np.array(dd["cost_per_1000"]) != base) else 1.0
        for rn, dd in r.items() if rn != "bayes_1/(1+k)_on_isotonic"}
    return out


def fairness(d, P, F):
    from fairlearn.postprocessing import ThresholdOptimizer
    y, S = d["y"], d["sensitive"]
    rows = {}

    def record(setting, a, flag, te):
        st = D.decision_stats(flag.astype(float), y[te], 0.5, K)
        g = S[a][te]
        rows.setdefault(a, {}).setdefault(setting, []).append(
            {"cost_per_1000": st["cost_per_1000"], "flag_rate": st["flag_rate"], "EOD": D.eo_gap(flag, y[te], g),
             "flag_rate_by_group": {gr: float(flag[g == gr].mean()) for gr in np.unique(g)}})

    for f, (tr, te) in enumerate(F):
        pw, ow = P[(f, "GB")][0]["isotonic"], P[(f, "GB")][1]["isotonic"]
        pn, on = P[(f, "GB-nodemo")][0]["isotonic"], P[(f, "GB-nodemo")][1]["isotonic"]
        flags = {"aware_single_threshold": pw >= D.cost_opt_threshold(ow, y[tr], K),
                 "unaware_single_threshold": pn >= D.cost_opt_threshold(on, y[tr], K)}
        for a in S:
            for nm, fl in flags.items():
                record(nm, a, fl, te)
            for eps in [0.05, 0.02]:
                th, info = D.fair_cost_thresholds(on, y[tr], S[a][tr], K, eps)
                record(f"fair_cost_thresholds_eps{eps}", a, D.apply_group_thresholds(pn, S[a][te], th), te)
                rows[a][f"fair_cost_thresholds_eps{eps}"][-1]["train_feasible"] = info["feasible"]
            to = ThresholdOptimizer(estimator=_Pass().fit(None), constraints="equalized_odds",
                                    objective="balanced_accuracy_score", prefit=True, predict_method="predict_proba")
            to.fit(pd.DataFrame({"s": on}), y[tr], sensitive_features=S[a][tr])
            fl = np.asarray(to.predict(pd.DataFrame({"s": pn}), sensitive_features=S[a][te],
                                       random_state=SEED + f)).astype(bool)
            record("fairlearn_ThresholdOptimizer_EO", a, fl, te)
    out = {"model": "GB + isotonic, k = 5, 5x2 CV; settings as in A5", "results": {}}
    for a, dd in rows.items():
        out["results"][a] = {}
        base = np.array([r["cost_per_1000"] for r in dd["unaware_single_threshold"]])
        for s, rr in dd.items():
            e = {m: ms([r[m] for r in rr]) for m in ["cost_per_1000", "flag_rate", "EOD"]}
            e["flag_rate_by_group"] = {gr: float(np.mean([r["flag_rate_by_group"][gr] for r in rr]))
                                       for gr in rr[0]["flag_rate_by_group"]}
            if "train_feasible" in rr[0]:
                e["train_feasible_folds"] = int(sum(r["train_feasible"] for r in rr))
            cst = np.array([r["cost_per_1000"] for r in rr])
            e["price_of_fairness_vs_unaware"] = float(cst.mean() - base.mean())
            e["p_cost_vs_unaware"] = float(stats.wilcoxon(cst - base).pvalue) if np.any(cst != base) else 1.0
            out["results"][a][s] = e
    nodemo = [c for c in d["features"] if c not in d["demo"]]
    out["proxy_auc_from_nondemographic_inputs"] = {}
    for a, tgt in [("female", (S["SEX"] == "female").astype(int)), ("age<25", (S["AGE<25"] == "<25").astype(int))]:
        pp = cross_val_predict(make("LGBM", n_threads=N_JOBS), d["X"][nodemo], tgt,
                               cv=StratifiedKFold(5, shuffle=True, random_state=SEED), method="predict_proba")[:, 1]
        out["proxy_auc_from_nondemographic_inputs"][a] = float(roc_auc_score(tgt, pp))
    out["EOD_noise_floor_unaware"] = noise_floor(d, P, F)
    out["group_default_rates"] = {a: {gr: float(y[S[a] == gr].mean()) for gr in np.unique(S[a])} for a in S}
    out["group_sizes"] = {a: {gr: int((S[a] == gr).sum()) for gr in np.unique(S[a])} for a in S}
    return out


def noise_floor(d, P, F, n_perm=200):
    """Test-fold EOD expected from sampling noise alone: keep the unaware single-threshold decisions, shuffle the
    group labels within each test fold (so decisions cannot depend on the group), and average the EOD."""
    y, S = d["y"], d["sensitive"]
    rng = np.random.default_rng(SEED)
    out = {}
    for a in S:
        vals = []
        for f, (tr, te) in enumerate(F):
            pn, on = P[(f, "GB-nodemo")][0]["isotonic"], P[(f, "GB-nodemo")][1]["isotonic"]
            flag = pn >= D.cost_opt_threshold(on, y[tr], K)
            g = S[a][te]
            vals.append(np.mean([D.eo_gap(flag, y[te], rng.permutation(g)) for _ in range(n_perm)]))
        out[a] = ms(vals)
    return out


def stage_noise():
    """Noise floor of the test-fold EOD for both data sets (Taiwan uses the study_a cache)."""
    out = {"what": "mean test-fold EOD after shuffling group labels within each test fold (200 permutations), "
                   "unaware GB, one cost-optimal threshold, k = 5"}
    for ds in ["taiwan", "german"]:
        d = load(ds)
        P = joblib.load(RES / ("A_cv_preds.joblib" if ds == "taiwan" else "E_cv_german.joblib"))
        out[ds] = noise_floor(d, P, make_folds(d))
    save_json(out, "E3_eod_noise_floor.json")
    log("E3 noise floor done")


def stage_german(recompute):
    d = load("german")
    F = make_folds(d)
    out = {"data": "Statlog German Credit (UCI 144): 1,000 applicants, 30% bad; documented cost matrix k = 5",
           "n": int(len(d["y"])), "n_inputs_one_hot": len(d["features"]), "demographic_inputs": d["demo"]}
    out["leakage"] = leakage(d)
    P = run_cv(d, F, recompute)
    out["benchmark"] = benchmark(d, P, F)
    out["cost"] = {m: {k: cost_rules(P, F, d["y"], m, k) for k in KS} for m in ["GB", "EBM", "LGBM", "XGB", "RF", "LR"]}
    out["fairness"] = fairness(d, P, F)
    save_json(out, "E1_german.json")
    log("E1 German done")


# ============================================================================ E2. nested hyperparameter tuning
TUNE = ["LR", "RF", "GB", "LGBM_DEFAULT", "XGB", "EBM"]
N_ITER = 20
SPACES = {
    "LR": {"C": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 100.0]},
    "RF": {"n_estimators": [300], "max_depth": [None, 6, 10, 16], "min_samples_leaf": [1, 5, 20, 50],
           "max_features": ["sqrt", 0.3, 0.5]},
    "GB": {"n_estimators": [100, 200, 400], "learning_rate": [0.02, 0.05, 0.1], "max_depth": [2, 3, 4, 5],
           "subsample": [0.7, 0.85, 1.0], "min_samples_leaf": [1, 20, 50]},
    "LGBM_DEFAULT": {"n_estimators": [100, 200, 400, 800], "learning_rate": [0.01, 0.03, 0.05, 0.1],
                     "num_leaves": [7, 15, 31, 63], "min_child_samples": [10, 20, 50, 100],
                     "subsample": [0.7, 0.85, 1.0], "subsample_freq": [1], "colsample_bytree": [0.6, 0.8, 1.0],
                     "reg_lambda": [0.0, 1.0, 10.0]},
    "XGB": {"n_estimators": [100, 200, 400, 800], "learning_rate": [0.01, 0.03, 0.05, 0.1], "max_depth": [2, 3, 4, 6],
            "min_child_weight": [1, 5, 10], "subsample": [0.7, 0.85, 1.0], "colsample_bytree": [0.6, 0.8, 1.0],
            "reg_lambda": [1.0, 5.0, 10.0]},
    "EBM": {"learning_rate": [0.005, 0.01, 0.02, 0.04], "interactions": [0, 5, 10, 20],
            "min_samples_leaf": [2, 4, 10, 20], "max_leaves": [2, 3, 4], "max_bins": [128, 256, 512]},
}


def candidates(m):
    size = int(np.prod([len(v) for v in SPACES[m].values()]))
    return list(ParameterSampler(SPACES[m], n_iter=min(N_ITER, size), random_state=SEED))


def cand_job(f, m, ci, params, Xa, ya):
    """Inner 3-fold log-loss of one candidate on one outer training half (a different split from the one that
    later produces the calibration OOF predictions)."""
    import warnings as w
    w.filterwarnings("ignore")
    oof = np.zeros(len(ya))
    for itr, ite in StratifiedKFold(3, shuffle=True, random_state=SEED + 100 + f).split(Xa, ya):
        oof[ite] = score(make(m, params=params).fit(Xa.iloc[itr], ya[itr]), Xa.iloc[ite])
    return f, m, ci, float(log_loss(ya, np.clip(oof, 1e-6, 1 - 1e-6)))


def run_tuning(d, F, recompute):
    cache = RES / f"E_tune_{d['name']}.joblib"
    if cache.exists() and not recompute:
        log("loading cached tuning", cache.name)
        return joblib.load(cache)
    X, y, feat = d["X"], d["y"], d["features"]
    C = {m: candidates(m) for m in TUNE}
    jobs = [(f, m, ci) for f in range(len(F)) for m in TUNE for ci in range(len(C[m]))]
    jobs.sort(key=lambda j: j[1] not in ("EBM", "GB"))
    res = Parallel(n_jobs=N_JOBS)(delayed(cand_job)(f, m, ci, C[m][ci], X.iloc[F[f][0]][feat], y[F[f][0]])
                                  for f, m, ci in jobs)
    loss = {}
    for f, m, ci, ll in res:
        loss.setdefault((f, m), {})[ci] = ll
    best = {fm: C[fm[1]][min(v, key=v.get)] for fm, v in loss.items()}
    log("search done", d["name"])
    fj = [(f, m) for f in range(len(F)) for m in TUNE]
    outs = Parallel(n_jobs=N_JOBS)(delayed(fold_job)(f, m, X.iloc[F[f][0]], y[F[f][0]], X.iloc[F[f][1]], feat, False,
                                                     best[(f, m)]) for f, m in fj)
    T = {"P": {(f, name(m)): (te, oo) for (f, m), (_, _, te, oo) in zip(fj, outs)},
         "best": {f"{f}|{name(m)}": best[(f, m)] for f, m in fj},
         "inner_logloss": {f"{f}|{name(m)}": loss[(f, m)] for f, m in fj}, "candidates": C}
    joblib.dump(T, cache)
    log("tuned refits done", d["name"])
    return T


def compare(d, F, Pdef, T):
    y = d["y"]
    Ptun = T["P"]
    out = {}
    for m in [name(x) for x in TUNE]:
        e = {}
        for tag, P in [("default", Pdef), ("tuned", Ptun)]:
            mets = {c: [pmetrics(y[F[f][1]], P[(f, m)][0][c]) for f in range(len(F))] for c in ("raw", "isotonic")}
            e[tag] = {"AUC": ms([r["AUC"] for r in mets["raw"]]), "PR_AUC": ms([r["PR_AUC"] for r in mets["raw"]]),
                      "Brier_raw": ms([r["Brier"] for r in mets["raw"]]),
                      "Brier_iso": ms([r["Brier"] for r in mets["isotonic"]]),
                      "ECE_raw": ms([r["ECE"] for r in mets["raw"]]), "ECE_iso": ms([r["ECE"] for r in mets["isotonic"]]),
                      "_auc_folds": [r["AUC"] for r in mets["raw"]]}
            for k in [5, 10]:
                cr = cost_rules(P, F, y, m, k, PAPER_THR.get(m) if d["name"] == "taiwan" else None)
                e[tag][f"cost_k{k}"] = {rn: cr[rn]["cost_per_1000"]["mean"] for rn in cr
                                        if rn != "wilcoxon_p_vs_bayes_isotonic"}
                e[tag][f"cost_k{k}_folds_bayes_iso"] = cr["bayes_1/(1+k)_on_isotonic"]["cost_per_1000"]
        a, b = np.array(e["default"]["_auc_folds"]), np.array(e["tuned"]["_auc_folds"])
        e["delta_AUC"] = float(b.mean() - a.mean())
        e["p_auc_tuned_vs_default"] = float(stats.wilcoxon(b, a).pvalue) if np.any(a != b) else 1.0
        c0 = np.array([_cost_folds(Pdef, F, y, m, 5)]).ravel()
        c1 = np.array([_cost_folds(Ptun, F, y, m, 5)]).ravel()
        e["delta_cost_k5_bayes_iso"] = float(c1.mean() - c0.mean())
        e["p_cost_k5_tuned_vs_default"] = float(stats.wilcoxon(c1, c0).pvalue) if np.any(c0 != c1) else 1.0
        e["chosen_params_by_fold"] = [T["best"][f"{f}|{m}"] for f in range(len(F))]
        out[m] = e
    tuned_auc = {m: np.array(out[m]["tuned"]["_auc_folds"]) for m in out}
    rank = sorted(out, key=lambda m: -tuned_auc[m].mean())
    summary = {"ranking_tuned_auc": rank, "t52_tuned_EBM_vs_GB_auc": t52(tuned_auc["EBM"], tuned_auc["GB"]),
               "t52_tuned_best_vs_others_auc": {m: t52(tuned_auc[rank[0]], tuned_auc[m]) for m in rank[1:]},
               "tuned_EBM_beats_GB_folds": int(np.sum(tuned_auc["EBM"] > tuned_auc["GB"]))}
    return {"models": out, "summary": summary}


def _cost_folds(P, F, y, m, k):
    return [D.cost_per_1000(P[(f, m)][0]["isotonic"], y[te], D.bayes_threshold(k), k) for f, (tr, te) in enumerate(F)]


def stage_tuning(recompute):
    out = {"protocol": f"nested random search, {N_ITER} candidates per model (LR: full grid of 10), inner 3-fold "
                       "log-loss on the outer training half; best candidate refitted as in study_a; 5x2 CV",
           "spaces": SPACES}
    for ds in ["taiwan", "german"]:
        d = load(ds)
        F = make_folds(d)
        Pdef = joblib.load(RES / ("A_cv_preds.joblib" if ds == "taiwan" else "E_cv_german.joblib"))
        T = run_tuning(d, F, recompute)
        out[ds] = compare(d, F, Pdef, T)
    save_json(out, "E2_tuning.json")
    plot_tuning(out)
    log("E2 tuning done")


def plot_tuning(out):
    plt = plt_setup()
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.5))
    for a, ds, ttl in [(ax[0], "taiwan", "Taiwan (30,000 clients)"), (ax[1], "german", "German (1,000 applicants)")]:
        ms_ = list(out[ds]["models"])
        xs = np.arange(len(ms_))
        for off, tag, col in [(-0.2, "default", "#9e9e9e"), (0.2, "tuned", "#1f77b4")]:
            mu = [out[ds]["models"][m][tag]["AUC"]["mean"] for m in ms_]
            sd = [out[ds]["models"][m][tag]["AUC"]["sd"] for m in ms_]
            a.bar(xs + off, mu, 0.4, yerr=sd, color=col, label=tag, capsize=1.5, error_kw={"lw": 0.6})
        lo = min(out[ds]["models"][m][t]["AUC"]["mean"] for m in ms_ for t in ("default", "tuned"))
        a.set_ylim(lo - 0.03, None)
        a.set_xticks(xs, ms_, fontsize=7)
        a.set_title(ttl, fontsize=8)
    ax[0].set_ylabel("test AUC")
    ax[0].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    savefig(fig, "E2_tuning")
    plt.close(fig)


if __name__ == "__main__":
    rc = "--recompute" in sys.argv
    stages = [a for a in sys.argv[1:] if not a.startswith("--")] or ["german", "tune", "noise"]
    if "german" in stages:
        stage_german(rc)
    if "tune" in stages:
        stage_tuning(rc)
    if "noise" in stages:
        stage_noise()
    log("all done")
