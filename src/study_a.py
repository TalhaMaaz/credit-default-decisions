"""Part A (course paper): Chang, Xu, Akinloye, Benson & Hall (2024), Annals of Operations Research,
DOI 10.1007/s10479-024-06134-x, revisited on the same Taiwan data.

  N1  Honest testing + correct probabilities
      A1  their protocol (over-sample the whole data set, then split) vs leakage-free protocols
      A2  5x2 repeated stratified CV of their 10 models + XGB + EBM; over-sampling inside training only;
          defaulter metrics; probability quality (Brier, ECE) and calibration; significance tests
  N2  Decide by money
      A3  F1 threshold (paper) vs 0.5 vs Bayes 1/(1+k) on calibrated PDs vs empirical cost-optimal, k = 1..10
  N3  Explainable + fair
      A4  glass-box EBM vs GB; SHAP global + per-client; EBM per-client
      A5  fairness audit (sex, age, marital status) and mitigation, priced in money (cost per 1,000 clients)

Run:   cd src && ../.venv/bin/python study_a.py [--recompute]      (about 10-15 min on 8 cores)
Out:   results/A*_*.json, figures/A*_*.{png,pdf}, results/A_cv_preds.joblib (cache, git-ignored)
"""
import sys
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import (average_precision_score, brier_score_loss, log_loss, precision_recall_fscore_support,
                             roc_auc_score)
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict, train_test_split

import decide as D
from common import N_JOBS, RES, SEED, ece, plt_setup, save_json, savefig
from datasets import load
from engine import ALL, PAPER_MODELS, SHOW, fold_job, make, ros, score

warnings.filterwarnings("ignore")
plt = plt_setup()
T0 = time.time()
DATA = load("taiwan")
X, y, FEAT = DATA["X"], DATA["y"], DATA["features"]
NODEMO = [c for c in FEAT if c not in DATA["demo"]]
SENS = DATA["sensitive"]
name = lambda m: SHOW.get(m, m)  # noqa: E731
KS = [1, 2, 3, 5, 10]
K_MAIN = 5
log = lambda *a: print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)  # noqa: E731

# Chang et al. Table 2 (weighted precision, recall, F1, accuracy, "AUC"), as published
PAPER_T2 = {"LR": [0.61, 0.78, 0.68, 0.78, 0.50], "DT": [0.80, 0.81, 0.80, 0.81, 0.66],
            "KNN": [0.70, 0.75, 0.71, 0.75, 0.54], "RF": [0.81, 0.82, 0.80, 0.82, 0.66],
            "NB": [0.74, 0.39, 0.39, 0.39, 0.56], "LGBM_DEFAULT": [0.77, 0.79, 0.78, 0.79, 0.63],
            "ADA": [0.81, 0.82, 0.79, 0.82, 0.64], "GB": [0.81, 0.82, 0.80, 0.82, 0.66],
            "LDA": [0.80, 0.81, 0.78, 0.81, 0.61], "MLP": [0.72, 0.74, 0.73, 0.74, 0.59]}
PAPER_THR = {"GB": 0.27, "RF": 0.25}   # thresholds the paper chose by F1


def holm(pvals):
    p = np.asarray(pvals, float)
    order, adj, run = np.argsort(p), np.empty(len(p)), 0.0
    for r, i in enumerate(order):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def t52(a, b):
    """Dietterich's 5x2cv paired t-test; folds are ordered (repeat, fold)."""
    d = (np.asarray(a) - np.asarray(b)).reshape(5, 2)
    s2 = ((d - d.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
    t = d[0, 0] / np.sqrt(s2.mean())
    return {"t": float(t), "p": float(2 * stats.t.sf(abs(t), 5))}


def ms(v):
    v = np.asarray(v, float)
    return {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0}


# ============================================================================ A1. protocols (N1)
def eval_split(m, Xa, ya, Xb, yb, seed):
    import warnings as w
    w.filterwarnings("ignore")
    mod = make(m, seed=seed).fit(Xa, ya)
    yp, s = mod.predict(Xb), score(mod, Xb)
    pw, rw, fw, _ = precision_recall_fscore_support(yb, yp, average="weighted", zero_division=0)
    pd_, rd, fd, _ = precision_recall_fscore_support(yb, yp, average="binary", zero_division=0)
    return {"w_precision": pw, "w_recall": rw, "w_F1": fw, "accuracy": float(np.mean(yp == yb)),
            "roc_auc": float(roc_auc_score(yb, s)), "pr_auc": float(average_precision_score(yb, s)),
            "default_precision": pd_, "default_recall": rd, "default_F1": fd, "mean_predicted_pd": float(np.mean(s))}


def stage_protocols():
    SEEDS = [42, 1, 2, 3, 4]
    out, jobs = {}, []
    for sd in SEEDS:
        Xo, yo = ros(X, y, sd)                                                    # as described in the paper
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
    out["results"] = {pr: {m: {k: ms([r[k] for r in rr]) for k in rr[0]} for m, rr in d.items()}
                      for pr, d in agg.items()}
    out["paper_table2"] = {name(m): dict(zip(["w_precision", "w_recall", "w_F1", "accuracy", "AUC"], v))
                           for m, v in PAPER_T2.items()}
    out["mean_abs_diff_to_paper_table2"] = {pr: float(np.mean(
        [abs(out["results"][pr][name(m)][k]["mean"] - PAPER_T2[m][i]) for m in PAPER_MODELS
         for i, k in enumerate(["w_precision", "w_recall", "w_F1", "accuracy"])])) for pr in agg}
    # a model that says "nobody defaults", scored with weighted metrics as in the paper
    p0, r0, f0, _ = precision_recall_fscore_support(y, np.zeros_like(y), average="weighted", zero_division=0)
    out["nobody_defaults_weighted"] = {"w_precision": p0, "w_recall": r0, "w_F1": f0, "accuracy": float(1 - y.mean())}
    save_json(out, "A1_protocols.json")
    plot_protocols(out)
    log("A1 protocols done")


def plot_protocols(out):
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
    xs = np.arange(len(PAPER_MODELS))
    lab = {"as_described": "over-sample, then split (case study)", "split_then_oversample": "split, then over-sample train",
           "no_oversampling": "no over-sampling"}
    for j, (k, ttl) in enumerate([("roc_auc", "ROC-AUC on test"), ("default_recall", "recall of defaulters (thr 0.5)")]):
        for off, pr, col in [(-0.27, "as_described", "#d62728"), (0, "split_then_oversample", "#1f77b4"),
                             (0.27, "no_oversampling", "#2ca02c")]:
            ax[j].bar(xs + off, [out["results"][pr][name(m)][k]["mean"] for m in PAPER_MODELS], 0.27, color=col,
                      label=lab[pr])
        ax[j].set_xticks(xs, [name(m) for m in PAPER_MODELS], rotation=60, fontsize=7)
        ax[j].set_ylim(0, 1.0)
        ax[j].set_title(ttl, fontsize=9)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    savefig(fig, "A1_protocols")
    plt.close(fig)


# ============================================================================ A2. CV benchmark (N1)
FOLDS = list(RepeatedStratifiedKFold(n_splits=2, n_repeats=5, random_state=SEED).split(X, y))
OS_MODELS = ["LR", "RF", "GB", "LGBM_DEFAULT", "ADA", "XGB"]   # also trained with over-sampling (inside training only)


def run_cv(recompute=False):
    cache = RES / "A_cv_preds.joblib"
    if cache.exists() and not recompute:
        log("loading cached CV predictions")
        return joblib.load(cache)
    jobs = ([(f, m, False, FEAT) for f in range(len(FOLDS)) for m in ALL]
            + [(f, m, True, FEAT) for f in range(len(FOLDS)) for m in OS_MODELS]
            + [(f, "GB", False, NODEMO) for f in range(len(FOLDS))])                   # "unaware" model for A5
    jobs.sort(key=lambda j: j[1] not in ("EBM", "GB", "MLP"))                          # slow ones first
    outs = Parallel(n_jobs=N_JOBS)(delayed(fold_job)(f, m, X.iloc[FOLDS[f][0]], y[FOLDS[f][0]],
                                                     X.iloc[FOLDS[f][1]], feats, os_) for f, m, os_, feats in jobs)
    P = {}
    for (f, m, os_, feats), (_, _, te, oo) in zip(jobs, outs):
        key = name(m) + ("+ROS" if os_ else "") + ("-nodemo" if feats is NODEMO else "")
        P[(f, key)] = (te, oo)
    joblib.dump(P, cache)
    log("CV done")
    return P


def pmetrics(yt, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    yp = (p >= 0.5).astype(int)
    _, rd, fd, _ = precision_recall_fscore_support(yt, yp, average="binary", zero_division=0)
    _, _, fw, _ = precision_recall_fscore_support(yt, yp, average="weighted", zero_division=0)
    return {"AUC": float(roc_auc_score(yt, p)), "PR_AUC": float(average_precision_score(yt, p)),
            "Brier": float(brier_score_loss(yt, p)), "LogLoss": float(log_loss(yt, p)), "ECE": ece(yt, p),
            "mean_PD": float(p.mean()), "recall_def@0.5": float(rd), "F1_def@0.5": float(fd),
            "weighted_F1@0.5": float(fw), "accuracy@0.5": float(np.mean(yp == yt))}


def stage_benchmark(P):
    keys = sorted({k for _, k in P})
    R = {k: {c: [pmetrics(y[FOLDS[f][1]], P[(f, k)][0][c]) for f in range(len(FOLDS))]
             for c in ("raw", "sigmoid", "isotonic")} for k in keys}
    V = lambda k, c, met: np.array([r[met] for r in R[k][c]])  # noqa: E731
    table = {k: {c: {met: ms(V(k, c, met)) for met in R[k][c][0]} for c in R[k]} for k in keys}
    plain = [name(m) for m in ALL]
    rank_auc = sorted(plain, key=lambda k: -table[k]["raw"]["AUC"]["mean"])
    best = rank_auc[0]
    others = [k for k in plain if k != best]
    mat = np.column_stack([V(k, "raw", "AUC") for k in plain])
    avg_rank = dict(zip(plain, stats.rankdata(-mat, axis=1).mean(0).astype(float)))
    out = {
        "folds": "5x2 repeated stratified CV; calibrators fitted on inner 3-fold out-of-fold training predictions",
        "table": table, "ranking_auc": rank_auc, "best_auc": best, "avg_rank_auc": avg_rank,
        "friedman_auc_p": float(stats.friedmanchisquare(*mat.T).pvalue),
        "wilcoxon_holm_best_vs_others_auc": dict(zip(others, map(float, holm(
            [stats.wilcoxon(V(best, "raw", "AUC"), V(k, "raw", "AUC")).pvalue for k in others])))),
        "t52_best_vs_others_auc": {k: t52(V(best, "raw", "AUC"), V(k, "raw", "AUC")) for k in others},
        "t52_EBM_vs_GB_auc": t52(V("EBM", "raw", "AUC"), V("GB", "raw", "AUC")),
        "calibration_effect": {k: {"Brier_raw": table[k]["raw"]["Brier"]["mean"],
                                   "Brier_isotonic": table[k]["isotonic"]["Brier"]["mean"],
                                   "ECE_raw": table[k]["raw"]["ECE"]["mean"],
                                   "ECE_isotonic": table[k]["isotonic"]["ECE"]["mean"],
                                   "p_brier": float(stats.wilcoxon(V(k, "raw", "Brier"), V(k, "isotonic", "Brier")).pvalue)}
                               for k in keys},
        "oversampling_effect": {name(m): {
            "AUC": [table[name(m)]["raw"]["AUC"]["mean"], table[name(m) + "+ROS"]["raw"]["AUC"]["mean"]],
            "mean_PD": [table[name(m)]["raw"]["mean_PD"]["mean"], table[name(m) + "+ROS"]["raw"]["mean_PD"]["mean"]],
            "Brier": [table[name(m)]["raw"]["Brier"]["mean"], table[name(m) + "+ROS"]["raw"]["Brier"]["mean"]],
            "Brier_ROS_then_isotonic": table[name(m) + "+ROS"]["isotonic"]["Brier"]["mean"],
            "recall_def@0.5": [table[name(m)]["raw"]["recall_def@0.5"]["mean"],
                               table[name(m) + "+ROS"]["raw"]["recall_def@0.5"]["mean"]],
            "p_auc": float(stats.wilcoxon(V(name(m), "raw", "AUC"), V(name(m) + "+ROS", "raw", "AUC")).pvalue),
            "p_brier": float(stats.wilcoxon(V(name(m), "raw", "Brier"), V(name(m) + "+ROS", "raw", "Brier")).pvalue)}
            for m in OS_MODELS},
        "true_default_rate": float(y.mean()),
    }
    save_json(out, "A2_benchmark.json")

    # reliability diagram: GB / XGB with and without over-sampling, and after isotonic
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.7), sharey=True)
    yy = np.concatenate([y[FOLDS[f][1]] for f in range(len(FOLDS))])
    for a, (ttl, kc) in zip(ax, [("trained on real balance", [("GB", "raw"), ("XGB", "raw"), ("LR", "raw")]),
                                 ("trained after over-sampling", [("GB+ROS", "raw"), ("XGB+ROS", "raw"), ("LR+ROS", "raw")]),
                                 ("over-sampling + isotonic", [("GB+ROS", "isotonic"), ("XGB+ROS", "isotonic"),
                                                               ("LR+ROS", "isotonic")])]):
        for k, c in kc:
            pp = np.concatenate([P[(f, k)][0][c] for f in range(len(FOLDS))])
            idx = np.clip((pp * 10).astype(int), 0, 9)
            keep = [b for b in range(10) if (idx == b).sum() >= 50]
            a.plot([pp[idx == b].mean() for b in keep], [yy[idx == b].mean() for b in keep], "o-", ms=2.5, lw=1,
                   label=k.split("+")[0])
        a.plot([0, 1], [0, 1], "k--", lw=0.7)
        a.set(title=ttl, xlabel="predicted PD")
        a.title.set_fontsize(8)
    ax[0].set_ylabel("observed default rate")
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    savefig(fig, "A2_reliability")
    plt.close(fig)
    log("A2 benchmark done")
    return out


# ============================================================================ A3. cost-based decisions (N2)
def stage_cost(P):
    out = {"convention": "missed defaulter costs k, refused good client costs 1; cost per 1,000 clients"}
    curves = {}
    for m in ["GB", "RF", "LGBM", "XGB", "EBM", "LR"]:
        out[m] = {}
        for k in KS:
            r = {}
            for f, (tr, te) in enumerate(FOLDS):
                te_raw, oo_raw = P[(f, m)][0]["raw"], P[(f, m)][1]["raw"]
                te_iso, oo_iso = P[(f, m)][0]["isotonic"], P[(f, m)][1]["isotonic"]
                rules = {"thr_0.5": (te_raw, 0.5),
                         "F1_threshold_from_train": (te_raw, D.f1_threshold(oo_raw, y[tr])),
                         "bayes_1/(1+k)_on_raw": (te_raw, D.bayes_threshold(k)),
                         "bayes_1/(1+k)_on_isotonic": (te_iso, D.bayes_threshold(k)),
                         "cost_opt_from_train": (te_iso, D.cost_opt_threshold(oo_iso, y[tr], k))}
                if m in PAPER_THR:
                    rules["paper_threshold"] = (te_raw, PAPER_THR[m])
                if (f, m + "+ROS") in P:   # over-sampled model with the textbook threshold: probabilities are shifted
                    rules["ROS_then_bayes_1/(1+k)"] = (P[(f, m + "+ROS")][0]["raw"], D.bayes_threshold(k))
                    rules["ROS_isotonic_then_bayes"] = (P[(f, m + "+ROS")][0]["isotonic"], D.bayes_threshold(k))
                for rn, (p, t) in rules.items():
                    st = D.decision_stats(p, y[te], t, k)
                    st["threshold"] = float(t)
                    for kk, v in st.items():
                        r.setdefault(rn, {}).setdefault(kk, []).append(float(v))
            base = np.array(r["bayes_1/(1+k)_on_isotonic"]["cost_per_1000"])
            out[m][k] = {rn: {kk: ms(v) for kk, v in d.items()} for rn, d in r.items()}
            out[m][k]["wilcoxon_p_vs_bayes_isotonic"] = {
                rn: float(stats.wilcoxon(np.array(d["cost_per_1000"]) - base).pvalue)
                if np.any(np.array(d["cost_per_1000"]) != base) else 1.0
                for rn, d in r.items() if rn != "bayes_1/(1+k)_on_isotonic"}
        # cost-vs-threshold curve (pooled test predictions, isotonic) for the figure
        if m == "GB":
            pp = np.concatenate([P[(f, m)][0]["isotonic"] for f in range(len(FOLDS))])
            yy = np.concatenate([y[FOLDS[f][1]] for f in range(len(FOLDS))])
            ts = np.linspace(0.02, 0.8, 79)
            curves = {k: [D.cost_per_1000(pp, yy, t, k) for t in ts] for k in KS}
    save_json(out, "A3_cost.json")

    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for k in [1, 2, 5, 10]:
        ax[0].plot(ts, curves[k], lw=1.2, label=f"k = {k}")
        ax[0].axvline(D.bayes_threshold(k), color=ax[0].lines[-1].get_color(), ls=":", lw=0.8)
    ax[0].axvline(0.27, color="k", ls="--", lw=0.8)
    ax[0].text(0.28, ax[0].get_ylim()[1] * 0.9, "published 0.27", fontsize=7)
    ax[0].set(xlabel="threshold (GB, isotonic PD)", ylabel="cost per 1,000 clients", title="cost vs threshold")
    ax[0].legend(fontsize=7)
    rules = [("thr_0.5", "0.5"), ("paper_threshold", "published 0.27"), ("F1_threshold_from_train", "F1 (train)"),
             ("bayes_1/(1+k)_on_isotonic", "1/(1+k), calibrated")]
    xs = np.arange(len(KS))
    for j, (rn, lab) in enumerate(rules):
        ax[1].bar(xs + (j - 1.5) * 0.2, [out["GB"][k][rn]["cost_per_1000"]["mean"] for k in KS], 0.2, label=lab)
    ax[1].set_xticks(xs, [f"k={k}" for k in KS])
    ax[1].set(ylabel="cost per 1,000 clients", title="GB: decision rules")
    ax[1].legend(fontsize=6)
    fig.tight_layout()
    savefig(fig, "A3_cost")
    plt.close(fig)
    log("A3 cost done")
    return out


# ============================================================================ A4. explanations (N3)
def stage_explain(bench):
    import shap
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEED)
    ebm = make("EBM", n_threads=N_JOBS).fit(Xtr, ytr)
    ebm_imp = {t: float(v) for t, v in zip(ebm.term_names_, ebm.term_importances())}
    gb = make("GB").fit(Xtr, ytr)
    expl = shap.TreeExplainer(gb)
    samp = Xte.sample(2000, random_state=SEED)
    sv = expl.shap_values(samp)
    shap_imp = dict(zip(FEAT, np.abs(sv).mean(axis=0).astype(float)))
    rk = lambda d: sorted(d, key=lambda f: -d[f])  # noqa: E731
    # two example clients: a defaulter flagged at the cost threshold (k=5) and a good client just below it
    p_te = gb.predict_proba(Xte)[:, 1]
    t5 = D.bayes_threshold(K_MAIN)
    i_flag = int(np.where((yte == 1) & (p_te >= 0.6))[0][0])
    i_ok = int(np.where((yte == 0) & (p_te < t5) & (p_te > t5 - 0.05))[0][0])
    clients = {}
    for lab, i in [("defaulter_flagged", i_flag), ("good_client_near_threshold", i_ok)]:
        row = Xte.iloc[[i]]
        s = expl.shap_values(row)[0]
        top = np.argsort(-np.abs(s))[:5]
        el = ebm.explain_local(row, np.array([yte[i]])).data(0)
        etop = np.argsort(-np.abs(el["scores"]))[:5]
        clients[lab] = {"gb_pd": float(p_te[i]), "ebm_pd": float(ebm.predict_proba(row)[0, 1]), "true": int(yte[i]),
                        "inputs": {c: float(row[c].iloc[0]) for c in ["LIMIT_BAL", "AGE", "PAY_0", "PAY_2", "BILL_AMT1",
                                                                       "PAY_AMT1"]},
                        "shap_top5_logodds": {FEAT[j]: float(s[j]) for j in top},
                        "ebm_top5_logodds": {el["names"][j]: float(el["scores"][j]) for j in etop}}
    gl = ebm.explain_global().data(list(ebm.term_names_).index("PAY_0"))
    edges, sc = np.asarray(gl["names"], float), np.asarray(gl["scores"], float)
    s_at = lambda v: sc[np.searchsorted(edges, v, side="right") - 1]  # noqa: E731
    out = {"cv_auc": {k: bench["table"][k]["raw"]["AUC"]["mean"] for k in ["EBM", "GB", "XGB", "RF", "LGBM", "LR"]},
           "cv_brier": {k: bench["table"][k]["raw"]["Brier"]["mean"] for k in ["EBM", "GB", "XGB", "RF", "LGBM", "LR"]},
           "t52_EBM_vs_GB_auc": bench["t52_EBM_vs_GB_auc"],
           "ebm_top8_terms": rk(ebm_imp)[:8], "shap_gb_top8": rk(shap_imp)[:8],
           "spearman_ebm_vs_shap_main_effects": float(stats.spearmanr([ebm_imp[f] for f in FEAT],
                                                                      [shap_imp[f] for f in FEAT]).statistic),
           "ebm_PAY0_odds_ratio": {"1_vs_0": float(np.exp(s_at(1) - s_at(0))), "2_vs_0": float(np.exp(s_at(2) - s_at(0)))},
           "rank_of_SEX": {"ebm": rk(ebm_imp).index("SEX") + 1, "shap": rk(shap_imp).index("SEX") + 1},
           "example_clients": clients}
    save_json(out, "A4_explain.json")

    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    x_ = edges[:-1]
    ax[0].step(x_, sc, where="post", color="#ff7f0e")
    ax[0].set(xlabel="PAY_0 (months late; -2..0 = paid)", ylabel="EBM contribution (log-odds)", title="EBM: PAY_0 shape")
    s = expl.shap_values(Xte.iloc[[i_flag]])[0]
    top = np.argsort(-np.abs(s))[:7][::-1]
    ax[1].barh([FEAT[j] for j in top], s[top], color=["#d62728" if v > 0 else "#1f77b4" for v in s[top]])
    ax[1].set(xlabel="SHAP (log-odds)", title=f"one client: PD = {p_te[i_flag]:.2f}")
    fig.tight_layout()
    savefig(fig, "A4_explain")
    plt.close(fig)
    log("A4 explain done")
    return out


# ============================================================================ A5. fairness (N3), priced in money
class _Pass(ClassifierMixin, BaseEstimator):
    def fit(self, Xp, yp=None):
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, Xp):
        s = np.asarray(Xp, float).ravel()
        return np.column_stack([1 - s, s])

    def predict(self, Xp):
        return (np.asarray(Xp, float).ravel() >= 0.5).astype(int)


def stage_fairness(P):
    from fairlearn.postprocessing import ThresholdOptimizer
    k = K_MAIN
    ATTR = ["SEX", "AGE<25", "AGE3", "MARRIAGE"]
    EPS = [0.05, 0.02]
    rows = {}

    def record(setting, a, f, flag, te):
        st = D.decision_stats(flag.astype(float), y[te], 0.5, k)
        g = SENS[a][te]
        r = {"cost_per_1000": st["cost_per_1000"], "bal_acc": st["bal_acc"], "flag_rate": st["flag_rate"],
             "EOD": D.eo_gap(flag, y[te], g), "DPD": D.dp_gap(flag, g),
             "flag_rate_by_group": {gr: float(flag[g == gr].mean()) for gr in np.unique(g)},
             "recall_by_group": {gr: float(flag[(g == gr) & (y[te] == 1)].mean()) for gr in np.unique(g)},
             "false_refusal_by_group": {gr: float(flag[(g == gr) & (y[te] == 0)].mean()) for gr in np.unique(g)}}
        rows.setdefault(a, {}).setdefault(setting, []).append(r)

    for f, (tr, te) in enumerate(FOLDS):
        pw, ow = P[(f, "GB")][0]["isotonic"], P[(f, "GB")][1]["isotonic"]
        pn, on = P[(f, "GB-nodemo")][0]["isotonic"], P[(f, "GB-nodemo")][1]["isotonic"]
        flags = {"aware_single_threshold": pw >= D.cost_opt_threshold(ow, y[tr], k),
                 "unaware_single_threshold": pn >= D.cost_opt_threshold(on, y[tr], k)}
        for a in ATTR:
            for nm, fl in flags.items():
                record(nm, a, f, fl, te)
            for eps in EPS:   # ours: cost-optimal group thresholds under an equalized-odds budget, unaware scores
                th, info = D.fair_cost_thresholds(on, y[tr], SENS[a][tr], k, eps)
                record(f"fair_cost_thresholds_eps{eps}", a, f, D.apply_group_thresholds(pn, SENS[a][te], th), te)
                rows[a][f"fair_cost_thresholds_eps{eps}"][-1]["train_feasible"] = info["feasible"]
            to = ThresholdOptimizer(estimator=_Pass().fit(None), constraints="equalized_odds",
                                    objective="balanced_accuracy_score", prefit=True, predict_method="predict_proba")
            to.fit(pd.DataFrame({"s": on}), y[tr], sensitive_features=SENS[a][tr])
            fl = np.asarray(to.predict(pd.DataFrame({"s": pn}), sensitive_features=SENS[a][te],
                                       random_state=SEED + f)).astype(bool)
            record("fairlearn_ThresholdOptimizer_EO", a, f, fl, te)

    out = {"model": "GB + isotonic calibration; decisions at cost ratio k = 5; 5x2 CV",
           "settings_explained": {
               "aware_single_threshold": "model sees sex/age/marriage/education; one cost-optimal threshold",
               "unaware_single_threshold": "demographic inputs removed; one cost-optimal threshold",
               "fair_cost_thresholds_epsX": "unaware model; one threshold per group, chosen on training OOF to minimise "
                                            "cost subject to equalized-odds gap <= X (ours)",
               "fairlearn_ThresholdOptimizer_EO": "unaware model; fairlearn post-processing, equalized odds, "
                                                  "balanced-accuracy objective (randomised)"},
           "results": {}}
    for a, d in rows.items():
        out["results"][a] = {}
        for s, rr in d.items():
            e = {m: ms([r[m] for r in rr]) for m in ["cost_per_1000", "bal_acc", "flag_rate", "EOD", "DPD"]}
            for gm in ["flag_rate_by_group", "recall_by_group", "false_refusal_by_group"]:
                e[gm] = {gr: float(np.mean([r[gm][gr] for r in rr])) for gr in rr[0][gm]}
            if "train_feasible" in rr[0]:
                e["train_feasible_folds"] = int(sum(r["train_feasible"] for r in rr))
            base = np.array([r["cost_per_1000"] for r in d["unaware_single_threshold"]])
            cst = np.array([r["cost_per_1000"] for r in rr])
            e["price_of_fairness_vs_unaware"] = float(cst.mean() - base.mean())
            e["p_cost_vs_unaware"] = float(stats.wilcoxon(cst - base).pvalue) if np.any(cst != base) else 1.0
            out["results"][a][s] = e
    # proxies: can the remaining inputs predict the protected attribute?
    proxy = {}
    for a, tgt in [("female", (SENS["SEX"] == "female").astype(int)), ("age<25", (SENS["AGE<25"] == "<25").astype(int)),
                   ("married", (SENS["MARRIAGE"] == "married").astype(int))]:
        pp = cross_val_predict(make("LGBM", n_threads=N_JOBS), X[NODEMO], tgt,
                               cv=StratifiedKFold(5, shuffle=True, random_state=SEED), method="predict_proba")[:, 1]
        proxy[a] = float(roc_auc_score(tgt, pp))
    out["proxy_auc_from_nondemographic_inputs"] = proxy
    save_json(out, "A5_fairness.json")

    plot_fairness(out)
    log("A5 fairness done")
    return out


def plot_fairness(out):
    """Cost vs equalized-odds gap for each decision setting: sex (little to fix), age < 25 (fixed cheaply),
    marital status (small group, mitigation fails)."""
    mk = {"aware_single_threshold": ("o", "Aware, one threshold"),
          "unaware_single_threshold": ("s", "Unaware, one threshold"),
          "fair_cost_thresholds_eps0.05": ("^", r"CFT, $\varepsilon$ = 0.05"),
          "fair_cost_thresholds_eps0.02": ("v", r"CFT, $\varepsilon$ = 0.02"),
          "fairlearn_ThresholdOptimizer_EO": ("x", "Fairlearn EO")}
    title = {"SEX": "Sex", "AGE<25": "Age < 25", "MARRIAGE": "Marital status"}
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5))
    for a_, a in zip(ax, title):
        for s, (mm, lab) in mk.items():
            e = out["results"][a][s]
            a_.scatter(e["EOD"]["mean"], e["cost_per_1000"]["mean"], marker=mm, s=36, label=lab)
        a_.set_xlabel("Equalized-odds gap", fontsize=8)
        a_.set_title(title[a], fontsize=9)
    ax[0].set_ylabel("Cost per 1,000 clients (k = 5)", fontsize=8)
    ax[0].legend(fontsize=6, loc="upper right")
    fig.tight_layout()
    savefig(fig, "A5_fairness")
    plt.close(fig)


if __name__ == "__main__":
    recompute = "--recompute" in sys.argv
    if recompute or not (RES / "A1_protocols.json").exists():
        stage_protocols()
    if "--plots-only" in sys.argv:          # redraw figures that can be made from saved JSON
        import json
        plot_protocols(json.load(open(RES / "A1_protocols.json")))
        plot_fairness(json.load(open(RES / "A5_fairness.json")))
        sys.exit(0)
    P = run_cv(recompute)
    bench = stage_benchmark(P)
    stage_cost(P)
    stage_explain(bench)
    stage_fairness(P)
    log("all done")
