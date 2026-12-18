"""Checks requested by the external review (DECISIONS.md D29). Uses the cached 5x2-CV predictions only.

Run:   cd src && ../.venv/bin/python study_rev.py      (a few minutes; needs results/A_cv_preds.joblib,
                                                        E_cv_german.joblib, E_tune_taiwan.joblib, E_tune_german.joblib)
Output: results/R1_review_checks.json

R1 permutation test of the equalized-odds gap. Group labels are shuffled within each class (Y = 0 and Y = 1
   separately), which keeps every group's default rate. One null draw is the mean test-fold EOD over the ten
   folds; B = 1,000 draws. p = (1 + #{null >= observed}) / (1 + B). Decisions are kept fixed.
R2 threshold tuned for cost directly on raw (uncalibrated) OOF scores, against 1/(1+k) on isotonic PDs.
R3 CFT test violation rate: share of test folds whose EOD exceeds the budget epsilon.
R4 calibration within groups of the isotonic PDs that the decisions use (unaware GB).
R5 fairness at other cost ratios (k = 2 and 10).
R6 Alpaydin's combined 5x2cv F-test next to Dietterich's 5x2cv t-test, with the mean difference and its 95% interval.
"""
import numpy as np
import pandas as pd
import joblib
from scipy import stats
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

import decide as D
from common import RES, SEED, ece, save_json
from datasets import load

K = 5
B = 1000
EPS = [0.05, 0.02]
T975 = stats.t.ppf(0.975, 9)
CACHE = {"taiwan": "A_cv_preds.joblib", "german": "E_cv_german.joblib"}
TUNED = {"taiwan": "E_tune_taiwan.joblib", "german": "E_tune_german.joblib"}
PAPER_THR = {"taiwan": 0.27}


def folds(d):
    return list(RepeatedStratifiedKFold(n_splits=2, n_repeats=5, random_state=SEED).split(d["X"], d["y"]))


def t52(a, b):
    """Dietterich's 5x2cv paired t-test; folds ordered (repeat, fold)."""
    d = (np.asarray(a) - np.asarray(b)).reshape(5, 2)
    s2 = ((d - d.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
    if s2.sum() == 0:
        return 1.0
    return float(2 * stats.t.sf(abs(d[0, 0] / np.sqrt(s2.mean())), 5))


def f52(a, b):
    """Alpaydin's combined 5x2cv F-test (Neural Computation 11(8), 1999): F = sum d^2 / (2 sum s^2) ~ F(10, 5)."""
    d = (np.asarray(a) - np.asarray(b)).reshape(5, 2)
    s2 = ((d - d.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
    if s2.sum() == 0:
        return 1.0
    return float(stats.f.sf((d ** 2).sum() / (2 * s2.sum()), 10, 5))


def compare(a, b):
    d = np.asarray(a) - np.asarray(b)
    half = T975 * d.std(ddof=1) / np.sqrt(len(d))
    return {"mean_a": float(np.mean(a)), "mean_b": float(np.mean(b)), "diff": float(d.mean()),
            "ci95": [float(d.mean() - half), float(d.mean() + half)], "p_F52": f52(a, b), "p_t52": t52(a, b),
            "p_wilcoxon": float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0}


class _Pass(ClassifierMixin, BaseEstimator):
    def fit(self, Xp, yp=None):
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, Xp):
        s = np.asarray(Xp, float).ravel()
        return np.column_stack([1 - s, s])

    def predict(self, Xp):
        return (np.asarray(Xp, float).ravel() >= 0.5).astype(int)


def fairness_decisions(d, P, F, a, k):
    """Test-fold decisions of B5, CFT (both budgets) and Fairlearn for attribute a, exactly as in A5/E1."""
    from fairlearn.postprocessing import ThresholdOptimizer
    y, S = d["y"], d["sensitive"]
    out = {"Aware": [], "B5": [], "CFT_0.05": [], "CFT_0.02": [], "Fairlearn": []}
    for f, (tr, te) in enumerate(F):
        pn, on = P[(f, "GB-nodemo")][0]["isotonic"], P[(f, "GB-nodemo")][1]["isotonic"]
        pw, ow = P[(f, "GB")][0]["isotonic"], P[(f, "GB")][1]["isotonic"]
        out["Aware"].append(pw >= D.cost_opt_threshold(ow, y[tr], k))
        out["B5"].append(pn >= D.cost_opt_threshold(on, y[tr], k))
        for eps in EPS:
            th, _ = D.fair_cost_thresholds(on, y[tr], S[a][tr], k, eps)
            out[f"CFT_{eps}"].append(D.apply_group_thresholds(pn, S[a][te], th))
        if k == K:
            to = ThresholdOptimizer(estimator=_Pass().fit(None), constraints="equalized_odds",
                                    objective="balanced_accuracy_score", prefit=True, predict_method="predict_proba")
            to.fit(pd.DataFrame({"s": on}), y[tr], sensitive_features=S[a][tr])
            out["Fairlearn"].append(np.asarray(to.predict(pd.DataFrame({"s": pn}), sensitive_features=S[a][te],
                                                          random_state=SEED + f)).astype(bool))
    return {m: v for m, v in out.items() if v}


def fast_eod(flag, y, code, ng):
    """Same value as decide.eo_gap, vectorized with integer group codes 0..ng-1."""
    out = 0.0
    for c in (1, 0):   # TPR among defaulters, FPR among non-defaulters
        m = y == c
        n = np.bincount(code[m], minlength=ng)
        r = np.bincount(code[m], weights=flag[m], minlength=ng)[n > 0] / n[n > 0]
        out = max(out, float(r.max() - r.min()))
    return out


def perm_test(dec, y, gs, tes, rng):
    """Observed mean test EOD and its within-class permutation null for every method (same permutations)."""
    codes, ng = [], []
    for g in gs:
        u, c = np.unique(g, return_inverse=True)
        codes.append(c), ng.append(len(u))
    ys = [y[te] for te in tes]
    fl = {m: [np.asarray(f, float) for f in v] for m, v in dec.items()}
    obs = {m: float(np.mean([D.eo_gap(f, yy, g) for f, yy, g in zip(dec[m], ys, gs)])) for m in dec}
    null = {m: np.empty(B) for m in dec}
    idx = [[np.flatnonzero(yy == c) for c in (0, 1)] for yy in ys]
    for b in range(B):
        perm = []
        for c, ii in zip(codes, idx):
            c = c.copy()
            for i in ii:
                c[i] = c[rng.permutation(i)]
            perm.append(c)
        for m in dec:
            null[m][b] = np.mean([fast_eod(f, yy, c, n) for f, yy, c, n in zip(fl[m], ys, perm, ng)])
    return {m: {"EOD": obs[m], "null_mean": float(null[m].mean()), "null_p95": float(np.quantile(null[m], 0.95)),
                "p": float((1 + np.sum(null[m] >= obs[m] - 1e-12)) / (1 + B))} for m in dec}


def main():
    res = {"what": __doc__.strip().splitlines()[0], "B": B, "R1_permutation": {}, "R2_raw_cost_tuned": {},
           "R3_cft_violation_rate": {}, "R4_group_calibration": {}, "R5_other_k": {}, "R6_tests": {}}
    rng = np.random.default_rng(SEED)
    for ds in ("taiwan", "german"):
        d = load(ds)
        y, S, F = d["y"], d["sensitive"], folds(d)
        P = joblib.load(RES / CACHE[ds])
        tes = [te for _, te in F]
        cost = lambda fl, te: D.decision_stats(fl.astype(float), y[te], 0.5, K)["cost_per_1000"]  # noqa: E731

        # R1 + R3 (k = 5)
        res["R1_permutation"][ds], res["R3_cft_violation_rate"][ds] = {}, {}
        for a in S:
            dec = fairness_decisions(d, P, F, a, K)
            gs = [S[a][te] for te in tes]
            res["R1_permutation"][ds][a] = perm_test(dec, y, gs, tes, rng)
            base = [cost(fl, te) for fl, te in zip(dec["B5"], tes)]
            for m in dec:
                res["R1_permutation"][ds][a][m]["extra_cost_vs_B5"] = float(
                    np.mean([cost(fl, te) for fl, te in zip(dec[m], tes)]) - np.mean(base))
            res["R3_cft_violation_rate"][ds][a] = {
                f"eps{eps}": float(np.mean([D.eo_gap(fl, y[te], g) > eps
                                            for fl, g, te in zip(dec[f"CFT_{eps}"], gs, tes)])) for eps in EPS}
            print(ds, a, {m: (round(v["EOD"], 3), round(v["null_p95"], 3), round(v["p"], 3))
                          for m, v in res["R1_permutation"][ds][a].items()}, flush=True)

        # R2: cost-tuned threshold on raw OOF scores
        res["R2_raw_cost_tuned"][ds] = {}
        for m in ("GB", "LGBM", "LR"):
            res["R2_raw_cost_tuned"][ds][m] = {}
            for k in (1, 2, 3, 5, 10):
                c_raw, c_iso, c_bay = [], [], []
                for f, (tr, te) in enumerate(F):
                    (te_p, oo_p) = P[(f, m)]
                    c_raw.append(D.cost_per_1000(te_p["raw"], y[te], D.cost_opt_threshold(oo_p["raw"], y[tr], k), k))
                    c_iso.append(D.cost_per_1000(te_p["isotonic"], y[te],
                                                 D.cost_opt_threshold(oo_p["isotonic"], y[tr], k), k))
                    c_bay.append(D.cost_per_1000(te_p["isotonic"], y[te], D.bayes_threshold(k), k))
                res["R2_raw_cost_tuned"][ds][m][str(k)] = {
                    "raw_cost_tuned_vs_bayes_isotonic": compare(c_raw, c_bay),
                    "isotonic_cost_tuned_vs_bayes_isotonic": compare(c_iso, c_bay)}

        # R4: calibration within groups (unaware GB, isotonic, pooled test folds)
        p_all = np.concatenate([P[(f, "GB-nodemo")][0]["isotonic"] for f in range(len(F))])
        y_all = np.concatenate([y[te] for te in tes])
        res["R4_group_calibration"][ds] = {}
        for a in S:
            g_all = np.concatenate([S[a][te] for te in tes])
            res["R4_group_calibration"][ds][a] = {
                str(gr): {"n_pooled": int((g_all == gr).sum()), "default_rate": float(y_all[g_all == gr].mean()),
                          "mean_PD": float(p_all[g_all == gr].mean()), "ECE": ece(y_all[g_all == gr], p_all[g_all == gr])}
                for gr in np.unique(g_all)}

        # R5: fairness at k = 2 and 10 (age below 25)
        res["R5_other_k"][ds] = {}
        for k in (2, 10):
            dec = fairness_decisions(d, P, F, "AGE<25", k)
            ck = lambda fl, te: D.cost_per_1000(fl.astype(float), y[te], 0.5, k)  # noqa: E731
            base = [ck(fl, te) for fl, te in zip(dec["B5"], tes)]
            res["R5_other_k"][ds][str(k)] = {
                m: {"EOD": float(np.mean([D.eo_gap(fl, y[te], S["AGE<25"][te]) for fl, te in zip(v, tes)])),
                    "extra_cost_vs_B5": float(np.mean([ck(fl, te) for fl, te in zip(v, tes)]) - np.mean(base))}
                for m, v in dec.items()}

        # R6: F-test next to the t-test for the comparisons quoted in the paper
        auc = lambda PP, m: [roc_auc_score(y[te], PP[(f, m)][0]["raw"]) for f, te in enumerate(tes)]  # noqa: E731
        models = ["EBM", "GB", "LGBM", "ADA", "RF", "XGB", "MLP", "KNN", "NB", "LR", "LDA", "DT"]
        A = {m: auc(P, m) for m in models}
        best = max(A, key=lambda m: np.mean(A[m]))
        r6 = {"untuned_best": best, "auc_best_vs_others": {m: compare(A[best], A[m]) for m in models if m != best}}
        if ds == "taiwan":
            r6["auc_EBM_vs_GB"] = compare(A["EBM"], A["GB"])
        T = joblib.load(RES / TUNED[ds])["P"]
        At = {m: auc(T, m) for m in ("LR", "RF", "GB", "LGBM", "XGB", "EBM")}
        bt = max(At, key=lambda m: np.mean(At[m]))
        r6["tuned_best"] = bt
        r6["tuned_auc_best_vs_others"] = {m: compare(At[bt], At[m]) for m in At if m != bt}
        if ds == "taiwan":
            r6["tuned_auc_EBM_vs_GB"] = compare(At["EBM"], At["GB"])
        r6["cost_GB"] = {}
        for k in (1, 5, 10):
            rows = {"bayes_iso": [], "F1": [], "thr_0.5": [], "paper": []}
            for f, (tr, te) in enumerate(F):
                te_p, oo_p = P[(f, "GB")]
                rows["bayes_iso"].append(D.cost_per_1000(te_p["isotonic"], y[te], D.bayes_threshold(k), k))
                rows["F1"].append(D.cost_per_1000(te_p["raw"], y[te], D.f1_threshold(oo_p["raw"], y[tr]), k))
                rows["thr_0.5"].append(D.cost_per_1000(te_p["raw"], y[te], 0.5, k))
                if ds in PAPER_THR:
                    rows["paper"].append(D.cost_per_1000(te_p["raw"], y[te], PAPER_THR[ds], k))
            r6["cost_GB"][str(k)] = {rn: compare(v, rows["bayes_iso"]) for rn, v in rows.items()
                                     if rn != "bayes_iso" and v}
        dec = fairness_decisions(d, P, F, "AGE<25", K)
        r6["cft005_cost_vs_B5_age25"] = compare([cost(fl, te) for fl, te in zip(dec["CFT_0.05"], tes)],
                                                [cost(fl, te) for fl, te in zip(dec["B5"], tes)])
        res["R6_tests"][ds] = r6
    save_json(res, "R1_review_checks.json")
    print("wrote results/R1_review_checks.json")


if __name__ == "__main__":
    main()
