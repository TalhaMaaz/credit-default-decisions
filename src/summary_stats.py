"""Trivial decision baselines and 95% confidence intervals for the headline numbers of the paper.

Run:   cd src && ../.venv/bin/python summary_stats.py      (seconds; reads results/*.json and the CV caches)
Output: results/E5_summary.json

- Trivial baselines need no model: refusing everyone costs (1 - default rate) per client and accepting everyone
  costs k * default rate. With stratified halves every test fold has the same default rate, so they are exact.
- 95% CI of a mean over the ten 5x2-CV test folds: mean +/- t(0.975, 9) * sd / sqrt(10). The folds share training
  data, so these intervals are somewhat too narrow; significance claims in the paper use the 5x2cv t-test instead.
- Threshold transfer: thresholds are chosen on inner out-of-fold (OOF) predictions but applied to the model refit on
  the whole training half. For the unaware GB (isotonic, k = 5) we compare OOF and test PDs by the two-sample KS
  distance and by the refusal rate at the chosen threshold (needs results/A_cv_preds.joblib, E_cv_german.joblib).
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

RES = Path(__file__).resolve().parent.parent / "results"
KS = ["1", "2", "3", "5", "10"]
RATE = {"Taiwan": 6636 / 30000, "German": 300 / 1000}
T = stats.t.ppf(0.975, 9)
FULL = "bayes_1/(1+k)_on_isotonic"


def ci(m):
    half = T * m["sd"] / 10 ** 0.5
    return {"mean": round(m["mean"], 4), "lo": round(m["mean"] - half, 4), "hi": round(m["mean"] + half, 4)}


def threshold_transfer():
    import joblib
    from sklearn.model_selection import RepeatedStratifiedKFold
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import decide as D
    from common import SEED
    from datasets import load
    out = {}
    for data, cache in (("Taiwan", "A_cv_preds.joblib"), ("German", "E_cv_german.joblib")):
        if not (RES / cache).exists():
            continue
        d = load(data.lower())
        y = d["y"]
        folds = RepeatedStratifiedKFold(n_splits=2, n_repeats=5, random_state=SEED).split(d["X"], y)
        P = joblib.load(RES / cache)
        r = []
        for f, (tr, te) in enumerate(folds):
            te_p, oo_p = P[(f, "GB-nodemo")][0]["isotonic"], P[(f, "GB-nodemo")][1]["isotonic"]
            t = D.cost_opt_threshold(oo_p, y[tr], 5)
            r.append([stats.ks_2samp(oo_p, te_p).statistic, (oo_p >= t).mean(), (te_p >= t).mean()])
        r = np.array(r)
        out[data] = {"ks_mean": round(r[:, 0].mean(), 3), "ks_max": round(r[:, 0].max(), 3),
                     "refusal_rate_oof": round(r[:, 1].mean(), 3), "refusal_rate_test": round(r[:, 2].mean(), 3)}
    return out


def main():
    taiwan = json.load(open(RES / "A3_cost.json"))
    german = json.load(open(RES / "E1_german.json"))["cost"]
    bench = json.load(open(RES / "A2_benchmark.json"))["table"]
    out = {"note": __doc__.strip().splitlines()[0], "t_0.975_9": round(T, 4), "trivial": {}, "cost_ci": {}, "auc_ci": {}}

    for data, rate in RATE.items():
        out["trivial"][data] = {k: {"refuse_all": round(1000 * (1 - rate), 1),
                                    "accept_all": round(1000 * int(k) * rate, 1)} for k in KS}

    for data, res in (("Taiwan", taiwan), ("German", german)):
        out["cost_ci"][data] = {}
        for model in ("GB", "EBM", "LGBM", "LR"):
            out["cost_ci"][data][model] = {
                k: {rule: ci(res[model][k][rule]["cost_per_1000"])
                    for rule in (FULL, "F1_threshold_from_train", "thr_0.5", "paper_threshold")
                    if rule in res[model][k]}
                for k in KS}

    for model in ("EBM", "GB", "LGBM"):
        out["auc_ci"][model] = ci(bench[model]["raw"]["AUC"])

    out["threshold_transfer"] = threshold_transfer()

    (RES / "E5_summary.json").write_text(json.dumps(out, indent=1))
    tw, gr = out["trivial"]["Taiwan"], out["trivial"]["German"]
    print("Taiwan refuse/accept all k=5:", tw["5"], " k=10:", tw["10"])
    print("German refuse/accept all k=5:", gr["5"], " k=10:", gr["10"])
    for k in ("5", "10"):
        print("Taiwan GB k=%s proposed" % k, out["cost_ci"]["Taiwan"]["GB"][k][FULL],
              "paper thr", out["cost_ci"]["Taiwan"]["GB"][k].get("paper_threshold"))
        print("German GB k=%s proposed" % k, out["cost_ci"]["German"]["GB"][k][FULL])
    print("AUC CI", out["auc_ci"])
    print("Threshold transfer", out["threshold_transfer"])


if __name__ == "__main__":
    main()
