"""Trivial decision baselines and 95% confidence intervals for the headline numbers of the paper.

Run:   cd src && ../.venv/bin/python summary_stats.py      (seconds; reads results/*.json only)
Output: results/E5_summary.json

- Trivial baselines need no model: refusing everyone costs (1 - default rate) per client and accepting everyone
  costs k * default rate. With stratified halves every test fold has the same default rate, so they are exact.
- 95% CI of a mean over the ten 5x2-CV test folds: mean +/- t(0.975, 9) * sd / sqrt(10). The folds share training
  data, so these intervals are somewhat too narrow; significance claims in the paper use the 5x2cv t-test instead.
"""
import json
from pathlib import Path

from scipy import stats

RES = Path(__file__).resolve().parent.parent / "results"
KS = ["1", "2", "3", "5", "10"]
RATE = {"Taiwan": 6636 / 30000, "German": 300 / 1000}
T = stats.t.ppf(0.975, 9)
FULL = "bayes_1/(1+k)_on_isotonic"


def ci(m):
    half = T * m["sd"] / 10 ** 0.5
    return {"mean": round(m["mean"], 4), "lo": round(m["mean"] - half, 4), "hi": round(m["mean"] + half, 4)}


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

    (RES / "E5_summary.json").write_text(json.dumps(out, indent=1))
    tw, gr = out["trivial"]["Taiwan"], out["trivial"]["German"]
    print("Taiwan refuse/accept all k=5:", tw["5"], " k=10:", tw["10"])
    print("German refuse/accept all k=5:", gr["5"], " k=10:", gr["10"])
    for k in ("5", "10"):
        print("Taiwan GB k=%s proposed" % k, out["cost_ci"]["Taiwan"]["GB"][k][FULL],
              "paper thr", out["cost_ci"]["Taiwan"]["GB"][k].get("paper_threshold"))
        print("German GB k=%s proposed" % k, out["cost_ci"]["German"]["GB"][k][FULL])
    print("AUC CI", out["auc_ci"])


if __name__ == "__main__":
    main()
