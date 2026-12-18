"""Preprocessing ablation (E4): what happens when a preprocessing step of the main pipeline is removed.

  scaling   StandardScaler removed for the scale-sensitive models (LR, KNN, MLP) on both data sets
  codes     Taiwan only: undocumented EDUCATION (0, 5, 6) and MARRIAGE (0) codes kept instead of merged into "other"

Same 5x2 folds, inner OOF calibration and test protocol as study_a / study_ext; the reference is the cached main run.

Run:   cd src && ../.venv/bin/python study_abl.py          (a few minutes on 8 cores)
Out:   results/E4_preproc_ablation.json
"""
import time
import warnings

import joblib
import numpy as np
from joblib import Parallel, delayed

import decide as D
from common import FEATURES, N_JOBS, RES, SEED, load_raw
from datasets import load
from engine import SHOW, fold_job
from study_a import ms, pmetrics, t52
from study_rev import f52
from study_ext import make_folds

warnings.filterwarnings("ignore")
T0 = time.time()
K = 5
log = lambda *a: print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)  # noqa: E731


def raw_codes_taiwan(d):
    """Taiwan inputs without merging the undocumented codes (SEX recoded exactly as in clean())."""
    df = load_raw()
    df["SEX"] = (df["SEX"] == 2).astype(int)
    X = df[FEATURES].copy()
    assert len(X) == len(d["X"]) and (X["LIMIT_BAL"].values == d["X"]["LIMIT_BAL"].values).all()
    return X


def summarize(y, F, P_ref, P_var):
    """Metrics of a variant against the cached reference, per test fold, with the 5x2cv t- and F-tests on AUC and cost."""
    out = {}
    for tag, P in [("reference", P_ref), ("variant", P_var)]:
        rows = [pmetrics(y[F[f][1]], P[f][0]["raw"]) for f in range(len(F))]
        cost = [D.cost_per_1000(P[f][0]["isotonic"], y[F[f][1]], D.bayes_threshold(K), K) for f in range(len(F))]
        out[tag] = {"AUC": ms([r["AUC"] for r in rows]), "Brier_raw": ms([r["Brier"] for r in rows]),
                    "ECE_raw": ms([r["ECE"] for r in rows]), "cost_k5_bayes_iso": ms(cost),
                    "_auc": [r["AUC"] for r in rows], "_cost": cost}
    out["delta_AUC"] = out["variant"]["AUC"]["mean"] - out["reference"]["AUC"]["mean"]
    out["delta_cost_k5"] = out["variant"]["cost_k5_bayes_iso"]["mean"] - out["reference"]["cost_k5_bayes_iso"]["mean"]
    out["t52_auc"] = t52(np.array(out["variant"]["_auc"]), np.array(out["reference"]["_auc"]))
    out["t52_cost"] = t52(np.array(out["variant"]["_cost"]), np.array(out["reference"]["_cost"]))
    out["f52_auc_p"] = f52(out["variant"]["_auc"], out["reference"]["_auc"])   # Alpaydin's combined F-test (D29)
    out["f52_cost_p"] = f52(out["variant"]["_cost"], out["reference"]["_cost"])
    for tag in ("reference", "variant"):
        out[tag].pop("_auc"), out[tag].pop("_cost")
    return out


def main():
    res = {"what": "preprocessing ablation; reference = main pipeline (cached); 5x2 CV; cost at k = 5 with "
                   "1/(1+k) on isotonic PDs; t52 = Dietterich 5x2cv t-test (variant vs reference)"}
    for dname, cache in [("taiwan", "A_cv_preds.joblib"), ("german", "E_cv_german.joblib")]:
        d = load(dname)
        X, y, F = d["X"], d["y"], make_folds(d)
        C = joblib.load(RES / cache)
        jobs = [("no_scaling", m, X, True) for m in ["LR", "KNN", "MLP"]]
        if dname == "taiwan":
            Xr = raw_codes_taiwan(d)
            jobs += [("raw_codes", m, Xr, False) for m in ["LR", "GB"]]
        flat = [(v, m, Xv, ns, f) for v, m, Xv, ns in jobs for f in range(len(F))]
        outs = Parallel(n_jobs=N_JOBS)(
            delayed(fold_job)(f, m, Xv.iloc[F[f][0]], y[F[f][0]], Xv.iloc[F[f][1]], list(Xv.columns),
                              False, None, not ns) for v, m, Xv, ns, f in flat)
        V = {}
        for (v, m, _, _, f), (_, _, te, oo) in zip(flat, outs):
            V.setdefault((v, m), {})[f] = (te, oo)
        res[dname] = {}
        for (v, m), Pv in V.items():
            key = SHOW.get(m, m)
            Pr = {f: C[(f, key)] for f in range(len(F))}
            res[dname].setdefault(v, {})[key] = summarize(y, F, Pr, Pv)
            log(dname, v, key, f"dAUC={res[dname][v][key]['delta_AUC']:+.4f}",
                f"dCost={res[dname][v][key]['delta_cost_k5']:+.1f}")
    from common import save_json
    save_json(res, "E4_preproc_ablation.json")
    log("done")


if __name__ == "__main__":
    main()
