"""Shared helpers: paths, data loading/cleaning, models, metrics (incl. the paper's SSM)."""
import json
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RES = ROOT / "results"
FIG = ROOT / "figures"
RES.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

SEED = 42
N_JOBS = min(8, os.cpu_count() or 1)
XLS = RAW / "default of credit card clients.xls"
CSV = RAW / "taiwan_uci350.csv"   # same data from OpenML 42477 (columns renamed to the UCI names)

PAY = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL = [f"BILL_AMT{i}" for i in range(1, 7)]
PAYAMT = [f"PAY_AMT{i}" for i in range(1, 7)]
DEMO = ["SEX", "EDUCATION", "MARRIAGE", "AGE"]
FEATURES = ["LIMIT_BAL"] + DEMO + PAY + BILL + PAYAMT          # the paper's 23 inputs
NOMINAL = ["EDUCATION", "MARRIAGE"]                              # one-hot for distance/linear models
TARGET = "default"

BASELINE = ["KNN", "LR", "DA", "NB", "ANN", "CT"]               # the paper's six methods
EXTRA = ["LGBM", "XGB", "EBM"]                                    # our additions
ALL_MODELS = BASELINE + EXTRA
CALIB = ["raw", "sigmoid", "isotonic"]
PAPER = {  # validation-set results, verified against the paper PDF (Tables 1-2)
    "KNN": {"area_ratio": 0.45, "ssm_r2": 0.876},
    "LR": {"area_ratio": 0.44, "ssm_r2": 0.794},
    "DA": {"area_ratio": 0.43, "ssm_r2": 0.659},
    "NB": {"area_ratio": 0.53, "ssm_r2": 0.899},
    "ANN": {"area_ratio": 0.54, "ssm_r2": 0.965, "ssm_A": 0.0145, "ssm_B": 0.998},
    "CT": {"area_ratio": 0.536, "ssm_r2": 0.278},
}
NAMES = {"KNN": "K-nearest neighbours", "LR": "Logistic regression", "DA": "Discriminant analysis",
         "NB": "Naive Bayes", "ANN": "Neural network", "CT": "Classification tree",
         "LGBM": "LightGBM", "XGB": "XGBoost", "EBM": "Explainable Boosting Machine"}


# ----------------------------------------------------------------------------- data
def load_raw():
    """UCI dataset 350. The Excel file has a title row (real header on the 2nd row); the CSV copy is identical
    (OpenML 42477, columns renamed to the UCI names; see DECISIONS.md D16)."""
    df = pd.read_excel(XLS, header=1) if XLS.exists() else pd.read_csv(CSV)
    return df.rename(columns={"default payment next month": TARGET})


def clean(df):
    """Map undocumented category codes to 'others' (see DECISIONS.md). Returns (clean_df, log dict)."""
    df = df.copy()
    log = {
        "EDUCATION_codes_before": {int(k): int(v) for k, v in df["EDUCATION"].value_counts().sort_index().items()},
        "MARRIAGE_codes_before": {int(k): int(v) for k, v in df["MARRIAGE"].value_counts().sort_index().items()},
    }
    df.loc[df["EDUCATION"].isin([0, 5, 6]), "EDUCATION"] = 4
    df.loc[df["MARRIAGE"] == 0, "MARRIAGE"] = 3
    df["SEX"] = (df["SEX"] == 2).astype(int)  # 1 = female, 0 = male
    log["EDUCATION_codes_after"] = {int(k): int(v) for k, v in df["EDUCATION"].value_counts().sort_index().items()}
    log["MARRIAGE_codes_after"] = {int(k): int(v) for k, v in df["MARRIAGE"].value_counts().sort_index().items()}
    return df, log


def load_clean():
    df, _ = clean(load_raw())
    return df


def age_group(age):
    return pd.cut(age, [0, 29, 45, 200], labels=["<30", "30-45", ">45"]).astype(str)


# ----------------------------------------------------------------------------- models
def make_model(name, features=FEATURES, n_threads=2):
    """All preprocessing lives inside the pipeline, so it is fitted on the training fold only."""
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    nominal = [c for c in NOMINAL if c in features]
    numeric = [c for c in features if c not in nominal]

    def scaled():
        return ColumnTransformer([("num", StandardScaler(), numeric),
                                  ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), nominal)])

    if name == "KNN":
        from sklearn.neighbors import KNeighborsClassifier
        return make_pipeline(scaled(), KNeighborsClassifier(n_neighbors=50, n_jobs=n_threads))
    if name == "LR":
        from sklearn.linear_model import LogisticRegression
        return make_pipeline(scaled(), LogisticRegression(max_iter=2000))
    if name == "DA":
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        return make_pipeline(scaled(), LinearDiscriminantAnalysis())
    if name == "NB":
        from sklearn.naive_bayes import GaussianNB
        return make_pipeline(scaled(), GaussianNB())
    if name == "ANN":
        from sklearn.neural_network import MLPClassifier
        return make_pipeline(scaled(), MLPClassifier(hidden_layer_sizes=(32,), alpha=1e-3, early_stopping=True,
                                                     max_iter=500, random_state=SEED))
    if name == "CT":
        from sklearn.tree import DecisionTreeClassifier
        return DecisionTreeClassifier(max_depth=6, min_samples_leaf=50, random_state=SEED)
    if name == "LGBM":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=50,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=SEED,
                              n_jobs=n_threads, verbose=-1)
    if name == "XGB":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=400, learning_rate=0.03, max_depth=4, subsample=0.8,
                             colsample_bytree=0.8, random_state=SEED, n_jobs=n_threads, eval_metric="logloss")
    if name == "EBM":
        from interpret.glassbox import ExplainableBoostingClassifier
        return ExplainableBoostingClassifier(interactions=10, outer_bags=8, random_state=SEED, n_jobs=n_threads)
    raise ValueError(name)


# ----------------------------------------------------------------------------- metrics
def lift_area_ratio(y, p):
    """Yeh & Lien's lift-chart area ratio: area between the model's cumulative-gains curve and the
    random-guess diagonal, divided by the same area for a perfect model. (Equals 2*AUC - 1 up to ties.)"""
    y = np.asarray(y)
    order = np.argsort(-np.asarray(p), kind="mergesort")
    n, pos = len(y), y.sum()
    x = np.arange(0, n + 1)
    model = np.concatenate([[0], np.cumsum(y[order])])
    best = np.minimum(x, pos)
    diag = x * pos / n
    trap = getattr(np, "trapezoid", None) or np.trapz
    return float(trap(model - diag, x) / trap(best - diag, x))


def ssm(y, p, n=50):
    """Sorting Smoothing Method: sort by predicted p; 'real' probability = mean outcome of the 2n+1 window
    centred on each case (only cases with a full window); then regress real = A + B * predicted."""
    order = np.argsort(np.asarray(p), kind="mergesort")
    ys, ps = np.asarray(y, float)[order], np.asarray(p, float)[order]
    k = 2 * n + 1
    real = np.convolve(ys, np.ones(k) / k, mode="valid")
    pred = ps[n:len(ps) - n]
    B, A = np.polyfit(pred, real, 1)
    r2 = np.corrcoef(pred, real)[0, 1] ** 2 if np.std(pred) > 0 else 0.0
    return {"r2": float(r2), "A": float(A), "B": float(B)}, pred, real


def ece(y, p, bins=10):
    """Expected calibration error with equal-width bins: weighted mean |observed rate - mean predicted|."""
    y, p = np.asarray(y), np.asarray(p)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    out = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            out += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(out)


def all_metrics(y, p, thr=0.5):
    from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    s, _, _ = ssm(y, p, 50)
    return {"error_rate": float(np.mean((p >= thr) != np.asarray(y))),
            "area_ratio": lift_area_ratio(y, p),
            "ssm_r2": s["r2"], "ssm_A": s["A"], "ssm_B": s["B"],
            "auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)),
            "brier": float(brier_score_loss(y, p)), "log_loss": float(log_loss(y, p)), "ece": ece(y, p)}


# ----------------------------------------------------------------------------- io / plotting
def save_json(obj, name):
    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    with open(RES / name, "w") as f:
        json.dump(obj, f, indent=2, default=conv)


def load_json(name):
    with open(RES / name) as f:
        return json.load(f)


def savefig(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")


def plt_setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 100,
                         "pdf.fonttype": 42, "ps.fonttype": 42})  # TrueType, no Type 3 fonts (IEEE PDF eXpress)
    warnings.filterwarnings("ignore")
    return plt


COLORS = {"KNN": "#7f7f7f", "LR": "#1f77b4", "DA": "#17becf", "NB": "#bcbd22", "ANN": "#d62728",
          "CT": "#8c564b", "LGBM": "#2ca02c", "XGB": "#9467bd", "EBM": "#ff7f0e"}


# ----------------------------------------------------------------------------- CV engine (module level so
# joblib workers can import it)
def platt(p_fit, y_fit):
    """Platt / sigmoid scaling on the log-odds of the uncalibrated probability."""
    from scipy.special import logit
    from sklearn.linear_model import LogisticRegression
    z = lambda p: logit(np.clip(p, 1e-6, 1 - 1e-6))[:, None]  # noqa: E731
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(z(p_fit), y_fit)
    return lambda p: lr.predict_proba(z(p))[:, 1]


def isotonic(p_fit, y_fit):
    from sklearn.isotonic import IsotonicRegression
    iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(p_fit, y_fit)
    return lambda p: np.clip(iso.predict(p), 0, 1)


def fit_predict_fold(m, Xa, ya, Xb, inner_seed, features=FEATURES):
    """Fit model m on the outer training fold (Xa, ya) and predict the test fold Xb. Inner 3-fold
    out-of-fold (OOF) predictions on the training fold are used to fit Platt and isotonic calibrators
    (and, in Phase 3, decision thresholds). The test fold is never used for fitting anything.
    Returns ({calib: test probs}, {calib: OOF train probs})."""
    from sklearn.model_selection import StratifiedKFold
    Xa, Xb = Xa[features], Xb[features]
    oof = np.zeros(len(ya))
    for itr, ite in StratifiedKFold(3, shuffle=True, random_state=inner_seed).split(Xa, ya):
        oof[ite] = make_model(m, features).fit(Xa.iloc[itr], ya[itr]).predict_proba(Xa.iloc[ite])[:, 1]
    p_te = make_model(m, features).fit(Xa, ya).predict_proba(Xb)[:, 1]
    out_te, out_oof = {"raw": p_te}, {"raw": oof}
    for c, maker in [("sigmoid", platt), ("isotonic", isotonic)]:
        cal = maker(oof, ya)
        out_te[c], out_oof[c] = cal(p_te), cal(oof)
    return out_te, out_oof
