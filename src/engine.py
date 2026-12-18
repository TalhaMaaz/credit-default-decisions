"""Models of Chang et al. (2024, Annals of OR) + our additions, and a leakage-free CV fold engine.
Module-level so joblib workers can import it."""
import numpy as np

from common import FEATURES, SEED, isotonic, platt

# Chang et al. (2024, Annals of OR) compare these ten models (scikit-learn / LightGBM, settings not reported)
PAPER_MODELS = ["LR", "DT", "KNN", "RF", "NB", "LGBM_DEFAULT", "ADA", "GB", "LDA", "MLP"]
SHOW = {"LGBM_DEFAULT": "LGBM"}  # display name
OUR_MODELS = ["XGB", "EBM"]
ALL = PAPER_MODELS + OUR_MODELS
NEEDS_SCALING = {"LDA", "LR", "SVM", "DNN", "KNN", "MLP", "NB"}


def make(name, seed=SEED, n_threads=2, params=None, scale=True):
    """Model by name with library defaults; `params` (dict, optional) overrides hyperparameters of the final
    estimator (used by the nested tuning in study_ext.py); scale=False drops the StandardScaler (ablation)."""
    est = _make(name, seed, n_threads)
    if not scale and hasattr(est, "steps"):
        est = est.steps[-1][1]
    if params:
        if hasattr(est, "steps"):
            est.set_params(**{f"{est.steps[-1][0]}__{k}": v for k, v in params.items()})
        else:
            est.set_params(**params)
    return est


def _make(name, seed=SEED, n_threads=2):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if name == "LDA":
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as M
        est = M()
    elif name == "LR":
        from sklearn.linear_model import LogisticRegression
        est = LogisticRegression(max_iter=2000)
    elif name == "SVM":
        from sklearn.svm import SVC
        est = SVC(kernel="rbf")                     # scores via decision_function (no internal Platt)
    elif name == "XGB":
        from xgboost import XGBClassifier
        est = XGBClassifier(random_state=seed, n_jobs=n_threads)   # library defaults
    elif name == "RF":
        from sklearn.ensemble import RandomForestClassifier
        est = RandomForestClassifier(random_state=seed, n_jobs=n_threads)
    elif name == "DNN":
        from sklearn.neural_network import MLPClassifier
        # paper: 4 hidden ReLU layers, 25 epochs (widths not reported -> 64, 64, 32, 16)
        est = MLPClassifier(hidden_layer_sizes=(64, 64, 32, 16), activation="relu", max_iter=25, random_state=seed)
    elif name == "DT":
        from sklearn.tree import DecisionTreeClassifier
        est = DecisionTreeClassifier(random_state=seed)
    elif name == "KNN":
        from sklearn.neighbors import KNeighborsClassifier
        est = KNeighborsClassifier(n_jobs=n_threads)
    elif name == "NB":
        from sklearn.naive_bayes import GaussianNB
        est = GaussianNB()
    elif name == "ADA":
        from sklearn.ensemble import AdaBoostClassifier
        est = AdaBoostClassifier(random_state=seed)
    elif name == "GB":
        from sklearn.ensemble import GradientBoostingClassifier
        est = GradientBoostingClassifier(random_state=seed)
    elif name == "MLP":
        from sklearn.neural_network import MLPClassifier
        est = MLPClassifier(max_iter=300, random_state=seed)
    elif name == "LGBM_DEFAULT":
        from lightgbm import LGBMClassifier
        est = LGBMClassifier(random_state=seed, n_jobs=n_threads, verbose=-1)
    elif name == "LGBM":
        from lightgbm import LGBMClassifier
        est = LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=50,
                             subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed,
                             n_jobs=n_threads, verbose=-1)
    elif name == "EBM":
        from interpret.glassbox import ExplainableBoostingClassifier
        est = ExplainableBoostingClassifier(interactions=10, outer_bags=8, random_state=seed, n_jobs=n_threads)
    else:
        raise ValueError(name)
    return make_pipeline(StandardScaler(), est) if name in NEEDS_SCALING else est


def score(model, X):
    """Probability of default; for the SVM (no probabilities) a logistic squash of the margin, labelled 'raw'."""
    if hasattr(model, "predict_proba") and not _is_svm(model):
        return model.predict_proba(X)[:, 1]
    return 1 / (1 + np.exp(-model.decision_function(X)))


def _is_svm(model):
    return type(model[-1] if hasattr(model, "steps") else model).__name__ == "SVC"


def ros(X, y, seed):
    """Random over-sampling of the minority class (with replacement) until both classes are equal."""
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    extra = rng.choice(pos, len(neg) - len(pos), replace=True)
    idx = np.concatenate([neg, pos, extra])
    return X.iloc[idx], y[idx]


def fold_job(f, m, Xa, ya, Xb, features=FEATURES, oversample=False, params=None, scale=True):
    """Fit on the outer training fold; 3-fold inner OOF predictions fit Platt/isotonic calibrators and are kept
    for threshold selection. The test fold is only predicted."""
    import warnings
    warnings.filterwarnings("ignore")
    from sklearn.model_selection import StratifiedKFold
    Xa, Xb = Xa[features], Xb[features]
    oof = np.zeros(len(ya))
    for itr, ite in StratifiedKFold(3, shuffle=True, random_state=SEED + f).split(Xa, ya):
        Xi, yi = ros(Xa.iloc[itr], ya[itr], SEED + f) if oversample else (Xa.iloc[itr], ya[itr])
        oof[ite] = score(make(m, params=params, scale=scale).fit(Xi, yi), Xa.iloc[ite])
    Xf, yf = ros(Xa, ya, SEED + f) if oversample else (Xa, ya)
    pt = score(make(m, params=params, scale=scale).fit(Xf, yf), Xb)
    te, oo = {"raw": pt}, {"raw": oof}
    for c, maker in [("sigmoid", platt), ("isotonic", isotonic)]:
        cal = maker(oof, ya)
        te[c], oo[c] = cal(pt), cal(oof)
    return f, m, te, oo


def split_job(seed, m, Xa, ya, Xb):
    """One random 80:20 split (paper style): fitted model's labels at its default rule + scores."""
    import warnings
    warnings.filterwarnings("ignore")
    model = make(m, seed=seed).fit(Xa, ya)
    return seed, m, model.predict(Xb), score(model, Xb)
