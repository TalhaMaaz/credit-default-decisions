"""Decision rules on top of predicted probabilities of default (PD). Shared by Part A and Part B.

Convention: flag = 1 means "predicted to default" (refuse / act). Cost of a missed defaulter (false negative) = k,
cost of refusing a good client (false positive) = 1. The Bayes rule for calibrated PDs is: flag if p >= 1/(1+k).
"""
import itertools

import numpy as np
from sklearn.metrics import precision_recall_fscore_support


def cost_per_1000(p, y, t, k):
    flag = np.asarray(p) >= t
    y = np.asarray(y)
    return 1000.0 * (k * np.sum(~flag & (y == 1)) + np.sum(flag & (y == 0))) / len(y)


def bayes_threshold(k):
    return 1.0 / (1.0 + k)


def _grid(p, n=401, extra=()):
    return np.unique(np.concatenate([np.quantile(p, np.linspace(0, 1, n)), np.asarray(extra, float)]))


def cost_opt_threshold(p, y, k):
    """Empirical threshold that minimises cost on (out-of-fold) training predictions."""
    g = _grid(p, extra=[0.5, bayes_threshold(k)])
    return float(g[int(np.argmin([cost_per_1000(p, y, t, k) for t in g]))])


def f1_threshold(p, y):
    """Threshold that maximises the defaulter F1 (what Chang et al. did, reporting 0.27 for GB)."""
    g = _grid(p)
    f = [precision_recall_fscore_support(y, (p >= t).astype(int), average="binary", zero_division=0)[2] for t in g]
    return float(g[int(np.argmax(f))])


def decision_stats(p, y, t, k):
    """Cost and the confusion-matrix rates of a thresholded decision. t may be a scalar or a per-row array."""
    flag = np.asarray(p) >= t
    y = np.asarray(y)
    tp, fn = np.sum(flag & (y == 1)), np.sum(~flag & (y == 1))
    fp, tn = np.sum(flag & (y == 0)), np.sum(~flag & (y == 0))
    return {"cost_per_1000": 1000.0 * (k * fn + fp) / len(y), "recall_defaulters": tp / max(tp + fn, 1),
            "false_refusal_rate": fp / max(fp + tn, 1), "flag_rate": flag.mean(),
            "bal_acc": 0.5 * (tp / max(tp + fn, 1) + tn / max(fp + tn, 1))}


# ----------------------------------------------------------------------------- fair, cost-optimal group thresholds
def fair_cost_thresholds(p, y, g, k, eps, n_grid=41):
    """Choose one threshold per group to minimise total cost subject to an equalized-odds gap <= eps
    (max over |TPR_a - TPR_b| and |FPR_a - FPR_b|). Exhaustive search over per-group quantile grids; deterministic
    (no randomisation, unlike fairlearn's ThresholdOptimizer). Fitted on out-of-fold training predictions.
    Returns ({group: threshold}, info). If no combination meets eps, returns the one with the smallest gap."""
    p, y, g = np.asarray(p), np.asarray(y), np.asarray(g)
    groups = sorted(np.unique(g))
    per = []
    for gr in groups:
        m = g == gr
        pg, yg = p[m], y[m]
        ts = _grid(pg, n_grid, extra=[bayes_threshold(k)])
        flag = pg[None, :] >= ts[:, None]
        pos, neg = max((yg == 1).sum(), 1), max((yg == 0).sum(), 1)
        fn = (~flag & (yg == 1)).sum(1)
        fp = (flag & (yg == 0)).sum(1)
        tpr = 1 - fn / pos
        fpr = fp / neg
        per.append((ts, k * fn + fp, tpr, fpr))
    idx = np.array(list(itertools.product(*[range(len(x[0])) for x in per])))
    cost = sum(per[j][1][idx[:, j]] for j in range(len(groups)))
    tpr = np.column_stack([per[j][2][idx[:, j]] for j in range(len(groups))])
    fpr = np.column_stack([per[j][3][idx[:, j]] for j in range(len(groups))])
    gap = np.maximum(tpr.max(1) - tpr.min(1), fpr.max(1) - fpr.min(1))
    ok = gap <= eps
    best = int(np.argmin(np.where(ok, cost, np.inf))) if ok.any() else int(np.argmin(gap))
    th = {gr: float(per[j][0][idx[best, j]]) for j, gr in enumerate(groups)}
    return th, {"feasible": bool(ok.any()), "train_gap": float(gap[best]),
                "train_cost_per_1000": 1000.0 * float(cost[best]) / len(y)}


def apply_group_thresholds(p, g, th, default=None):
    t = np.array([th.get(x, default if default is not None else 0.5) for x in np.asarray(g)])
    return np.asarray(p) >= t


def eo_gap(flag, y, g):
    """Equalized-odds difference: max over groups of the TPR range and the FPR range."""
    flag, y, g = np.asarray(flag, bool), np.asarray(y), np.asarray(g)
    tpr, fpr = [], []
    for gr in np.unique(g):
        m = g == gr
        tpr.append(flag[m & (y == 1)].mean() if (m & (y == 1)).any() else np.nan)
        fpr.append(flag[m & (y == 0)].mean() if (m & (y == 0)).any() else np.nan)
    return float(max(np.nanmax(tpr) - np.nanmin(tpr), np.nanmax(fpr) - np.nanmin(fpr)))


def dp_gap(flag, g):
    flag, g = np.asarray(flag, bool), np.asarray(g)
    r = [flag[g == gr].mean() for gr in np.unique(g)]
    return float(max(r) - min(r))
