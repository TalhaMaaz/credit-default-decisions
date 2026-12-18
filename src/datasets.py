"""Dataset registry: 'taiwan' (UCI 350, main data set) and 'german' (UCI 144, Statlog German Credit, second data
set used for the generalization and tuning checks in study_ext.py). Same interface for both.

load(name) -> dict with
    X          DataFrame of model inputs
    y          0/1 numpy array (1 = default)
    features   list of input columns
    demo       demographic columns inside `features` (dropped for the "unaware" model)
    sensitive  {attribute name: numpy array of group labels} used for fairness audits
"""
import numpy as np
import pandas as pd

from common import FEATURES, RAW, TARGET, age_group, load_clean


def _taiwan():
    df = load_clean()
    sens = {
        "SEX": np.where(df["SEX"] == 1, "female", "male"),
        "AGE<25": np.where(df["AGE"] < 25, "<25", ">=25"),          # Kozodoi et al. (2022) convention
        "AGE3": age_group(df["AGE"]).values,                         # <30, 30-45, >45
        "MARRIAGE": df["MARRIAGE"].map({1: "married", 2: "single", 3: "other"}).values,
    }
    return {"name": "taiwan", "X": df[FEATURES].copy(), "y": df[TARGET].values.astype(int),
            "features": list(FEATURES), "demo": ["SEX", "EDUCATION", "MARRIAGE", "AGE"], "sensitive": sens}


GERMAN_DIR = RAW / "german"
GERMAN_COLS = ["checking_status", "duration", "credit_history", "purpose", "credit_amount", "savings", "employment",
               "installment_rate", "personal_status_sex", "other_debtors", "residence_since", "property", "age",
               "other_installment_plans", "housing", "existing_credits", "job", "people_liable", "telephone",
               "foreign_worker", "class"]
GERMAN_NUMERIC = ["duration", "credit_amount", "installment_rate", "residence_since", "age", "existing_credits",
                  "people_liable"]


def _german():
    """Statlog German Credit (UCI 144): 1,000 applicants, 300 bad (= default, y = 1), 20 inputs. Its documentation
    prescribes a cost matrix in which a bad applicant accepted costs 5 and a good applicant refused costs 1 (k = 5).
    Qualitative inputs are one-hot encoded (first level dropped). Sex comes from 'personal status and sex' (A92 =
    female; A95 does not occur)."""
    df = pd.read_csv(GERMAN_DIR / "german.data", sep=r"\s+", header=None, names=GERMAN_COLS)
    y = (df.pop("class") == 2).astype(int).values
    cats = [c for c in df.columns if c not in GERMAN_NUMERIC]
    sex = np.where(df["personal_status_sex"] == "A92", "female", "male")
    age = df["age"].values
    X = pd.get_dummies(df, columns=cats, drop_first=True, dtype=float)
    X[GERMAN_NUMERIC] = X[GERMAN_NUMERIC].astype(float)
    demo = ["age"] + [c for c in X.columns if c.startswith(("personal_status_sex_", "foreign_worker_"))]
    sens = {"SEX": sex, "AGE<25": np.where(age < 25, "<25", ">=25")}
    return {"name": "german", "X": X, "y": y, "features": list(X.columns), "demo": demo, "sensitive": sens,
            "k_documented": 5}


REGISTRY = {"taiwan": _taiwan, "german": _german}


def load(name="taiwan"):
    if name not in REGISTRY:
        raise KeyError(f"unknown data set {name!r}; known: {sorted(REGISTRY)}")
    d = REGISTRY[name]()
    assert len(d["X"]) == len(d["y"]) and set(np.unique(d["y"])) == {0, 1}
    assert all(c in d["features"] for c in d["demo"])
    assert all(len(v) == len(d["y"]) for v in d["sensitive"].values())
    return d


if __name__ == "__main__":
    for nm in REGISTRY:
        d = load(nm)
        print(nm, d["X"].shape, d["y"].mean().round(4), "demo:", len(d["demo"]))
        for a, g in d["sensitive"].items():
            vc = pd.Series(g).value_counts().to_dict()
            rate = {gr: round(float(d["y"][g == gr].mean()), 3) for gr in vc}
            print(" ", a, vc, "default rate", rate)
