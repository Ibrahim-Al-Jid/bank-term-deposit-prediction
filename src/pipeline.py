"""Reusable modelling pipeline for the bank term deposit subscription project.

The script reproduces every number in the notebook and in the READMEs:

    python src/pipeline.py --data data/bank-additional-full.csv --out results

It writes ``results/metrics.json``, ``results/model_comparison.csv`` and the
figures under ``results/``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.naive_bayes import CategoricalNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, KBinsDiscretizer, OneHotEncoder, OrdinalEncoder, StandardScaler

TARGET = "y"
SENTINEL_PDAYS = 999
SEED = 42
MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
DAYS = ["mon", "tue", "wed", "thu", "fri"]

# Illustrative economics used only for threshold selection, not claimed as the
# bank's real figures: one outbound contact costs C, one subscription is worth V.
CONTACT_COST = 5.0
VALUE_PER_SUBSCRIPTION = 100.0


# --------------------------------------------------------------------------- #
# Data loading and feature engineering
# --------------------------------------------------------------------------- #
def load_data(path: str | Path) -> pd.DataFrame:
    """Read the semicolon-separated UCI file and turn the target into 0/1."""
    df = pd.read_csv(path, sep=";")
    df[TARGET] = (df[TARGET].str.strip().str.lower() == "yes").astype(int)
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Encode the two facts the raw columns hide.

    * ``pdays == 999`` is a sentinel for "never contacted before", not a number
      of days. It becomes a flag plus a real number of days (NaN when unknown).
    * ``campaign`` is heavily right-skewed (up to 56 calls), so it also gets a
      log1p copy for the linear model.
    """
    out = df.copy()
    out["was_contacted_before"] = (out["pdays"] != SENTINEL_PDAYS).astype(int)
    out["days_since_last_contact"] = out["pdays"].where(out["pdays"] != SENTINEL_PDAYS)
    out["campaign_log1p"] = np.log1p(out["campaign"])
    return out


def build_xy(df: pd.DataFrame, include_duration: bool = False) -> tuple[pd.DataFrame, pd.Series]:
    """Split features from target.

    ``duration`` is dropped by default: it is the length of the call that is
    being predicted, so it is only known after the outcome has happened.
    """
    features = add_features(df)
    drop = ["pdays", "campaign", TARGET]
    if not include_duration:
        drop.append("duration")
    X = features.drop(columns=drop)
    y = features[TARGET]
    return X, y


# --------------------------------------------------------------------------- #
# Preprocessing
# --------------------------------------------------------------------------- #
def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric = X.select_dtypes(include=np.number).columns.tolist()
    categorical = X.select_dtypes(exclude=np.number).columns.tolist()
    return ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric,
            ),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ]
    )


def _as_int(values: np.ndarray) -> np.ndarray:
    return values.astype(int)


def build_nb_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """CategoricalNB needs integer category codes, so numbers are binned.

    The original notebook fed one-hot columns to GaussianNB, which assumes each
    feature is normally distributed - not true for 0/1 dummies.
    """
    numeric = X.select_dtypes(include=np.number).columns.tolist()
    categorical = X.select_dtypes(exclude=np.number).columns.tolist()
    return ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("bin", KBinsDiscretizer(n_bins=10, encode="ordinal", strategy="quantile", subsample=None)),
                        ("int", FunctionTransformer(_as_int)),
                    ]
                ),
                numeric,
            ),
            ("cat", Pipeline([("ord", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)), ("shift", FunctionTransformer(lambda v: v + 1))]), categorical),
        ]
    )


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
def build_models(X: pd.DataFrame, preprocessor: ColumnTransformer | None = None) -> dict[str, Pipeline]:
    pre = preprocessor if preprocessor is not None else build_preprocessor(X)
    nb_pre = build_nb_preprocessor(X)
    return {
        "Dummy (prior)": Pipeline([("prep", pre), ("model", DummyClassifier(strategy="prior"))]),
        "Logistic Regression": Pipeline(
            [
                ("prep", pre),
                (
                    "model",
                    LogisticRegression(max_iter=2000, C=0.1, class_weight="balanced", solver="lbfgs"),
                ),
            ]
        ),
        "Naive Bayes (Categorical)": Pipeline([("prep", nb_pre), ("model", CategoricalNB(min_categories=1))]),
        "Random Forest": Pipeline(
            [
                ("prep", pre),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=200,
                        min_samples_leaf=20,
                        max_features="sqrt",
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=SEED,
                    ),
                ),
            ]
        ),
        "Gradient Boosting": Pipeline(
            [
                ("prep", pre),
                (
                    "model",
                    HistGradientBoostingClassifier(
                        learning_rate=0.08,
                        max_iter=300,
                        max_leaf_nodes=31,
                        l2_regularization=1.0,
                        early_stopping=True,
                        validation_fraction=0.1,
                        random_state=SEED,
                    ),
                ),
            ]
        ),
    }


def build_smote_model(X: pd.DataFrame) -> Pipeline:
    """Logistic Regression with SMOTE applied inside the training folds only."""
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline

    return ImbPipeline(
        [
            ("prep", build_preprocessor(X)),
            ("smote", SMOTE(random_state=SEED)),
            ("model", LogisticRegression(max_iter=2000, C=0.1, solver="lbfgs")),
        ]
    )


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def score_predictions(y_true, proba, threshold: float = 0.5) -> dict:
    pred = (np.asarray(proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(threshold), 4),
        "roc_auc": round(float(roc_auc_score(y_true, proba)), 4),
        "pr_auc": round(float(average_precision_score(y_true, proba)), 4),
        "accuracy": round(float(accuracy_score(y_true, pred)), 4),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
        "brier": round(float(brier_score_loss(y_true, proba)), 4),
        "contacted": int(tp + fp),
        "subscribers_found": int(tp),
        "subscribers_missed": int(fn),
    }


def expected_profit(y_true, proba, threshold: float, contact_cost: float = CONTACT_COST,
                    value: float = VALUE_PER_SUBSCRIPTION) -> float:
    """Total profit per contact campaign under the illustrative economics."""
    pred = (np.asarray(proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    contacted = tp + fp
    return float(tp * value - contacted * contact_cost)


def best_profit_threshold(y_true, proba, contact_cost: float = CONTACT_COST,
                          value: float = VALUE_PER_SUBSCRIPTION) -> tuple[float, float]:
    grid = np.unique(np.round(np.asarray(proba), 4))
    profits = [expected_profit(y_true, proba, t, contact_cost, value) for t in grid]
    i = int(np.argmax(profits))
    return float(grid[i]), float(profits[i])


def compare_models(models: dict[str, Pipeline], X_train, y_train, cv: int = 5) -> pd.DataFrame:
    scoring = {
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
        "accuracy": "accuracy",
        "recall": "recall",
        "precision": "precision",
    }
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=SEED)
    rows = []
    for name, pipe in models.items():
        scores = cross_validate(pipe, X_train, y_train, cv=skf, scoring=scoring, n_jobs=1)
        rows.append(
            {
                "model": name,
                "roc_auc": scores["test_roc_auc"].mean(),
                "roc_auc_std": scores["test_roc_auc"].std(),
                "pr_auc": scores["test_pr_auc"].mean(),
                "pr_auc_std": scores["test_pr_auc"].std(),
                "accuracy": scores["test_accuracy"].mean(),
                "recall": scores["test_recall"].mean(),
                "precision": scores["test_precision"].mean(),
            }
        )
    return pd.DataFrame(rows).sort_values("pr_auc", ascending=False).reset_index(drop=True)


def decile_summary(y_true, proba, q: int = 10) -> pd.DataFrame:
    """Subscription rate, lift and cumulative capture by score decile."""
    frame = pd.DataFrame({"score": proba, "subscribed": np.asarray(y_true)})
    frame["decile"] = pd.qcut(frame["score"].rank(method="first"), q, labels=False) + 1
    out = frame.groupby("decile")["subscribed"].agg(clients="count", subscribers="sum", rate="mean")
    out = out.sort_index(ascending=False)
    out["lift"] = out["rate"] / np.mean(y_true)
    out["cumulative_capture"] = out["subscribers"].cumsum() / out["subscribers"].sum()
    return out


def temporal_check(X: pd.DataFrame, y: pd.Series) -> list[dict]:
    """Train on the first 80% of contacts, test on the last 20%."""
    split_at = int(len(X) * 0.8)
    X_tr, X_te = X.iloc[:split_at], X.iloc[split_at:]
    y_tr, y_te = y.iloc[:split_at], y.iloc[split_at:]
    models = build_models(X_tr)
    rows = []
    for name in ["Logistic Regression", "Random Forest", "Gradient Boosting"]:
        proba = models[name].fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
        pr_auc = average_precision_score(y_te, proba)
        rows.append(
            {
                "model": name,
                "roc_auc": round(float(roc_auc_score(y_te, proba)), 4),
                "pr_auc": round(float(pr_auc), 4),
                "pr_auc_over_baseline": round(float(pr_auc / y_te.mean()), 4),
            }
        )
    return rows


def leakage_demo(data_path, X_train, y_train, X_test, y_test) -> list[dict]:
    """The original notebook's protocol next to two honest ones."""
    from imblearn.over_sampling import SMOTE
    from sklearn.preprocessing import StandardScaler

    raw = pd.read_csv(data_path, sep=";").drop_duplicates()
    dummied = pd.get_dummies(raw, drop_first=True)
    X_raw, y_raw = dummied.drop("y_yes", axis=1), dummied["y_yes"]
    X_res, y_res = SMOTE(random_state=SEED).fit_resample(X_raw, y_raw)
    Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(X_res, y_res, test_size=0.2, random_state=SEED)
    scaler = StandardScaler().fit(Xr_tr)
    leaky = LogisticRegression(max_iter=2000).fit(scaler.transform(Xr_tr), yr_tr)
    p_leaky = leaky.predict_proba(scaler.transform(Xr_te))[:, 1]

    df = load_data(data_path)
    X_dur, y_dur = build_xy(df, include_duration=True)
    Xd_tr, Xd_te, yd_tr, yd_te = train_test_split(X_dur, y_dur, test_size=0.2, stratify=y_dur, random_state=SEED)
    p_dur = build_models(Xd_tr)["Logistic Regression"].fit(Xd_tr, yd_tr).predict_proba(Xd_te)[:, 1]

    p_honest = build_models(X_train)["Logistic Regression"].fit(X_train, y_train).predict_proba(X_test)[:, 1]

    rows = [
        ("Original: SMOTE before split, duration kept", yr_te, p_leaky),
        ("Honest split, duration kept", yd_te, p_dur),
        ("Honest split, duration excluded (production model)", y_test, p_honest),
    ]
    return [
        {
            "protocol": label,
            "roc_auc": round(float(roc_auc_score(y_true, proba)), 4),
            "pr_auc": round(float(average_precision_score(y_true, proba)), 4),
            "accuracy": round(float(accuracy_score(y_true, (np.asarray(proba) >= 0.5).astype(int))), 4),
        }
        for label, y_true, proba in rows
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/bank-additional-full.csv")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_data(args.data)
    X, y = build_xy(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )

    models = build_models(X_train)
    models["Logistic Regression + SMOTE"] = build_smote_model(X_train)
    comparison = compare_models(models, X_train, y_train)
    comparison.to_csv(out_dir / "model_comparison.csv", index=False)

    best_name = comparison.iloc[0]["model"]
    best_model = models[best_name].fit(X_train, y_train)
    proba_test = best_model.predict_proba(X_test)[:, 1]

    # Pick the decision threshold on out-of-fold training predictions only.
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = cross_val_predict(models[best_name], X_train, y_train, cv=skf, method="predict_proba", n_jobs=1)[:, 1]
    threshold, _ = best_profit_threshold(y_train, oof)

    deciles = decile_summary(y_test, proba_test)
    temporal = temporal_check(X, y)
    leakage = leakage_demo(args.data, X_train, y_train, X_test, y_test)

    metrics = {
        "dataset": {
            "rows": int(len(df)),
            "features_used": int(X.shape[1]),
            "positive_rate": round(float(y.mean()), 4),
            "duplicates_kept": int(df.duplicated().sum()),
        },
        "split": {"train": int(len(X_train)), "test": int(len(X_test)), "stratified": True, "seed": SEED},
        "selected_model": best_name,
        "threshold_from_oof": round(threshold, 4),
        "test_random_split": {
            "at_0.5": score_predictions(y_test, proba_test, 0.5),
            "at_profit_threshold": score_predictions(y_test, proba_test, threshold),
        },
        "top_decile": {
            "subscription_rate": round(float(deciles.loc[10, "rate"]), 4),
            "lift": round(float(deciles.loc[10, "lift"]), 3),
            "capture": round(float(deciles.loc[10, "cumulative_capture"]), 4),
        },
        "temporal_split": temporal,
        "leakage_demo": leakage,
        "economics": {"contact_cost": CONTACT_COST, "value_per_subscription": VALUE_PER_SUBSCRIPTION},
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
