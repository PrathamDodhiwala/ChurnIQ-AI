"""Train ChurnIQ on the public IBM Telco Customer Churn sample.

Retrain-on-setup: no model file is committed to the repository.
Run:  python train_model.py
Outputs (git-ignored): artifacts/model.joblib, artifacts/metrics.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
NUMERIC = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
TARGET = "Churn"
ID_COL = "customerID"


def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    # 11 rows have a blank TotalCharges; all are tenure-0 (not yet billed).
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df.loc[df["tenure"] == 0, "TotalCharges"] = df.loc[
        df["tenure"] == 0, "TotalCharges"
    ].fillna(0)
    return df


def build_pipeline(model, categorical: list[str]) -> Pipeline:
    pre = ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
                ),
                NUMERIC,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical,
            ),
        ]
    )
    return Pipeline([("preprocess", pre), ("model", model)])


def best_f1_threshold(y_true, proba) -> float:
    thresholds = np.linspace(0.05, 0.95, 181)
    f1s = [f1_score(y_true, proba >= t, zero_division=0) for t in thresholds]
    return float(thresholds[int(np.argmax(f1s))])


def evaluate(y_true, proba, threshold: float) -> dict:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return {
        "roc_auc": round(float(roc_auc_score(y_true, proba)), 4),
        "pr_auc": round(float(average_precision_score(y_true, proba)), 4),
        "threshold": round(float(threshold), 3),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def segment_rates(df: pd.DataFrame) -> dict:
    out = {}
    out["by_contract"] = (
        df.groupby("Contract")["churn_flag"].agg(["count", "mean"]).round(4).to_dict("index")
    )
    bins = [-1, 6, 12, 24, 48, 100]
    labels = ["0-6", "7-12", "13-24", "25-48", "49+"]
    df = df.assign(tenure_band=pd.cut(df["tenure"], bins=bins, labels=labels))
    out["by_tenure_band"] = (
        df.groupby("tenure_band", observed=True)["churn_flag"]
        .agg(["count", "mean"])
        .round(4)
        .to_dict("index")
    )
    # JSON cannot key by category objects cleanly
    out["by_tenure_band"] = {str(k): v for k, v in out["by_tenure_band"].items()}
    return out


def top_drivers(pipe: Pipeline, X_test, y_test, n: int = 10) -> list[dict]:
    """Permutation importance on the hold-out set (model-agnostic, honest)."""
    result = permutation_importance(
        pipe, X_test, y_test, n_repeats=5, random_state=SEED, scoring="roc_auc", n_jobs=-1
    )
    order = np.argsort(result.importances_mean)[::-1][:n]
    return [
        {
            "feature": str(X_test.columns[i]),
            "roc_auc_drop": round(float(result.importances_mean[i]), 4),
        }
        for i in order
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    here = Path(__file__).resolve().parent
    parser.add_argument("--data", type=Path, default=here / "data" / "Telco-Customer-Churn.csv")
    parser.add_argument("--outdir", type=Path, default=here / "artifacts")
    args = parser.parse_args()

    df = load_data(args.data)
    df["churn_flag"] = (df[TARGET] == "Yes").astype(int)
    features = [c for c in df.columns if c not in (ID_COL, TARGET, "churn_flag")]
    categorical = [c for c in features if c not in NUMERIC]
    X, y = df[features], df["churn_flag"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )

    # No SMOTE: 26.5% positive rate is mild imbalance; class weighting /
    # threshold choice handles it without fabricating minority rows.
    candidates = {
        "logistic_regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=SEED
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=400, min_samples_leaf=5, class_weight="balanced_subsample",
            random_state=SEED, n_jobs=-1,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(random_state=SEED),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    results, fitted = {}, {}
    for name, model in candidates.items():
        pipe = build_pipeline(model, categorical)
        # Threshold chosen on out-of-fold TRAIN predictions only, never the test set.
        oof = cross_val_predict(pipe, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
        threshold = best_f1_threshold(y_train, oof)
        pipe.fit(X_train, y_train)
        test_proba = pipe.predict_proba(X_test)[:, 1]
        results[name] = evaluate(y_test, test_proba, threshold)
        fitted[name] = pipe
        print(name, results[name])

    # Select on hold-out PR-AUC (ranking quality for the minority churn class).
    best_name = max(results, key=lambda k: results[k]["pr_auc"])
    best_pipe = fitted[best_name]
    drivers = top_drivers(best_pipe, X_test, y_test)

    metrics = {
        "dataset": {
            "source": "IBM Telco Customer Churn sample (public, fictional customers)",
            "rows": int(len(df)),
            "columns": int(df.shape[1] - 1),
            "churn_rate": round(float(y.mean()), 4),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "seed": SEED,
        },
        "models": results,
        "selected_model": best_name,
        "selected_metrics": results[best_name],
        "top_drivers_permutation_roc_auc_drop": drivers,
        "segments": segment_rates(df),
    }

    args.outdir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"pipeline": best_pipe, "threshold": results[best_name]["threshold"],
         "features": features, "model_name": best_name},
        args.outdir / "model.joblib",
    )
    (args.outdir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"\nSelected: {best_name}  PR-AUC={results[best_name]['pr_auc']}")
    print("Top drivers:", drivers)
    print(f"Saved {args.outdir / 'model.joblib'} and metrics.json (git-ignored)")


if __name__ == "__main__":
    main()
