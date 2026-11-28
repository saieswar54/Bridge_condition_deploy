"""Train and evaluate the bridge-condition classifier from the bundled CSV."""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "bridge_1.csv"
MODEL_PATH = ROOT / "models" / "best_model.pkl"
META_PATH = ROOT / "models" / "model_meta.json"
REPORTS = ROOT / "reports"
NUM_COLS = ["age_of_bridge", "traffic_volume"]
CAT_COLS = ["material_type", "maintenance_level"]
FEATURES = NUM_COLS + CAT_COLS
TARGET = "bridge_condition"
SEED = 42


def build_pipeline(estimator) -> Pipeline:
    preprocessing = ColumnTransformer(
        [
            ("numeric", StandardScaler(), NUM_COLS),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
        ],
        sparse_threshold=0,
    )
    return Pipeline([("preprocessing", preprocessing), ("classifier", estimator)])


def load_dataset() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Training data not found: {DATA_PATH}")
    data = pd.read_csv(DATA_PATH)
    data.columns = data.columns.astype(str).str.strip().str.lower()
    data = data.drop_duplicates().reset_index(drop=True)
    missing = sorted(set(FEATURES + [TARGET]) - set(data.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing)}")
    data = data[FEATURES + [TARGET]].copy()
    for column in NUM_COLS:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    for column in CAT_COLS:
        data[column] = data[column].astype("string").str.strip()
    data[TARGET] = pd.to_numeric(data[TARGET], errors="coerce")
    data = data.dropna().reset_index(drop=True)
    data[TARGET] = data[TARGET].astype(int)
    if data.empty or not set(data[TARGET].unique()).issubset({0, 1}):
        raise ValueError("Training data must contain rows and a binary 0/1 target.")
    if data[TARGET].nunique() != 2:
        raise ValueError("Training data must contain both bridge-condition classes.")
    return data


def main() -> None:
    data = load_dataset()
    X, y = data[FEATURES], data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )
    candidates = {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=SEED
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=5, min_samples_leaf=3, class_weight="balanced", random_state=SEED
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=SEED,
            n_jobs=-1,
        ),
        "Gaussian Naive Bayes": GaussianNB(),
        "Support Vector Machine": SVC(
            class_weight="balanced", probability=True, random_state=SEED
        ),
    }
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    results: dict[str, dict] = {}
    fitted: dict[str, Pipeline] = {}

    for name, estimator in candidates.items():
        pipeline = build_pipeline(estimator)
        cv_scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=folds,
            scoring={"f1": "f1", "accuracy": "accuracy"},
            n_jobs=1,
        )
        started = time.perf_counter()
        pipeline.fit(X_train, y_train)
        training_seconds = time.perf_counter() - started
        prediction = pipeline.predict(X_test)
        started = time.perf_counter()
        pipeline.predict(X_test.iloc[:1])
        prediction_ms = (time.perf_counter() - started) * 1000
        results[name] = {
            "validation_f1": float(cv_scores["test_f1"].mean()),
            "validation_f1_std": float(cv_scores["test_f1"].std()),
            "validation_accuracy": float(cv_scores["test_accuracy"].mean()),
            "test_accuracy": float(accuracy_score(y_test, prediction)),
            "precision": float(precision_score(y_test, prediction, zero_division=0)),
            "recall": float(recall_score(y_test, prediction, zero_division=0)),
            "f1": float(f1_score(y_test, prediction, zero_division=0)),
            "training_time_seconds": training_seconds,
            "prediction_time_ms": prediction_ms,
        }
        fitted[name] = pipeline

    # The test set is kept out of model selection. Ties resolve by name so the
    # result stays reproducible without consulting holdout performance.
    champion_name = sorted(
        results, key=lambda name: (-results[name]["validation_f1"], name)
    )[0]
    champion = fitted[champion_name]
    test_prediction = champion.predict(X_test)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    joblib.dump(champion, MODEL_PATH)

    metadata = {
        "best_model": champion_name,
        "target": TARGET,
        "label_map": {"0": "Poor", "1": "Good"},
        "num_cols": NUM_COLS,
        "cat_cols": CAT_COLS,
        "num_ranges": {
            column: {
                "min": float(data[column].min()),
                "max": float(data[column].max()),
                "mean": float(data[column].mean()),
            }
            for column in NUM_COLS
        },
        "categories": {
            column: sorted(data[column].astype(str).unique().tolist())
            for column in CAT_COLS
        },
        "training_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "random_state": SEED,
    }
    selection = {
        "champion": {
            "model_name": champion_name,
            "display_name": champion_name,
            "explanation": "Selected by the highest stratified cross-validation F1 score on the training split.",
        },
        "candidates": results,
    }
    metrics = {
        "accuracy": float(accuracy_score(y_test, test_prediction)),
        "precision": float(precision_score(y_test, test_prediction, zero_division=0)),
        "recall": float(recall_score(y_test, test_prediction, zero_division=0)),
        "f1": float(f1_score(y_test, test_prediction, zero_division=0)),
        "champion_validation_accuracy_pct": results[champion_name]["validation_accuracy"] * 100,
        "champion_prediction_time_ms": results[champion_name]["prediction_time_ms"],
        "training_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
    }
    details = {
        "champion_model": champion_name,
        "champion_confusion_matrix": confusion_matrix(y_test, test_prediction, labels=[0, 1]).tolist(),
        "classification_report": classification_report(
            y_test, test_prediction, labels=[0, 1], target_names=["Poor", "Good"],
            output_dict=True, zero_division=0,
        ),
    }

    for path, payload in (
        (META_PATH, metadata),
        (REPORTS / "model_selection.json", selection),
        (REPORTS / "metrics.json", metrics),
        (REPORTS / "evaluation_details.json", details),
    ):
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    pd.DataFrame.from_dict(results, orient="index").rename_axis("model").to_csv(
        REPORTS / "model_comparison.csv"
    )
    print(f"Champion: {champion_name}")
    print(f"Holdout accuracy: {metrics['accuracy']:.3f} | F1: {metrics['f1']:.3f}")
    print(f"Model saved to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
