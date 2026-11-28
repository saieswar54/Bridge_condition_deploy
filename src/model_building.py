import os
import json
import time
import warnings

import numpy as np
import pandas as pd
import joblib
import mlflow
import mlflow.sklearn
import optuna
import yaml
# pip install optuna-integration[mlflow]
from optuna.integration.mlflow import MLflowCallback
from optuna.trial import FixedTrial

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
)

os.environ["LOKY_MAX_CPU_COUNT"] = "4"  # or 1
warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
with open("params.yaml", "r", encoding="utf-8") as _params_file:
    PARAMS = yaml.safe_load(_params_file)

TARGET = "bridge_condition"
NUM_COLS = ["age_of_bridge", "traffic_volume"]
CAT_COLS = ["material_type", "maintenance_level"]
FEATURES = NUM_COLS + CAT_COLS
N_TRIALS = int(PARAMS["n_trials"])
CV_FOLDS = int(PARAMS["cv_folds"])
RANDOM_STATE = int(PARAMS["random_state"])
MODEL_DIR = "models/bridge"
os.makedirs(MODEL_DIR, exist_ok=True)

# ----------------------------------------------------------------------------
# Load the already split, selected feature matrices from the DVC stages.
X_train = pd.read_csv("data/processed/X_train.csv")[FEATURES]
X_test = pd.read_csv("data/processed/X_test.csv")[FEATURES]
y_train = pd.read_csv("data/processed/y_train.csv")[TARGET].astype(int)
y_test = pd.read_csv("data/processed/y_test.csv")[TARGET].astype(int)
df = pd.concat([
    pd.concat([X_train, X_test], ignore_index=True),
    pd.concat([y_train, y_test], ignore_index=True).rename(TARGET),
], axis=1)


# ----------------------------------------------------------------------------
# Pipeline: [scaler on numeric + one-hot on categorical] -> Model
# ----------------------------------------------------------------------------
def build_pipeline(scaler_type, model):
    scaler = StandardScaler() if scaler_type == "standard" else MinMaxScaler()
    preprocessor = ColumnTransformer(
        [
            ("Scaler", scaler, NUM_COLS),
            ("Encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
        ]
    )
    return Pipeline([("Preprocessor", preprocessor), ("Model", model)])


# ----------------------------------------------------------------------------
# Model builders: each takes an Optuna trial and returns an (unfitted) model.
# Using FixedTrial(best_params) later lets us rebuild the best model with the
# exact same code, so no big if/elif block is needed.
# ----------------------------------------------------------------------------
def build_lr(trial):
    penalty = trial.suggest_categorical("penalty", ["l1", "l2"])
    return LogisticRegression(
        C=trial.suggest_float("C", 1e-3, 1e2, log=True),
        penalty=penalty,
        solver="liblinear",  # supports both l1 and l2
        class_weight=trial.suggest_categorical("class_weight", [None, "balanced"]),
        max_iter=1000,
    )


def build_dt(trial):
    return DecisionTreeClassifier(
        criterion=trial.suggest_categorical("criterion", ["gini", "entropy", "log_loss"]),
        max_depth=trial.suggest_int("max_depth", 2, 30),
        min_samples_split=trial.suggest_int("min_samples_split", 2, 20),
        min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 20),
        max_features=trial.suggest_categorical("max_features", [None, "sqrt", "log2"]),
        class_weight=trial.suggest_categorical("class_weight", [None, "balanced"]),
        random_state=RANDOM_STATE,
    )


def build_rf(trial):
    return RandomForestClassifier(
        n_estimators=trial.suggest_int("n_estimators", 100, 500, step=50),
        criterion=trial.suggest_categorical("criterion", ["gini", "entropy", "log_loss"]),
        max_depth=trial.suggest_int("max_depth", 2, 30),
        min_samples_split=trial.suggest_int("min_samples_split", 2, 20),
        min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 20),
        max_features=trial.suggest_categorical("max_features", ["sqrt", "log2", None]),
        bootstrap=trial.suggest_categorical("bootstrap", [True, False]),
        class_weight=trial.suggest_categorical("class_weight", [None, "balanced", "balanced_subsample"]),
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def build_gnb(trial):
    return GaussianNB(
        var_smoothing=trial.suggest_float("var_smoothing", 1e-11, 1e-3, log=True)
    )


def build_svm(trial):
    kernel = trial.suggest_categorical("kernel", ["linear", "rbf", "poly", "sigmoid"])
    params = {"C": trial.suggest_float("C", 1e-3, 1e2, log=True), "kernel": kernel}
    # Kernel-specific hyperparameters
    if kernel in ["rbf", "poly", "sigmoid"]:
        params["gamma"] = trial.suggest_float("gamma", 1e-4, 1e0, log=True)
    if kernel == "poly":
        params["degree"] = trial.suggest_int("degree", 2, 5)
    params["class_weight"] = trial.suggest_categorical("class_weight", [None, "balanced"])
    # probability=True so the app can show confidence
    return SVC(probability=True, random_state=RANDOM_STATE, **params)


MODEL_BUILDERS = {
    "LogisticRegression": build_lr,
    "DecisionTree": build_dt,
    "RandomForest": build_rf,
    "GaussianNB": build_gnb,
    "SVM": build_svm,
}


def make_objective(build_model):
    """Create an Optuna objective that tunes the scaler + the model."""

    def objective(trial):
        scaler_type = trial.suggest_categorical("scaler_type", ["standard", "minmax"])
        pipe = build_pipeline(scaler_type, build_model(trial))
        skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
        return cross_val_score(pipe, X_train, y_train, scoring=PARAMS["selection_metric"], cv=skf).mean()

    return objective


# ----------------------------------------------------------------------------
# Run experiments
# ----------------------------------------------------------------------------
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
mlflow.set_tracking_uri("file:./mlruns_bridge_dvc")
mlflow.set_experiment(PARAMS["experiment_name"])

model_dict = {name: i for i, name in enumerate(MODEL_BUILDERS.keys())}
scaler_dict = {"standard": 0, "minmax": 1}
results = {}
fitted = {}

for model_name, build_fn in MODEL_BUILDERS.items():
    print(f"\n--- Optimizing {model_name} ---")

    # One parent run per algorithm, one nested child run per Optuna trial
    with mlflow.start_run(run_name=model_name):
        mlflow_cb = MLflowCallback(
            tracking_uri=None,
            metric_name="cv_balanced_accuracy",
            mlflow_kwargs={"nested": True},
        )

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
        )

        start_opt = time.time()
        study.optimize(make_objective(build_fn), n_trials=N_TRIALS, callbacks=[mlflow_cb])
        opt_time = time.time() - start_opt

        best_params = study.best_params
        print(f"Best CV balanced accuracy for {model_name}: {study.best_value:.4f}")
        print(f"Best params: {best_params}")

        # Rebuild the best pipeline from the best params
        best_trial = FixedTrial(best_params)
        pipeline = build_pipeline(best_params["scaler_type"], build_fn(best_trial))

        # Train the final model on the full training set
        start_fit = time.time()
        pipeline.fit(X_train, y_train)
        fit_time = time.time() - start_fit

        # Evaluate
        start_test = time.time()
        y_pred = pipeline.predict(X_test)
        test_time = time.time() - start_test
        y_train_pred = pipeline.predict(X_train)

        train_acc = accuracy_score(y_train, y_train_pred)
        test_acc = accuracy_score(y_test, y_pred)
        train_balanced_acc = balanced_accuracy_score(y_train, y_train_pred)
        test_balanced_acc = balanced_accuracy_score(y_test, y_pred)
        test_prec = precision_score(y_test, y_pred, zero_division=0)
        test_rec = recall_score(y_test, y_pred, zero_division=0)
        test_f1 = f1_score(y_test, y_pred, zero_division=0)
        cm = confusion_matrix(y_test, y_pred)

        print(f"{model_name} Train Acc: {train_acc:.4f}, Test Acc: {test_acc:.4f}, "
              f"Precision: {test_prec:.4f}, Recall: {test_rec:.4f}, F1: {test_f1:.4f}")
        print(f"{model_name} Opt Time: {opt_time:.2f}s, Fit Time: {fit_time:.2f}s, "
              f"Test Time: {test_time:.4f}s")
        print(f"Confusion matrix:\n{cm}")

        # Save model (also used by the app) and track its size
        model_path = os.path.join(MODEL_DIR, f"{model_name}_final_model.pkl")
        joblib.dump(pipeline, model_path)
        model_size = os.path.getsize(model_path)
        fitted[model_name] = pipeline

        # Log to MLflow (parent run)
        mlflow.log_params({f"best_{k}": v for k, v in best_params.items()})
        mlflow.log_metric("model_id", model_dict[model_name])
        mlflow.log_metric("Scaler_id", scaler_dict[best_params["scaler_type"]])
        mlflow.log_metric("best_cv_balanced_accuracy", study.best_value)
        mlflow.log_metric("train_accuracy", train_acc)
        mlflow.log_metric("test_accuracy", test_acc)
        mlflow.log_metric("test_balanced_accuracy", test_balanced_acc)
        mlflow.log_metric("test_precision", test_prec)
        mlflow.log_metric("test_recall", test_rec)
        mlflow.log_metric("test_f1", test_f1)
        mlflow.log_metric("opt_time", opt_time)
        mlflow.log_metric("train_time", fit_time)
        mlflow.log_metric("test_time", test_time)
        mlflow.log_metric("model_size", model_size)
        mlflow.sklearn.log_model(
            pipeline,
            name=f"{model_name}_bridge_model",
            serialization_format="cloudpickle",
        )  # , registered_model_name=f"Bridge_{model_name}_Best")

    results[model_name] = {
        "best_params": best_params,
        "cv_balanced_accuracy": study.best_value,
        "train_accuracy": train_acc,
        "train_balanced_accuracy": train_balanced_acc,
        "test_accuracy": test_acc,
        "test_balanced_accuracy": test_balanced_acc,
        "test_precision": test_prec,
        "test_recall": test_rec,
        "test_f1": test_f1,
        "opt_time": opt_time,
        "fit_time": fit_time,
        "test_time": test_time,
        "model_size_bytes": model_size,
        "confusion_matrix": cm.tolist(),
    }

# ----------------------------------------------------------------------------
# Summary
# ----------------------------------------------------------------------------
print("\n--- Summary ---")
for model_name, res in results.items():
    print(f"{model_name}: CV Balanced Acc={res['cv_balanced_accuracy']:.4f}, Train Acc={res['train_accuracy']:.4f}, "
          f"Test Acc={res['test_accuracy']:.4f}, F1={res['test_f1']:.4f}, "
          f"Fit Time={res['fit_time']:.2f}s, Model Size={res['model_size_bytes']} bytes")

# Pick by stratified CV balanced accuracy, so both classes count equally.
best_name = max(results, key=lambda m: results[m]["cv_balanced_accuracy"])
print(f"\nBest model (by CV balanced accuracy): {best_name}")
joblib.dump(fitted[best_name], os.path.join(MODEL_DIR, "best_model.pkl"))

# ----------------------------------------------------------------------------
# Metadata for the Streamlit app
# ----------------------------------------------------------------------------
meta = {
    "best_model": best_name,
    "selection_metric": PARAMS["selection_metric"],
    "training_class_counts": {str(k): int(v) for k, v in y_train.value_counts().sort_index().items()},
    "target": TARGET,
    "label_map": {"0": "Poor", "1": "Good"},
    "num_cols": NUM_COLS,
    "cat_cols": CAT_COLS,
    "num_ranges": {
        c: {"min": float(df[c].min()), "max": float(df[c].max()), "mean": float(df[c].mean())}
        for c in NUM_COLS
    },
    "categories": {c: sorted(df[c].unique().tolist()) for c in CAT_COLS},
    "results": results,
}
with open(os.path.join(MODEL_DIR, "model_meta.json"), "w") as f:
    json.dump(meta, f, indent=2, default=str)
print(f"Saved models and metadata to ./{MODEL_DIR}/")