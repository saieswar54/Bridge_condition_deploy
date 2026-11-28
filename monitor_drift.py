from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp

ROOT = Path(__file__).resolve().parent
REPORTS_DIR = ROOT / "reports"
INFERENCE_LOG_PATH = REPORTS_DIR / "inference_log.csv"
DRIFT_JSON_PATH = REPORTS_DIR / "drift_report.json"
DRIFT_HTML_PATH = REPORTS_DIR / "drift_report.html"
DRIFT_ALERT_MD_PATH = REPORTS_DIR / "drift_alert.md"
REFERENCE_DATA_PATH = ROOT / "data" / "processed" / "X_train.csv"
FEATURES = ["age_of_bridge", "traffic_volume", "material_type", "maintenance_level"]
NUMERIC_FEATURES = ["age_of_bridge", "traffic_volume"]
CATEGORICAL_FEATURES = ["material_type", "maintenance_level"]
DRIFT_P_VALUE = 0.05
DRIFT_SHARE_THRESHOLD_PCT = 25.0


def _normalize_frame(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame.columns = frame.columns.astype(str).str.strip().str.lower()
    missing = sorted(set(FEATURES) - set(frame.columns))
    if missing:
        raise ValueError(f"Data is missing required drift features: {', '.join(missing)}")
    frame = frame[FEATURES]
    for col in CATEGORICAL_FEATURES:
        frame[col] = frame[col].astype(str).str.strip()
    for col in NUMERIC_FEATURES:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    return frame.dropna(subset=NUMERIC_FEATURES).reset_index(drop=True)


def _load_reference(path: Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists() and path == REFERENCE_DATA_PATH:
        # The original project stores its source data at the repository root.
        fallback = ROOT / "bridge_1.csv"
        if fallback.exists():
            path = fallback
    if not path.exists():
        raise FileNotFoundError(
            f"Reference dataset not found at {path}. Add data/processed/X_train.csv "
            "or keep bridge_1.csv in the project folder."
        )
    return _normalize_frame(pd.read_csv(path))


def load_inference_logs(path: Path = INFERENCE_LOG_PATH) -> pd.DataFrame:
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=["timestamp", *FEATURES, "prediction_code", "prediction_label"])
    try:
        return pd.read_csv(path)
    except (pd.errors.EmptyDataError, pd.errors.ParserError):
        return pd.DataFrame(columns=["timestamp", *FEATURES, "prediction_code", "prediction_label"])


def _append_records(records: pd.DataFrame, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    records.to_csv(path, mode="a", header=not path.exists() or path.stat().st_size == 0, index=False)


def log_inference(input_df: pd.DataFrame, prediction_code: int, prediction_label: str,
                  probabilities: dict[str, float] | None = None) -> None:
    row = _normalize_frame(input_df).iloc[0].to_dict()
    row.update(timestamp=datetime.now(timezone.utc).isoformat(), prediction_code=int(prediction_code),
               prediction_label=str(prediction_label))
    if probabilities:
        row.update({f"probability_{k.lower()}": float(v) for k, v in probabilities.items()})
    _append_records(pd.DataFrame([row]), INFERENCE_LOG_PATH)


def log_batch_inferences(batch_df: pd.DataFrame, pred_codes: Any, pred_labels: list[str], probs: Any = None) -> None:
    data = _normalize_frame(batch_df)
    codes = np.asarray(pred_codes).tolist()
    if len(data) != len(codes) or len(data) != len(pred_labels):
        raise ValueError("Batch features and prediction outputs must have matching lengths.")
    data.insert(0, "timestamp", datetime.now(timezone.utc).isoformat())
    data["prediction_code"] = codes
    data["prediction_label"] = pred_labels
    if probs is not None:
        probs = np.asarray(probs)
        if probs.ndim == 2 and probs.shape[1] >= 2:
            data["probability_poor"] = probs[:, 0]
            data["probability_good"] = probs[:, 1]
    _append_records(data, INFERENCE_LOG_PATH)


def _summary(series: pd.Series, numeric: bool) -> str:
    if numeric:
        values = pd.to_numeric(series, errors="coerce").dropna()
        if values.empty:
            return "no valid values"
        return f"mean={values.mean():.3g}, median={values.median():.3g}"
    counts = series.astype(str).value_counts(normalize=True).head(3)
    return ", ".join(f"{key}: {value:.0%}" for key, value in counts.items()) or "no values"


def _feature_result(reference: pd.Series, current: pd.Series, numeric: bool) -> dict[str, Any]:
    if numeric:
        ref = pd.to_numeric(reference, errors="coerce").dropna().to_numpy()
        cur = pd.to_numeric(current, errors="coerce").dropna().to_numpy()
        if not len(ref) or not len(cur):
            statistic, p_value = 0.0, 1.0
        else:
            test = ks_2samp(ref, cur)
            statistic, p_value = float(test.statistic), float(test.pvalue)
        test_name = "Kolmogorov-Smirnov"
        shift = f"mean shift={float(np.mean(cur) - np.mean(ref)):.3g}" if len(ref) and len(cur) else "insufficient data"
    else:
        ref = reference.astype(str).value_counts()
        cur = current.astype(str).value_counts()
        categories = sorted(set(ref.index) | set(cur.index))
        observed = np.array([[ref.get(c, 0) for c in categories], [cur.get(c, 0) for c in categories]])
        if len(categories) < 2 or observed.sum() == 0:
            statistic, p_value = 0.0, 1.0
        else:
            statistic, p_value, _, _ = chi2_contingency(observed, correction=False)
            statistic, p_value = float(statistic), float(p_value)
        test_name = "Chi-Square"
        top_ref = ref.idxmax() if len(ref) else "none"
        top_cur = cur.idxmax() if len(cur) else "none"
        shift = f"most common: {top_ref} → {top_cur}"
    return {
        "feature_type": "numeric" if numeric else "categorical",
        "test_name": test_name,
        "statistic": statistic,
        "p_value": p_value,
        "drift_detected": p_value < DRIFT_P_VALUE,
        "reference_summary": _summary(reference, numeric),
        "current_summary": _summary(current, numeric),
        "shift_summary": shift,
    }


def _send_webhook(url: str, report: dict[str, Any]) -> None:
    message = (f"Bridge feature drift {'DETECTED' if report['dataset_drift_detected'] else 'not detected'}: "
               f"{report['drifted_features']}/{report['total_features']} features drifted.")
    payload = json.dumps({"text": message, "content": message}).encode("utf-8")
    request = Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(request, timeout=10) as response:
        response.read()


def _write_reports(report: dict[str, Any]) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    DRIFT_JSON_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    title = "DATA DRIFT DETECTED" if report["dataset_drift_detected"] else "DISTRIBUTION HEALTHY"
    rows = "".join(
        f"<tr><td>{name}</td><td>{item['test_name']}</td><td>{'DRIFT' if item['drift_detected'] else 'PASS'}</td>"
        f"<td>{item['p_value']:.4g}</td><td>{item['reference_summary']}</td><td>{item['current_summary']}</td></tr>"
        for name, item in report["features"].items()
    )
    html = ("<!doctype html><meta charset='utf-8'><title>Bridge drift report</title>"
            "<style>body{font:15px system-ui;margin:2rem;color:#172033}table{border-collapse:collapse;width:100%}"
            "td,th{padding:.6rem;border:1px solid #ccd}th{background:#eef}</style>"
            f"<h1>{title}</h1><p>{report['drifted_features']} of {report['total_features']} features drifted; "
            f"{report['current_samples']} production samples; generated {report['timestamp']}.</p>"
            "<table><tr><th>Feature</th><th>Test</th><th>Status</th><th>p-value</th>"
            f"<th>Baseline</th><th>Production</th></tr>{rows}</table>")
    DRIFT_HTML_PATH.write_text(html, encoding="utf-8")
    md = [f"# {title}", "", f"- Generated: {report['timestamp']}",
          f"- Drifted features: {report['drifted_features']} / {report['total_features']}", "",
          "| Feature | Status | p-value |", "|---|---|---:|"]
    md.extend(f"| {name} | {'DRIFT' if item['drift_detected'] else 'PASS'} | {item['p_value']:.4g} |"
              for name, item in report["features"].items())
    DRIFT_ALERT_MD_PATH.write_text("\n".join(md) + "\n", encoding="utf-8")


def run_drift_check(reference_path: Path = REFERENCE_DATA_PATH, logs_path: Path = INFERENCE_LOG_PATH,
                    generate_sample: bool = False, simulate_drift: bool = False,
                    webhook_url: str | None = None) -> dict[str, Any]:
    reference = _load_reference(Path(reference_path))
    if generate_sample:
        rng = np.random.default_rng(42 if not simulate_drift else 7)
        sample = reference.sample(n=min(50, len(reference)), replace=len(reference) < 50, random_state=42).reset_index(drop=True)
        if simulate_drift:
            sample["age_of_bridge"] = np.clip(sample["age_of_bridge"] + 50, 0, None)
            sample["traffic_volume"] = sample["traffic_volume"] * 3 + 1000
            for col in CATEGORICAL_FEATURES:
                sample[col] = reference[col].mode().iloc[0]
        log_batch_inferences(sample, np.zeros(len(sample), dtype=int), ["Simulated"] * len(sample))

    logs = load_inference_logs(Path(logs_path))
    if logs.empty:
        raise FileNotFoundError(f"No inference logs found at {logs_path}. Submit predictions or run a simulation first.")
    current = _normalize_frame(logs)
    features = {}
    for col in NUMERIC_FEATURES:
        features[col] = _feature_result(reference[col], current[col], True)
    for col in CATEGORICAL_FEATURES:
        features[col] = _feature_result(reference[col], current[col], False)
    drifted = sum(result["drift_detected"] for result in features.values())
    share = 100.0 * drifted / len(features)
    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "reference_samples": int(len(reference)),
        "current_samples": int(len(current)),
        "total_features": len(features),
        "drifted_features": int(drifted),
        "drift_share_pct": round(share, 2),
        "dataset_drift_threshold_pct": DRIFT_SHARE_THRESHOLD_PCT,
        "dataset_drift_detected": share >= DRIFT_SHARE_THRESHOLD_PCT,
        "features": features,
    }
    _write_reports(report)
    target = webhook_url or os.getenv("DRIFT_WEBHOOK_URL")
    if target:
        _send_webhook(target, report)
    return report

