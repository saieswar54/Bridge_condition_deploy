from pathlib import Path
import json
import pandas as pd

MODEL_META = Path("models/bridge/model_meta.json")
METRICS = Path("reports/bridge_metrics.json")
DETAILS = Path("reports/bridge_evaluation.json")
COMPARISON = Path("reports/bridge_model_comparison.csv")


def main():
    meta = json.loads(MODEL_META.read_text(encoding="utf-8"))
    champion = meta["best_model"]
    result = meta["results"][champion]
    metrics = {
        "accuracy": float(result["test_accuracy"]),
        "precision": float(result["test_precision"]),
        "recall": float(result["test_recall"]),
        "f1": float(result["test_f1"]),
        "balanced_accuracy": float(result["test_balanced_accuracy"]),
        "cv_balanced_accuracy": float(result["cv_balanced_accuracy"]),
    }
    comparison = pd.DataFrame([
        {
            "Model": name,
            "CV Balanced Accuracy": float(item["cv_balanced_accuracy"]),
            "Train Accuracy": float(item["train_accuracy"]),
            "Test Accuracy": float(item["test_accuracy"]),
            "Test Balanced Accuracy": float(item["test_balanced_accuracy"]),
            "Test F1": float(item["test_f1"]),
            "Search Seconds": float(item["opt_time"]),
            "Model Size (bytes)": int(item["model_size_bytes"]),
        }
        for name, item in meta["results"].items()
    ]).sort_values("CV Balanced Accuracy", ascending=False)
    details = {
        "dataset": "bridge_1.csv",
        "target": meta["target"],
        "champion": champion,
        "label_map": meta["label_map"],
        "selection_metric": meta["selection_metric"],
        "training_class_counts": meta["training_class_counts"],
        "confusion_matrix": result["confusion_matrix"],
        "model_results": meta["results"],
    }
    METRICS.parent.mkdir(parents=True, exist_ok=True)
    METRICS.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    DETAILS.write_text(json.dumps(details, indent=2), encoding="utf-8")
    comparison.to_csv(COMPARISON, index=False)
    print(f"Champion: {champion}; balanced test accuracy: {metrics['balanced_accuracy']:.4f}")
    print(f"Metrics saved to {METRICS}")


if __name__ == "__main__":
    main()
