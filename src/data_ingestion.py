from pathlib import Path
import pandas as pd

SOURCE = Path("bridge_1.csv")
OUTPUT = Path("data/ingested/bridge.csv")
FEATURES = ["age_of_bridge", "traffic_volume", "material_type", "maintenance_level"]
TARGET = "bridge_condition"


def main():
    frame = pd.read_csv(SOURCE)
    frame.columns = frame.columns.astype(str).str.strip().str.lower()
    required = FEATURES + [TARGET]
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"bridge_1.csv is missing required columns: {missing}")
    frame = frame[required].drop_duplicates().reset_index(drop=True)
    for col in ("age_of_bridge", "traffic_volume", TARGET):
        frame[col] = pd.to_numeric(frame[col], errors="raise")
    for col in ("material_type", "maintenance_level"):
        frame[col] = frame[col].astype(str).str.strip()
    if frame.empty or frame[TARGET].nunique() < 2:
        raise ValueError("Bridge data must contain rows from both target classes.")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUTPUT, index=False)
    print(f"Ingested {len(frame)} bridge rows into {OUTPUT}")


if __name__ == "__main__":
    main()
