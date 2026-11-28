from pathlib import Path
import pandas as pd

FEATURES = ["age_of_bridge", "traffic_volume", "material_type", "maintenance_level"]
TARGET = "bridge_condition"
SPLITS = {
    "train": Path("data/processed/train.csv"),
    "test": Path("data/processed/test.csv"),
}


def main():
    for split, path in SPLITS.items():
        frame = pd.read_csv(path)
        required = FEATURES + [TARGET]
        missing = sorted(set(required) - set(frame.columns))
        if missing:
            raise ValueError(f"{path} is missing columns: {missing}")
        frame[FEATURES].to_csv(path.with_name(f"X_{split}.csv"), index=False)
        frame[[TARGET]].to_csv(path.with_name(f"y_{split}.csv"), index=False)
    print("Bridge features and target columns separated.")


if __name__ == "__main__":
    main()
