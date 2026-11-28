from pathlib import Path
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

INPUT = Path("data/ingested/bridge.csv")
TRAIN = Path("data/processed/train.csv")
TEST = Path("data/processed/test.csv")
TARGET = "bridge_condition"


def main():
    params = yaml.safe_load(Path("params.yaml").read_text(encoding="utf-8"))
    frame = pd.read_csv(INPUT)
    train, test = train_test_split(
        frame,
        test_size=float(params["test_size"]),
        random_state=int(params["random_state"]),
        stratify=frame[TARGET],
    )
    TRAIN.parent.mkdir(parents=True, exist_ok=True)
    train.to_csv(TRAIN, index=False)
    test.to_csv(TEST, index=False)
    print(f"Train rows: {len(train)}; test rows: {len(test)}")


if __name__ == "__main__":
    main()
