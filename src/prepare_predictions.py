import pickle
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def main():
    df = pd.read_csv("data/train.csv", dtype={"listing_id": str})

    X = df.drop(columns=["listing_id", "snapshot_date", "price"])

    _, X_test = train_test_split(
        X, test_size=0.2, random_state=42
    )

    baseline, new = train_test_split(
        X_test, test_size=0.5, random_state=42
    )

    with open("artifacts/model.pkl", "rb") as f:
        model = pickle.load(f)

    output = Path("data/predictions")
    output.mkdir(parents=True, exist_ok=True)

    for name, sample in [("baseline", baseline), ("new", new)]:
        predictions = pd.DataFrame({
            "prediction": model.predict(sample)
        })

        predictions.to_csv(output / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()
