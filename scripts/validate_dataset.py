
from pathlib import Path
import pandas as pd

DATA_DIR = Path("data")

REQUIRED_COLUMNS = [
    "timestamp",
    "elapsed_s",
    "scenario_id",
    "dx",
    "dy",
    "dz",
    "distance",
    "dvx",
    "dvy",
    "dvz",
]

FEATURE_COLUMNS = [
    "dx", "dy", "dz",
    "dvx", "dvy", "dvz",
    "distance",
]


def inspect_file(path):
    print("\n" + "=" * 65)
    print(f"FILE: {path.name}")
    print("=" * 65)

    df = pd.read_csv(path)

    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        print("ERROR: Missing columns:", missing_columns)
        return None

    print("Rows:", len(df))
    print("Columns:", len(df.columns))

    if len(df) == 0:
        print("ERROR: File is empty.")
        return None

    print("\nMissing values:")
    print(df[FEATURE_COLUMNS].isna().sum())

    print("\nDistance statistics (meters):")
    print(df["distance"].describe())

    print("\nFeature ranges:")
    print(df[FEATURE_COLUMNS].agg(["min", "max"]))

    print("\nUnique distance values:", df["distance"].nunique())

    if df["distance"].nunique() <= 1:
        print("WARNING: Distance never changes.")
    else:
        print("OK: Distance changes during the recording.")

    if df[FEATURE_COLUMNS].isna().any().any():
        print("WARNING: Some feature values are missing.")

    if not df["distance"].between(0, 100).all():
        print("WARNING: Check for unrealistic distance values.")

    return df


def main():
    files = sorted(DATA_DIR.glob("trajectory_*.csv"))

    if not files:
        print("No trajectory CSV files found in data/.")
        return

    all_data = []

    print("FOUND", len(files), "TRAJECTORY FILE(S)")

    for path in files:
        df = inspect_file(path)

        if df is not None:
            all_data.append(df)

    if not all_data:
        print("\nNo valid trajectory files found.")
        return

    combined = pd.concat(all_data, ignore_index=True)

    print("\n" + "=" * 65)
    print("COMBINED TRAJECTORY SUMMARY")
    print("=" * 65)

    print("Valid files:", len(all_data))
    print("Total rows:", len(combined))
    print("Total missing feature values:")
    print(combined[FEATURE_COLUMNS].isna().sum().sum())

    print("\nRows per scenario:")
    if "scenario_id" in combined.columns:
        print(combined["scenario_id"].value_counts())

    labeled_path = DATA_DIR / "dataset_labeled.csv"

    if labeled_path.exists():
        print("\n" + "=" * 65)
        print("COLLISION LABEL CHECK")
        print("=" * 65)

        labeled = pd.read_csv(labeled_path)

        if "collision" in labeled.columns:
            print("Total labeled rows:", len(labeled))
            print("\nClass counts:")
            print(labeled["collision"].value_counts().sort_index())

            print("\nClass proportions:")
            print(
                labeled["collision"]
                .value_counts(normalize=True)
                .sort_index()
                .round(3)
            )

            print("\nCollision label meanings:")
            print("0 = no predicted collision within the horizon")
            print("1 = predicted collision within the horizon")

            if labeled["collision"].nunique() < 2:
                print("WARNING: Only one class is present.")
                print("A binary classifier cannot be trained properly.")
            else:
                print("Both classes are present.")

        else:
            print("WARNING: No 'collision' column found.")

    else:
        print("\nNo dataset_labeled.csv found.")
        print("Run scripts/label_data.py first.")

    print("\nVALIDATION FINISHED.")


if __name__ == "__main__":
    main()
