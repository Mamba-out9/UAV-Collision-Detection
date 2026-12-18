#!/usr/bin/env python3

from pathlib import Path
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

DATA_DIR = Path("data/live_experiments")

files = sorted(DATA_DIR.glob("live_detection_*.csv"))

if not files:
    raise FileNotFoundError("No live experiment CSV files found.")

frames = []

for file in files:
    df = pd.read_csv(file)
    df["source_file"] = file.name
    frames.append(df)

data = pd.concat(frames, ignore_index=True)

required = [
    "dx",
    "dy",
    "center_distance",
    "rf_prediction",
    "rf_probability",
    "geometric_reference"
]

for column in required:
    if column not in data.columns:
        raise ValueError(f"Missing column: {column}")

data = data.dropna(subset=required)

data["rf_prediction"] = data["rf_prediction"].astype(int)
data["geometric_reference"] = (
    data["geometric_reference"].astype(int)
)

# Determine obstacle direction from relative position
def get_direction(row):
    dx = row["dx"]
    dy = row["dy"]

    if abs(dx) >= abs(dy):
        return "EAST" if dx >= 0 else "WEST"

    return "NORTH" if dy >= 0 else "SOUTH"

data["direction"] = data.apply(get_direction, axis=1)

y_true = data["geometric_reference"]
y_pred = data["rf_prediction"]

print("\n==========================================")
print("LIVE RANDOM FOREST EVALUATION")
print("==========================================")

print("CSV files:", len(files))
print("Total samples:", len(data))

print("\nOVERALL PERFORMANCE")
print("------------------------------------------")

print(f"Accuracy : {accuracy_score(y_true, y_pred):.4f}")
print(f"Precision: {precision_score(y_true, y_pred, zero_division=0):.4f}")
print(f"Recall   : {recall_score(y_true, y_pred, zero_division=0):.4f}")
print(f"F1-score : {f1_score(y_true, y_pred, zero_division=0):.4f}")

tn, fp, fn, tp = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1]
).ravel()

print("\nCONFUSION MATRIX")
print("------------------------------------------")
print("True SAFE / Predicted SAFE:", tn)
print("True SAFE / Predicted RISK:", fp)
print("True RISK / Predicted SAFE:", fn)
print("True RISK / Predicted RISK:", tp)

print("\nDIRECTIONAL PERFORMANCE")
print("------------------------------------------")

for direction in ["EAST", "WEST", "NORTH", "SOUTH"]:

    subset = data[data["direction"] == direction]

    if subset.empty:
        print(f"\n{direction}: NO DATA")
        continue

    actual = subset["geometric_reference"]
    predicted = subset["rf_prediction"]

    print(f"\n{direction}")
    print("Samples:", len(subset))
    print(f"Accuracy : {accuracy_score(actual, predicted):.4f}")
    print(f"Precision: {precision_score(actual, predicted, zero_division=0):.4f}")
    print(f"Recall   : {recall_score(actual, predicted, zero_division=0):.4f}")
    print(f"F1-score : {f1_score(actual, predicted, zero_division=0):.4f}")

    matrix = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1]
    )

    print("Confusion matrix:")
    print(matrix)

print("\nDISTANCE DISTRIBUTION")
print("------------------------------------------")

print(
    data.groupby("geometric_reference")["center_distance"]
    .describe()
)

# Save evaluated dataset
output = DATA_DIR / "combined_live_evaluation.csv"
data.to_csv(output, index=False)

print("\nCombined evaluation data saved to:")
print(output)

print("\n==========================================")
print("EVALUATION COMPLETE")
print("==========================================")
