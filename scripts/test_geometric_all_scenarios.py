
import os
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    balanced_accuracy_score
)

# ==========================================
# CONFIGURATION
# ==========================================

DATASET_PATH = "data/combined_uav_collision_dataset.csv"

OUTPUT_DIR = "reports/geometric_detector"

THRESHOLD = 1.5

SCENARIOS = [
    "west",
    "north",
    "east",
    "south",
    "east_proximity",
    "north_proximity",
    "south_proximity",
    "west_proximity"
]

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==========================================
# LOAD DATASET
# ==========================================

df = pd.read_csv(DATASET_PATH)

print("\n==========================================")
print("GEOMETRIC DETECTOR - ALL SCENARIOS")
print("==========================================")

print("Total dataset samples:", len(df))
print("Risk threshold:", THRESHOLD, "m")

# ==========================================
# CHECK REQUIRED COLUMNS
# ==========================================

required_columns = [
    "scenario",
    "dx",
    "dy",
    "dz",
    "collision_risk_label"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

if df[required_columns].isnull().any().any():
    raise ValueError(
        "Missing values detected in required columns."
    )

# ==========================================
# CALCULATE GEOMETRIC DISTANCE
# ==========================================

df["calculated_distance"] = np.sqrt(
    df["dx"] ** 2
    + df["dy"] ** 2
    + df["dz"] ** 2
)

# ==========================================
# APPLY GEOMETRIC DETECTOR
# ==========================================

df["geometric_prediction"] = (
    df["calculated_distance"] <= THRESHOLD
).astype(int)

# ==========================================
# VALIDATE ALL SCENARIOS
# ==========================================

results = []

print("\n==========================================")
print("INDIVIDUAL SCENARIO RESULTS")
print("==========================================")

for scenario in SCENARIOS:

    subset = df[df["scenario"] == scenario].copy()

    if subset.empty:
        print(f"\nERROR: No samples found for {scenario}")
        continue

    y_true = subset["collision_risk_label"]
    y_pred = subset["geometric_prediction"]

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(
        y_true, y_pred, zero_division=0
    )
    recall = recall_score(
        y_true, y_pred, zero_division=0
    )
    f1 = f1_score(
        y_true, y_pred, zero_division=0
    )
    balanced_acc = balanced_accuracy_score(
        y_true, y_pred
    )

    agreement = (y_true == y_pred).sum()

    print("\n------------------------------------------")
    print("SCENARIO:", scenario)
    print("------------------------------------------")

    print("Samples:", len(subset))
    print("Original labels:")
    print(y_true.value_counts().sort_index().to_dict())

    print("Geometric predictions:")
    print(y_pred.value_counts().sort_index().to_dict())

    print("Minimum distance:",
          round(subset["calculated_distance"].min(), 4), "m")

    print("Maximum distance:",
          round(subset["calculated_distance"].max(), 4), "m")

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1-score:", round(f1, 4))
    print("Balanced accuracy:", round(balanced_acc, 4))

    print("\nConfusion matrix:")
    print(cm)

    print("False negatives:", cm[1, 0])
    print("False positives:", cm[0, 1])
    print("Label agreement:", agreement, "/", len(subset))

    results.append({
        "scenario": scenario,
        "samples": len(subset),
        "class_0": int((y_true == 0).sum()),
        "class_1": int((y_true == 1).sum()),
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "balanced_accuracy": balanced_acc,
        "false_negatives": cm[1, 0],
        "false_positives": cm[0, 1],
        "minimum_distance": subset["calculated_distance"].min(),
        "maximum_distance": subset["calculated_distance"].max(),
        "label_agreement": int(agreement),
        "status": "PASS" if agreement == len(subset) else "FAIL"
    })

# ==========================================
# OVERALL RESULTS
# ==========================================

print("\n==========================================")
print("OVERALL RESULTS - ALL SCENARIOS")
print("==========================================")

y_true_all = df["collision_risk_label"]
y_pred_all = df["geometric_prediction"]

overall_cm = confusion_matrix(
    y_true_all,
    y_pred_all,
    labels=[0, 1]
)

print("Total samples:", len(df))

print("Accuracy:",
      round(accuracy_score(y_true_all, y_pred_all), 4))

print("Precision:",
      round(precision_score(
          y_true_all, y_pred_all, zero_division=0
      ), 4))

print("Recall:",
      round(recall_score(
          y_true_all, y_pred_all, zero_division=0
      ), 4))

print("F1-score:",
      round(f1_score(
          y_true_all, y_pred_all, zero_division=0
      ), 4))

print("Balanced accuracy:",
      round(balanced_accuracy_score(
          y_true_all, y_pred_all
      ), 4))

print("\nOverall confusion matrix:")
print(overall_cm)

print("\nTotal false negatives:", overall_cm[1, 0])
print("Total false positives:", overall_cm[0, 1])

# ==========================================
# SAVE RESULTS
# ==========================================

results_df = pd.DataFrame(results)

results_path = os.path.join(
    OUTPUT_DIR,
    "all_scenario_results.csv"
)

predictions_path = os.path.join(
    OUTPUT_DIR,
    "all_scenario_predictions.csv"
)

results_df.to_csv(results_path, index=False)
df.to_csv(predictions_path, index=False)

print("\n==========================================")
print("FINAL SCENARIO VERIFICATION")
print("==========================================")

print(
    results_df[
        ["scenario", "samples", "accuracy",
         "false_negatives", "false_positives", "status"]
    ].to_string(index=False)
)

if len(results_df) == len(SCENARIOS):
    all_passed = (results_df["status"] == "PASS").all()
else:
    all_passed = False

if all_passed:
    print("\nALL SCENARIOS PASSED.")
else:
    print("\nSOME SCENARIOS FAILED. CHECK RESULTS.")

print("\nResults saved:")
print(results_path)
print(predictions_path)

print("\nTesting completed.")

