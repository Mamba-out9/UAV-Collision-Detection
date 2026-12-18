
import os
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    roc_auc_score,
    confusion_matrix
)

# ==================================================
# CONFIGURATION
# ==================================================

DATASET_PATH = "data/combined_uav_collision_dataset.csv"

OUTPUT_DIR = "reports/random_forest_direction_independent"

SCENARIOS = [
    "east_proximity",
    "north_proximity",
    "south_proximity",
    "west_proximity"
]

TARGET = "collision_risk_label"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==================================================
# LOAD DATASET
# ==================================================

df = pd.read_csv(DATASET_PATH)

print("\n==========================================")
print("DIRECTION-INDEPENDENT FEATURE ENGINEERING")
print("==========================================")

print("Original dataset samples:", len(df))

# ==================================================
# CREATE NEW FEATURES
# ==================================================

df["abs_dx"] = df["dx"].abs()
df["abs_dy"] = df["dy"].abs()
df["abs_dz"] = df["dz"].abs()

# Horizontal distance only.
# Do NOT create or use total 3D distance as a model input.

df["horizontal_distance"] = np.sqrt(
    df["dx"] ** 2 + df["dy"] ** 2
)

# Direction-independent velocity magnitude.

df["speed_3d"] = np.sqrt(
    df["velocity_n"] ** 2
    + df["velocity_e"] ** 2
    + df["velocity_d"] ** 2
)

FEATURES = [
    "abs_dx",
    "abs_dy",
    "abs_dz",
    "horizontal_distance",
    "speed_3d"
]

print("\nNew model features:")
for feature in FEATURES:
    print("-", feature)

print("\nTotal features:", len(FEATURES))

# ==================================================
# VERIFY FEATURES
# ==================================================

print("\n==========================================")
print("FEATURE VERIFICATION")
print("==========================================")

print(df[FEATURES].describe().round(4))

print("\nMissing feature values:")
print(df[FEATURES].isnull().sum())

# ==================================================
# LEAVE-ONE-PROXIMITY-SCENARIO-OUT VALIDATION
# ==================================================

results = []
all_predictions = []

print("\n==========================================")
print("RANDOM FOREST VALIDATION")
print("==========================================")

for held_out in SCENARIOS:

    print("\n------------------------------------------")
    print("HELD-OUT SCENARIO:", held_out)
    print("------------------------------------------")

    train_df = df[df["scenario"] != held_out].copy()
    test_df = df[df["scenario"] == held_out].copy()

    X_train = train_df[FEATURES]
    y_train = train_df[TARGET]

    X_test = test_df[FEATURES]
    y_test = test_df[TARGET]

    print("Training samples:", len(train_df))
    print("Testing samples:", len(test_df))

    print("Training classes:")
    print(y_train.value_counts().to_dict())

    print("Testing classes:")
    print(y_test.value_counts().to_dict())

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )
    balanced_acc = balanced_accuracy_score(
        y_test, predictions
    )
    roc_auc = roc_auc_score(y_test, probabilities)

    cm = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    )

    print("\nVALIDATION RESULTS")
    print("Accuracy:         ", round(accuracy, 4))
    print("Precision:        ", round(precision, 4))
    print("Recall:           ", round(recall, 4))
    print("F1-score:         ", round(f1, 4))
    print("Balanced accuracy:", round(balanced_acc, 4))
    print("ROC-AUC:          ", round(roc_auc, 4))

    print("\nConfusion matrix:")
    print(cm)

    print("\nFalse negatives:", cm[1, 0])
    print("False positives:", cm[0, 1])

    results.append({
        "held_out_scenario": held_out,
        "training_samples": len(train_df),
        "testing_samples": len(test_df),
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "balanced_accuracy": balanced_acc,
        "roc_auc": roc_auc,
        "true_negatives": cm[0, 0],
        "false_positives": cm[0, 1],
        "false_negatives": cm[1, 0],
        "true_positives": cm[1, 1]
    })

    fold_predictions = test_df[
        ["scenario", TARGET]
    ].copy()

    fold_predictions["predicted_label"] = predictions
    fold_predictions["risk_probability"] = probabilities

    all_predictions.append(fold_predictions)

# ==================================================
# SAVE RESULTS
# ==================================================

results_df = pd.DataFrame(results)

results_path = os.path.join(
    OUTPUT_DIR, "scenario_results.csv"
)

results_df.to_csv(results_path, index=False)

predictions_df = pd.concat(
    all_predictions, ignore_index=True
)

predictions_path = os.path.join(
    OUTPUT_DIR, "held_out_predictions.csv"
)

predictions_df.to_csv(
    predictions_path, index=False
)

# ==================================================
# OVERALL PERFORMANCE
# ==================================================

y_true = predictions_df[TARGET]
y_pred = predictions_df["predicted_label"]

overall_cm = confusion_matrix(
    y_true, y_pred, labels=[0, 1]
)

print("\n==========================================")
print("OVERALL DIRECTION-INDEPENDENT RESULTS")
print("==========================================")

print("Accuracy:",
      round(accuracy_score(y_true, y_pred), 4))

print("Precision:",
      round(precision_score(y_true, y_pred, zero_division=0), 4))

print("Recall:",
      round(recall_score(y_true, y_pred, zero_division=0), 4))

print("F1-score:",
      round(f1_score(y_true, y_pred, zero_division=0), 4))

print("Balanced accuracy:",
      round(balanced_accuracy_score(y_true, y_pred), 4))

print("ROC-AUC:",
      round(roc_auc_score(
          y_true, predictions_df["risk_probability"]
      ), 4))

print("\nOverall confusion matrix:")
print(overall_cm)

print("\nTotal false negatives:", overall_cm[1, 0])
print("Total false positives:", overall_cm[0, 1])

print("\nScenario results saved to:", results_path)
print("Predictions saved to:", predictions_path)

print("\nExperiment completed.")
