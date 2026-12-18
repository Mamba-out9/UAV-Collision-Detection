
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score
)

DATASET = "data/combined_uav_collision_dataset.csv"
MODEL_PATH = "models/direction_invariant_rf.joblib"
VALIDATION_PATH = "data/rf_center_distance_oof.csv"

TARGET = "collision_risk_label"
DISTANCE_THRESHOLD = 1.5

SCENARIOS = [
    "east_proximity",
    "west_proximity",
    "north_proximity",
    "south_proximity"
]

FEATURES = ["center_distance"]


def create_model():
    return RandomForestClassifier(
        n_estimators=500,
        max_depth=4,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )


print("\n======================================")
print("RF TRAINING: 3D CENTER DISTANCE")
print("======================================")

df = pd.read_csv(DATASET)

required = [
    "scenario",
    "horizontal_distance",
    "dz",
    TARGET
]

missing = [c for c in required if c not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

# Reconstruct actual 3D center-to-center distance.
df["center_distance"] = np.sqrt(
    df["horizontal_distance"] ** 2 + df["dz"] ** 2
)

df = df.dropna(
    subset=["center_distance", TARGET, "scenario"]
).reset_index(drop=True)

df[TARGET] = df[TARGET].astype(int)
df["scenario"] = df["scenario"].astype(str)

# Check whether labels agree with the distance rule.
expected_labels = (
    df["center_distance"] <= DISTANCE_THRESHOLD
).astype(int)

mismatches = int(
    (expected_labels != df[TARGET]).sum()
)

print("Total samples:", len(df))
print("Label/distance disagreements:", mismatches)

if mismatches:
    print(
        "WARNING: Some existing labels do not match "
        "the 1.5 m center-distance rule."
    )

X = df[FEATURES]
y = df[TARGET]

print("\nClass distribution:")
print(y.value_counts().sort_index())

# Leave-one-proximity-scenario-out validation.
oof = pd.Series(np.nan, index=df.index, dtype=float)

print("\n======================================")
print("LEAVE-ONE-SCENARIO-OUT VALIDATION")
print("======================================")

for scenario in SCENARIOS:

    test_mask = df["scenario"] == scenario
    train_mask = ~test_mask

    if not test_mask.any():
        raise RuntimeError(
            f"No samples found for {scenario}"
        )

    model = create_model()

    model.fit(
        X.loc[train_mask],
        y.loc[train_mask]
    )

    positive_index = list(model.classes_).index(1)

    probabilities = model.predict_proba(
        X.loc[test_mask]
    )[:, positive_index]

    oof.loc[test_mask] = probabilities

    predictions = (probabilities >= 0.5).astype(int)

    actual = y.loc[test_mask]

    print(f"\n{scenario.upper()}")
    print("Samples:", len(actual))
    print("Accuracy:", round(
        accuracy_score(actual, predictions), 4
    ))
    print("Precision:", round(
        precision_score(actual, predictions, zero_division=0), 4
    ))
    print("Recall:", round(
        recall_score(actual, predictions, zero_division=0), 4
    ))
    print("F1:", round(
        f1_score(actual, predictions, zero_division=0), 4
    ))
    print("Confusion matrix:")
    print(confusion_matrix(actual, predictions, labels=[0, 1]))

# Only proximity scenarios are included in OOF metrics.
validation_mask = df["scenario"].isin(SCENARIOS)

if oof.loc[validation_mask].isna().any():
    raise RuntimeError("Some proximity samples have no OOF predictions.")

actual = y.loc[validation_mask]
probabilities = oof.loc[validation_mask].to_numpy()
predictions = (probabilities >= 0.5).astype(int)

print("\n======================================")
print("POOLED OOF RESULTS — THRESHOLD 0.5")
print("======================================")

print("Samples:", len(actual))
print("Accuracy:", round(accuracy_score(actual, predictions), 4))
print("Precision:", round(
    precision_score(actual, predictions, zero_division=0), 4
))
print("Recall:", round(
    recall_score(actual, predictions, zero_division=0), 4
))
print("F1:", round(
    f1_score(actual, predictions, zero_division=0), 4
))
print("Balanced accuracy:", round(
    balanced_accuracy_score(actual, predictions), 4
))
print("ROC-AUC:", round(
    roc_auc_score(actual, probabilities), 4
))
print("Confusion matrix:")
print(confusion_matrix(actual, predictions, labels=[0, 1]))

# Save OOF results.
output = df.loc[
    validation_mask,
    ["scenario", "center_distance", TARGET]
].copy()

output["rf_probability"] = probabilities
output["rf_prediction"] = predictions

os.makedirs("data", exist_ok=True)

output.to_csv(VALIDATION_PATH, index=False)

# Train final model using all available samples.
print("\n======================================")
print("TRAINING FINAL MODEL")
print("======================================")

final_model = create_model()
final_model.fit(X, y)

model_data = {
    "model": final_model,
    "features": FEATURES,
    "threshold": DISTANCE_THRESHOLD,
    "decision_threshold": 0.5,
    "target": TARGET,
    "model_type": "center_distance_random_forest",
    "n_estimators": 500,
    "random_state": 42
}

os.makedirs("models", exist_ok=True)

joblib.dump(model_data, MODEL_PATH)

print("\nModel saved:", MODEL_PATH)
print("Features:", FEATURES)
print("RF decision threshold: 0.5")
print("Geometric distance threshold:", DISTANCE_THRESHOLD)
print("Feature importance:", final_model.feature_importances_)
print("OOF results saved:", VALIDATION_PATH)

print("\nTRAINING COMPLETED")
