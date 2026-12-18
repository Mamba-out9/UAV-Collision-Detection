
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier

DATASET_PATH = "data/combined_uav_collision_dataset.csv"
MODEL_PATH = "models/direction_independent_rf.joblib"

THRESHOLD = 1.5

print("=" * 60)
print("FINAL DIRECTION-INDEPENDENT RANDOM FOREST TRAINING")
print("=" * 60)

# Load dataset
df = pd.read_csv(DATASET_PATH)

print("\nDataset shape:", df.shape)

# Check required columns
required = [
    "dx", "dy", "dz",
    "velocity_n", "velocity_e", "velocity_d",
    "collision_risk_label"
]

missing = [col for col in required if col not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

# Create direction-independent features
df["abs_dx"] = df["dx"].abs()
df["abs_dy"] = df["dy"].abs()
df["abs_dz"] = df["dz"].abs()

df["horizontal_distance"] = np.sqrt(
    df["dx"] ** 2 + df["dy"] ** 2
)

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

TARGET = "collision_risk_label"

X = df[FEATURES]
y = df[TARGET].astype(int)

# Check data
if X.isnull().any().any():
    raise ValueError("Feature data contains missing values.")

if not set(y.unique()).issubset({0, 1}):
    raise ValueError("Target must contain only classes 0 and 1.")

print("\nFeatures:", FEATURES)
print("\nClass distribution:")
print(y.value_counts().sort_index())

# Train final model on complete dataset
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

model.fit(X, y)

# Save model and metadata
os.makedirs("models", exist_ok=True)

model_package = {
    "model": model,
    "features": FEATURES,
    "threshold": THRESHOLD,
    "target": TARGET
}

joblib.dump(model_package, MODEL_PATH)

print("\n" + "=" * 60)
print("MODEL SAVED SUCCESSFULLY")
print("=" * 60)

print("\nFile:", MODEL_PATH)
print("Estimators:", model.n_estimators)
print("Input features:", model.n_features_in_)
print("Feature names:", list(model.feature_names_in_))
print("Classes:", model.classes_)

print("\nFeature importances:")

for name, importance in zip(
    FEATURES,
    model.feature_importances_
):
    print(f"{name}: {importance:.5f}")

print("\nTraining complete.")
