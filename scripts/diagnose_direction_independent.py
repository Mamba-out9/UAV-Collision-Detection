
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier

# ==========================================
# CONFIGURATION
# ==========================================

df = pd.read_csv(
    "data/combined_uav_collision_dataset.csv"
)

FEATURES = [
    "abs_dx",
    "abs_dy",
    "abs_dz",
    "horizontal_distance",
    "speed_3d"
]

TARGET = "collision_risk_label"

SCENARIOS = [
    "east_proximity",
    "north_proximity",
    "south_proximity",
    "west_proximity"
]

# ==========================================
# CREATE FEATURES
# ==========================================

df["abs_dx"] = df["dx"].abs()
df["abs_dy"] = df["dy"].abs()
df["abs_dz"] = df["dz"].abs()

df["horizontal_distance"] = np.sqrt(
    df["dx"]**2 + df["dy"]**2
)

df["speed_3d"] = np.sqrt(
    df["velocity_n"]**2
    + df["velocity_e"]**2
    + df["velocity_d"]**2
)

# ==========================================
# TRAIN WITHOUT NORTH
# ==========================================

train = df[
    df["scenario"] != "north_proximity"
].copy()

test = df[
    df["scenario"] == "north_proximity"
].copy()

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

model.fit(
    train[FEATURES],
    train[TARGET]
)

probabilities = model.predict_proba(
    test[FEATURES]
)[:, 1]

test["risk_probability"] = probabilities

# ==========================================
# FEATURE IMPORTANCE
# ==========================================

print("\n==========================================")
print("FEATURE IMPORTANCE")
print("==========================================")

importance = pd.DataFrame({
    "feature": FEATURES,
    "importance": model.feature_importances_
})

importance = importance.sort_values(
    "importance",
    ascending=False
)

print(importance.to_string(index=False))

# ==========================================
# NORTH PREDICTION PROBABILITIES
# ==========================================

print("\n==========================================")
print("NORTH PROXIMITY PREDICTION PROBABILITIES")
print("==========================================")

for label in [0, 1]:

    subset = test[
        test[TARGET] == label
    ]

    print("\nActual class:", label)
    print("Samples:", len(subset))

    print(
        subset["risk_probability"]
        .describe()
        .round(4)
        .to_string()
    )

# ==========================================
# FEATURE DISTRIBUTIONS
# ==========================================

print("\n==========================================")
print("NORTH FEATURE DISTRIBUTIONS")
print("==========================================")

print(
    test.groupby(TARGET)[FEATURES]
    .agg(["min", "mean", "max"])
    .round(4)
    .to_string()
)

# ==========================================
# COMPARISON WITH TRAINING POSITIVES
# ==========================================

print("\n==========================================")
print("TRAINING POSITIVE FEATURE DISTRIBUTIONS")
print("==========================================")

print(
    train[train[TARGET] == 1][FEATURES]
    .agg(["min", "mean", "max"])
    .round(4)
    .to_string()
)

print("\nDiagnosis completed.")

