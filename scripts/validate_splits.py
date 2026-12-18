
import pandas as pd

# ==========================================
# VALIDATION SPLIT CHECK
# ==========================================

DATA_PATH = "data/combined_uav_collision_dataset.csv"

PROXIMITY_SCENARIOS = [
    "east_proximity",
    "north_proximity",
    "south_proximity",
    "west_proximity"
]

FEATURES = [
    "dx",
    "dy",
    "dz",
    "velocity_n",
    "velocity_e",
    "velocity_d"
]

TARGET = "collision_risk_label"

df = pd.read_csv(DATA_PATH)

print("\n==========================================")
print("UAV COLLISION - VALIDATION SPLIT CHECK")
print("==========================================")

# Check required columns
required_columns = FEATURES + [TARGET, "scenario"]

missing = [
    column for column in required_columns
    if column not in df.columns
]

if missing:
    raise ValueError(f"Missing columns: {missing}")

print("\nSelected input features:")
for feature in FEATURES:
    print("-", feature)

print("\nTarget:", TARGET)

# Check feature and target values
print("\nMissing values in selected data:")
print(df[FEATURES + [TARGET]].isnull().sum())

if df[FEATURES + [TARGET]].isnull().any().any():
    raise ValueError("Missing values detected!")

if not set(df[TARGET].unique()).issubset({0, 1}):
    raise ValueError("Unexpected target labels detected!")

# Four leave-one-proximity-scenario-out folds
for scenario in PROXIMITY_SCENARIOS:

    train_df = df[df["scenario"] != scenario].copy()
    test_df = df[df["scenario"] == scenario].copy()

    print("\n==========================================")
    print("HELD-OUT SCENARIO:", scenario)
    print("==========================================")

    print("\nTraining samples:", len(train_df))
    print("Testing samples:", len(test_df))

    print("\nTraining class distribution:")
    print(train_df[TARGET].value_counts().sort_index().to_dict())

    print("\nTesting class distribution:")
    print(test_df[TARGET].value_counts().sort_index().to_dict())

    # Both classes must exist in training and testing
    if train_df[TARGET].nunique() != 2:
        print("WARNING: Training data does not contain both classes!")

    if test_df[TARGET].nunique() != 2:
        print("WARNING: Testing data does not contain both classes!")

    # Confirm no overlap in scenario identity
    assert scenario not in train_df["scenario"].unique()
    assert set(test_df["scenario"].unique()) == {scenario}

    print("\nScenario separation: PASSED")

print("\n==========================================")
print("VALIDATION SPLIT CHECK COMPLETED")
print("==========================================")
