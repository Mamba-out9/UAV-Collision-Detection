
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ==========================================
# UAV COLLISION DATASET - EXPLORATORY ANALYSIS
# ==========================================

DATA_PATH = Path("data/combined_uav_collision_dataset.csv")
OUTPUT_DIR = Path("reports/eda")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)

print("\n==========================================")
print("UAV COLLISION DATASET - EXPLORATORY ANALYSIS")
print("==========================================")

# 1. Basic dataset information
print("\n========== DATASET INFORMATION ==========")
print("Total samples:", len(df))
print("Total columns:", len(df.columns))
print("Dataset shape:", df.shape)

print("\nColumn names:")
print(df.columns.tolist())

# 2. Missing values
print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

# 3. Class distribution
print("\n========== OVERALL CLASS DISTRIBUTION ==========")
print(df["collision_risk_label"].value_counts().sort_index())

print("\nClass percentages:")
print(
    df["collision_risk_label"]
    .value_counts(normalize=True)
    .sort_index()
    .mul(100)
    .round(2)
)

# 4. Class distribution by scenario
print("\n========== CLASS DISTRIBUTION BY SCENARIO ==========")

scenario_table = pd.crosstab(
    df["scenario"],
    df["collision_risk_label"],
    margins=True
)

print(scenario_table)

# 5. Class distribution by movement phase
print("\n========== CLASS DISTRIBUTION BY MOVEMENT PHASE ==========")

phase_table = pd.crosstab(
    df["movement_phase"],
    df["collision_risk_label"],
    margins=True
)

print(phase_table)

# 6. Obstacle distance statistics
print("\n========== OBSTACLE DISTANCE STATISTICS ==========")

print(
    df.groupby("scenario")["obstacle_distance"]
    .agg(["count", "min", "mean", "max", "std"])
    .round(3)
)

print("\nDistance statistics by class:")
print(
    df.groupby("collision_risk_label")["obstacle_distance"]
    .agg(["count", "min", "mean", "median", "max", "std"])
    .round(3)
)

# 7. UAV velocity statistics
velocity_columns = [
    "velocity_n",
    "velocity_e",
    "velocity_d"
]

print("\n========== VELOCITY STATISTICS BY CLASS ==========")

print(
    df.groupby("collision_risk_label")[velocity_columns]
    .agg(["mean", "std", "min", "max"])
    .round(4)
)

# 8. UAV position statistics
position_columns = [
    "north",
    "east",
    "down"
]

print("\n========== POSITION STATISTICS BY CLASS ==========")

print(
    df.groupby("collision_risk_label")[position_columns]
    .agg(["mean", "std", "min", "max"])
    .round(4)
)

# 9. Duplicate rows
print("\n========== DUPLICATE CHECK ==========")
print("Duplicate rows:", df.duplicated().sum())

# 10. Numeric data overview
print("\n========== NUMERIC DATA DESCRIPTION ==========")
print(df.select_dtypes(include="number").describe().round(3))

# ==========================================
# VISUALIZATIONS
# ==========================================

# Plot 1: Class distribution by scenario
scenario_counts = pd.crosstab(
    df["scenario"],
    df["collision_risk_label"]
)

ax = scenario_counts.plot(
    kind="bar",
    figsize=(11, 6)
)

ax.set_title("Proximity-Risk Class Distribution by Scenario")
ax.set_xlabel("Scenario")
ax.set_ylabel("Number of Samples")
ax.legend(["Class 0", "Class 1"])
plt.xticks(rotation=35, ha="right")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "class_distribution_by_scenario.png",
    dpi=300
)
plt.close()

# Plot 2: Obstacle distance distribution
plt.figure(figsize=(10, 6))

for label in sorted(df["collision_risk_label"].unique()):
    subset = df.loc[
        df["collision_risk_label"] == label,
        "obstacle_distance"
    ]

    plt.hist(
        subset,
        bins=30,
        alpha=0.6,
        label=f"Class {label}"
    )

plt.axvline(
    x=1.5,
    linestyle="--",
    label="1.5 m threshold"
)

plt.title("Obstacle Distance Distribution by Class")
plt.xlabel("Obstacle Distance (m)")
plt.ylabel("Frequency")
plt.legend()
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "obstacle_distance_distribution.png",
    dpi=300
)
plt.close()

# Plot 3: Velocity distributions
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for ax, column in zip(axes, velocity_columns):
    for label in sorted(df["collision_risk_label"].unique()):
        subset = df.loc[
            df["collision_risk_label"] == label,
            column
        ]

        ax.hist(
            subset,
            bins=30,
            alpha=0.6,
            label=f"Class {label}"
        )

    ax.set_title(column)
    ax.set_xlabel("Velocity (m/s)")
    ax.set_ylabel("Frequency")
    ax.legend()

plt.suptitle("UAV Velocity Distributions by Class")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "velocity_distributions.png",
    dpi=300
)
plt.close()

print("\n========== EDA COMPLETED ==========")
print("Plots saved in:", OUTPUT_DIR)
print("1. class_distribution_by_scenario.png")
print("2. obstacle_distance_distribution.png")
print("3. velocity_distributions.png")
print("===================================")

