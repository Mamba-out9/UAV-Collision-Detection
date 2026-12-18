
import os
import pandas as pd

DATA_FILE = os.path.expanduser(
    "~/uav_collision_project/data/uav_collision_dataset.csv"
)

df = pd.read_csv(DATA_FILE)

print("\n========== DATASET OVERVIEW ==========")

print("Total samples:", len(df))
print("Number of columns:", len(df.columns))
print("Missing values:", df.isnull().sum().sum())

print("\n========== MOVEMENT PHASES ==========")

print(df["movement_phase"].value_counts())

print("\n========== OBSTACLE DISTANCE ==========")

print(df["obstacle_distance"].describe())

print("\nMinimum obstacle distance:",
      round(df["obstacle_distance"].min(), 4), "m")

print("Maximum obstacle distance:",
      round(df["obstacle_distance"].max(), 4), "m")

print("\n========== DISTANCE BY PHASE ==========")

phase_stats = df.groupby("movement_phase")[
    "obstacle_distance"
].agg([
    "count",
    "mean",
    "min",
    "max",
    "std"
])

print(phase_stats)

print("\n========== VELOCITY STATISTICS ==========")

velocity_columns = [
    "velocity_n",
    "velocity_e",
    "velocity_d"
]

print(df[velocity_columns].describe())

print("\n========== LABEL DISTRIBUTION ==========")

print(df["collision_risk_label"].value_counts())

print("\nLabel percentages:")

print(
    df["collision_risk_label"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

print("\n========== POSITION VARIATION ==========")

position_columns = [
    "gazebo_x",
    "gazebo_y",
    "gazebo_z"
]

print(df[position_columns].agg(["min", "max", "std"]))

print("\n========== DATASET QUALITY ==========")

print("Duplicate timestamps:",
      df["timestamp_unix"].duplicated().sum())

print("Time span:",
      round(
          df["timestamp_unix"].max()
          - df["timestamp_unix"].min(),
          2
      ),
      "seconds"
)

if df["collision_risk_label"].nunique() < 2:
    print("\nWARNING:")
    print("Only one label class exists.")
    print("Do not train a classifier yet.")
else:
    print("\nBoth label classes are present.")

print("\nAnalysis completed.")

