
import pandas as pd

df = pd.read_csv(
    "data/combined_uav_collision_dataset.csv"
)

features = [
    "dx",
    "dy",
    "dz",
    "velocity_n",
    "velocity_e",
    "velocity_d"
]

print("\n==========================================")
print("RELATIVE FEATURE DISTRIBUTION ANALYSIS")
print("==========================================")

# Feature statistics for every scenario
for scenario in df["scenario"].unique():

    subset = df[df["scenario"] == scenario]

    print("\n------------------------------------------")
    print("SCENARIO:", scenario)
    print("------------------------------------------")

    print(
        subset.groupby("collision_risk_label")[features]
        .agg(["min", "mean", "max"])
        .round(4)
        .to_string()
    )

# Compare North proximity against all other experiments
print("\n==========================================")
print("NORTH PROXIMITY VS OTHER SCENARIOS")
print("==========================================")

north = df[df["scenario"] == "north_proximity"]
others = df[df["scenario"] != "north_proximity"]

print("\nNorth proximity feature ranges:")
print(
    north[features].agg(["min", "mean", "max"]).round(4)
)

print("\nAll other scenarios feature ranges:")
print(
    others[features].agg(["min", "mean", "max"]).round(4)
)

print("\n==========================================")
print("NORTH PROXIMITY LABEL DISTRIBUTION")
print("==========================================")

print(north["collision_risk_label"].value_counts())

print("\nAnalysis completed.")
