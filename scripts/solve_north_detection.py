
import pandas as pd
import numpy as np

# ==========================================
# CONFIGURATION
# ==========================================

DATASET = "data/combined_uav_collision_dataset.csv"

THRESHOLD = 1.5

# ==========================================
# LOAD NORTH DATA
# ==========================================

df = pd.read_csv(DATASET)

north = df[
    df["scenario"] == "north_proximity"
].copy()

# ==========================================
# CALCULATE EXACT 3D DISTANCE
# ==========================================

north["calculated_distance"] = np.sqrt(
    north["dx"] ** 2
    + north["dy"] ** 2
    + north["dz"] ** 2
)

# ==========================================
# APPLY EXACT GEOMETRIC RULE
# ==========================================

north["geometric_prediction"] = (
    north["calculated_distance"] <= THRESHOLD
).astype(int)

# ==========================================
# VERIFY AGAINST EXISTING LABELS
# ==========================================

north["label_match"] = (
    north["geometric_prediction"]
    == north["collision_risk_label"]
)

print("\n==========================================")
print("NORTH PROXIMITY - GEOMETRIC DETECTOR")
print("==========================================")

print("Total samples:", len(north))

print("\nOriginal labels:")
print(north["collision_risk_label"].value_counts())

print("\nGeometric detector predictions:")
print(north["geometric_prediction"].value_counts())

print("\nDistance statistics:")
print(
    north["calculated_distance"]
    .describe()
    .round(4)
)

print("\n==========================================")
print("CONFUSION MATRIX")
print("==========================================")

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    recall_score,
    precision_score,
    f1_score
)

y_true = north["collision_risk_label"]
y_pred = north["geometric_prediction"]

print(confusion_matrix(y_true, y_pred, labels=[0, 1]))

print("\nAccuracy:", accuracy_score(y_true, y_pred))
print("Precision:", precision_score(y_true, y_pred, zero_division=0))
print("Recall:", recall_score(y_true, y_pred, zero_division=0))
print("F1-score:", f1_score(y_true, y_pred, zero_division=0))

print("\nLabel agreement:", north["label_match"].sum(), "/", len(north))

# ==========================================
# SAVE NORTH RESULTS
# ==========================================

output = "reports/north_geometric_detection.csv"

north.to_csv(output, index=False)

print("\nResults saved to:", output)
print("\nNorth verification completed.")
