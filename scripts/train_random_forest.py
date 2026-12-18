
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

import joblib

# ==========================================
# CONFIGURATION
# ==========================================

DATA_PATH = Path("data/combined_uav_collision_dataset.csv")

OUTPUT_DIR = Path("reports/random_forest")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "dx",
    "dy",
    "dz",
    "velocity_n",
    "velocity_e",
    "velocity_d"
]

TARGET = "collision_risk_label"

PROXIMITY_SCENARIOS = [
    "east_proximity",
    "north_proximity",
    "south_proximity",
    "west_proximity"
]

THRESHOLD = 1.5

# ==========================================
# LOAD DATA
# ==========================================

df = pd.read_csv(DATA_PATH)

print("\n==========================================")
print("RANDOM FOREST - UAV PROXIMITY DETECTION")
print("==========================================")

X_all = df[FEATURES]
y_all = df[TARGET]

print("\nTotal dataset samples:", len(df))
print("Input features:", FEATURES)

# ==========================================
# MODEL CONFIGURATION
# ==========================================

def create_model():

    return RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

# ==========================================
# LEAVE-ONE-SCENARIO-OUT VALIDATION
# ==========================================

results = []
all_predictions = []
all_true_labels = []
all_probabilities = []

print("\n========== VALIDATION RESULTS ==========")

for scenario in PROXIMITY_SCENARIOS:

    train_df = df[df["scenario"] != scenario].copy()
    test_df = df[df["scenario"] == scenario].copy()

    X_train = train_df[FEATURES]
    y_train = train_df[TARGET]

    X_test = test_df[FEATURES]
    y_test = test_df[TARGET]

    model = create_model()

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)[:, 1]

    # Metrics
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

    auc = roc_auc_score(y_test, probabilities)

    cm = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    print("\n------------------------------------------")
    print("HELD-OUT SCENARIO:", scenario)
    print("------------------------------------------")

    print("Training samples:", len(train_df))
    print("Testing samples:", len(test_df))

    print(f"Accuracy:          {accuracy:.4f}")
    print(f"Precision:         {precision:.4f}")
    print(f"Recall:            {recall:.4f}")
    print(f"F1-score:          {f1:.4f}")
    print(f"Balanced accuracy: {balanced_acc:.4f}")
    print(f"ROC-AUC:           {auc:.4f}")

    print("\nConfusion matrix:")
    print(cm)

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["Class 0", "Class 1"],
            zero_division=0
        )
    )

    print("True negatives:", tn)
    print("False positives:", fp)
    print("False negatives:", fn)
    print("True positives:", tp)

    results.append({
        "scenario": scenario,
        "samples": len(test_df),
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "balanced_accuracy": balanced_acc,
        "roc_auc": auc,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    })

    all_predictions.extend(predictions)
    all_true_labels.extend(y_test.tolist())
    all_probabilities.extend(probabilities)

# ==========================================
# AGGREGATED RESULTS
# ==========================================

results_df = pd.DataFrame(results)

print("\n==========================================")
print("AGGREGATED VALIDATION RESULTS")
print("==========================================")

print(results_df.round(4).to_string(index=False))

# Sample-weighted metrics over the four held-out tests
y_true = np.array(all_true_labels)
y_pred = np.array(all_predictions)
y_prob = np.array(all_probabilities)

print("\n========== OVERALL HELD-OUT PERFORMANCE ==========")

print("Total held-out samples:", len(y_true))

print(f"Accuracy:          {accuracy_score(y_true, y_pred):.4f}")
print(f"Precision:         {precision_score(y_true, y_pred, zero_division=0):.4f}")
print(f"Recall:            {recall_score(y_true, y_pred, zero_division=0):.4f}")
print(f"F1-score:          {f1_score(y_true, y_pred, zero_division=0):.4f}")
print(f"Balanced accuracy: {balanced_accuracy_score(y_true, y_pred):.4f}")
print(f"ROC-AUC:           {roc_auc_score(y_true, y_prob):.4f}")

overall_cm = confusion_matrix(
    y_true, y_pred, labels=[0, 1]
)

print("\nOverall confusion matrix:")
print(overall_cm)

# ==========================================
# MATHEMATICAL DISTANCE BASELINE
# ==========================================

print("\n========== EXACT DISTANCE BASELINE ==========")

# Reproduce the original label-generation rule
exact_distance = np.sqrt(
    df.loc[
        df["scenario"].isin(PROXIMITY_SCENARIOS),
        "dx"
    ] ** 2
    +
    df.loc[
        df["scenario"].isin(PROXIMITY_SCENARIOS),
        "dy"
    ] ** 2
    +
    df.loc[
        df["scenario"].isin(PROXIMITY_SCENARIOS),
        "dz"
    ] ** 2
)

exact_predictions = (
    exact_distance <= THRESHOLD
).astype(int).to_numpy()

print(
    "Exact rule accuracy:",
    accuracy_score(y_true, exact_predictions)
)

print(
    "Exact rule recall:",
    recall_score(y_true, exact_predictions, zero_division=0)
)

print(
    "Exact rule F1:",
    f1_score(y_true, exact_predictions, zero_division=0)
)

# ==========================================
# SAVE RESULTS
# ==========================================

results_path = OUTPUT_DIR / "scenario_results.csv"

results_df.to_csv(results_path, index=False)

predictions_df = pd.DataFrame({
    "true_label": y_true,
    "predicted_label": y_pred,
    "risk_probability": y_prob
})

predictions_df.to_csv(
    OUTPUT_DIR / "held_out_predictions.csv",
    index=False
)

# ==========================================
# CONFUSION MATRIX VISUALIZATION
# ==========================================

plt.figure(figsize=(7, 6))

plt.imshow(overall_cm)

plt.title("Random Forest - Overall Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.xticks([0, 1], ["Class 0", "Class 1"])
plt.yticks([0, 1], ["Class 0", "Class 1"])

for i in range(2):
    for j in range(2):
        plt.text(
            j, i,
            str(overall_cm[i, j]),
            ha="center",
            va="center",
            fontsize=14
        )

plt.colorbar()
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "overall_confusion_matrix.png",
    dpi=300
)

plt.close()

# ==========================================
# METRIC COMPARISON PLOT
# ==========================================

metric_columns = [
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "balanced_accuracy",
    "roc_auc"
]

results_df.set_index("scenario")[metric_columns].plot(
    kind="bar",
    figsize=(12, 6),
    ylim=(0, 1.05)
)

plt.title("Random Forest Performance by Held-Out Scenario")
plt.ylabel("Score")
plt.xlabel("Held-Out Scenario")
plt.xticks(rotation=25, ha="right")
plt.legend(loc="lower right")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "scenario_performance.png",
    dpi=300
)

plt.close()

# ==========================================
# TRAIN FINAL MODEL ON ALL DATA
# ==========================================

# This model is saved for later use.
# Its performance must NOT be reported as independent test performance.
final_model = create_model()

final_model.fit(X_all, y_all)

joblib.dump(
    {
        "model": final_model,
        "features": FEATURES,
        "threshold": THRESHOLD,
        "target": TARGET
    },
    MODEL_DIR / "uav_collision_random_forest.joblib"
)

print("\n==========================================")
print("EXPERIMENT COMPLETED")
print("==========================================")

print("Validation results:", results_path)

print("Predictions:",
      OUTPUT_DIR / "held_out_predictions.csv")

print("Confusion matrix:",
      OUTPUT_DIR / "overall_confusion_matrix.png")

print("Performance plot:",
      OUTPUT_DIR / "scenario_performance.png")

print("Saved final model:",
      MODEL_DIR / "uav_collision_random_forest.joblib")

print("\n==========================================")
