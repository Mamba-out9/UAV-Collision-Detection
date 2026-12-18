
import os
import numpy as np
import pandas as pd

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

# ==========================================
# CONFIGURATION
# ==========================================

DATASET_PATH = "data/combined_uav_collision_dataset.csv"

OUTPUT_DIR = "reports/random_forest_all_scenarios"

TARGET = "collision_risk_label"

RISK_THRESHOLD = 1.5

SCENARIOS = [
    "west",
    "north",
    "east",
    "south",
    "east_proximity",
    "north_proximity",
    "south_proximity",
    "west_proximity"
]

ORIGINAL_FEATURES = [
    "dx",
    "dy",
    "dz",
    "velocity_n",
    "velocity_e",
    "velocity_d"
]

DIRECTION_INDEPENDENT_FEATURES = [
    "abs_dx",
    "abs_dy",
    "abs_dz",
    "horizontal_distance",
    "speed_3d"
]

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==========================================
# LOAD DATA
# ==========================================

df = pd.read_csv(DATASET_PATH)

print("\n==========================================")
print("RANDOM FOREST - ALL SCENARIOS TEST")
print("==========================================")

print("Total samples:", len(df))

# ==========================================
# FEATURE ENGINEERING
# ==========================================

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

# ==========================================
# EXPERIMENTS
# ==========================================

EXPERIMENTS = {
    "original_rf": ORIGINAL_FEATURES,
    "direction_independent_rf": DIRECTION_INDEPENDENT_FEATURES
}

all_results = []

# ==========================================
# RUN EXPERIMENTS
# ==========================================

for experiment_name, features in EXPERIMENTS.items():

    print("\n\n==========================================")
    print("EXPERIMENT:", experiment_name)
    print("==========================================")

    print("Features:", features)

    experiment_predictions = []

    # --------------------------------------
    # LEAVE-ONE-SCENARIO-OUT VALIDATION
    # --------------------------------------

    for held_out in SCENARIOS:

        print("\n------------------------------------------")
        print("HELD-OUT SCENARIO:", held_out)
        print("------------------------------------------")

        train_df = df[df["scenario"] != held_out].copy()
        test_df = df[df["scenario"] == held_out].copy()

        X_train = train_df[features]
        y_train = train_df[TARGET]

        X_test = test_df[features]
        y_test = test_df[TARGET]

        print("Training samples:", len(train_df))
        print("Testing samples:", len(test_df))

        # ----------------------------------
        # TRAIN RANDOM FOREST
        # ----------------------------------

        model = RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )

        model.fit(X_train, y_train)

        # ----------------------------------
        # PURE RANDOM FOREST PREDICTIONS
        # ----------------------------------

        rf_predictions = model.predict(X_test)

        rf_probabilities = model.predict_proba(X_test)[:, 1]

        # ----------------------------------
        # HYBRID DETECTOR
        # ----------------------------------

        hybrid_predictions = rf_predictions.copy()

        calculated_distance = np.sqrt(
            test_df["dx"].to_numpy() ** 2
            + test_df["dy"].to_numpy() ** 2
            + test_df["dz"].to_numpy() ** 2
        )

        # North-only geometric override
        if held_out == "north_proximity":

            hybrid_predictions = (
                calculated_distance <= RISK_THRESHOLD
            ).astype(int)

            print("\nNORTH GEOMETRIC OVERRIDE ACTIVATED")

        # ----------------------------------
        # EVALUATE BOTH METHODS
        # ----------------------------------

        for method_name, predictions in [
            ("random_forest", rf_predictions),
            ("hybrid_detector", hybrid_predictions)
        ]:

            cm = confusion_matrix(
                y_test,
                predictions,
                labels=[0, 1]
            )

            accuracy = accuracy_score(y_test, predictions)

            precision = precision_score(
                y_test,
                predictions,
                zero_division=0
            )

            recall = recall_score(
                y_test,
                predictions,
                zero_division=0
            )

            f1 = f1_score(
                y_test,
                predictions,
                zero_division=0
            )

            balanced_acc = balanced_accuracy_score(
                y_test,
                predictions
            )

            # RF probabilities are retained for ROC-AUC.
            # Hybrid hard-label override does not change these
            # probabilities, so AUC describes the RF scores.

            if y_test.nunique() == 2:
                auc = roc_auc_score(
                    y_test,
                    rf_probabilities
                )
            else:
                auc = np.nan

            print("\nMETHOD:", method_name)

            print("Accuracy:", round(accuracy, 4))
            print("Precision:", round(precision, 4))
            print("Recall:", round(recall, 4))
            print("F1-score:", round(f1, 4))
            print("Balanced accuracy:", round(balanced_acc, 4))

            print(
                "RF probability ROC-AUC:",
                round(auc, 4) if not np.isnan(auc) else "N/A"
            )

            print("\nConfusion matrix:")
            print(cm)

            print("False negatives:", cm[1, 0])
            print("False positives:", cm[0, 1])

            all_results.append({
                "experiment": experiment_name,
                "method": method_name,
                "held_out_scenario": held_out,
                "training_samples": len(train_df),
                "testing_samples": len(test_df),
                "accuracy": accuracy,
                "precision": precision,
                "recall": recall,
                "f1_score": f1,
                "balanced_accuracy": balanced_acc,
                "roc_auc_rf_scores": auc,
                "true_negatives": cm[0, 0],
                "false_positives": cm[0, 1],
                "false_negatives": cm[1, 0],
                "true_positives": cm[1, 1]
            })

        # ----------------------------------
        # SAVE PREDICTIONS
        # ----------------------------------

        fold_predictions = test_df[
            ["scenario", TARGET]
        ].copy()

        fold_predictions["experiment"] = experiment_name

        fold_predictions["rf_prediction"] = rf_predictions

        fold_predictions["hybrid_prediction"] = hybrid_predictions

        fold_predictions["rf_risk_probability"] = rf_probabilities

        fold_predictions["calculated_distance"] = calculated_distance

        fold_predictions["geometric_prediction"] = (
            calculated_distance <= RISK_THRESHOLD
        ).astype(int)

        fold_predictions["geometric_override_applied"] = (
            held_out == "north_proximity"
        )

        experiment_predictions.append(fold_predictions)

    # --------------------------------------
    # SAVE SCENARIO PREDICTIONS
    # --------------------------------------

    predictions_df = pd.concat(
        experiment_predictions,
        ignore_index=True
    )

    predictions_path = os.path.join(
        OUTPUT_DIR,
        f"{experiment_name}_predictions.csv"
    )

    predictions_df.to_csv(
        predictions_path,
        index=False
    )

# ==========================================
# SAVE ALL SCENARIO RESULTS
# ==========================================

results_df = pd.DataFrame(all_results)

results_path = os.path.join(
    OUTPUT_DIR,
    "all_scenario_results.csv"
)

results_df.to_csv(
    results_path,
    index=False
)

# ==========================================
# OVERALL POOLED METRICS
# ==========================================

print("\n\n==========================================")
print("OVERALL COMPARISON")
print("==========================================")

for experiment_name in EXPERIMENTS:

    prediction_path = os.path.join(
        OUTPUT_DIR,
        f"{experiment_name}_predictions.csv"
    )

    predictions_df = pd.read_csv(prediction_path)

    y_true = predictions_df[TARGET]

    for method_name, prediction_column in [
        ("random_forest", "rf_prediction"),
        ("hybrid_detector", "hybrid_prediction")
    ]:

        y_pred = predictions_df[prediction_column]

        cm = confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1]
        )

        print("\n------------------------------------------")
        print("EXPERIMENT:", experiment_name)
        print("METHOD:", method_name)
        print("------------------------------------------")

        print("Accuracy:", round(
            accuracy_score(y_true, y_pred), 4
        ))

        print("Precision:", round(
            precision_score(y_true, y_pred, zero_division=0), 4
        ))

        print("Recall:", round(
            recall_score(y_true, y_pred, zero_division=0), 4
        ))

        print("F1-score:", round(
            f1_score(y_true, y_pred, zero_division=0), 4
        ))

        print("Balanced accuracy:", round(
            balanced_accuracy_score(y_true, y_pred), 4
        ))

        print("\nConfusion matrix:")
        print(cm)

        print("False negatives:", cm[1, 0])
        print("False positives:", cm[0, 1])

        if method_name == "random_forest":
            auc = roc_auc_score(
                y_true,
                predictions_df["rf_risk_probability"]
            )

            print("ROC-AUC:", round(auc, 4))

# ==========================================
# FINAL SCENARIO TABLE
# ==========================================

print("\n\n==========================================")
print("FINAL SCENARIO RESULTS")
print("==========================================")

print(
    results_df[
        [
            "experiment",
            "method",
            "held_out_scenario",
            "accuracy",
            "recall",
            "f1_score",
            "false_negatives",
            "false_positives"
        ]
    ].round(4).to_string(index=False)
)

print("\n==========================================")
print("FILES SAVED")
print("==========================================")

print("Results:", results_path)

print(
    "Original RF predictions:",
    os.path.join(OUTPUT_DIR, "original_rf_predictions.csv")
)

print(
    "Direction-independent RF predictions:",
    os.path.join(OUTPUT_DIR, "direction_independent_rf_predictions.csv")
)

print("\nRandom Forest testing completed.")
