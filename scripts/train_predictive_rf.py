import os
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, balanced_accuracy_score,
    roc_auc_score, confusion_matrix
)

DATA_PATH = "data/combined_uav_collision_dataset.csv"
MODEL_PATH = "models/predictive_collision_rf.joblib"
OUTPUT_DIR = "data/predictive_validation"

PREDICTION_HORIZON = 2.0
RISK_DISTANCE = 1.5
MAX_GAP = 0.10
THRESHOLD = 0.5

BASELINE_FEATURES = ["center_distance"]

PREDICTIVE_FEATURES = [
    "center_distance",
    "closing_speed",
    "relative_speed",
    "predicted_closest_distance",
    "predicted_distance_2s",
    "time_to_closest_approach"
]

TEST_SCENARIOS = [
    "east_proximity",
    "west_proximity",
    "north_proximity",
    "south_proximity"
]


def create_model():
    return RandomForestClassifier(
        n_estimators=500,
        max_depth=8,
        min_samples_leaf=4,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    )


def prepare_dataset():
    df = pd.read_csv(DATA_PATH)
    df = df.sort_values(
        ["scenario", "timestamp_unix"]
    ).reset_index(drop=True)

    records = []

    for scenario, group in df.groupby("scenario"):
        group = group.sort_values(
            "timestamp_unix"
        ).reset_index(drop=True)

        t = group["timestamp_unix"].to_numpy(float)
        r = group[["dx", "dy", "dz"]].to_numpy(float)

        # Relative position: UAV -> stationary obstacle.
        # Relative velocity: obstacle velocity - UAV velocity.
        vrel = np.column_stack([
            -group["velocity_e"].to_numpy(float),
            -group["velocity_n"].to_numpy(float),
             group["velocity_d"].to_numpy(float)
        ])

        distance = np.linalg.norm(r, axis=1)
        relative_speed = np.linalg.norm(vrel, axis=1)

        closing_speed = (
            -np.sum(r * vrel, axis=1)
            / np.maximum(distance, 1e-8)
        )

        velocity_squared = np.sum(vrel**2, axis=1)

        t_cpa_raw = np.divide(
            -np.sum(r * vrel, axis=1),
            velocity_squared,
            out=np.zeros(len(group)),
            where=velocity_squared > 1e-8
        )

        t_cpa = np.clip(
            t_cpa_raw, 0, PREDICTION_HORIZON
        )

        predicted_closest = np.linalg.norm(
            r + vrel * t_cpa[:, None], axis=1
        )

        predicted_2s = np.linalg.norm(
            r + vrel * PREDICTION_HORIZON, axis=1
        )

        segment_ids = np.zeros(len(group), dtype=int)

        if len(t) > 1:
            segment_ids[1:] = np.cumsum(
                np.diff(t) > MAX_GAP
            )

        count = 0

        for segment_id in np.unique(segment_ids):
            indices = np.where(
                segment_ids == segment_id
            )[0]

            st = t[indices]
            sd = distance[indices]

            for j, original_idx in enumerate(indices):

                if distance[original_idx] <= RISK_DISTANCE:
                    continue

                target_time = st[j] + PREDICTION_HORIZON

                if st[-1] < target_time:
                    continue

                end = np.searchsorted(
                    st, target_time, side="right"
                )

                future_min = np.min(sd[j:end])
                label = int(future_min <= RISK_DISTANCE)

                records.append({
                    "scenario": scenario,
                    "timestamp_unix": t[original_idx],
                    "center_distance": distance[original_idx],
                    "closing_speed": closing_speed[original_idx],
                    "relative_speed": relative_speed[original_idx],
                    "predicted_closest_distance":
                        predicted_closest[original_idx],
                    "predicted_distance_2s":
                        predicted_2s[original_idx],
                    "time_to_closest_approach":
                        t_cpa[original_idx],
                    "future_min_distance": future_min,
                    "future_risk": label
                })

                count += 1

        print(f"{scenario}: {count} samples")

    data = pd.DataFrame(records)

    if data.empty:
        raise RuntimeError("No usable predictive samples.")

    if data[PREDICTIVE_FEATURES].isna().any().any():
        raise RuntimeError("Missing model features.")

    print("\n========== DATASET ==========")
    print("Total:", len(data))
    print("Labels:", data.future_risk.value_counts().to_dict())
    print("\nScenario label distribution:")
    print(pd.crosstab(data.scenario, data.future_risk))

    return data


def metrics(y, pred, prob):
    result = {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "balanced_accuracy": (
            balanced_accuracy_score(y, pred)
            if len(np.unique(y)) == 2 else np.nan
        ),
        "roc_auc": (
            roc_auc_score(y, prob)
            if len(np.unique(y)) == 2 else np.nan
        )
    }

    return result


def print_metrics(name, y, pred, prob):
    m = metrics(y, pred, prob)

    print(f"\n{name}")
    for key, value in m.items():
        print(f"{key:22s}: {value:.4f}" if pd.notna(value)
              else f"{key:22s}: N/A (one class only)")

    print("Confusion matrix:")
    print(confusion_matrix(y, pred, labels=[0, 1]))

    return m


def validate(data):
    oof = data.copy()

    for col in [
        "baseline_probability", "baseline_prediction",
        "predictive_probability", "predictive_prediction"
    ]:
        oof[col] = np.nan

    for held_out in TEST_SCENARIOS:
        train = data[data.scenario != held_out].copy()
        test = data[data.scenario == held_out].copy()

        if test.empty:
            print(f"\nSkipping missing scenario: {held_out}")
            continue

        y_train = train.future_risk.astype(int)
        y_test = test.future_risk.astype(int)

        if y_train.nunique() < 2:
            raise RuntimeError(
                f"Training fold lacks both classes: {held_out}"
            )

        print(f"\n{'='*55}")
        print("HELD-OUT:", held_out)
        print("Train:", len(train), y_train.value_counts().to_dict())
        print("Test:", len(test), y_test.value_counts().to_dict())

        baseline = create_model()
        baseline.fit(train[BASELINE_FEATURES], y_train)

        bp = baseline.predict_proba(
            test[BASELINE_FEATURES]
        )[:, 1]
        bpred = (bp >= THRESHOLD).astype(int)

        predictive = create_model()
        predictive.fit(train[PREDICTIVE_FEATURES], y_train)

        pp = predictive.predict_proba(
            test[PREDICTIVE_FEATURES]
        )[:, 1]
        ppred = (pp >= THRESHOLD).astype(int)

        oof.loc[test.index, "baseline_probability"] = bp
        oof.loc[test.index, "baseline_prediction"] = bpred
        oof.loc[test.index, "predictive_probability"] = pp
        oof.loc[test.index, "predictive_prediction"] = ppred

        print_metrics("BASELINE", y_test, bpred, bp)
        print_metrics("PREDICTIVE", y_test, ppred, pp)

    evaluated = oof.dropna(
        subset=["baseline_prediction", "predictive_prediction"]
    ).copy()

    if evaluated.empty:
        raise RuntimeError("No out-of-fold predictions produced.")

    y = evaluated.future_risk.astype(int)

    print("\n========== POOLED OUT-OF-FOLD RESULTS ==========")

    bm = print_metrics(
        "BASELINE DISTANCE-ONLY RF",
        y,
        evaluated.baseline_prediction.astype(int),
        evaluated.baseline_probability
    )

    pm = print_metrics(
        "PREDICTIVE POSITION + MOTION RF",
        y,
        evaluated.predictive_prediction.astype(int),
        evaluated.predictive_probability
    )

    print("\n========== COMPARISON ==========")

    for key in bm:
        if pd.notna(bm[key]) and pd.notna(pm[key]):
            print(
                f"{key}: baseline={bm[key]:.4f}, "
                f"predictive={pm[key]:.4f}, "
                f"difference={pm[key]-bm[key]:+.4f}"
            )

    return oof, evaluated


def train_final(data):
    model = create_model()

    model.fit(
        data[PREDICTIVE_FEATURES],
        data.future_risk.astype(int)
    )

    importance = pd.DataFrame({
        "feature": PREDICTIVE_FEATURES,
        "importance": model.feature_importances_
    }).sort_values("importance", ascending=False)

    print("\n========== FEATURE IMPORTANCE ==========")
    print(importance.to_string(index=False))

    package = {
        "model": model,
        "features": PREDICTIVE_FEATURES,
        "target": "future_risk",
        "model_type": "predictive_random_forest",
        "risk_distance": RISK_DISTANCE,
        "prediction_horizon": PREDICTION_HORIZON,
        "max_gap": MAX_GAP,
        "decision_threshold": THRESHOLD,
        "training_samples": len(data),
        "feature_importance": importance.to_dict("records")
    }

    os.makedirs("models", exist_ok=True)
    joblib.dump(package, MODEL_PATH)

    print("\nSaved:", MODEL_PATH)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    data = prepare_dataset()
    oof, evaluated = validate(data)

    oof.to_csv(
        os.path.join(OUTPUT_DIR, "predictive_rf_oof_predictions.csv"),
        index=False
    )

    train_final(data)

    print("\n========== COMPLETE ==========")
    print("Evaluated samples:", len(evaluated))
    print("Prediction horizon:", PREDICTION_HORIZON, "seconds")


if __name__ == "__main__":
    main()
