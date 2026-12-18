#!/usr/bin/env python3

import csv
import json
import math
import socket
import time
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_DIR / "models" / "direction_invariant_rf.joblib"

OUTPUT_DIR = PROJECT_DIR / "data" / "live_experiments"

UDP_IP = "127.0.0.1"
UDP_PORT = 5005

DISPLAY_INTERVAL = 1.0


# ============================================================
# LOAD RANDOM FOREST
# ============================================================

print("=" * 60)
print("UAV LIVE COLLISION DETECTOR")
print("=" * 60)

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

model_data = joblib.load(MODEL_PATH)

model = model_data["model"]
FEATURES = model_data["features"]

RISK_DISTANCE = float(model_data["threshold"])
DECISION_THRESHOLD = float(model_data["decision_threshold"])

if FEATURES != ["center_distance"]:
    raise ValueError(
        f"Unexpected model features: {FEATURES}"
    )

if not hasattr(model, "predict_proba"):
    raise TypeError("Loaded Random Forest has no predict_proba method.")

classes = list(model.classes_)

if 1 not in classes:
    raise ValueError(
        f"Risk class 1 is missing. Model classes: {classes}"
    )

RISK_CLASS_INDEX = classes.index(1)

print("Model:", model_data.get("model_type"))
print("Features:", FEATURES)
print("Estimators:", model_data.get("n_estimators"))
print("Risk distance:", RISK_DISTANCE, "m")
print("Decision threshold:", DECISION_THRESHOLD)


# ============================================================
# OUTPUT CSV
# ============================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

run_time = datetime.now().strftime("%Y%m%d_%H%M%S")

OUTPUT_FILE = OUTPUT_DIR / f"live_detection_{run_time}.csv"

CSV_COLUMNS = [
    "timestamp",
    "uav_x",
    "uav_y",
    "uav_z",
    "obstacle_x",
    "obstacle_y",
    "obstacle_z",
    "dx",
    "dy",
    "dz",
    "horizontal_distance",
    "center_distance",
    "rf_prediction",
    "rf_probability",
    "geometric_reference"
]


# ============================================================
# DISTANCE CALCULATION
# ============================================================

def calculate_measurements(data):

    required_fields = [
        "uav_x",
        "uav_y",
        "uav_z",
        "obstacle_x",
        "obstacle_y",
        "obstacle_z"
    ]

    for field in required_fields:
        if field not in data:
            raise ValueError(f"Missing telemetry field: {field}")

    ux = float(data["uav_x"])
    uy = float(data["uav_y"])
    uz = float(data["uav_z"])

    ox = float(data["obstacle_x"])
    oy = float(data["obstacle_y"])
    oz = float(data["obstacle_z"])

    values = [ux, uy, uz, ox, oy, oz]

    if not all(math.isfinite(v) for v in values):
        raise ValueError("Non-finite position received.")

    dx = ox - ux
    dy = oy - uy
    dz = oz - uz

    horizontal_distance = math.sqrt(dx**2 + dy**2)

    center_distance = math.sqrt(
        dx**2 + dy**2 + dz**2
    )

    return {
        "uav_x": ux,
        "uav_y": uy,
        "uav_z": uz,
        "obstacle_x": ox,
        "obstacle_y": oy,
        "obstacle_z": oz,
        "dx": dx,
        "dy": dy,
        "dz": dz,
        "horizontal_distance": horizontal_distance,
        "center_distance": center_distance
    }


# ============================================================
# RANDOM FOREST INFERENCE
# ============================================================

def predict_collision(center_distance):

    features = pd.DataFrame(
        [[center_distance]],
        columns=FEATURES
    )

    probabilities = model.predict_proba(features)[0]

    risk_probability = float(
        probabilities[RISK_CLASS_INDEX]
    )

    prediction = int(
        risk_probability >= DECISION_THRESHOLD
    )

    return prediction, risk_probability


# ============================================================
# MAIN LIVE DETECTOR
# ============================================================

def main():

    sample_count = 0
    last_display_time = 0.0

    print("\nOpening UDP receiver...")
    print(f"Listening on {UDP_IP}:{UDP_PORT}")

    udp_socket = socket.socket(
        socket.AF_INET,
        socket.SOCK_DGRAM
    )

    udp_socket.setsockopt(
        socket.SOL_SOCKET,
        socket.SO_REUSEADDR,
        1
    )

    udp_socket.bind((UDP_IP, UDP_PORT))

    print("\nWaiting for Gazebo telemetry...")
    print("Press CTRL+C to stop.")
    print("=" * 60)

    try:

        with open(
            OUTPUT_FILE,
            "w",
            newline="",
            buffering=1
        ) as csv_file:

            writer = csv.DictWriter(
                csv_file,
                fieldnames=CSV_COLUMNS
            )

            writer.writeheader()

            while True:

                packet, sender = udp_socket.recvfrom(65535)

                try:

                    data = json.loads(
                        packet.decode("utf-8")
                    )

                    measurements = calculate_measurements(data)

                    distance = measurements["center_distance"]

                    # ONE RANDOM FOREST
                    prediction, probability = predict_collision(
                        distance
                    )

                    # Independent geometric reference
                    geometric_prediction = int(
                        distance <= RISK_DISTANCE
                    )

                    label = "RISK" if prediction else "SAFE"

                    timestamp = float(
                        data.get("timestamp", time.time())
                    )

                    timestamp_text = datetime.fromtimestamp(
                        timestamp
                    ).astimezone().isoformat(
                        timespec="milliseconds"
                    )

                    # CSV RECORD
                    row = {
                        "timestamp": timestamp_text,
                        **measurements,
                        "rf_prediction": prediction,
                        "rf_probability": probability,
                        "geometric_reference": geometric_prediction
                    }

                    writer.writerow(row)

                    sample_count += 1

                    # DISPLAY ONCE PER SECOND
                    current_time = time.monotonic()

                    if (
                        current_time - last_display_time
                        >= DISPLAY_INTERVAL
                    ):

                        print("\n" + "-" * 55)

                        print(f"SAMPLE: {sample_count}")

                        print(
                            f"Distance: {distance:.3f} m | "
                            f"Horizontal: "
                            f"{measurements['horizontal_distance']:.3f} m"
                        )

                        print(
                            f"UAV: "
                            f"({measurements['uav_x']:.3f}, "
                            f"{measurements['uav_y']:.3f}, "
                            f"{measurements['uav_z']:.3f})"
                        )

                        print(
                            f"Obstacle: "
                            f"({measurements['obstacle_x']:.3f}, "
                            f"{measurements['obstacle_y']:.3f}, "
                            f"{measurements['obstacle_z']:.3f})"
                        )

                        print(
                            f"RANDOM FOREST: {label} | "
                            f"Probability: {probability:.3f}"
                        )

                        print(
                            f"GEOMETRIC REFERENCE: "
                            f"{'RISK' if geometric_prediction else 'SAFE'} "
                            f"| Threshold: {RISK_DISTANCE:.2f} m"
                        )

                        print(
                            f"CSV samples saved: {sample_count}"
                        )

                        last_display_time = current_time

                except (
                    json.JSONDecodeError,
                    UnicodeDecodeError,
                    ValueError,
                    TypeError,
                    KeyError
                ) as error:

                    print("Invalid telemetry packet:", error)

    except KeyboardInterrupt:

        print("\n\nLive detection stopped.")

    finally:

        udp_socket.close()

        print("Total samples:", sample_count)
        print("Experiment file:", OUTPUT_FILE)
        print("=" * 60)


if __name__ == "__main__":
    main()

