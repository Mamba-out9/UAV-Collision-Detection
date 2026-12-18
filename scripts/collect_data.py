import sys
import csv
import math
import re
import subprocess
import time
from pathlib import Path
from datetime import datetime

TOPIC = "/world/default/pose/info"

UAV_NAME = "x500_0"
OBSTACLE_NAME = "box_obstacle"

SCENARIO_ID = sys.argv[1] if len(sys.argv) > 1 else "scenario_01"
SAMPLE_INTERVAL = 0.1  # 10 samples per second

OUTPUT_FILE = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("data/trajectory_01.csv")

positions = {}
previous_relative_position = None
previous_sample_time = None
start_time = time.monotonic()
last_sample_time = 0.0

FIELDS = [
    "timestamp",
    "elapsed_s",
    "scenario_id",
    "dx", "dy", "dz",
    "distance",
    "dvx", "dvy", "dvz"
]

def extract_position(pose_text):
    name_match = re.search(r'name:\s*"([^"]+)"', pose_text)

    if not name_match:
        return None, None

    name = name_match.group(1)

    if name not in {UAV_NAME, OBSTACLE_NAME}:
        return None, None

    position_match = re.search(
        r'position\s*\{([^}]*)\}',
        pose_text,
        re.DOTALL
    )

    if not position_match:
        return None, None

    position_text = position_match.group(1)

    def get_coordinate(axis):
        match = re.search(
            rf'{axis}:\s*([-+0-9.eE]+)',
            position_text
        )
        return float(match.group(1)) if match else 0.0

    return name, {
        "x": get_coordinate("x"),
        "y": get_coordinate("y"),
        "z": get_coordinate("z")
    }

def save_sample(writer):
    global previous_relative_position
    global previous_sample_time
    global last_sample_time

    if UAV_NAME not in positions or OBSTACLE_NAME not in positions:
        return

    now = time.monotonic()

    if now - last_sample_time < SAMPLE_INTERVAL:
        return

    uav = positions[UAV_NAME]
    obstacle = positions[OBSTACLE_NAME]

    dx = obstacle["x"] - uav["x"]
    dy = obstacle["y"] - uav["y"]
    dz = obstacle["z"] - uav["z"]

    distance = math.sqrt(dx**2 + dy**2 + dz**2)

    if previous_relative_position is None:
        dvx = dvy = dvz = 0.0
    else:
        dt = now - previous_sample_time

        dvx = (dx - previous_relative_position["x"]) / dt
        dvy = (dy - previous_relative_position["y"]) / dt
        dvz = (dz - previous_relative_position["z"]) / dt

    elapsed = now - start_time

    writer.writerow({
        "timestamp": datetime.now().isoformat(timespec="milliseconds"),
        "elapsed_s": round(elapsed, 3),
        "scenario_id": SCENARIO_ID,
        "dx": round(dx, 4),
        "dy": round(dy, 4),
        "dz": round(dz, 4),
        "distance": round(distance, 4),
        "dvx": round(dvx, 4),
        "dvy": round(dvy, 4),
        "dvz": round(dvz, 4)
    })

    previous_relative_position = {
        "x": dx,
        "y": dy,
        "z": dz
    }

    previous_sample_time = now
    last_sample_time = now

    print(
        f"Time: {elapsed:6.1f}s | "
        f"Distance: {distance:6.3f} m | "
        f"Relative velocity: "
        f"({dvx:.2f}, {dvy:.2f}, {dvz:.2f}) m/s"
    )

def main():
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    print("Starting Gazebo data collection...")
    print("Topic:", TOPIC)
    print("Output:", OUTPUT_FILE)
    print("Scenario:", SCENARIO_ID)
    print("Sampling target: 10 Hz")
    print("Press Ctrl+C to stop.\n")

    command = ["gz", "topic", "-e", "-t", TOPIC]

    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1
    )

    collecting = False
    brace_count = 0
    pose_buffer = ""

    try:
        with OUTPUT_FILE.open("w", newline="") as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=FIELDS)
            writer.writeheader()

            for line in process.stdout:
                if not collecting:
                    if "pose {" in line:
                        collecting = True
                        pose_buffer = line
                        brace_count = line.count("{") - line.count("}")
                else:
                    pose_buffer += line
                    brace_count += line.count("{") - line.count("}")

                if collecting and brace_count == 0:
                    name, position = extract_position(pose_buffer)

                    if name and position:
                        positions[name] = position

                        if name == UAV_NAME:
                            save_sample(writer)
                            csvfile.flush()

                    collecting = False
                    pose_buffer = ""

    except KeyboardInterrupt:
        print("\nStopping data collection...")

    finally:
        process.terminate()
        process.wait()

    print("\nData collection stopped.")
    print("CSV saved to:", OUTPUT_FILE)

if __name__ == "__main__":
    main()
