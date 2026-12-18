
import csv
import sys
import time
from pathlib import Path

from gz.transport13 import Node
from gz.msgs10.pose_v_pb2 import Pose_V


# ==========================================
# 1. SCENARIO CONFIGURATION
# ==========================================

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

if len(sys.argv) != 2:
    print("Usage: python gazebo_recorder.py <scenario>")
    print("Available scenarios:", SCENARIOS)
    sys.exit(1)

SCENARIO = sys.argv[1]

if SCENARIO not in SCENARIOS:
    raise ValueError(f"Unknown scenario: {SCENARIO}")

TOPIC = "/world/default/pose/info"

OUTPUT_DIR = Path("data/experiments") / SCENARIO
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "gazebo_positions.csv"


# ==========================================
# 2. CSV CONFIGURATION
# ==========================================

file = open(OUTPUT_FILE, "w", newline="")

writer = csv.writer(file)

writer.writerow([
    "timestamp_unix",
    "timestamp",
    "gazebo_x",
    "gazebo_y",
    "gazebo_z",
    "obstacle_x",
    "obstacle_y",
    "obstacle_z",
    "obstacle_distance"
])

sample_count = 0


# ==========================================
# 3. GAZEBO CALLBACK
# ==========================================

def callback(msg):

    global sample_count

    uav = None
    obstacle = None

    for pose in msg.pose:

        if pose.name == "x500_0":
            uav = pose

        elif pose.name == "box_obstacle":
            obstacle = pose

    if uav is None or obstacle is None:
        return

    ux = uav.position.x
    uy = uav.position.y
    uz = uav.position.z

    ox = obstacle.position.x
    oy = obstacle.position.y
    oz = obstacle.position.z

    dx = ux - ox
    dy = uy - oy
    dz = uz - oz

    distance = (dx**2 + dy**2 + dz**2)**0.5

    timestamp_unix = time.time()
    timestamp = time.strftime(
        "%Y-%m-%d %H:%M:%S",
        time.localtime(timestamp_unix)
    )

    writer.writerow([
        timestamp_unix,
        timestamp,
        ux,
        uy,
        uz,
        ox,
        oy,
        oz,
        distance
    ])

    file.flush()

    sample_count += 1


# ==========================================
# 4. START RECORDER
# ==========================================

node = Node()

print("======================================")
print("GAZEBO POSITION RECORDER")
print("======================================")

print("Scenario:", SCENARIO)
print("Topic:", TOPIC)
print("Output directory:", OUTPUT_DIR)
print("Output file:", OUTPUT_FILE)

print("======================================")

if not node.subscribe(Pose_V, TOPIC, callback):

    print("ERROR: Could not subscribe to Gazebo topic.")
    file.close()
    sys.exit(1)

else:

    print("Gazebo recorder running.")
    print("Press Ctrl+C to stop.")

    try:

        while True:
            time.sleep(1)

    except KeyboardInterrupt:

        print("\nStopping recorder...")

    finally:

        file.close()

        print("\n======================================")
        print("RECORDING FINISHED")
        print("======================================")

        print("Scenario:", SCENARIO)
        print("Total samples:", sample_count)
        print("CSV saved:", OUTPUT_FILE)

        print("======================================")
