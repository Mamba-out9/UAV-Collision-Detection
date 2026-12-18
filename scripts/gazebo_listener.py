
import math
from datetime import datetime

from gz.transport13 import Node
from gz.msgs10.pose_v_pb2 import Pose_V


UAV_NAME = "x500_0"
OBSTACLE_NAME = "box_obstacle"

WORLD_NAME = "default"
TOPIC = f"/world/{WORLD_NAME}/pose/info"


def timestamp():
    return datetime.now().strftime("%H:%M:%S.%f")[:-3]


def pose_callback(msg):
    poses = {}

    for pose in msg.pose:
        if pose.name in (UAV_NAME, OBSTACLE_NAME):
            poses[pose.name] = (
                pose.position.x,
                pose.position.y,
                pose.position.z
            )

    if UAV_NAME not in poses or OBSTACLE_NAME not in poses:
        return

    ux, uy, uz = poses[UAV_NAME]
    ox, oy, oz = poses[OBSTACLE_NAME]

    dx = ox - ux
    dy = oy - uy
    dz = oz - uz

    distance = math.sqrt(dx**2 + dy**2 + dz**2)

    print("\n========== UAV COLLISION DATA ==========")
    print(f"TIME: {timestamp()}")
    print(f"UAV position: ({ux:.3f}, {uy:.3f}, {uz:.3f})")
    print(f"Obstacle position: ({ox:.3f}, {oy:.3f}, {oz:.3f})")
    print(f"dx: {dx:.3f} m")
    print(f"dy: {dy:.3f} m")
    print(f"dz: {dz:.3f} m")
    print(f"DISTANCE: {distance:.3f} m")
    print("========================================")


def main():
    node = Node()

    print("Starting Gazebo UAV listener...")
    print(f"Listening to: {TOPIC}")
    print(f"UAV: {UAV_NAME}")
    print(f"Obstacle: {OBSTACLE_NAME}")
    print("Press Ctrl+C to stop.\n")

    if not node.subscribe(Pose_V, TOPIC, pose_callback):
        print("ERROR: Could not subscribe to Gazebo topic.")
        return

    try:
        while True:
            import time
            time.sleep(0.1)

    except KeyboardInterrupt:
        print("\nGazebo listener stopped.")


if __name__ == "__main__":
    main()
