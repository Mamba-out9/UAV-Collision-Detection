
import json
import socket
import time

from gz.transport13 import Node
from gz.msgs10.pose_v_pb2 import Pose_V


# Gazebo pose topic
TOPIC = "/world/default/pose/info"

# UDP destination
HOST = "127.0.0.1"
PORT = 5005

server = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
client_address = (HOST, PORT)

sample_count = 0


def callback(msg):
    global sample_count

    uav = None
    obstacle = None

    # Find the UAV and obstacle in Gazebo
    for pose in msg.pose:

        if pose.name == "x500_0":
            uav = pose

        elif pose.name == "box_obstacle":
            obstacle = pose

    # Wait until both models are available
    if uav is None or obstacle is None:
        return

    # UAV position
    ux = uav.position.x
    uy = uav.position.y
    uz = uav.position.z

    # Obstacle position
    ox = obstacle.position.x
    oy = obstacle.position.y
    oz = obstacle.position.z

    # Prepare position data
    data = {
        "timestamp": time.time(),

        "uav_x": ux,
        "uav_y": uy,
        "uav_z": uz,

        "obstacle_x": ox,
        "obstacle_y": oy,
        "obstacle_z": oz
    }

    # Send data to the live detector
    server.sendto(
        json.dumps(data).encode("utf-8"),
        client_address
    )

    sample_count += 1

    # Display status once per second
    if sample_count % 100 == 0:

        print(
            f"Gazebo receiver active | "
            f"Samples: {sample_count} | "
            f"UAV: ({ux:.2f}, {uy:.2f}, {uz:.2f}) | "
            f"Obstacle: ({ox:.2f}, {oy:.2f}, {oz:.2f})"
        )


# Create Gazebo subscriber
node = Node()

if not node.subscribe(Pose_V, TOPIC, callback):

    print("ERROR: Could not subscribe to Gazebo pose topic.")
    raise SystemExit(1)


print("======================================")
print("GAZEBO LIVE RECEIVER")
print("======================================")
print("Topic:", TOPIC)
print("UDP destination:", f"{HOST}:{PORT}")
print("Waiting for UAV and obstacle positions...")
print("======================================")


try:

    while True:
        time.sleep(1)

except KeyboardInterrupt:

    print("\nGazebo receiver stopped.")

finally:

    server.close()
