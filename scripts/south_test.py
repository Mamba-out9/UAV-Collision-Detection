
import asyncio
import csv
import math
import os
import time
from datetime import datetime

from mavsdk import System
from mavsdk.offboard import VelocityNedYaw


# ---------------- CONFIGURATION ----------------

TAKEOFF_ALTITUDE = 2.0

MOVEMENT_SPEED = -0.10
MOVEMENT_DURATION = 3.0

SETPOINT_RATE = 20
SETPOINT_INTERVAL = 1.0 / SETPOINT_RATE

RETURN_SPEED_LIMIT = 0.15
RETURN_TIMEOUT = 20.0

MAX_DISPLACEMENT = 0.80

OUTPUT_FILE = os.path.expanduser(
    "~/uav_collision_project/data/mavsdk_south_positions.csv"
)


# ---------------- TIMESTAMP ----------------

def timestamp():
    return datetime.now().strftime("%H:%M:%S.%f")[:-3]


# ---------------- CSV RECORDING ----------------

def record_sample(writer, pv, phase):

    unix_time = time.time()

    readable_time = datetime.fromtimestamp(
        unix_time
    ).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]

    p = pv.position
    v = pv.velocity

    writer.writerow([
        f"{unix_time:.6f}",
        readable_time,
        f"{p.north_m:.5f}",
        f"{p.east_m:.5f}",
        f"{p.down_m:.5f}",
        f"{v.north_m_s:.5f}",
        f"{v.east_m_s:.5f}",
        f"{v.down_m_s:.5f}",
        phase
    ])


# ---------------- UTILITIES ----------------

def clamp(value, minimum, maximum):
    return max(minimum, min(maximum, value))


# ---------------- CONTINUOUS SETPOINTS ----------------

async def send_setpoints(drone, stop_event, command, yaw):

    while not stop_event.is_set():

        await drone.offboard.set_velocity_ned(
            VelocityNedYaw(
                command["north"],
                command["east"],
                command["down"],
                yaw
            )
        )

        await asyncio.sleep(SETPOINT_INTERVAL)


# ---------------- MOVEMENT PHASE ----------------

async def run_phase(
    drone,
    position_stream,
    writer,
    north,
    east,
    down,
    yaw,
    duration,
    phase_name
):

    print(f"\n{phase_name}")

    command = {
        "north": north,
        "east": east,
        "down": down
    }

    stop_event = asyncio.Event()

    control_task = asyncio.create_task(
        send_setpoints(drone, stop_event, command, yaw)
    )

    start_time = time.monotonic()
    last_position = None

    try:

        while time.monotonic() - start_time < duration:

            pv = await asyncio.wait_for(
                position_stream.__anext__(),
                timeout=2.0
            )

            last_position = pv.position

            record_sample(
                writer,
                pv,
                phase_name
            )

            print(
                f"TIME: {timestamp()} | "
                f"N={pv.position.north_m:.3f}, "
                f"E={pv.position.east_m:.3f}, "
                f"D={pv.position.down_m:.3f}"
            )

    finally:

        stop_event.set()
        await control_task

        await drone.offboard.set_velocity_ned(
            VelocityNedYaw(0.0, 0.0, 0.0, yaw)
        )

    return last_position


# ---------------- RETURN TO START ----------------

async def return_home(
    drone,
    position_stream,
    writer,
    home,
    yaw
):

    print("\nRETURNING TO STARTING POSITION")

    command = {
        "north": 0.0,
        "east": 0.0,
        "down": 0.0
    }

    stop_event = asyncio.Event()

    control_task = asyncio.create_task(
        send_setpoints(drone, stop_event, command, yaw)
    )

    start_time = time.monotonic()
    stable_count = 0
    sample_count = 0

    try:

        while time.monotonic() - start_time < RETURN_TIMEOUT:

            pv = await asyncio.wait_for(
                position_stream.__anext__(),
                timeout=2.0
            )

            current = pv.position

            record_sample(
                writer,
                pv,
                "RETURN"
            )

            error_n = home.north_m - current.north_m
            error_e = home.east_m - current.east_m
            error_d = home.down_m - current.down_m

            horizontal_error = math.sqrt(
                error_n ** 2 + error_e ** 2
            )

            vertical_error = abs(error_d)

            if horizontal_error > MAX_DISPLACEMENT:
                raise RuntimeError(
                    "Safety limit exceeded during return."
                )

            if (
                horizontal_error < 0.10
                and vertical_error < 0.15
            ):
                stable_count += 1
            else:
                stable_count = 0

            if stable_count >= 5:

                print("Starting position reached.")

                command["north"] = 0.0
                command["east"] = 0.0
                command["down"] = 0.0

                return True

            command["north"] = clamp(
                0.6 * error_n,
                -RETURN_SPEED_LIMIT,
                RETURN_SPEED_LIMIT
            )

            command["east"] = clamp(
                0.6 * error_e,
                -RETURN_SPEED_LIMIT,
                RETURN_SPEED_LIMIT
            )

            command["down"] = clamp(
                -0.5 * (current.down_m - home.down_m),
                -0.10,
                0.10
            )

            sample_count += 1

            if sample_count % 5 == 0:

                print(
                    f"RETURN | "
                    f"N={current.north_m:.3f}, "
                    f"E={current.east_m:.3f}, "
                    f"D={current.down_m:.3f} | "
                    f"Horizontal error={horizontal_error:.3f} m"
                )

        print("WARNING: Return timeout reached.")
        return False

    finally:

        stop_event.set()
        await control_task

        await drone.offboard.set_velocity_ned(
            VelocityNedYaw(0.0, 0.0, 0.0, yaw)
        )


# ---------------- MAIN PROGRAM ----------------

async def main():

    os.makedirs(
        os.path.dirname(OUTPUT_FILE),
        exist_ok=True
    )

    csv_file = open(
        OUTPUT_FILE,
        "w",
        newline="",
        buffering=1
    )

    writer = csv.writer(csv_file)

    writer.writerow([
        "timestamp_unix",
        "timestamp",
        "north",
        "east",
        "down",
        "velocity_n",
        "velocity_e",
        "velocity_d",
        "movement_phase"
    ])

    drone = System()
    offboard_started = False

    try:

        print("Connecting to PX4...")

        await drone.connect(
            system_address="udpin://0.0.0.0:14540"
        )

        async for state in drone.core.connection_state():

            if state.is_connected:
                print("Connected to PX4")
                break

        print("Waiting for local position...")

        async for health in drone.telemetry.health():

            if health.is_local_position_ok:
                print("Local position ready")
                break

        # TAKEOFF

        print("\nSetting takeoff altitude...")

        await drone.action.set_takeoff_altitude(
            TAKEOFF_ALTITUDE
        )

        print("Arming...")
        await drone.action.arm()

        print("Taking off...")
        await drone.action.takeoff()

        await asyncio.sleep(8)

        # READ YAW

        async for attitude in drone.telemetry.attitude_euler():
            yaw = attitude.yaw_deg
            break

        print(f"Current yaw: {yaw:.2f} degrees")

        # POSITION STREAM

        position_stream = (
            drone.telemetry.position_velocity_ned()
        )

        initial = await asyncio.wait_for(
            position_stream.__anext__(),
            timeout=3.0
        )

        print(
            "\nInitial position: "
            f"N={initial.position.north_m:.3f}, "
            f"E={initial.position.east_m:.3f}, "
            f"D={initial.position.down_m:.3f}"
        )

        # START OFFBOARD

        await drone.offboard.set_velocity_ned(
            VelocityNedYaw(0.0, 0.0, 0.0, yaw)
        )

        await drone.offboard.start()
        offboard_started = True

        # HOVER BASELINE

        last_position = await run_phase(
            drone,
            position_stream,
            writer,
            0.0, 0.0, 0.0,
            yaw,
            3.0,
            "HOVER"
        )

        if last_position is None:
            raise RuntimeError("No position data received.")

        home = last_position

        print(
            "\nRECORDED HOME POSITION: "
            f"N={home.north_m:.3f}, "
            f"E={home.east_m:.3f}, "
            f"D={home.down_m:.3f}"
        )

        # MOVEMENT TEST

        print(
            "\nSOUTH TEST: "
            f"North velocity={MOVEMENT_SPEED:.2f} m/s"
        )

        await run_phase(
            drone,
            position_stream,
            writer,
            MOVEMENT_SPEED,
            0.0,
	    0.0,
            yaw,
            MOVEMENT_DURATION,
            "MOVEMENT"
        )

        # HOVER AFTER MOVEMENT

        await run_phase(
            drone,
            position_stream,
            writer,
            0.0, 0.0, 0.0,
            yaw,
            2.0,
            "HOVER"
        )

        # RETURN HOME

        returned = await return_home(
            drone,
            position_stream,
            writer,
            home,
            yaw
        )

        if returned:
            print("Return procedure completed.")
        else:
            print(
                "Return was not confirmed. "
                "Landing at current position."
            )

        # LANDING

        print("\nStopping Offboard...")

        await drone.offboard.stop()
        offboard_started = False

        print("Landing...")

        await drone.action.land()

        await asyncio.sleep(10)

        print("\nTest finished.")

    except Exception as error:

        print("\nERROR:", error)

        if offboard_started:

            try:

                await drone.offboard.set_velocity_ned(
                    VelocityNedYaw(0.0, 0.0, 0.0, 0.0)
                )

                await asyncio.sleep(1)

                await drone.offboard.stop()
                offboard_started = False

            except Exception as stop_error:
                print("Offboard stop error:", stop_error)

        try:
            await drone.action.land()
            print("Landing command sent.")

        except Exception as land_error:
            print("Landing command error:", land_error)

    finally:

        csv_file.close()

        print("\nMAVSDK CSV saved:")
        print(OUTPUT_FILE)


if __name__ == "__main__":
    asyncio.run(main())
