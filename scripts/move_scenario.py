
import asyncio
import sys

from mavsdk import System
from mavsdk.offboard import VelocityNedYaw


# Horizontal velocity in m/s and duration in seconds.
# NED convention:
# North: positive north velocity
# South: negative north velocity
# East: positive east velocity
# West: negative east velocity

SPEED = 0.6

SCENARIOS = {
    "north": [
        (SPEED, 0.0, 5.0)
    ],

    "south": [
        (-SPEED, 0.0, 5.0)
    ],

    "east": [
        (0.0, SPEED, 5.0)
    ],

    "turn": [
        (SPEED, 0.0, 3.0),
        (0.0, SPEED, 3.0)
    ]
}


async def get_current_yaw(drone):
    async for attitude in drone.telemetry.attitude_euler():
        return attitude.yaw_deg


async def main():

    if len(sys.argv) < 2 or sys.argv[1] not in SCENARIOS:
        print("Choose a scenario: north, south, east, turn")
        return

    scenario = sys.argv[1]

    drone = System()
    offboard_started = False

    try:
        # 1. Connect to PX4
        print("Connecting to PX4...")

        await drone.connect(
            system_address="udpin://0.0.0.0:14540"
        )

        async for state in drone.core.connection_state():
            if state.is_connected:
                print("Connected to PX4.")
                break

        # 2. Wait for local position estimate
        print("Waiting for local position estimate...")

        async for health in drone.telemetry.health():
            if health.is_local_position_ok:
                print("Local position is OK.")
                break

        # 3. Set takeoff altitude
        await drone.action.set_takeoff_altitude(2.0)

        print("Arming...")
        await drone.action.arm()

        print("Taking off...")
        await drone.action.takeoff()

        await asyncio.sleep(7)

        # 4. Read current heading
        yaw = await get_current_yaw(drone)

        print(f"Current yaw: {yaw:.1f} degrees")

        # 5. Send initial zero-velocity setpoint
        await drone.offboard.set_velocity_ned(
            VelocityNedYaw(0.0, 0.0, 0.0, yaw)
        )

        # 6. Start Offboard mode
        print("Starting Offboard mode...")
        await drone.offboard.start()

        offboard_started = True

        print(f"Running scenario: {scenario}")

        # 7. Execute each movement segment
        for north, east, duration in SCENARIOS[scenario]:

            print(
                f"Moving: North={north:.2f} m/s, "
                f"East={east:.2f} m/s, "
                f"Duration={duration:.1f} seconds"
            )

            start_time = asyncio.get_running_loop().time()

            while (
                asyncio.get_running_loop().time() - start_time
                < duration
            ):

                await drone.offboard.set_velocity_ned(
                    VelocityNedYaw(
                        north,
                        east,
                        0.0,
                        yaw
                    )
                )

                await asyncio.sleep(0.1)

        # 8. Stop horizontal movement and hover
        print("Hovering...")

        for _ in range(30):
            await drone.offboard.set_velocity_ned(
                VelocityNedYaw(0.0, 0.0, 0.0, yaw)
            )
            await asyncio.sleep(0.1)

        # 9. Stop Offboard mode
        print("Stopping Offboard mode...")
        await drone.offboard.stop()

        offboard_started = False

        # 10. Land
        print("Landing...")
        await drone.action.land()

        await asyncio.sleep(7)

        print("Scenario completed successfully.")

    except Exception as error:
        print(f"ERROR: {error}")

    finally:

        if offboard_started:
            try:
                print("Stopping Offboard mode...")
                await drone.offboard.stop()
            except Exception as error:
                print(f"Could not stop Offboard: {error}")

        try:
            print("Checking landing...")
            await drone.action.land()
        except Exception as error:
            print(f"Landing command failed: {error}")


if __name__ == "__main__":
    asyncio.run(main())
