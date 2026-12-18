
import asyncio
from mavsdk import System
from mavsdk.offboard import VelocityNedYaw


async def main():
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

        await drone.action.set_takeoff_altitude(2.0)

        print("Arming...")
        await drone.action.arm()

        print("Taking off...")
        await drone.action.takeoff()
        await asyncio.sleep(7)

        async for attitude in drone.telemetry.attitude_euler():
            yaw = attitude.yaw_deg
            break

        print("Starting WEST movement test...")

        # Send initial setpoint before starting offboard mode
        await drone.offboard.set_velocity_ned(
            VelocityNedYaw(0.0, 0.0, 0.0, yaw)
        )

        await drone.offboard.start()
        offboard_started = True

        # Move west at 0.1 m/s for 1 second
        for _ in range(10):
            await drone.offboard.set_velocity_ned(
                VelocityNedYaw(0.0, -0.1, 0.0, yaw)
            )
            await asyncio.sleep(0.1)

        print("Movement complete. Hovering...")

        # Hover for 3 seconds
        for _ in range(30):
            await drone.offboard.set_velocity_ned(
                VelocityNedYaw(0.0, 0.0, 0.0, yaw)
            )
            await asyncio.sleep(0.1)

        print("Stopping offboard mode...")
        await drone.offboard.stop()
        offboard_started = False

        print("Landing...")
        await drone.action.land()
        await asyncio.sleep(7)

        print("Test finished successfully.")

    except Exception as error:
        print("ERROR:", error)

        if offboard_started:
            try:
                await drone.offboard.stop()
            except Exception as stop_error:
                print("Offboard stop error:", stop_error)

        print("Inspect the UAV in Gazebo before another test.")


if __name__ == "__main__":
    asyncio.run(main())
