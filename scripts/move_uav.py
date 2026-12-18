
import asyncio
from mavsdk import System


async def main():
    drone = System()

    try:
        # 1. Connect to PX4
        print("Connecting to PX4...")
        await drone.connect(system_address="udpin://0.0.0.0:14540")

        async for state in drone.core.connection_state():
            if state.is_connected:
                print("Connected to PX4!")
                break

        # 2. Wait for a valid local position estimate
        print("Waiting for local position...")
        async for health in drone.telemetry.health():
            if health.is_local_position_ok:
                print("Local position is OK.")
                break

        # 3. Set takeoff altitude and arm
        await drone.action.set_takeoff_altitude(1.5)

        print("Arming UAV...")
        await drone.action.arm()

        # 4. Take off
        print("Taking off...")
        await drone.action.takeoff()
        await asyncio.sleep(6)

        # 5. Send an initial Offboard setpoint
        print("Preparing Offboard mode...")
        await drone.offboard.set_velocity_ned(
            north_m_s=0.3,
            east_m_s=0.0,
            down_m_s=0.0,
            yaw_deg=0.0
        )

        await drone.offboard.start()
        print("Offboard mode started.")

        # 6. Move slowly for 2 seconds.
        # Continue sending setpoints at 10 Hz.
        print("Moving UAV...")
        for _ in range(20):
            await drone.offboard.set_velocity_ned(
                north_m_s=0.3,
                east_m_s=0.0,
                down_m_s=0.0,
                yaw_deg=0.0
            )
            await asyncio.sleep(0.1)

        # 7. Stop horizontal movement and hover
        print("Hovering...")
        for _ in range(30):
            await drone.offboard.set_velocity_ned(
                north_m_s=0.0,
                east_m_s=0.0,
                down_m_s=0.0,
                yaw_deg=0.0
            )
            await asyncio.sleep(0.1)

        print("Movement test completed.")

    finally:
        # 8. Stop Offboard and land
        try:
            await drone.offboard.stop()
        except Exception as error:
            print("Could not stop Offboard:", error)

        print("Landing...")
        try:
            await drone.action.land()
            await asyncio.sleep(6)
        except Exception as error:
            print("Landing command failed:", error)

        print("Test finished.")


if __name__ == "__main__":
    asyncio.run(main())
