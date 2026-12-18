
import asyncio
from mavsdk import System


async def main():
    drone = System()

    print("Connecting to PX4...")
    await drone.connect(system_address="udpin://0.0.0.0:14540")

    async for state in drone.core.connection_state():
        if state.is_connected:
            print("PX4 connected.")
            break

    print("Waiting for position estimate...")
    async for health in drone.telemetry.health():
        if health.is_global_position_ok:
            print("Position estimate OK.")
            break

    await drone.action.set_takeoff_altitude(1.4)

    print("Arming...")
    await drone.action.arm()

    print("Taking off to 1.4 m...")
    await drone.action.takeoff()

    # Wait until the target altitude is reached
    async for position in drone.telemetry.position():
        altitude = position.relative_altitude_m
        print(f"Altitude: {altitude:.2f} m")

        if altitude >= 1.30:
            break

    print("\nTarget altitude reached.")
    print("Hovering for 60 seconds.")

    for second in range(60):
        async for position in drone.telemetry.position():
            print(
                f"Time: {second + 1}/60 s | "
                f"Altitude: {position.relative_altitude_m:.2f} m"
            )
            break

        await asyncio.sleep(1)

    print("\nLanding...")
    await drone.action.land()

    print("Waiting for landing...")
    async for position in drone.telemetry.position():
        if abs(position.relative_altitude_m) < 0.15:
            break

    print("Landing completed.")


if __name__ == "__main__":
    asyncio.run(main())
