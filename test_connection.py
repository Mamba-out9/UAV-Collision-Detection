import asyncio
from mavsdk import System

async def main():
    drone = System()

    print("Connecting to PX4...")
    await drone.connect(system_address="udpin://0.0.0.0:14540")

    print("Waiting for PX4 connection...")

    async for state in drone.core.connection_state():
        if state.is_connected:
            print("SUCCESS: Connected to PX4!")
            break

    print("Receiving UAV telemetry...")

    async for position in drone.telemetry.position_velocity_ned():
        print(position)
        break

asyncio.run(main())
