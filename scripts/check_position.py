import asyncio
from mavsdk import System

async def main():
    drone = System()

    await drone.connect(
        system_address="udpin://0.0.0.0:14540"
    )

    async for state in drone.core.connection_state():
        if state.is_connected:
            print("Connected")
            break

    async for position in drone.telemetry.position_velocity_ned():
        print("Position NED:", position.position)
        print("Velocity NED:", position.velocity)
        await asyncio.sleep(1)

asyncio.run(main())
