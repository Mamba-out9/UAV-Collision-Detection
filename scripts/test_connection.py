import asyncio
from mavsdk import System


async def main():

    # Create a MAVSDK vehicle object
    drone = System()

    # Connect to PX4 SITL through UDP
    await drone.connect(
        system_address="udpin://0.0.0.0:14540"
    )

    print("Waiting for PX4 connection...")

    # Wait until PX4 is connected
    async for state in drone.core.connection_state():

        if state.is_connected:

            print("PX4 connected successfully!")

            break

    # Read UAV position and velocity
    async for data in drone.telemetry.position_velocity_ned():

        position = data.position
        velocity = data.velocity

        print("\nUAV POSITION")
        print("North:", position.north_m)
        print("East:", position.east_m)
        print("Down:", position.down_m)

        print("\nUAV VELOCITY")
        print("North velocity:", velocity.north_m_s)
        print("East velocity:", velocity.east_m_s)
        print("Down velocity:", velocity.down_m_s)

        break


if __name__ == "__main__":

    asyncio.run(main())

