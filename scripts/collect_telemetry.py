
import asyncio
import csv
from datetime import datetime, timezone
from pathlib import Path

from mavsdk import System


# Project configuration
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
OUTPUT_FILE = DATA_DIR / "uav_telemetry.csv"

COLLECTION_DURATION = 60  # seconds
CONNECTION_ADDRESS = "udpin://0.0.0.0:14540"


async def main():

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    drone = System()

    print("Connecting to PX4...")

    await drone.connect(
        system_address=CONNECTION_ADDRESS
    )

    print("Waiting for PX4 connection...")

    async for state in drone.core.connection_state():

        if state.is_connected:
            print("Successfully connected to PX4!")
            break

    print("\nStarting telemetry collection...")
    print(f"Duration: {COLLECTION_DURATION} seconds")
    print(f"Output: {OUTPUT_FILE}")

    fieldnames = [
        "timestamp",
        "elapsed_s",
        "north_m",
        "east_m",
        "down_m",
        "velocity_north_m_s",
        "velocity_east_m_s",
        "velocity_down_m_s"
    ]

    start_time = asyncio.get_running_loop().time()
    samples = 0

    with open(
        OUTPUT_FILE,
        mode="w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        async for telemetry in drone.telemetry.position_velocity_ned():

            elapsed = (
                asyncio.get_running_loop().time()
                - start_time
            )

            if elapsed >= COLLECTION_DURATION:
                break

            position = telemetry.position
            velocity = telemetry.velocity

            row = {
                "timestamp": datetime.now(
                    timezone.utc
                ).isoformat(),

                "elapsed_s": round(elapsed, 3),

                "north_m": position.north_m,
                "east_m": position.east_m,
                "down_m": position.down_m,

                "velocity_north_m_s": velocity.north_m_s,
                "velocity_east_m_s": velocity.east_m_s,
                "velocity_down_m_s": velocity.down_m_s
            }

            writer.writerow(row)
            csv_file.flush()

            samples += 1

            print(
                f"Sample {samples}: "
                f"N={position.north_m:.3f} m, "
                f"E={position.east_m:.3f} m, "
                f"D={position.down_m:.3f} m"
            )

    print("\nTelemetry collection completed.")
    print(f"Total samples collected: {samples}")
    print(f"CSV saved to: {OUTPUT_FILE}")


if __name__ == "__main__":

    try:
        asyncio.run(main())

    except KeyboardInterrupt:
        print("\nCollection interrupted by user.")
