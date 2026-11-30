"""Application entry point for the handheld companion prototype."""

import asyncio

from config import DeploymentMode, Settings
from gemini.service import (
    SetupState,
    listen_for_emergency_hold,
    listen_for_setup_combo,
    run_gemini_live,
    start_web_server,
    write_status_loop,
)
from interfaces import CompanionPeripherals


def create_peripherals(settings: Settings) -> CompanionPeripherals:
    if settings.mode is DeploymentMode.HARDWARE:
        from peripherals.hardware import create_peripherals as create_hardware

        return create_hardware(settings)

    from peripherals.mock import create_peripherals as create_mock

    return create_mock(settings)


async def run() -> None:
    settings = Settings.from_env()
    peripherals = create_peripherals(settings)
    setup_state = SetupState()
    try:
        await peripherals.start()
        # The dashboard website runs the whole time the device is on, so family
        # can always see live status and recordings.
        await start_web_server(setup_state)
        # Device tasks run independently of the Gemini voice session, so they
        # keep working even while Gemini is busy, idle, or disconnected. The
        # SOS button reads the live location at fire time (real GPS on the Pi).
        device_tasks = [
            asyncio.create_task(write_status_loop(
                peripherals, setup_state,
                location_is_live=settings.mode is DeploymentMode.HARDWARE,
            )),
            # Hold Camera + Talk together (~2s) to toggle setup mode, which is
            # what unlocks editing the emergency contacts in the dashboard.
            asyncio.create_task(
                listen_for_setup_combo(
                    peripherals.talk_button, peripherals.camera_button, setup_state
                )
            ),
        ]
        emergency_button = getattr(peripherals, "emergency_button", None)
        if emergency_button is not None:
            device_tasks.append(
                asyncio.create_task(
                    listen_for_emergency_hold(emergency_button, peripherals.location)
                )
            )
        try:
            await run_gemini_live(settings, peripherals)
        finally:
            for task in device_tasks:
                task.cancel()
            await asyncio.gather(*device_tasks, return_exceptions=True)
            if setup_state.server is not None and setup_state.server.poll() is None:
                setup_state.server.terminate()
    finally:
        await peripherals.close()


def main() -> None:
    asyncio.run(run())


if __name__ == "__main__":
    main()
