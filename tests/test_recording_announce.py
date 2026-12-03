"""Recording start/stop: device announces; Gemini audio is muted."""

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import recording
from gemini import service as gemini_service
from interfaces import AudioOutputFrame


class RecordingAnnounceTests(unittest.IsolatedAsyncioTestCase):
    async def test_start_recording_announces_only_on_success(self) -> None:
        announcements: list[str] = []

        async def announce(text: str) -> None:
            announcements.append(text)

        with (
            patch.object(recording, "is_recording", return_value=False),
            patch.object(
                recording,
                "start_recording",
                return_value={"status": "started", "message": "Recording started."},
            ),
            patch.object(gemini_service, "_announce", new=announce),
        ):
            handled = await gemini_service._maybe_handle_recording_command(
                "Start recording."
            )

        self.assertTrue(handled)
        self.assertEqual(announcements, ["Recording started."])

    async def test_start_recording_failure_is_silent(self) -> None:
        announcements: list[str] = []

        async def announce(text: str) -> None:
            announcements.append(text)

        with (
            patch.object(recording, "is_recording", return_value=False),
            patch.object(
                recording,
                "start_recording",
                return_value={"status": "no_camera", "message": "Couldn't start."},
            ),
            patch.object(gemini_service, "_announce", new=announce),
        ):
            handled = await gemini_service._maybe_handle_recording_command(
                "start recording"
            )

        self.assertTrue(handled)
        self.assertEqual(announcements, [])

    async def test_stop_recording_announces_saved_only(self) -> None:
        announcements: list[str] = []

        async def announce(text: str) -> None:
            announcements.append(text)

        with (
            patch.object(recording, "is_recording", return_value=True),
            patch.object(
                recording,
                "stop_recording",
                return_value={
                    "status": "saved",
                    "message": "Saved a 0:05 recording.",
                },
            ),
            patch.object(gemini_service, "_announce", new=announce),
        ):
            handled = await gemini_service._maybe_handle_recording_command(
                "stop recording"
            )

        self.assertTrue(handled)
        self.assertEqual(announcements, ["Recording saved."])

    async def test_recording_command_mutes_gemini_audio(self) -> None:
        interrupts: list[bool] = []

        class FakeAudioOutput:
            async def play(self, frame) -> None:
                raise AssertionError("Muted Gemini audio must not play.")

            async def interrupt(self) -> None:
                interrupts.append(True)

        audio_queue = asyncio.Queue()
        audio_queue.put_nowait(AudioOutputFrame(pcm=b"\x01\x02"))
        response = SimpleNamespace(
            server_content=SimpleNamespace(
                interrupted=False,
                turn_complete=False,
                input_transcription=SimpleNamespace(text="Start recording."),
                output_transcription=None,
                model_turn=SimpleNamespace(
                    parts=[
                        SimpleNamespace(
                            inline_data=SimpleNamespace(
                                mime_type="audio/pcm;rate=24000",
                                data=b"\x03\x04",
                            )
                        )
                    ]
                ),
            )
        )

        with (
            patch.object(recording, "is_recording", return_value=False),
            patch.object(
                recording,
                "start_recording",
                return_value={"status": "started", "message": "Recording started."},
            ),
            patch.object(gemini_service, "_announce", new=AsyncMock()),
        ):
            speaking, muted = await gemini_service.handle_live_response(
                response,
                SimpleNamespace(audio_output=FakeAudioOutput()),
                audio_queue,
            )

        self.assertTrue(muted)
        self.assertFalse(speaking)
        self.assertTrue(audio_queue.empty())
        self.assertEqual(interrupts, [True])


if __name__ == "__main__":
    unittest.main()
