"""Recording start/stop: device announces; Gemini audio is muted."""

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import recording
from gemini import service as gemini_service
from interfaces import AudioOutputFrame


class RecordingAnnounceTests(unittest.IsolatedAsyncioTestCase):
    def test_bundled_recording_phrases_do_not_need_espeak(self) -> None:
        with patch.object(gemini_service, "_resolve_espeak_bin", return_value=None):
            started = gemini_service._synthesize_announcement_pcm("Recording started.")
            saved = gemini_service._synthesize_announcement_pcm("Recording saved.")
        self.assertGreater(len(started), 1000)
        self.assertGreater(len(saved), 1000)

    async def test_start_recording_returns_announce_phrase(self) -> None:
        with (
            patch.object(recording, "is_recording", return_value=False),
            patch.object(
                recording,
                "start_recording",
                return_value={"status": "started", "message": "Recording started."},
            ),
        ):
            handled, phrase = await gemini_service._maybe_handle_recording_command(
                "Start recording."
            )

        self.assertTrue(handled)
        self.assertEqual(phrase, "Recording started.")

    async def test_start_recording_failure_has_no_phrase(self) -> None:
        with (
            patch.object(recording, "is_recording", return_value=False),
            patch.object(
                recording,
                "start_recording",
                return_value={"status": "no_camera", "message": "Couldn't start."},
            ),
        ):
            handled, phrase = await gemini_service._maybe_handle_recording_command(
                "start recording"
            )

        self.assertTrue(handled)
        self.assertIsNone(phrase)

    async def test_stop_recording_returns_saved_phrase(self) -> None:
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
        ):
            handled, phrase = await gemini_service._maybe_handle_recording_command(
                "stop recording"
            )

        self.assertTrue(handled)
        self.assertEqual(phrase, "Recording saved.")

    async def test_recording_command_mutes_then_announces_on_speaker(self) -> None:
        interrupts: list[bool] = []
        played: list[bytes] = []
        announcements: list[str] = []

        class FakeAudioOutput:
            async def play(self, frame) -> None:
                played.append(frame.pcm)

            async def interrupt(self) -> None:
                interrupts.append(True)

            def get_volume(self) -> int:
                return 7

            def adjust_volume(self, steps: int) -> int:
                return 7

        async def announce(text: str, audio_output=None) -> None:
            announcements.append(text)
            if audio_output is not None:
                await audio_output.play(AudioOutputFrame(pcm=b"\x11\x11"))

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
            patch.object(gemini_service, "_announce", new=announce),
        ):
            speaking, muted = await gemini_service.handle_live_response(
                response,
                SimpleNamespace(audio_output=FakeAudioOutput()),
                audio_queue,
            )

        self.assertTrue(muted)
        self.assertFalse(speaking)
        self.assertTrue(audio_queue.empty())
        self.assertEqual(announcements, ["Recording started."])
        self.assertEqual(played, [b"\x11\x11"])
        self.assertGreaterEqual(len(interrupts), 1)


if __name__ == "__main__":
    unittest.main()
