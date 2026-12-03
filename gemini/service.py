"""Function-based Gemini Live API transport skeleton."""

import array
import asyncio
import io
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import wave
import webbrowser
from collections.abc import Awaitable, Callable
from typing import Any

import emergency_calls
import recording
from config import DeploymentMode, Settings
from interfaces import (
    AUDIO_OUTPUT_SAMPLE_RATE_HZ,
    VIDEO_FRAMES_PER_SECOND,
    VOLUME_MAX,
    VOLUME_STEP,
    AudioOutput,
    AudioOutputFrame,
    Button,
    CompanionPeripherals,
)
from location.navigation import NavigationController
from location.tools import (
    LOCATION_TOOL_NAMES,
    build_location_tools,
    handle_location_tool_call,
)
from vision.tools import (
    FOCUS_TOOL,
    VisionState,
    ZOOM_TOOL,
    build_camera_tools,
    build_system_instruction,
    handle_tool_call,
    save_debug_frame,
)


LIVE_CONNECT_ATTEMPTS = 3
LIVE_CONNECT_RETRY_SECONDS = 2.0

# Hold the emergency button at least this long before the alert fires, so a
# brief accidental press never calls anyone.
EMERGENCY_HOLD_SECONDS = 5.0


async def _fire_emergency(location=None) -> None:
    """Call the saved emergency contacts in priority order.

    Runs the blocking call off the event loop so the rest of the device keeps
    responding, reads the live location fix at fire time, and swallows any
    error — an alert failure must never crash IRIS.
    """
    print("[Emergency] Button held — firing emergency alert.", flush=True)
    await _announce("Sending an emergency alert now.")
    location_text = None
    if location is not None:
        try:
            fix = await location.current_fix()
            location_text = (
                f"{fix.latitude:.5f}, {fix.longitude:.5f} "
                f"(accuracy {fix.accuracy_meters:.0f} m)"
            )
        except Exception as error:
            print(f"[Emergency] Could not read location: {error!r}", flush=True)
    try:
        result = await asyncio.to_thread(
            emergency_calls.call_emergency_contacts,
            location_text,       # location string (None if unavailable)
            "emergency button",  # reason
            None,                # mock=None -> decided by IRIS_CALLS_MODE in .env
            False,               # interactive=False (never block on input())
        )
        print(f"[Emergency] {result.get('message', result)}", flush=True)
        # Say the real outcome out loud, so the user knows whether it worked.
        status = result.get("status")
        if status == "emailed":
            names = ", ".join(result.get("emailed", [])) or "your contacts"
            await _announce(f"Emergency alert sent. I emailed {names}.")
        elif status == "no_contacts":
            await _announce("I could not send an emergency alert. No contacts are saved.")
        elif status == "email_not_configured":
            await _announce("I could not send the emergency alert. Email is not set up.")
        elif status == "no_email_contacts":
            await _announce("I could not send the emergency alert. No contact has an email address.")
        else:
            await _announce("I could not send the emergency alert.")
    except Exception as error:
        print(f"[Emergency] Alert failed: {error!r}", flush=True)
        await _announce("The emergency alert failed.")


async def listen_for_emergency_hold(
    button: Button, location=None, hold_seconds: float = EMERGENCY_HOLD_SECONDS
) -> None:
    """Fire the emergency alert when the button is held for hold_seconds.

    A quick tap does nothing: releasing before the time is up cancels it.
    """
    pressed_at: float | None = None
    async for event in button.events():
        if event.pressed:
            pressed_at = time.monotonic()
        else:
            if pressed_at is not None:
                held = time.monotonic() - pressed_at
                pressed_at = None
                if held >= hold_seconds:
                    await _fire_emergency(location)
                else:
                    remaining = hold_seconds - held
                    print(
                        f"[Emergency] Released too soon "
                        f"(hold {remaining:.1f}s longer to trigger).",
                        flush=True,
                    )


# ============================================================
# Voice recording ("start recording" / "stop recording")
# The DEVICE records and announces the real result. Gemini is told (below)
# never to claim recording status, since it doesn't actually control it.
# ============================================================

RECORDING_INSTRUCTION = (
    "The device controls video recording by itself and announces only "
    "'Recording started' or 'Recording saved' out loud. "
    "If the user says start recording, stop recording, or stop the recording: "
    "remain completely silent. Produce no spoken reply at all for that turn. "
    "Do not acknowledge, explain, apologize, or mention recording, the camera, "
    "or device controls. The device announcement is the only response."
)


def _with_recording_note(instruction: str) -> str:
    """Append the recording note to Gemini's system instruction (a string)."""
    return instruction + "\n\n" + RECORDING_INSTRUCTION


# Announcements: speak one line at a time, dropping an exact repeat heard in the
# last few seconds. Prefer Iris's speaker (PortAudio) so the Voice HAT is used
# at the current volume; fall back to system TTS if needed.
_announce_lock = asyncio.Lock()
_announce_recent: dict[str, float] = {}
_ANNOUNCE_REPEAT_GAP = 4.0
_ANNOUNCE_MIN_VOLUME = 5  # keep status lines audible after volume-down taps


def _resample_mono_i16(pcm: bytes, src_hz: int, dst_hz: int) -> bytes:
    """Nearest-neighbor resample of signed 16-bit mono PCM."""
    if src_hz <= 0 or dst_hz <= 0 or src_hz == dst_hz or not pcm:
        return pcm
    samples = array.array("h")
    samples.frombytes(pcm[: len(pcm) - (len(pcm) % 2)])
    if not samples:
        return b""
    out = array.array("h")
    last = len(samples) - 1
    total = max(1, int(round(len(samples) * dst_hz / src_hz)))
    for index in range(total):
        src_index = min(last, index * src_hz // dst_hz)
        out.append(samples[src_index])
    return out.tobytes()


def _wav_to_output_pcm(wav_bytes: bytes) -> bytes:
    """Convert a WAV blob to 24 kHz mono PCM for AudioOutputFrame."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as handle:
        channels = handle.getnchannels()
        width = handle.getsampwidth()
        rate = handle.getframerate()
        frames = handle.readframes(handle.getnframes())
    if width != 2:
        raise ValueError(f"Announcement WAV must be 16-bit PCM, got width={width}.")
    if channels == 2:
        frames = audioop_tomono(frames)
    elif channels != 1:
        raise ValueError(f"Announcement WAV channels not supported: {channels}.")
    return _resample_mono_i16(frames, rate, AUDIO_OUTPUT_SAMPLE_RATE_HZ)


def audioop_tomono(stereo_pcm: bytes) -> bytes:
    """Average stereo int16 frames into mono."""
    samples = array.array("h")
    samples.frombytes(stereo_pcm[: len(stereo_pcm) - (len(stereo_pcm) % 4)])
    mono = array.array("h")
    for index in range(0, len(samples) - 1, 2):
        mono.append((samples[index] + samples[index + 1]) // 2)
    return mono.tobytes()


_ESPEAK_CANDIDATES = ("espeak-ng", "espeak")
_espeak_bin: str | None | bool = False  # False = not resolved yet

# Fixed status lines ship as WAV so recording works without apt TTS.
_ANNOUNCE_WAV_BY_TEXT = {
    "Recording started.": "recording_started.wav",
    "Recording saved.": "recording_saved.wav",
}


def _announce_assets_dir() -> str:
    """Directory with pre-rendered announcement WAVs (repo assets/announce)."""
    return os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "assets",
        "announce",
    )


def _pcm_from_bundled_announce(text: str) -> bytes | None:
    """Return 24 kHz mono PCM for a known phrase, or None if no asset."""
    name = _ANNOUNCE_WAV_BY_TEXT.get(text)
    if not name:
        return None
    path = os.path.join(_announce_assets_dir(), name)
    if not os.path.isfile(path):
        return None
    with open(path, "rb") as handle:
        return _wav_to_output_pcm(handle.read())


def _resolve_espeak_bin() -> str | None:
    """Return the first available espeak binary, or None if neither is installed."""
    global _espeak_bin
    if _espeak_bin is False:
        found: str | None = None
        for name in _ESPEAK_CANDIDATES:
            path = shutil.which(name)
            if path:
                found = path
                break
        _espeak_bin = found
    return _espeak_bin if isinstance(_espeak_bin, str) else None


def _espeak_missing_hint() -> str:
    return (
        "No espeak TTS found (tried espeak-ng, espeak). "
        "Install with: sudo apt install espeak-ng"
    )


def _synthesize_announcement_pcm(text: str) -> bytes:
    """Render spoken text to 24 kHz mono PCM (bundled WAV, espeak, or macOS say)."""
    bundled = _pcm_from_bundled_announce(text)
    if bundled is not None:
        return bundled

    if sys.platform == "darwin":
        with tempfile.NamedTemporaryFile(suffix=".aiff", delete=False) as handle:
            aiff_path = handle.name
        wav_path = aiff_path + ".wav"
        try:
            subprocess.run(
                ["say", "-o", aiff_path, text],
                check=True,
                capture_output=True,
                timeout=20,
            )
            subprocess.run(
                ["afconvert", "-f", "WAVE", "-d", "LEI16", aiff_path, wav_path],
                check=True,
                capture_output=True,
                timeout=20,
            )
            with open(wav_path, "rb") as handle:
                return _wav_to_output_pcm(handle.read())
        finally:
            for path in (aiff_path, wav_path):
                try:
                    os.unlink(path)
                except OSError:
                    pass

    # Raspberry Pi / Linux: espeak writes a WAV to stdout.
    espeak = _resolve_espeak_bin()
    if not espeak:
        raise FileNotFoundError(_espeak_missing_hint())
    result = subprocess.run(
        [espeak, "--stdout", "-s", "150", text],
        check=False,
        capture_output=True,
        timeout=20,
    )
    if result.returncode != 0 or not result.stdout:
        detail = (result.stderr or b"").decode("utf-8", errors="replace")[:200]
        raise RuntimeError(
            f"{os.path.basename(espeak)} failed "
            f"(code {result.returncode}): {detail or 'no audio'}"
        )
    return _wav_to_output_pcm(result.stdout)


async def _announce(
    text: str,
    audio_output: AudioOutput | None = None,
) -> None:
    """Say something out loud (and print it), one voice at a time.

    When audio_output is provided, play through Iris's speaker so the Voice HAT
    and software volume are used. Otherwise fall back to system TTS.
    """
    now = time.monotonic()
    if now - _announce_recent.get(text, 0.0) < _ANNOUNCE_REPEAT_GAP:
        return
    _announce_recent[text] = now
    print(f"[Device] {text}", flush=True)
    async with _announce_lock:
        if audio_output is not None:
            try:
                # Free the ALSA device if Gemini still holds it, then play TTS
                # through the same path as Live audio (volume-aware).
                await audio_output.interrupt()
                pcm = await asyncio.to_thread(_synthesize_announcement_pcm, text)
                # Temporarily boost very low volume so status lines stay audible.
                original = None
                get_volume = getattr(audio_output, "get_volume", None)
                adjust_volume = getattr(audio_output, "adjust_volume", None)
                if callable(get_volume) and callable(adjust_volume):
                    original = get_volume()
                    if original < _ANNOUNCE_MIN_VOLUME:
                        adjust_volume(_ANNOUNCE_MIN_VOLUME - original)
                try:
                    # Play in ~100 ms chunks at 24 kHz mono (4800 bytes).
                    chunk = AUDIO_OUTPUT_SAMPLE_RATE_HZ * 2 // 10
                    for offset in range(0, len(pcm), chunk):
                        piece = pcm[offset : offset + chunk]
                        if piece:
                            await audio_output.play(AudioOutputFrame(pcm=piece))
                finally:
                    if original is not None and callable(adjust_volume):
                        adjust_volume(original - get_volume())
                return
            except Exception as error:
                print(f"[Device] Speaker announce failed: {error!r}", flush=True)

        try:
            if sys.platform == "darwin":
                cmd = ["say", text]
            else:
                espeak = _resolve_espeak_bin()
                if not espeak:
                    print(f"[Device] {_espeak_missing_hint()}", flush=True)
                    return
                cmd = [espeak, text]
            completed = await asyncio.to_thread(
                subprocess.run,
                cmd,
                check=False,
                capture_output=True,
                timeout=20,
            )
            if completed.returncode != 0:
                detail = (completed.stderr or b"").decode("utf-8", errors="replace")
                print(
                    f"[Device] System TTS failed (code {completed.returncode}): "
                    f"{detail[:200]}",
                    flush=True,
                )
        except Exception as error:
            print(f"[Device] System TTS unavailable: {error!r}", flush=True)


def _is_recording_command(text: str) -> bool:
    """True when the user asked to start or stop dashcam recording."""
    low = text.lower()
    return (
        "start recording" in low
        or "stop recording" in low
        or "stop the recording" in low
    )


async def _maybe_handle_recording_command(text: str) -> tuple[bool, str | None]:
    """Start/stop the dashcam when asked.

    Returns (handled, announcement). announcement is set only for a successful
    start/stop so the caller can speak it on Iris's speaker after muting Gemini.
    """
    if not _is_recording_command(text):
        return False, None

    low = text.lower()
    if "start recording" in low:
        if recording.is_recording():
            return True, None
        result = await asyncio.to_thread(recording.start_recording, "voice")
        print(f"[Recording] (voice) {result.get('message', result)}", flush=True)
        if result.get("status") == "started":
            return True, "Recording started."
        return True, None

    if recording.is_recording():
        result = await asyncio.to_thread(recording.stop_recording)
        print(f"[Recording] (voice) {result.get('message', result)}", flush=True)
        if result.get("status") == "saved":
            return True, "Recording saved."
    return True, None


async def _mute_model_playback(
    peripherals: CompanionPeripherals,
    audio_queue: asyncio.Queue[AudioOutputFrame],
) -> None:
    """Drop queued Gemini audio and stop anything currently playing."""
    while True:
        try:
            audio_queue.get_nowait()
        except asyncio.QueueEmpty:
            break
        else:
            audio_queue.task_done()
    await peripherals.audio_output.interrupt()


# ============================================================
# Dashboard website + live status
# The website (web_server.py) runs the whole time the device is on, so family
# can always see status and recordings. Editing contacts is gated by setup mode.
# ============================================================

SETUP_PORT = os.getenv("IRIS_WEB_PORT", "8080")
SETUP_URL = f"http://localhost:{SETUP_PORT}"
STATUS_PATH = emergency_calls.CONTACTS_PATH.parent / "status.json"


class SetupState:
    """Shared device state. `active` = setup mode (whether contacts can be
    edited); `server` is the always-on dashboard website process."""

    def __init__(self) -> None:
        self.active = False
        self.server: "subprocess.Popen | None" = None


async def start_web_server(setup_state: SetupState) -> None:
    """Start the dashboard website once, at boot, and keep it running the whole
    time the device is on."""
    if setup_state.server is not None and setup_state.server.poll() is None:
        return
    try:
        env = dict(os.environ, IRIS_WEB_PORT=SETUP_PORT)
        setup_state.server = await asyncio.to_thread(
            subprocess.Popen, [sys.executable, "web_server.py"], env=env
        )
        await asyncio.sleep(1.0)
        print(f"[Dashboard] Monitoring website running at {SETUP_URL}", flush=True)
    except Exception as error:
        print(f"[Dashboard] Could not start the website: {error!r}", flush=True)


def _battery_percent():
    """Real battery percent. On the Pi this reads the MAX17048 fuel gauge over
    I2C (address 0x36, SOC register 0x04); on the laptop it falls back to
    psutil. Returns None if neither is available."""
    # Raspberry Pi: MAX17048 fuel gauge on I2C bus 1 (GPIO2 SDA / GPIO3 SCL).
    try:
        import smbus2
        bus = smbus2.SMBus(1)
        try:
            raw = bus.read_word_data(0x36, 0x04)      # SOC (state-of-charge) register
        finally:
            bus.close()
        # read_word_data returns the word little-endian; the MAX17048 sends it
        # big-endian, so swap the bytes. High byte = whole %, low byte = 1/256ths.
        soc = (((raw & 0xFF) << 8) | (raw >> 8)) / 256.0
        if 0 <= soc <= 100:
            return int(round(soc))
    except Exception:
        pass
    # Laptop: psutil.
    try:
        import psutil
        battery = psutil.sensors_battery()
        if battery is not None:
            return int(battery.percent)
    except Exception:
        pass
    return None


async def write_status_loop(
    peripherals: CompanionPeripherals, setup_state: SetupState,
    location_is_live: bool = False,
) -> None:
    """Write the REAL device status to status.json a few times a second, so the
    dashboard shows live values (camera, recording, battery, location) instead
    of fakes. Location comes from the same peripheral the SOS uses: the fake
    fix in mock mode, the real GPS fix on the Pi."""
    import json
    while True:
        location = None
        try:
            fix = await peripherals.location.current_fix()
            location = {
                "lat": round(fix.latitude, 5),
                "lon": round(fix.longitude, 5),
                "accuracy": round(fix.accuracy_meters, 1),
                "live": location_is_live,
            }
        except Exception:
            location = None     # no fix yet (e.g. GPS still searching)
        status = {
            "camera_on": bool(getattr(peripherals.camera, "is_on", False)),
            "recording": recording.is_recording(),
            "battery": _battery_percent(),
            "location": location,
            "editing_allowed": setup_state.active,
            "updated": time.time(),
        }
        try:
            STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
            STATUS_PATH.write_text(json.dumps(status))
        except OSError:
            pass
        await asyncio.sleep(1.5)


# ---- Setup mode: hold Camera + Talk together to toggle contact editing ----

# Hold both buttons together this long before setup mode toggles. Long enough
# that holding just one (talk or camera) on its own never triggers it.
SETUP_HOLD_SECONDS = 2.0

# When one setup button goes down, wait this long to see if the OTHER is also
# going down. If it is, the press is part of the Camera+Talk setup gesture, so
# talk/camera do NOT fire. Forgiving enough for a slightly staggered press.
SETUP_COMBO_WINDOW = 0.35


async def _enable_editing(setup_state: SetupState) -> None:
    """Setup mode ON: allow editing contacts, open the dashboard, announce."""
    setup_state.active = True
    try:
        await asyncio.to_thread(webbrowser.open, SETUP_URL)
    except Exception:
        pass
    await _announce(
        "Setup mode is on. You can now edit the emergency contacts. Hold the "
        "camera and talk buttons together again to leave setup mode."
    )


async def _disable_editing(setup_state: SetupState) -> None:
    """Setup mode OFF: contacts go back to view-only. The dashboard stays up."""
    setup_state.active = False
    await _announce("Setup mode is off. The contacts are locked again.")


async def listen_for_setup_combo(
    talk_button: Button,
    camera_button: Button,
    setup_state: SetupState,
    hold_seconds: float = SETUP_HOLD_SECONDS,
) -> None:
    """Hold Talk + Camera together to TOGGLE setup mode on/off.

    Both buttons are already watched by the talk/camera handlers, so instead of
    consuming their events here (which would steal them), we just read their
    current pressed state. Each full hold toggles once; you must release before
    it will toggle again.
    """
    held_since: float | None = None
    fired = False
    while True:
        both_down = (
            getattr(talk_button, "_pressed", False)
            and getattr(camera_button, "_pressed", False)
        )
        if both_down:
            if held_since is None:
                held_since = time.monotonic()
            elif not fired and time.monotonic() - held_since >= hold_seconds:
                fired = True
                if setup_state.active:
                    await _disable_editing(setup_state)
                else:
                    await _enable_editing(setup_state)
        else:
            held_since = None
            fired = False
        await asyncio.sleep(0.1)


def _is_inactivity_close(error: BaseException) -> bool:
    """True if this is Gemini closing the session for inactivity (code 1008)."""
    text = f"{error}".lower()
    return "inactivity" in text or "1008" in text


async def _wait_for_talk_press(button: Button) -> None:
    """Block until the Talk button is pressed. IRIS reconnects to Gemini only
    when the user actually wants it — never automatically."""
    async for event in button.events():
        if event.pressed:
            print("[Live] Talk pressed — reconnecting.", flush=True)
            return


async def run_gemini_live(
    settings: Settings, peripherals: CompanionPeripherals
) -> None:
    """Open the Live session and run its concurrent interaction tasks."""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=settings.gemini_api_key)
    live_config = types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        # Let Gemini see pictures at full quality (small label text).
        media_resolution=types.MediaResolution.MEDIA_RESOLUTION_HIGH,
        # Camera tools + rules. The laptop webcam faces you, so left and
        # right are flipped; the Pi camera points away like a phone.
        system_instruction=_with_recording_note(
            build_system_instruction(
                camera_faces_user=settings.mode is DeploymentMode.MOCK
            )
        ),
        tools=[build_camera_tools(types), build_location_tools(types)],
        realtime_input_config=types.RealtimeInputConfig(
            automatic_activity_detection=types.AutomaticActivityDetection(
                disabled=True
            )
        ),
        input_audio_transcription=types.AudioTranscriptionConfig(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
    )

    # Outer loop: Gemini closes the session after a quiet spell (error 1008).
    # Instead of crashing we PARK the voice session and wait for a Talk press to
    # reconnect. The dashboard, status, and SOS keep running the whole time
    # (they live in separate device tasks), so monitoring never stops.
    while True:
        last_error: BaseException | None = None
        for attempt in range(1, LIVE_CONNECT_ATTEMPTS + 1):
            try:
                print(
                    f"[Live] Connecting to Gemini ({settings.gemini_live_model})"
                    f" attempt {attempt}/{LIVE_CONNECT_ATTEMPTS}…",
                    flush=True,
                )
                async with client.aio.live.connect(
                    model=settings.gemini_live_model,
                    config=live_config,
                ) as session:
                    print("[Live] Connected.", flush=True)
                    await stream_live_session(
                        peripherals,
                        session,
                        settings.google_maps_api_key,
                        use_gps=settings.mode is DeploymentMode.HARDWARE,
                    )
                return  # the session ended on its own -> we're done
            except (TimeoutError, OSError, ConnectionError) as error:
                last_error = error
                print(f"[Live] Connect failed: {error!r}", flush=True)
                if attempt < LIVE_CONNECT_ATTEMPTS:
                    await asyncio.sleep(LIVE_CONNECT_RETRY_SECONDS)
            except Exception as error:
                if _is_inactivity_close(error):
                    print(
                        "[Live] Session closed (inactivity). "
                        "Press Talk to wake IRIS.",
                        flush=True,
                    )
                    await _announce(
                        "I paused listening after a quiet spell. "
                        "Press the talk button to wake me up."
                    )
                    await _wait_for_talk_press(peripherals.talk_button)
                    break  # leave the attempt loop; the outer while reconnects
                raise  # any other error is real -> let it propagate
        else:
            # Every connect attempt failed (no reconnect-break, no return).
            raise ConnectionError(
                "Timed out opening the Gemini Live WebSocket after "
                f"{LIVE_CONNECT_ATTEMPTS} attempts. Check internet "
                "(ping/DNS), firewall, and that GEMINI_API_KEY / "
                "GEMINI_LIVE_MODEL are valid."
            ) from last_error


async def stream_live_session(
    peripherals: CompanionPeripherals,
    session: Any,
    maps_api_key: str = "",
    *,
    use_gps: bool = False,
) -> None:
    """Run response and control tasks until one ends or the session fails."""
    state = VisionState()
    user_idle = asyncio.Event()
    user_idle.set()
    model_idle = asyncio.Event()
    model_idle.set()
    nav_cue_lock = asyncio.Lock()
    navigator = NavigationController(
        lambda phrase: speak_navigation_cue(
            session, phrase, model_idle=model_idle, cue_lock=nav_cue_lock
        ),
        idle=user_idle,
        location=peripherals.location,
        use_gps=use_gps,
        model_idle=model_idle,
    )
    tasks = (
        asyncio.create_task(
            receive_live_responses(
                session,
                peripherals,
                state,
                maps_api_key,
                navigator,
                model_idle=model_idle,
            )
        ),
        asyncio.create_task(
            listen_for_button_events(peripherals, session, state, user_idle)
        ),
    )
    try:
        done, _ = await asyncio.wait(
            tasks,
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in done:
            task.result()
        finished_names = ", ".join(task.get_name() for task in done)
        raise RuntimeError(
            "Gemini Live interaction task(s) ended unexpectedly: "
            f"{finished_names}."
        )
    finally:
        navigator.cancel()
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def speak_navigation_cue(
    session: Any,
    phrase: str,
    *,
    model_idle: asyncio.Event | None = None,
    cue_lock: asyncio.Lock | None = None,
) -> None:
    """Ask Gemini to say one GPS sentence and nothing else.

    Serialized and gated on model_idle so cues do not overlap Gemini's
    current spoken turn (which triggers Live WebSocket 1007).
    """
    from google.genai import types

    lock = cue_lock if cue_lock is not None else asyncio.Lock()
    async with lock:
        if model_idle is not None:
            await model_idle.wait()
            model_idle.clear()
        print(f"[Navigation] {phrase}", flush=True)
        try:
            await session.send_realtime_input(activity_start=types.ActivityStart())
            await session.send_realtime_input(text=f"[Navigation cue: {phrase}]")
            # Tiny pad so the turn is never an empty audio activity.
            await session.send_realtime_input(
                audio=types.Blob(
                    data=NAV_CUE_SILENCE_PCM, mime_type="audio/pcm;rate=16000"
                )
            )
            await session.send_realtime_input(activity_end=types.ActivityEnd())
            if model_idle is not None:
                try:
                    await asyncio.wait_for(model_idle.wait(), timeout=45.0)
                except asyncio.TimeoutError:
                    model_idle.set()
                    print(
                        "[Navigation] Timed out waiting for cue playback.",
                        flush=True,
                    )
        except Exception as error:
            if model_idle is not None and not model_idle.is_set():
                model_idle.set()
            print(f"[Navigation] Cue send failed: {error!r}", flush=True)


async def send_audio_frames(
    peripherals: CompanionPeripherals, session: Any
) -> None:
    """Forward 16 kHz mono PCM microphone frames to the Live session."""
    # Import the SDK type here so importing this module does not require an
    # installed SDK until a Live session is actually used.
    from google.genai import types

    # The peripheral implementation owns microphone capture and yields frames
    # that already match the agreed mono, 16-bit, 16 kHz PCM contract.
    async for frame in peripherals.audio_input.frames():
        # Live API expects raw PCM bytes with the input sample rate in the MIME
        # type; the SDK wraps the bytes as a Blob for its WebSocket message.
        audio = types.Blob(
            data=frame.pcm,
            mime_type="audio/pcm;rate=16000",
        )

        # Send each captured frame immediately so the cloud stream stays live.
        await session.send_realtime_input(audio=audio)


# False = Gemini gets ONE fresh picture when you finish asking (plus the
# zoom/refocus pictures), not a nonstop stream. With a nonstop stream Gemini
# tends to latch onto an old frame. One picture per question is clearer,
# cheaper and more private. The camera itself stays running so it's warm.
STREAM_CAMERA_FRAMES = False


async def keep_camera_running(peripherals: CompanionPeripherals) -> None:
    """Keep the camera on (and warm) without sending anything to Gemini."""
    async for _ in peripherals.camera.frames():
        await asyncio.sleep(1 / VIDEO_FRAMES_PER_SECOND)


async def send_video_frames(
    peripherals: CompanionPeripherals, session: Any
) -> None:
    """Forward JPEG camera frames to the Live session at no more than 1 FPS."""
    from google.genai import types

    async for frame in peripherals.camera.frames():
        video = types.Blob(data=frame.jpeg, mime_type="image/jpeg")
        await session.send_realtime_input(video=video)
        await asyncio.sleep(1 / VIDEO_FRAMES_PER_SECOND)


async def receive_live_responses(
    session: Any,
    peripherals: CompanionPeripherals,
    state: VisionState | None = None,
    maps_api_key: str = "",
    navigator: NavigationController | None = None,
    model_idle: asyncio.Event | None = None,
) -> None:
    """Receive model events independently from speaker playback."""
    audio_queue: asyncio.Queue[AudioOutputFrame] = asyncio.Queue()
    tasks = (
        asyncio.create_task(
            receive_live_events(
                session,
                peripherals,
                audio_queue,
                state,
                maps_api_key,
                navigator,
                model_idle=model_idle,
            ),
            name="gemini-live-receiver",
        ),
        asyncio.create_task(
            play_queued_audio(peripherals, audio_queue),
            name="gemini-live-audio-player",
        ),
    )
    try:
        done, _ = await asyncio.wait(
            tasks,
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in done:
            task.result()
        finished_names = ", ".join(task.get_name() for task in done)
        raise RuntimeError(
            "Gemini Live response task(s) ended unexpectedly: "
            f"{finished_names}."
        )
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def receive_live_events(
    session: Any,
    peripherals: CompanionPeripherals,
    audio_queue: asyncio.Queue[AudioOutputFrame],
    state: VisionState | None = None,
    maps_api_key: str = "",
    navigator: NavigationController | None = None,
    model_idle: asyncio.Event | None = None,
) -> None:
    """Receive complete model turns continuously and enqueue their audio."""
    if state is None:
        state = VisionState()
    tool_tasks: set[asyncio.Task] = set()
    speaking = False
    mute_model_audio = False
    while True:
        # The SDK receive iterator finishes after one complete model turn.
        # Start another iterator so the WebSocket remains ready for the next
        # push-to-talk interaction.
        received_response = False
        async for response in session.receive():
            received_response = True

            # Gemini asked for a camera, location, or directions tool.
            # Run it in the background so we keep receiving.
            tool_call = getattr(response, "tool_call", None)
            if tool_call is not None:
                task = asyncio.create_task(
                    dispatch_tool_call(
                        tool_call,
                        session,
                        peripherals,
                        state,
                        maps_api_key,
                        navigator,
                    )
                )
                tool_tasks.add(task)
                task.add_done_callback(_finish_tool_task(tool_tasks))
                continue

            speaking, mute_model_audio = await handle_live_response(
                response,
                peripherals,
                audio_queue,
                speaking=speaking,
                model_idle=model_idle,
                mute_model_audio=mute_model_audio,
            )

        if not received_response:
            raise RuntimeError(
                "Gemini Live response stream ended without a response."
            )


class _ToolCalls:
    def __init__(self, function_calls: list) -> None:
        self.function_calls = function_calls


def _split_tool_calls(tool_call: Any) -> tuple[_ToolCalls | None, _ToolCalls | None, _ToolCalls | None]:
    camera_names = {ZOOM_TOOL, FOCUS_TOOL}
    camera, location, unknown = [], [], []
    for call in tool_call.function_calls or ():
        name = getattr(call, "name", None)
        if name in camera_names:
            camera.append(call)
        elif name in LOCATION_TOOL_NAMES:
            location.append(call)
        else:
            unknown.append(call)
    return (
        _ToolCalls(camera) if camera else None,
        _ToolCalls(location) if location else None,
        _ToolCalls(unknown) if unknown else None,
    )


async def dispatch_tool_call(
    tool_call: Any,
    session: Any,
    peripherals: CompanionPeripherals,
    state: VisionState,
    maps_api_key: str,
    navigator: NavigationController | None = None,
) -> None:
    """Send camera calls to the camera handler and location calls to Maps."""
    camera_call, location_call, unknown_call = _split_tool_calls(tool_call)
    if camera_call is not None:
        await handle_tool_call(camera_call, session, peripherals.camera, state)
    if unknown_call is not None:
        await handle_tool_call(unknown_call, session, peripherals.camera, state)
    if location_call is not None:
        await handle_location_tool_call(
            location_call,
            session,
            peripherals.location,
            maps_api_key,
            navigator,
        )


def _finish_tool_task(tool_tasks: set):
    def done(task: asyncio.Task) -> None:
        tool_tasks.discard(task)
        if not task.cancelled() and task.exception() is not None:
            print(f"[Live] Tool call failed: {task.exception()}", flush=True)

    return done


async def play_queued_audio(
    peripherals: CompanionPeripherals,
    audio_queue: asyncio.Queue[AudioOutputFrame],
) -> None:
    """Play model audio in a separate task so events remain responsive."""
    while True:
        frame = await audio_queue.get()
        try:
            await peripherals.audio_output.play(frame)
        finally:
            audio_queue.task_done()


async def handle_live_response(
    response: Any,
    peripherals: CompanionPeripherals,
    audio_queue: asyncio.Queue[AudioOutputFrame],
    speaking: bool = False,
    model_idle: asyncio.Event | None = None,
    mute_model_audio: bool = False,
) -> tuple[bool, bool]:
    """Queue PCM chunks, or flush queued/current audio on interruption.

    Returns (speaking, mute_model_audio). mute_model_audio stays True for the
    rest of a turn after a start/stop-recording command so Gemini's reply is
    discarded and only the device announcement is heard.
    """
    server_content = response.server_content
    if server_content is None:
        return speaking, mute_model_audio

    heard = getattr(server_content, "input_transcription", None)
    if heard is not None and getattr(heard, "text", None):
        print(f"[You] {heard.text}", flush=True)
        # The device handles "start/stop recording" itself (not Gemini).
        handled, phrase = await _maybe_handle_recording_command(heard.text)
        if handled:
            mute_model_audio = True
            # Free the speaker first, then announce on Iris's Voice HAT path.
            await _mute_model_playback(peripherals, audio_queue)
            speaking = False
            if model_idle is not None:
                model_idle.set()
            if phrase:
                await _announce(phrase, audio_output=peripherals.audio_output)
    said = getattr(server_content, "output_transcription", None)
    if said is not None and getattr(said, "text", None):
        if mute_model_audio:
            print(f"[Iris] (muted recording reply) {said.text}", flush=True)
        else:
            print(f"[Iris] {said.text}", flush=True)

    if server_content.interrupted:
        await _mute_model_playback(peripherals, audio_queue)
        if speaking:
            print("[Live] Interrupted: stopped Gemini playback.", flush=True)
        speaking = False
        if model_idle is not None:
            model_idle.set()

    model_turn = server_content.model_turn
    if model_turn is not None:
        for part in model_turn.parts or ():
            inline_data = part.inline_data
            if inline_data is None:
                continue

            mime_type = inline_data.mime_type or ""
            if not mime_type.startswith("audio/pcm"):
                continue
            if f"rate={AUDIO_OUTPUT_SAMPLE_RATE_HZ}" not in mime_type:
                raise ValueError(
                    "Gemini audio must be 24 kHz PCM; received "
                    f"{mime_type!r}."
                )
            if not isinstance(inline_data.data, bytes):
                raise TypeError("Gemini PCM audio data must be bytes.")

            if mute_model_audio:
                # Drop Gemini's spoken reply; the device already announced.
                continue

            if not speaking:
                print("[Live] Speaking: playing Gemini audio.", flush=True)
                speaking = True
                if model_idle is not None:
                    model_idle.clear()

            audio_queue.put_nowait(AudioOutputFrame(pcm=inline_data.data))

    if server_content.turn_complete:
        if speaking:
            print("[Live] Gemini finished speaking.", flush=True)
            speaking = False
        # Always release waiters (nav cues) even for text-only / empty turns.
        if model_idle is not None:
            model_idle.set()
        mute_model_audio = False

    return speaking, mute_model_audio


# Told to Gemini at the start of every question, so it always knows if it
# has a live picture. Without this, when the camera is off Gemini keeps
# describing old pictures it still remembers.
CAMERA_ON_NOTE = (
    "[Camera note: the camera is ON. Pictures sent during this question are "
    "live. Answer only from them.]"
)
CAMERA_OFF_NOTE = (
    "[Camera note: the camera is OFF. You have NO current picture. Do not "
    "describe anything from earlier pictures. If this question needs the "
    "camera, ask the user to press the camera button.]"
)

# Taps shorter than this get padded with silence (see end_talking).
MIN_TALK_S = 1.0
# 0.5 s of silence: 16 kHz, mono, 16-bit = 2 bytes per sample.
SILENCE_PCM = bytes(16000 * 2 // 2)
# Short pad so navigation cue turns are never empty audio activities.
NAV_CUE_SILENCE_PCM = bytes(16000 * 2 // 10)  # 0.1 s


async def listen_for_button_events(
    peripherals: CompanionPeripherals,
    session: Any,
    state: VisionState | None = None,
    user_idle: asyncio.Event | None = None,
) -> None:
    """Hold Space to talk. Press C once to turn the camera on, again to turn it off."""
    from google.genai import types

    if state is None:
        state = VisionState()
    background: set[asyncio.Task] = set()

    question_streamer: asyncio.Task | None = None
    talk_started = 0.0
    told_camera_on = False

    async def tell_camera_on() -> None:
        """Camera turned on mid-question: tell Gemini before the first picture."""
        nonlocal told_camera_on
        if not told_camera_on:
            told_camera_on = True
            await session.send_realtime_input(text=CAMERA_ON_NOTE)

    async def send_picture(label: str | None = None) -> bool:
        """Send one fresh camera picture to Gemini (if the camera is on)."""
        camera = peripherals.camera
        camera_on = bool(
            getattr(camera, "is_on", getattr(camera, "_enabled", False))
        )
        if not camera_on:
            return False
        fresh = getattr(camera, "_fresh_frame", None)
        if fresh is None:
            return False
        frame = await fresh()
        if frame is None:
            return False
        if label is not None:
            save_debug_frame(frame, label)
        await tell_camera_on()
        await session.send_realtime_input(
            video=types.Blob(data=frame.jpeg, mime_type="image/jpeg")
        )
        return True

    async def stream_question_pictures() -> None:
        """While the user is talking, send a picture every second.

        Gemini uses pictures that arrive DURING the question. A single
        picture sent right as the user lets go of Talk gets ignored.
        """
        try:
            while True:
                await send_picture()
                await asyncio.sleep(1 / VIDEO_FRAMES_PER_SECOND)
        except asyncio.CancelledError:
            pass

    async def start_talking() -> None:
        nonlocal question_streamer, talk_started, told_camera_on
        if user_idle is not None:
            user_idle.clear()
        talk_started = time.monotonic()
        await session.send_realtime_input(activity_start=types.ActivityStart())
        # Tell Gemini right away whether it has a live picture.
        camera = peripherals.camera
        told_camera_on = bool(
            getattr(camera, "is_on", getattr(camera, "_enabled", False))
        )
        await session.send_realtime_input(
            text=CAMERA_ON_NOTE if told_camera_on else CAMERA_OFF_NOTE
        )
        # New question: camera back to 1x and retry limits reset.
        state.reset_view()
        state.touch()  # keeps the camera from auto-turning-off mid-use
        new_question = getattr(peripherals.camera, "new_question", None)
        if new_question is not None:
            await new_question()
        # Send pictures while the user asks. Runs even if the camera is off,
        # so turning it on mid-question still works (send_picture skips
        # while it's off).
        question_streamer = asyncio.create_task(stream_question_pictures())

    async def end_talking() -> None:
        nonlocal question_streamer
        if question_streamer is not None:
            question_streamer.cancel()
            await asyncio.gather(question_streamer, return_exceptions=True)
            question_streamer = None
        # One last picture of the view when the question ends, then give
        # Gemini a moment to take it in before it starts answering.
        if await send_picture(label="question"):
            print("[Vision] Sent pictures with your question.", flush=True)
            await asyncio.sleep(0.3)
        # Very quick tap = almost no audio in the question. Gemini rejects
        # that (error 1007 "Precondition check failed") and closes the
        # connection, so pad the question with a little silence.
        if time.monotonic() - talk_started < MIN_TALK_S:
            await session.send_realtime_input(
                audio=types.Blob(data=SILENCE_PCM, mime_type="audio/pcm;rate=16000")
            )
        await session.send_realtime_input(activity_end=types.ActivityEnd())
        if user_idle is not None:
            user_idle.set()

    tasks = (
        asyncio.create_task(
            listen_for_capture_button(
                peripherals.talk_button,
                peripherals.audio_input.start_capture,
                peripherals.audio_input.stop_capture,
                lambda: send_audio_frames(peripherals, session),
                status_label="Listening (sending microphone audio)",
                on_capture_started=start_talking,
                on_capture_stopped=end_talking,
                combo_check=lambda: getattr(
                    peripherals.camera_button, "_pressed", False
                ),
            )
        ),
        asyncio.create_task(
            listen_for_camera_toggle(
                peripherals.camera_button,
                peripherals.camera,
                (lambda: send_video_frames(peripherals, session))
                if STREAM_CAMERA_FRAMES
                else (lambda: keep_camera_running(peripherals)),
                state,
                play_sound=lambda pcm: _play_sound(peripherals, pcm, background),
                combo_check=lambda: getattr(
                    peripherals.talk_button, "_pressed", False
                ),
            )
        ),
        asyncio.create_task(
            listen_for_volume_button(
                peripherals.volume_up_button,
                peripherals.audio_output,
                steps=VOLUME_STEP,
                label="up",
            )
        ),
        asyncio.create_task(
            listen_for_volume_button(
                peripherals.volume_down_button,
                peripherals.audio_output,
                steps=-VOLUME_STEP,
                label="down",
            )
        ),
    )
    try:
        done, _ = await asyncio.wait(
            tasks,
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in done:
            task.result()
        raise RuntimeError("A peripheral button event stream ended unexpectedly.")
    finally:
        if question_streamer is not None:
            question_streamer.cancel()
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def listen_for_volume_button(
    button: Button,
    audio_output: AudioOutput,
    *,
    steps: int,
    label: str,
) -> None:
    """Press once to nudge playback volume up or down."""
    events = button.events().__aiter__()
    while True:
        event = await anext(events)
        if event.pressed:
            level = audio_output.adjust_volume(steps)
            print(f"[Live] Volume {label}: {level}/{VOLUME_MAX}.", flush=True)


async def listen_for_capture_button(
    button: Button,
    start_capture: Callable[[], Awaitable[None]],
    stop_capture: Callable[[], Awaitable[None]],
    send_frames: Callable[[], Awaitable[None]],
    status_label: str,
    on_capture_stopped: Callable[[], Awaitable[None]] | None = None,
    on_capture_started: Callable[[], Awaitable[None]] | None = None,
    combo_check: Callable[[], bool] | None = None,
) -> None:
    """Start streaming while a button is held, then stop on release."""
    events = button.events().__aiter__()
    next_event = asyncio.create_task(anext(events))
    sender: asyncio.Task[None] | None = None

    try:
        while True:
            waiting = {next_event}
            if sender is not None:
                waiting.add(sender)
            done, _ = await asyncio.wait(
                waiting,
                return_when=asyncio.FIRST_COMPLETED,
            )

            if next_event in done:
                event = next_event.result()
                next_event = asyncio.create_task(anext(events))

                if event.pressed and sender is None:
                    if combo_check is not None:
                        await asyncio.sleep(SETUP_COMBO_WINDOW)
                        if combo_check():
                            continue  # Camera also held: setup gesture, not talk.
                    if on_capture_started is not None:
                        await on_capture_started()
                    await start_capture()
                    sender = asyncio.create_task(send_frames())
                    print(f"[Live] {status_label}.", flush=True)
                elif not event.pressed and sender is not None:
                    await stop_capture()
                    await sender
                    sender = None
                    if on_capture_stopped is not None:
                        await on_capture_stopped()
                    print(f"[Live] Stopped: {status_label}.", flush=True)

            # Surface sender failures promptly instead of leaving a failed
            # camera/audio loop hidden while waiting for the next key event.
            if sender is not None and sender in done:
                sender.result()
                raise RuntimeError(
                    "A capture frame stream ended before its button was released."
                )
    finally:
        if not next_event.done():
            next_event.cancel()
        await asyncio.gather(next_event, return_exceptions=True)

        if sender is not None:
            await stop_capture()
            if not sender.done():
                await sender


# ============================================================
# Camera toggle: press C once = on, press again = off
# ============================================================

# Camera turns itself off after this long with no questions, so it doesn't
# drain the battery or keep sending pictures if the user forgets it's on.
CAMERA_AUTO_OFF_S = 60.0


def make_beep(frequency_hz: float, duration_s: float = 0.12, volume: float = 0.25) -> bytes:
    """A short beep as 24 kHz mono 16-bit PCM (same format as Gemini's audio)."""
    rate = AUDIO_OUTPUT_SAMPLE_RATE_HZ
    count = int(rate * duration_s)
    fade = max(1, int(rate * 0.01))  # 10 ms fade in/out so it doesn't click
    samples = array.array("h")
    for i in range(count):
        envelope = min(1.0, i / fade, (count - 1 - i) / fade)
        value = volume * envelope * math.sin(2 * math.pi * frequency_hz * i / rate)
        samples.append(int(value * 32767))
    return samples.tobytes()


CAMERA_ON_BEEP = make_beep(1200) + make_beep(1600)   # rising = on
CAMERA_OFF_BEEP = make_beep(900) + make_beep(600)    # falling = off


def _play_sound(peripherals: CompanionPeripherals, pcm: bytes, background: set) -> None:
    """Play a beep without waiting for it to finish."""
    task = asyncio.create_task(peripherals.audio_output.play(AudioOutputFrame(pcm=pcm)))
    background.add(task)
    task.add_done_callback(background.discard)


async def listen_for_camera_toggle(
    button: Button,
    camera: Any,
    send_frames: Callable[[], Awaitable[None]],
    state: VisionState,
    play_sound: Callable[[bytes], None] | None = None,
    auto_off_s: float = CAMERA_AUTO_OFF_S,
    combo_check: Callable[[], bool] | None = None,
) -> None:
    """Press C: camera on (rising beep). Press C again: off (falling beep).

    Also turns off by itself after auto_off_s with no questions.
    """
    events = button.events().__aiter__()
    next_event = asyncio.create_task(anext(events))
    sender: asyncio.Task[None] | None = None

    async def turn_on() -> None:
        nonlocal sender
        await camera.start_capture()
        sender = asyncio.create_task(send_frames())
        state.touch()
        if play_sound is not None:
            play_sound(CAMERA_ON_BEEP)
        print("[Live] Camera ON.", flush=True)

    async def turn_off(reason: str) -> None:
        nonlocal sender
        await camera.stop_capture()
        if sender is not None:
            try:
                await asyncio.wait_for(sender, timeout=3)
            except Exception as error:  # a stuck/failed sender shouldn't crash IRIS
                print(f"[Live] Camera sender stopped with: {error!r}", flush=True)
            sender = None
        if play_sound is not None:
            play_sound(CAMERA_OFF_BEEP)
        print(f"[Live] Camera OFF ({reason}).", flush=True)

    try:
        while True:
            waiting = {next_event}
            timeout = None
            if sender is not None:
                waiting.add(sender)
                timeout = max(0.0, state.last_activity + auto_off_s - time.monotonic())

            done, _ = await asyncio.wait(
                waiting, timeout=timeout, return_when=asyncio.FIRST_COMPLETED
            )

            # Nothing happened for a while: auto-off.
            if not done:
                if time.monotonic() - state.last_activity >= auto_off_s:
                    await turn_off("no questions for a while")
                continue

            if next_event in done:
                event = next_event.result()
                next_event = asyncio.create_task(anext(events))
                # Only the press counts; letting go of C does nothing.
                if event.pressed:
                    if combo_check is not None:
                        await asyncio.sleep(SETUP_COMBO_WINDOW)
                        if combo_check():
                            continue  # Talk also held: setup gesture, not camera.
                    if sender is None:
                        await turn_on()
                    else:
                        await turn_off("button")
                continue

            # The picture stream stopped on its own (camera problem).
            if sender is not None and sender in done:
                error = None if sender.cancelled() else sender.exception()
                sender = None
                print(f"[Live] Camera stream stopped: {error!r}", flush=True)
                await camera.stop_capture()
                if play_sound is not None:
                    play_sound(CAMERA_OFF_BEEP)
    finally:
        if not next_event.done():
            next_event.cancel()
        await asyncio.gather(next_event, return_exceptions=True)
        if sender is not None:
            await camera.stop_capture()
            if not sender.done():
                sender.cancel()
            await asyncio.gather(sender, return_exceptions=True)