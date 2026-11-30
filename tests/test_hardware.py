import asyncio
import sys
import types
import unittest
from unittest.mock import patch

from config import DeploymentMode, Settings
from interfaces import AudioInputFrame, AudioOutputFrame, ButtonEvent
from peripherals import hardware


class HardwareDriverTests(unittest.IsolatedAsyncioTestCase):
    async def test_hardware_factory_uses_provisional_gpio_assignments(self) -> None:
        created_buttons = []

        class FakeGPIOButton:
            def __init__(self, pin, *, pull_up, bounce_time):
                self.pin = pin
                self.pull_up = pull_up
                self.bounce_time = bounce_time
                self.when_pressed = None
                self.when_released = None
                created_buttons.append(self)

            def close(self) -> None:
                pass

        gpiozero = types.ModuleType("gpiozero")
        gpiozero.Button = FakeGPIOButton
        settings = Settings(
            mode=DeploymentMode.HARDWARE,
            gemini_api_key="test-key",
            gemini_live_model="test-model",
            google_maps_api_key="maps-key",
            gps_serial_port="/dev/gps-test",
            gps_baud_rate=9600,
        )

        with patch.dict(sys.modules, {"gpiozero": gpiozero}):
            peripherals = hardware.create_peripherals(settings)

        self.assertIsInstance(peripherals.audio_input, hardware.PiAudioInput)
        self.assertIsInstance(peripherals.audio_output, hardware.PiAudioOutput)
        self.assertIsInstance(peripherals.camera, hardware.PiCamera)
        self.assertIsInstance(peripherals.location, hardware.NeoM8NLocation)
        self.assertEqual(peripherals.location._port, "/dev/gps-test")
        self.assertEqual(peripherals.location._baud_rate, 9600)
        self.assertEqual(
            [device.pin for device in created_buttons],
            [
                hardware.TALK_BUTTON_GPIO,
                hardware.CAMERA_BUTTON_GPIO,
                hardware.VOLUME_UP_BUTTON_GPIO,
                hardware.VOLUME_DOWN_BUTTON_GPIO,
                hardware.EMERGENCY_BUTTON_GPIO,
            ],
        )
        self.assertEqual(
            [device.pull_up for device in created_buttons],
            [True, True, True, True, True],
        )
        peripherals.location.apply_nmea_for_tests(
            "$GPGGA,123519,4807.038,N,01131.000,E,1,08,0.9,545.4,M,46.9,M,,*47"
        )
        fix = await peripherals.location.current_fix()
        self.assertAlmostEqual(fix.latitude, 48.1173, places=4)
        await peripherals.close()

    async def test_gpio_button_publishes_async_press_and_release_events(self) -> None:
        class FakeGPIOButton:
            def __init__(self, *_args, **_kwargs):
                self.when_pressed = None
                self.when_released = None

            def close(self) -> None:
                pass

        gpiozero = types.ModuleType("gpiozero")
        gpiozero.Button = FakeGPIOButton
        with patch.dict(sys.modules, {"gpiozero": gpiozero}):
            button = hardware.PiButton(17)

        async def receive_events():
            events = button.events()
            press_task = asyncio.create_task(anext(events))
            await asyncio.sleep(0)
            button._device.when_pressed()
            pressed = await asyncio.wait_for(press_task, timeout=1)

            release_task = asyncio.create_task(anext(events))
            await asyncio.sleep(0)
            button._device.when_released()
            released = await asyncio.wait_for(release_task, timeout=1)
            await events.aclose()
            return pressed, released

        pressed, released = await receive_events()
        await button.close()

        self.assertEqual(pressed, ButtonEvent(pressed=True, timestamp=pressed.timestamp))
        self.assertEqual(released, ButtonEvent(pressed=False, timestamp=released.timestamp))
        self.assertGreaterEqual(released.timestamp, pressed.timestamp)

    async def test_pi_audio_input_opens_at_device_rate_and_downsamples(self) -> None:
        import array

        class FakeInputStream:
            active = False

            def __init__(self, **kwargs):
                self.kwargs = kwargs
                self.callback = kwargs["callback"]

            def start(self) -> None:
                self.active = True

            def stop(self) -> None:
                # Three stereo frames at 48 kHz → one 16 kHz mono sample after /3.
                samples = array.array("h", [100, 100, 100, 100, 100, 100])
                self.callback(samples.tobytes(), 3, None, None)
                self.active = False

            def close(self) -> None:
                pass

        sounddevice = types.ModuleType("sounddevice")
        sounddevice.RawInputStream = FakeInputStream

        with patch.dict(sys.modules, {"sounddevice": sounddevice}):
            audio_input = hardware.PiAudioInput()
            await audio_input.start_capture()
            stream = audio_input._stream
            await audio_input.stop_capture()
            frames = [frame async for frame in audio_input.frames()]
            await audio_input.close()

        self.assertEqual(stream.kwargs["samplerate"], hardware.DEVICE_SAMPLE_RATE_HZ)
        self.assertEqual(stream.kwargs["channels"], hardware.DEVICE_CHANNELS)
        self.assertEqual(frames, [AudioInputFrame(pcm=array.array("h", [100]).tobytes())])

    async def test_pi_audio_output_upsamples_to_device_rate_and_interrupts(self) -> None:
        import array

        streams = []

        class FakeOutputStream:
            active = False

            def __init__(self, **kwargs):
                self.kwargs = kwargs
                self.frames = []
                self.stopped = False
                self.closed = False
                streams.append(self)

            def start(self) -> None:
                self.active = True

            def write(self, pcm: bytes) -> None:
                self.frames.append(pcm)

            def stop(self) -> None:
                self.stopped = True
                self.active = False

            def close(self) -> None:
                self.closed = True

        sounddevice = types.ModuleType("sounddevice")
        sounddevice.RawOutputStream = FakeOutputStream
        sounddevice.PortAudioError = OSError

        with patch.dict(sys.modules, {"sounddevice": sounddevice}):
            audio_output = hardware.PiAudioOutput()
            # Full volume so scale_pcm is a no-op; assert resample path alone.
            from interfaces import VOLUME_MAX

            audio_output.adjust_volume(VOLUME_MAX - audio_output.get_volume())
            # One 24 kHz mono sample → two 48 kHz mono → stereo L/R pair twice.
            await audio_output.play(AudioOutputFrame(pcm=array.array("h", [7]).tobytes()))
            await audio_output.interrupt()

        self.assertEqual(streams[0].kwargs["samplerate"], hardware.DEVICE_SAMPLE_RATE_HZ)
        self.assertEqual(streams[0].kwargs["channels"], hardware.DEVICE_CHANNELS)
        self.assertEqual(streams[0].kwargs["device"], None)
        self.assertEqual(
            streams[0].frames,
            [array.array("h", [7, 7, 7, 7]).tobytes()],
        )
        self.assertTrue(streams[0].stopped)
        self.assertTrue(streams[0].closed)

    def test_audio_resample_helpers(self) -> None:
        import array

        stereo = array.array("h", [10, 30, 20, 40]).tobytes()
        self.assertEqual(
            hardware._stereo_i16_to_mono(stereo),
            array.array("h", [20, 30]).tobytes(),
        )
        pending = bytearray()
        down = hardware._downsample_i16_mono(
            array.array("h", [1, 2, 3, 4, 5]).tobytes(), 3, pending
        )
        self.assertEqual(down, array.array("h", [1]).tobytes())
        self.assertEqual(bytes(pending), array.array("h", [4, 5]).tobytes())
        up = hardware._upsample_i16_mono(array.array("h", [9]).tobytes(), 2)
        self.assertEqual(up, array.array("h", [9, 9]).tobytes())
        self.assertEqual(
            hardware._mono_i16_to_stereo(array.array("h", [5]).tobytes()),
            array.array("h", [5, 5]).tobytes(),
        )

    async def test_hardware_module_import_does_not_require_opencv(self) -> None:
        """Importing/creating peripherals must not load OpenCV (Pi BLAS issue)."""
        import builtins
        import importlib

        real_import = builtins.__import__

        def block_cv2(name, globals=None, locals=None, fromlist=(), level=0):
            if name == "cv2" or name.startswith("cv2."):
                raise ImportError(
                    "libopenblas.so.0: cannot open shared object file: "
                    "No such file or directory"
                )
            return real_import(name, globals, locals, fromlist, level)

        gpiozero = types.ModuleType("gpiozero")

        class FakeGPIOButton:
            def __init__(self, *_args, **_kwargs):
                self.when_pressed = None
                self.when_released = None

            def close(self) -> None:
                pass

        gpiozero.Button = FakeGPIOButton
        settings = Settings(
            mode=DeploymentMode.HARDWARE,
            gemini_api_key="test-key",
            gemini_live_model="test-model",
            google_maps_api_key="maps-key",
            gps_serial_port="/dev/gps-test",
            gps_baud_rate=9600,
        )

        with patch.dict(sys.modules, {"gpiozero": gpiozero, "cv2": None}):
            with patch.object(builtins, "__import__", block_cv2):
                reloaded = importlib.reload(hardware)
                peripherals = reloaded.create_peripherals(settings)
                self.assertIsInstance(peripherals.camera, reloaded.PiCamera)
                self.assertIsInstance(peripherals.location, reloaded.NeoM8NLocation)
                await peripherals.close()

        # Restore the module under its normal import path for later tests.
        importlib.reload(hardware)

    async def test_pi_camera_captures_jpeg_without_opencv(self) -> None:
        class FakePicamera2:
            def __init__(self) -> None:
                self.started = False
                self.closed = False
                self.config = None
                self.capture_file_calls = 0
                self.controls = []
                self.sensor_resolution = (3280, 2464)
                self.camera_controls = {}
                self.camera_properties = {
                    "ScalerCropMaximum": (0, 0, 3280, 2464),
                    "PixelArraySize": (3280, 2464),
                }
                self._crop = (0, 280, 3280, 1845)

            def create_preview_configuration(self, main, sensor=None):
                self.config = main
                self.sensor = sensor
                return {"main": main, "sensor": sensor}

            def configure(self, config) -> None:
                self.applied = config

            def start(self) -> None:
                self.started = True

            def set_controls(self, controls) -> None:
                self.controls.append(controls)
                if "ScalerCrop" in controls:
                    self._crop = controls["ScalerCrop"]

            def capture_metadata(self):
                return {"ScalerCrop": self._crop}

            def capture_file(self, file_output, format=None) -> None:
                self.capture_file_calls += 1
                self.assert_format = format
                file_output.write(b"\xff\xd8picamera-jpeg\xff\xd9")

            def capture_array(self):
                raise AssertionError(
                    "capture_array should not be used when capture_file works"
                )

            def stop(self) -> None:
                self.started = False

            def close(self) -> None:
                self.closed = True

        picamera2 = types.ModuleType("picamera2")
        picamera2.Picamera2 = FakePicamera2

        with patch.dict(sys.modules, {"picamera2": picamera2, "cv2": None}):
            with patch.object(hardware, "CAMERA_WARM_UP_S", 0):
                camera = hardware.PiCamera()
                self.assertFalse(camera.is_on)
                await camera.start_capture()
                self.assertTrue(camera.is_on)
                fake = camera._camera
                frames = camera.frames()
                frame = await asyncio.wait_for(anext(frames), timeout=2)
                fresh = await camera._fresh_frame()
                zoom = await camera.zoom_to(2.0, 0.5, 0.5)
                focus = await camera.retry_autofocus()
                await camera.stop_capture()
                self.assertFalse(camera.is_on)
                await frames.aclose()
                await camera.close()

        self.assertGreaterEqual(fake.capture_file_calls, 3)
        self.assertEqual(fake.assert_format, "jpeg")
        self.assertEqual(frame.jpeg, b"\xff\xd8picamera-jpeg\xff\xd9")
        self.assertEqual(fresh.jpeg, b"\xff\xd8picamera-jpeg\xff\xd9")
        self.assertEqual(zoom["status"], "ok")
        self.assertEqual(zoom["zoom_level"], 2.0)
        self.assertIn("ScalerCrop", fake.controls[0])
        self.assertEqual(focus["status"], "not_supported")
        self.assertIsNotNone(zoom.get("frame"))

    async def test_pi_camera_falls_back_to_pillow_when_capture_file_unavailable(
        self,
    ) -> None:
        class FakeImage:
            def __init__(self, _array) -> None:
                pass

            def save(self, buffer, format=None) -> None:
                if format != "JPEG":
                    raise AssertionError(f"expected JPEG, got {format!r}")
                buffer.write(b"\xff\xd8pillow-jpeg\xff\xd9")

        class FakePicamera2:
            def __init__(self) -> None:
                self.started = False
                self.closed = False
                self.sensor_resolution = (3280, 2464)
                self.camera_controls = {}
                self.camera_properties = {
                    "ScalerCropMaximum": (0, 0, 3280, 2464),
                    "PixelArraySize": (3280, 2464),
                }

            def create_preview_configuration(self, main, sensor=None):
                return {"main": main, "sensor": sensor}

            def configure(self, config) -> None:
                pass

            def start(self) -> None:
                self.started = True

            def set_controls(self, controls) -> None:
                pass

            def capture_file(self, file_output, format=None) -> None:
                raise RuntimeError("JPEG still capture not configured")

            def capture_array(self):
                # Minimal ndarray-like object: supports the BGR↔RGB flip.
                import numpy as np

                return np.zeros((2, 2, 3), dtype=np.uint8)

            def stop(self) -> None:
                self.started = False

            def close(self) -> None:
                self.closed = True

        picamera2 = types.ModuleType("picamera2")
        picamera2.Picamera2 = FakePicamera2
        pil = types.ModuleType("PIL")
        pil_image = types.ModuleType("PIL.Image")
        pil_image.fromarray = FakeImage
        pil.Image = pil_image

        with patch.dict(
            sys.modules,
            {
                "picamera2": picamera2,
                "PIL": pil,
                "PIL.Image": pil_image,
                "cv2": None,
            },
        ):
            with patch.object(hardware, "CAMERA_WARM_UP_S", 0):
                camera = hardware.PiCamera()
                await camera.start_capture()
                frames = camera.frames()
                frame = await asyncio.wait_for(anext(frames), timeout=2)
                await camera.stop_capture()
                await frames.aclose()
                await camera.close()

        self.assertEqual(frame.jpeg, b"\xff\xd8pillow-jpeg\xff\xd9")
