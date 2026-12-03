# Iris

Handheld voice companion for blind and visually impaired users. Iris runs on a
Raspberry Pi 5 (or a laptop in mock mode) and talks through Google’s Gemini
Live API: hold Talk to speak, get short spoken answers, use the camera for
scene and text help, get walking directions, record incidents, and send an
emergency email with live location.

Domain code lives under `location/`, `vision/`, `gemini/`, and `peripherals/`.
`interfaces.py` defines the async hardware boundary and audio/video frame
formats. Laptop development uses webcam, mic, speaker, and keyboard drivers in
`peripherals/mock.py`.

## Features

- **Voice conversation** — Gemini Live; mic audio only while Talk is held
- **Vision** — camera on/off, zoom and refocus tools, short spoken scene/text help
- **Navigation** — current location, nearby places, English turn-by-turn walking
  cues (Google Maps Routes + Places), off-route and GPS-loss prompts
- **Dashcam recording** — say “start recording” / “stop recording”; clips save
  under `data/recordings/` with camera + mic; device announces start/saved
- **Emergency alert** — hold the emergency button ~5s to email contacts (with
  location) via Gmail; contacts managed in the dashboard
- **Dashboard** — always-on local website for status, contacts, accounts, and
  recordings; contact editing unlocks in **setup mode** (hold Camera + Talk)
- **Volume** — software gain levels 0–10 on playback

## Setup

1. Python 3.10+, create a virtual environment, install `requirements.txt`.
2. Copy `.env.example` to `.env` and fill in keys (see below).
3. Install **ffmpeg** (recording): `brew install ffmpeg` or `sudo apt install ffmpeg`.
4. Optional on Pi for spoken status lines beyond recording (emergency/setup):
   `sudo apt install espeak-ng`. Recording start/stop uses bundled WAVs in
   `assets/announce/` and does not require espeak.
5. Run:

```bash
python main.py
```

Dashboard (started with the app): **http://localhost:8080**  
On the same Wi‑Fi, use the Pi’s LAN IP on port `8080` (override with
`IRIS_WEB_PORT`).

### Environment (`.env`)

| Variable | Purpose |
|----------|---------|
| `DEPLOYMENT_MODE` | `mock` (laptop) or `hardware` (Pi 5) |
| `GEMINI_API_KEY` | Google AI Studio / Gemini API key |
| `GEMINI_LIVE_MODEL` | Default `gemini-3.8-live` |
| `GOOGLE_MAPS_API_KEY` | Routes API + Places API (New) — required in both modes |
| `MOCK_LATITUDE` / `MOCK_LONGITUDE` / `MOCK_LOCATION_ACCURACY_METERS` | Mock GPS only |
| `GPS_SERIAL_PORT` / `GPS_BAUD_RATE` | Hardware GPS (defaults `/dev/serial0`, baud from `.env`) |
| `GMAIL_ADDRESS` / `GMAIL_APP_PASSWORD` | Emergency email sender (Google App Password) |

## Controls

### Laptop (mock)

| Input | Action |
|-------|--------|
| Hold **Space** | Talk (send mic to Gemini) |
| **C** | Toggle camera |
| **Up** / **Down** | Volume |
| Hold **E** ~5s | Emergency alert |
| Hold **C** + **Space** ~2s | Toggle setup mode (edit contacts on dashboard) |

Ask “where am I?”, for directions, or for the nearest gas station to start
guidance. In mock mode Iris simulates walking along the route.

### Raspberry Pi (hardware)

| Button | BCM GPIO | Physical pin |
|--------|----------|--------------|
| Talk | 17 | 11 |
| Camera | 27 | 13 |
| Volume up | 23 | 16 |
| Volume down | 24 | 18 |
| Emergency | 25 | 22 |

Update `*_BUTTON_GPIO` in `peripherals/hardware.py` if your wiring differs.
Hold **Camera + Talk** ~2s for setup mode. Hold **Emergency** ~5s to alert.

## Dashboard and setup mode

The monitoring site runs whenever Iris is on (`web_server.py`):

- Live status (camera, recording, battery, location)
- Emergency contacts (edit only in setup mode; max 5)
- Accounts (admin vs viewer)
- Saved recordings

Contacts and status live under `data/` (gitignored): `contacts.json`,
`status.json`, `recordings/`, etc.

## Raspberry Pi hardware

Hardware mode expects:

- ALSA-default **mic** and **MAX98357A** I2S speaker
- CSI **Camera Module 3 Wide** (Picamera2: `sudo apt install python3-picamera2`;
  use a venv that can import system packages)
- Optional **MAX17048** fuel gauge on I2C for battery % on the dashboard
- **u-blox NEO-M8N** UART GPS

### NEO-M8N GPS (UART)

| NEO-M8N | Pi 5 | Notes |
|---------|------|--------|
| VCC | 3V3 (physical pin 1) | 3.3 V only for this breakout |
| GND | GND (physical pin 6) | |
| TX | GPIO15 / RXD (physical pin 10) | Crossed TX/RX |
| RX | GPIO14 / TXD (physical pin 8) | |
| PPS | leave disconnected | Not used (keeps I2S free) |

OS bring-up (Raspberry Pi OS Bookworm):

1. `sudo raspi-config` → Interface Options → Serial Port: **No** login shell,
   **Yes** serial hardware.
2. In `/boot/firmware/config.txt`: `enable_uart=1`; free the PL011 if needed
   (`dtoverlay=disable-bt`).
3. Remove `console=serial0,115200` from `/boot/firmware/cmdline.txt` if present.
4. `sudo systemctl disable hciuart` if Bluetooth held the UART, then reboot.
5. Confirm `ls -l /dev/serial0` (usually → `/dev/ttyAMA0`).
6. Place the antenna with a clear sky view; a cold start can take several minutes.

Buttons on BCM 17/27 do not conflict with UART on GPIO 14/15. Configure ALSA
defaults and the MAX98357A I2S overlay before `DEPLOYMENT_MODE=hardware`.

Hardware mode does **not** need OpenCV for CSI capture (Picamera2 JPEG /
Pillow). If OpenCV elsewhere fails with `libopenblas.so.0`, install
`sudo apt install libopenblas0`.

## Project layout

| Path | Role |
|------|------|
| `main.py` | Entry point |
| `gemini/` | Live session, tools, announcements, dashboard/status hooks |
| `vision/` | Camera tool instruction and zoom/focus handlers |
| `location/` | GPS, Places, Routes, turn-by-turn navigation |
| `peripherals/` | Pi hardware and laptop mock drivers |
| `recording.py` | Dashcam (ffmpeg / Pi camera + mic tap) |
| `emergency_calls.py` | Gmail alert (+ optional Twilio call path) |
| `web_server.py` | Local dashboard |
| `assets/announce/` | Bundled “Recording started/saved” speech |
| `tests/` | Unit tests |

```bash
python -m unittest discover -s tests -v
```

## Audio / video notes

Mock mode sends 16 kHz mono PCM mic audio and JPEG frames (at most one per
second) to Gemini Live, and plays 24 kHz PCM on the laptop speaker. Keyboard
hooks use `pynput` (may need accessibility permission on some OSes).
