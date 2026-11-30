"""IRIS setup-mode website -- the local dashboard you open in a browser.
 
This is the web page that opens when the user holds Camera + Talk to enter
setup mode. Run it on your laptop and go to http://localhost:5000 -- you can
sign up, log in, and add emergency contacts. The contacts you add here are
saved to the SAME file emergency_calls.py reads (~/.iris/contacts.json), so
adding a contact in the browser means the emergency feature will call them.
 
Run it:
    python web_server.py
Then open your browser to:
    http://localhost:5000
 
No Flask, no pip install -- only Python's built-in modules. Free, runs off
your own laptop. (It's only reachable on your machine while it's running,
which is exactly how a device's own setup page works.)
"""
 
import json
import os
import re
import hashlib
import secrets
import socket
import logging
from pathlib import Path
from urllib.parse import urlparse, parse_qs
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
 
# Reuse the real emergency code so the website and the alert feature agree on
# where contacts live and how phone numbers are cleaned up.
import emergency_calls
# The dashcam recorder -- we read its saved clip list to show on the dashboard.
import recording
 
logger = logging.getLogger(__name__)
 
# Listen on 0.0.0.0 so other devices on the SAME WiFi can reach the dashboard
# at this machine's local IP (not just this machine's own localhost). Family on
# the same network can open it; it is still NOT on the public internet.
HOST = "0.0.0.0"
PORT = int(os.getenv("IRIS_WEB_PORT", "5000"))
 
CONTACTS_PATH = emergency_calls.CONTACTS_PATH            # data/contacts.json
ACCOUNT_PATH = CONTACTS_PATH.parent / "account.json"     # old single account (migrated)
ACCOUNTS_PATH = CONTACTS_PATH.parent / "accounts.json"   # all accounts (admin + viewers)
STATUS_PATH = CONTACTS_PATH.parent / "status.json"       # live device status (app writes it)
 
 
MAX_CONTACTS = 5          # most emergency contacts the device will keep/call
 
 
def _read_status() -> dict:
    """The device's live status, written by the running app."""
    try:
        return json.loads(STATUS_PATH.read_text())
    except (OSError, ValueError):
        return {}
 
 
def _editing_allowed() -> bool:
    """Contacts can be edited only while the device is in setup mode. If there
    is no status file at all (app not running, e.g. standalone testing), don't
    lock, so the page still works on its own."""
    status = _read_status()
    if not status:
        return True
    return bool(status.get("editing_allowed", False))
 
# Logged-in browser sessions (token -> account id). In memory only: restarting
# the server logs everyone out. We store the id (not the role) so permission
# changes take effect immediately, without the person signing in again.
SESSIONS: dict[str, int] = {}
 
 
# ============================================================
# Storage helpers (contacts + the one account)
# ============================================================
 
def _ensure_dir() -> None:
    CONTACTS_PATH.parent.mkdir(parents=True, exist_ok=True)
 
 
def _load_contacts() -> list[dict]:
    """Read contacts.json as a plain list of dicts (keeps id/name/phone/priority)."""
    try:
        raw = json.loads(CONTACTS_PATH.read_text())
    except (FileNotFoundError, ValueError, OSError):
        return []
    if isinstance(raw, dict):                      # tolerate {"contacts":[...]}
        raw = raw.get("contacts") or []
    out = []
    for i, item in enumerate(raw if isinstance(raw, list) else [], start=1):
        if not isinstance(item, dict):
            continue
        out.append({
            "id": item.get("id") or i,
            "name": str(item.get("name", "")).strip(),
            "email": str(item.get("email", "")).strip(),
            "phone": str(item.get("phone", "")).strip(),
            "priority": int(item.get("priority", 1) or 1),
        })
    out.sort(key=lambda c: c["priority"])
    return out
 
 
def _save_contacts(contacts: list[dict]) -> None:
    """Write contacts.json in the format emergency_calls.py expects, chmod 600."""
    _ensure_dir()
    CONTACTS_PATH.write_text(json.dumps(contacts, indent=2))
    try:
        os.chmod(CONTACTS_PATH, 0o600)             # keep contacts private
    except OSError:
        pass
 
 
def _hash_password(password: str, salt: str) -> str:
    """Salted PBKDF2 hash -- we never store the raw password."""
    return hashlib.pbkdf2_hmac(
        "sha256", password.encode(), salt.encode(), 100_000
    ).hex()
 
 
# ---- Accounts: one admin (full control) + viewers (limited) --------------
#
# Each account: {id, name, email, salt, hash, role, can_view_recordings}.
#   role "admin"  -> full control: edit contacts (in setup mode), delete
#                    recordings, manage accounts, watch recordings.
#   role "viewer" -> monitoring only. Can watch recordings ONLY if the admin
#                    turned that on for them (can_view_recordings).
# The FIRST account created becomes the admin; after that only the admin can
# add more accounts.
 
def _load_accounts() -> list[dict]:
    try:
        data = json.loads(ACCOUNTS_PATH.read_text())
        return data if isinstance(data, list) else []
    except (FileNotFoundError, ValueError, OSError):
        pass
    # One-time migration: an older single-account file becomes the admin.
    try:
        old = json.loads(ACCOUNT_PATH.read_text())
        if isinstance(old, dict) and old.get("email"):
            migrated = [{
                "id": 1, "name": old.get("name", "Admin"), "email": old["email"],
                "salt": old.get("salt", ""), "hash": old.get("hash", ""),
                "role": "admin", "can_view_recordings": True,
            }]
            _save_accounts(migrated)
            return migrated
    except (FileNotFoundError, ValueError, OSError):
        pass
    return []
 
 
def _save_accounts(accounts: list[dict]) -> None:
    _ensure_dir()
    ACCOUNTS_PATH.write_text(json.dumps(accounts, indent=2))
    try:
        os.chmod(ACCOUNTS_PATH, 0o600)          # password hashes live here
    except OSError:
        pass
 
 
def _find_by_email(email: str):
    email = (email or "").strip().lower()
    for a in _load_accounts():
        if a.get("email") == email:
            return a
    return None
 
 
def _find_by_id(account_id):
    for a in _load_accounts():
        if a.get("id") == account_id:
            return a
    return None
 
 
def _public_account(a: dict) -> dict:
    """An account without its secrets, for sending to the browser."""
    return {
        "id": a.get("id"), "name": a.get("name"), "email": a.get("email"),
        "role": a.get("role", "viewer"),
        "can_view_recordings": bool(a.get("can_view_recordings")),
    }
 
 
def _try_add_contact(name: str, phone_raw: str, email: str = "") -> str:
    """Add someone to the emergency contacts too (used by the account form).
    Email is the active alert channel, so the account's email is used here.
    Respects setup mode and the 5-contact cap. Returns a message to show."""
    phone = emergency_calls._normalize_phone(phone_raw) or ""
    email = (email or "").strip()
    if not (email or phone):
        return "Account created, but no email or phone, so they weren't added as an emergency contact."
    if not _editing_allowed():
        return "Account created. To also add them as an emergency contact, enter setup mode on the device first."
    contacts = _load_contacts()
    if len(contacts) >= MAX_CONTACTS:
        return f"Account created, but you already have {MAX_CONTACTS} emergency contacts (the max)."
    next_id = max([c.get("id", 0) for c in contacts], default=0) + 1
    order = max([c.get("priority", 0) for c in contacts], default=0) + 1
    contacts.append({"id": next_id, "name": name.strip(), "phone": phone,
                     "email": email, "priority": min(MAX_CONTACTS, order)})
    _save_contacts(contacts)
    return f"Also added as emergency contact (#{min(MAX_CONTACTS, order)})."
 
 
def _create_account(name, email, password, role="viewer", can_view_recordings=False) -> dict:
    accounts = _load_accounts()
    salt = secrets.token_hex(16)
    new_id = max([a.get("id", 0) for a in accounts], default=0) + 1
    account = {
        "id": new_id, "name": name.strip(), "email": email.strip().lower(),
        "salt": salt, "hash": _hash_password(password, salt),
        "role": role, "can_view_recordings": bool(can_view_recordings),
    }
    accounts.append(account)
    _save_accounts(accounts)
    return account
 
 
def _new_session(account_id: int) -> str:
    token = secrets.token_urlsafe(24)
    SESSIONS[token] = account_id
    return token
 
 
# ============================================================
# The web page (dark/teal IRIS dashboard)
# ============================================================
 
PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>IRIS Family Dashboard</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap">
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.min.css">
<script src="https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.min.js"></script>
<style>
  :root{
    --bg:#0e1420;--surface:#151d2a;--surface2:#1d2838;--surface3:#243247;--line:#2a3650;
    --accent:#2dd4bf;--accent-dim:rgba(45,212,191,.12);
    --fg:#eef2f8;--muted:#9aa7bd;--faint:#5f6c82;
    --ok:#34d399;--ok-dim:rgba(52,211,153,.12);--warn:#fbbf24;--crit:#fb7185;
    --radius:16px;--maxw:1040px;
    --sans:"Inter",system-ui,sans-serif;--display:"Space Grotesk","Inter",sans-serif;
    color-scheme:dark;
  }
  *{box-sizing:border-box}html,body{height:100%}
  [hidden]{display:none!important}   /* make the hidden attribute always win over id rules */
  body{margin:0;color:var(--fg);font-family:var(--sans);line-height:1.5;padding:0 16px;
    background:var(--bg);
    background-image:radial-gradient(1100px 520px at 50% -340px,rgba(45,212,191,.10),transparent 70%);
    background-repeat:no-repeat;background-attachment:fixed;-webkit-font-smoothing:antialiased}
  h1,h2,h3{font-family:var(--display);margin:0;letter-spacing:-.01em}
  button{font-family:inherit;cursor:pointer}input,select{font-family:inherit}
  .mono{font-variant-numeric:tabular-nums}
  /* ---- brand mark ---- */
  .brand{display:flex;align-items:center;gap:11px}
  .brand .mark{width:34px;height:34px;border-radius:10px;flex-shrink:0;display:grid;place-items:center;
    background:linear-gradient(150deg,var(--accent),#14b8a6);box-shadow:0 6px 18px -6px rgba(45,212,191,.6)}
  .brand .mark svg{width:19px;height:19px;display:block}
  .brand .logo{font-family:var(--display);font-weight:700;font-size:20px;letter-spacing:.14em;color:var(--fg)}
  .brand .tag{color:var(--muted);font-size:12.5px}
  /* ---- login ---- */
  #login{min-height:100%;display:flex;align-items:center;justify-content:center;padding-block:40px}
  .card{background:var(--surface);border:1px solid var(--line);border-radius:var(--radius)}
  .login-card{width:100%;max-width:412px;padding:32px 30px;box-shadow:0 30px 70px -40px rgba(0,0,0,.8)}
  .login-card .brand{margin-bottom:6px}.login-card .brand .logo{font-size:23px}
  .login-head{font-family:var(--display);font-size:25px;font-weight:600;margin:22px 0 4px}
  .login-head+.sub{margin-bottom:2px}
  .setup-note{display:flex;gap:11px;background:var(--accent-dim);border:1px solid rgba(45,212,191,.22);
    border-radius:12px;padding:12px 14px;font-size:12.5px;color:var(--muted);margin:20px 0}
  .setup-note b{color:var(--fg)}.setup-note svg{width:16px;height:16px;flex-shrink:0;color:var(--accent);margin-top:1px}
  label{display:block;font-size:12.5px;color:var(--muted);margin:15px 0 6px;font-weight:500}
  .field{width:100%;background:var(--surface2);border:1px solid var(--line);color:var(--fg);
    border-radius:11px;padding:12px 13px;font-size:14px;transition:border-color .15s,box-shadow .15s}
  .field::placeholder{color:var(--faint)}
  .field:focus{outline:none;border-color:var(--accent);box-shadow:0 0 0 3px var(--accent-dim)}
  .btn{background:var(--accent);color:#052e2a;border:none;border-radius:11px;padding:12px 16px;
    font-weight:700;font-size:14px;width:100%;margin-top:20px;transition:filter .15s,transform .05s}
  .btn:hover{filter:brightness(1.08)}.btn:active{transform:translateY(1px)}
  .btn.secondary{background:transparent;color:var(--fg);border:1px solid var(--line);font-weight:600}
  .btn.secondary:hover{filter:none;border-color:var(--faint);background:var(--surface2)}
  .err{color:var(--crit);font-size:13px;margin-top:12px;min-height:16px}
  /* ---- app shell ---- */
  #app{max-width:var(--maxw);margin:0 auto;padding-block:18px;min-height:100%}
  .topbar{display:flex;align-items:center;justify-content:space-between;gap:12px;
    padding-bottom:16px;border-bottom:1px solid var(--line);margin-bottom:18px;flex-wrap:wrap}
  .who{display:flex;align-items:center;gap:12px;font-size:13px;color:var(--muted)}
  .who b{color:var(--fg);font-weight:600}
  .icon-btn{background:var(--surface2);border:1px solid var(--line);color:var(--muted);
    border-radius:9px;padding:7px 12px;font-size:12.5px;font-weight:600;transition:all .15s}
  .icon-btn:hover{color:var(--fg);border-color:var(--faint)}
  .icon-btn.danger:hover{color:var(--crit);border-color:var(--crit)}
  nav.tabs{display:flex;gap:4px;overflow-x:auto;margin-bottom:22px;
    background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:4px}
  nav.tabs button{background:none;border:none;color:var(--muted);font-size:13.5px;font-weight:600;
    padding:9px 15px;white-space:nowrap;border-radius:8px;transition:all .15s}
  nav.tabs button:hover{color:var(--fg)}
  nav.tabs button[aria-current="true"]{color:var(--fg);background:var(--surface3)}
  .h-row{display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:16px;flex-wrap:wrap}
  .h-row h2{font-size:21px}.sub{color:var(--muted);font-size:13px;margin-top:3px}
  /* ---- overview HERO ---- */
  .hero{position:relative;overflow:hidden;background:var(--surface);border:1px solid var(--line);
    border-radius:var(--radius);padding:24px 26px;display:flex;align-items:center;gap:22px;margin-bottom:14px}
  .hero::before{content:"";position:absolute;inset:0;pointer-events:none;
    background:radial-gradient(420px 220px at 12% 0%,var(--hero-glow,var(--ok-dim)),transparent 72%)}
  .hero .ring{position:relative;flex-shrink:0;width:68px;height:68px;border-radius:50%;
    display:grid;place-items:center;background:var(--hero-glow,var(--ok-dim));color:var(--hero-c,var(--ok))}
  .hero .ring::after{content:"";position:absolute;inset:0;border-radius:50%;
    border:2px solid var(--hero-c,var(--ok));opacity:.55;animation:pulse 2.4s ease-out infinite}
  @keyframes pulse{0%{transform:scale(1);opacity:.55}70%{transform:scale(1.35);opacity:0}100%{opacity:0}}
  @media(prefers-reduced-motion:reduce){.hero .ring::after{animation:none}}
  .hero.off .ring::after{animation:none;opacity:0}
  .hero .ring svg{width:30px;height:30px}
  .hero .htext{position:relative;min-width:0}
  .hero .hstat{font-family:var(--display);font-size:25px;font-weight:600;color:var(--hero-c,var(--fg));line-height:1.15}
  .hero .hsub{color:var(--muted);font-size:13.5px;margin-top:4px}
  /* ---- stat strip ---- */
  .tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(156px,1fr));gap:12px}
  .tile{background:var(--surface);border:1px solid var(--line);border-radius:14px;padding:15px 16px;
    display:flex;align-items:center;gap:13px}
  .tile .tico{width:38px;height:38px;border-radius:10px;flex-shrink:0;display:grid;place-items:center;
    background:var(--surface2);color:var(--muted)}
  .tile .tico svg{width:19px;height:19px}
  .tile .k{font-size:11px;color:var(--muted);text-transform:uppercase;letter-spacing:.07em;font-weight:600}
  .tile .v{font-family:var(--display);font-size:19px;font-weight:600;margin-top:2px;line-height:1.2}
  .dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:7px;vertical-align:middle}
  /* ---- lists / contacts ---- */
  .list{display:flex;flex-direction:column;gap:10px}
  .contact{display:flex;align-items:center;gap:13px;background:var(--surface);border:1px solid var(--line);
    border-radius:13px;padding:14px 16px;transition:border-color .15s}
  .contact:hover{border-color:var(--faint)}
  .contact .avatar{width:40px;height:40px;border-radius:12px;background:var(--accent-dim);color:var(--accent);
    display:flex;align-items:center;justify-content:center;font-family:var(--display);font-weight:700;flex-shrink:0}
  .contact .info{flex:1;min-width:0}.contact .nm{font-weight:600}
  .contact .ph{color:var(--muted);font-size:13px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
  .prio{font-size:10.5px;font-weight:700;letter-spacing:.05em;text-transform:uppercase;border-radius:7px;padding:4px 9px;flex-shrink:0}
  .prio.p1{color:var(--accent);background:var(--accent-dim)}
  .prio.p2{color:var(--warn);background:rgba(251,191,36,.14)}
  .prio.p3{color:var(--muted);background:var(--surface2)}
  .block{background:var(--surface);border:1px solid var(--line);border-radius:var(--radius);padding:18px 19px;margin-top:16px}
  .block h3{font-size:14px;margin-bottom:13px}
  .form-grid{display:grid;grid-template-columns:1fr 1fr;gap:13px}.form-grid .full{grid-column:1/-1}
  @media(max-width:480px){.form-grid{grid-template-columns:1fr}.hero{flex-direction:column;text-align:center}}
  .empty{color:var(--muted);font-size:14px;text-align:center;padding:34px;border:1px dashed var(--line);border-radius:13px}
  .foot-note{color:var(--faint);font-size:12px;margin-top:26px;text-align:center}
  /* ---- live location map ---- */
  .mapcard{background:var(--surface);border:1px solid var(--line);border-radius:var(--radius);overflow:hidden;margin-top:14px}
  .maphead{display:flex;align-items:center;justify-content:space-between;padding:14px 18px 12px;font-family:var(--display);font-weight:600;font-size:14px}
  .maphead .maptag{font-size:10px;font-weight:700;letter-spacing:.05em;color:var(--warn)}
  #map{height:300px;width:100%;background:var(--surface2);z-index:0}
  .mapfoot{padding:11px 18px;font-size:12.5px;color:var(--muted);border-top:1px solid var(--line)}
  .leaflet-container{background:var(--surface2)!important;font-family:var(--sans)}
  .iris-marker{width:16px;height:16px;border-radius:50%;background:var(--accent);border:3px solid #052e2a;
    box-shadow:0 0 0 4px var(--accent-dim),0 0 16px 3px rgba(45,212,191,.55)}
</style>
</head>
<body>
 
<section id="login">
  <div class="card login-card">
    <div class="brand"><span class="mark"><svg viewBox="0 0 24 24" fill="none" stroke="#052e2a" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3l7 3v5c0 4.4-3 7.6-7 9-4-1.4-7-4.6-7-9V6z"/><path d="M9 12l2 2 4-4"/></svg></span><span class="logo">IRIS</span></div>
    <div class="login-head">Welcome back</div>
    <div class="sub">Keep an eye on your family member's device.</div>
    <div class="setup-note"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="5" y="11" width="14" height="10" rx="2"/><path d="M8 11V7a4 4 0 0 1 8 0v4"/></svg>
      <span>First time? Hold <b>Camera + Talk</b> on the device to enter <b>setup mode</b>, then use <b>Create account</b>.</span></div>
    <label for="nm">Your name <span style="color:var(--faint)">(only for Create account)</span></label>
    <input class="field" id="nm" placeholder="e.g. Sarah" autocomplete="off">
    <label for="em">Email</label>
    <input class="field" id="em" type="email" placeholder="you@example.com" autocomplete="off">
    <label for="pw">Password</label>
    <input class="field" id="pw" type="password" placeholder="At least 6 characters" autocomplete="off">
    <div style="display:flex;gap:10px;margin-top:20px">
      <button class="btn" id="signinBtn" type="button" style="margin:0">Sign in</button>
      <button class="btn secondary" id="signupBtn" type="button" style="margin:0">Create account</button>
    </div>
    <div class="err" id="loginErr"></div>
  </div>
</section>
 
<section id="app" hidden>
  <div class="topbar">
    <div class="brand"><span class="mark"><svg viewBox="0 0 24 24" fill="none" stroke="#052e2a" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3l7 3v5c0 4.4-3 7.6-7 9-4-1.4-7-4.6-7-9V6z"/><path d="M9 12l2 2 4-4"/></svg></span><span class="logo">IRIS</span><span class="tag">Family Dashboard</span></div>
    <div class="who"><span id="whoName">Signed in</span>
      <button class="icon-btn" id="logoutBtn">Log out</button></div>
  </div>
  <nav class="tabs" id="tabs">
    <button data-tab="overview" aria-current="true">Overview</button>
    <button data-tab="contacts">Emergency Contacts</button>
    <button data-tab="recordings" id="tabRecordings">Recordings</button>
    <button data-tab="accounts" id="tabAccounts" hidden>Accounts</button>
  </nav>
 
  <div class="panel" id="tab-overview">
    <div class="h-row"><div><h2>Overview</h2><div class="sub">A live look at your family member's device.</div></div></div>
    <div class="hero" id="hero">
      <div class="ring" id="heroRing"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="M20 6L9 17l-5-5"/></svg></div>
      <div class="htext">
        <div class="hstat" id="heroStat">Checking the device&hellip;</div>
        <div class="hsub" id="heroSub">Connecting to your family member's IRIS.</div>
      </div>
    </div>
    <div class="tiles">
      <div class="tile"><div class="tico"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="2" y="7" width="16" height="10" rx="2.2"/><path d="M22 10.5v3"/></svg></div><div><div class="k">Battery</div><div class="v mono" id="tBattery">&mdash;</div></div></div>
      <div class="tile"><div class="tico"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M23 7l-7 5 7 5V7z"/><rect x="1" y="5" width="15" height="14" rx="2.2"/></svg></div><div><div class="k">Camera</div><div class="v" id="tCamera"><span class="dot" style="background:var(--faint)"></span>&hellip;</div></div></div>
      <div class="tile"><div class="tico"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="3.4" fill="currentColor" stroke="none"/></svg></div><div><div class="k">Recording</div><div class="v" id="tRecording"><span class="dot" style="background:var(--faint)"></span>&hellip;</div></div></div>
      <div class="tile"><div class="tico"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 21s7-5.6 7-11a7 7 0 1 0-14 0c0 5.4 7 11 7 11z"/><circle cx="12" cy="10" r="2.5"/></svg></div><div><div class="k">Location <span id="tLocTag" style="font-size:9px">&mdash;</span></div><div class="v mono" id="tLocation" style="font-size:12.5px">&mdash;</div></div></div>
    </div>
    <div class="mapcard">
      <div class="maphead"><span>Live location</span><span class="maptag" id="mapTag">&mdash;</span></div>
      <div id="map"></div>
      <div class="mapfoot" id="mapFoot">Waiting for a location fix&hellip;</div>
    </div>
    <div class="block"><h3>How this works</h3>
      <div class="sub">If your family member holds the emergency button, IRIS emails the contacts on the next tab &mdash; with their live location &mdash; and reads the alert out loud. You can add or change contacts whenever the device is in setup mode.</div></div>
  </div>
 
  <div class="panel" id="tab-contacts" hidden>
    <div class="h-row">
      <div><h2>Emergency Contacts</h2><div class="sub">Alerted in order if your family member needs help. #1 is contacted first.</div></div>
      <button class="icon-btn" id="addBtn">+ Add contact</button>
    </div>
    <div class="setup-note" id="editLock" hidden><span>&#128274;</span>
      <span>Editing is locked. On the device, hold <b>Camera + Talk</b> to enter setup mode, then you can add or remove contacts.</span></div>
    <div class="list" id="contactList"></div>
    <div class="block" id="contactForm" hidden>
      <h3 id="formTitle">Add contact</h3>
      <div class="form-grid">
        <div><label for="cName">Name</label><input class="field" id="cName" placeholder="e.g. Mom"></div>
        <div><label for="cEmail">Email (the alert is sent here)</label><input class="field" id="cEmail" type="email" placeholder="mom@example.com"></div>
        <div><label for="cPhone">Phone (optional, for future calls)</label><input class="field" id="cPhone" placeholder="+1 312 555 0101"></div>
        <div class="full"><label for="cPrio">Order (1 = first, up to 5 contacts)</label>
          <input class="field" id="cPrio" type="number" min="1" max="5" value="1"></div>
      </div>
      <div class="err" id="formErr"></div>
      <div style="display:flex;gap:10px;margin-top:16px">
        <button class="btn" style="width:auto;margin:0" id="saveContact">Save</button>
        <button class="btn secondary" style="width:auto;margin:0" id="cancelContact">Cancel</button>
      </div>
    </div>
    <div class="foot-note">Saved to the device's contacts.json &mdash; the emergency feature reads the same file.</div>
  </div>
 
  <div class="panel" id="tab-recordings" hidden>
    <div class="h-row"><div><h2>Recordings</h2><div class="sub">Clips the device saved &mdash; like a dashcam for incidents.</div></div>
      <button class="icon-btn" id="refreshClips">Refresh</button></div>
    <div class="list" id="clipList"></div>
    <div class="foot-note">Press the record button on the device to start/stop a clip. Saved to the device's recordings folder.</div>
  </div>
 
  <div class="panel" id="tab-accounts" hidden>
    <div class="h-row">
      <div><h2>Accounts</h2><div class="sub">You're the admin. Add family members and choose who can watch recordings.</div></div>
      <button class="icon-btn" id="addAcctBtn">+ Add person</button>
    </div>
    <div class="list" id="acctList"></div>
    <div class="block" id="acctForm" hidden>
      <h3>Add a family member</h3>
      <div class="form-grid">
        <div><label for="aName">Name</label><input class="field" id="aName" placeholder="e.g. Dad"></div>
        <div><label for="aEmail">Email</label><input class="field" id="aEmail" type="email" placeholder="dad@example.com"></div>
        <div class="full"><label for="aPass">Starter password (they can use it to sign in)</label>
          <input class="field" id="aPass" type="password" placeholder="At least 6 characters"></div>
        <div class="full"><label style="display:flex;align-items:center;gap:8px;cursor:pointer">
          <input type="checkbox" id="aRec" style="width:auto"> Allow this person to watch recordings</label></div>
        <div class="full"><label style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
          <input type="checkbox" id="aContact" style="width:auto"> Also add them as an emergency contact
          <span id="aContactNote" style="color:var(--warn);font-size:11px" hidden>&mdash; enter setup mode on the device to enable</span></label></div>
        <div class="full" id="aPhoneWrap" hidden><label for="aPhone">Phone number (for emergency calls)</label>
          <input class="field" id="aPhone" placeholder="+1 312 555 0101"></div>
      </div>
      <div class="err" id="acctErr"></div>
      <div style="display:flex;gap:10px;margin-top:16px">
        <button class="btn" style="width:auto;margin:0" id="saveAcct">Add</button>
        <button class="btn secondary" style="width:auto;margin:0" id="cancelAcct">Cancel</button>
      </div>
    </div>
    <div class="foot-note">Viewers can only monitor. Only you (admin) can edit contacts, delete recordings, and manage accounts.</div>
  </div>
</section>
 
<script>
(function(){
  "use strict";
  var $=function(s){return document.querySelector(s);};
  var token=null, signupMode=false, editingId=null, me=null;
  function isAdmin(){ return me && me.role==="admin"; }
  function canRec(){ return me && (me.role==="admin" || me.can_view_recordings); }
  function esc(s){return String(s).replace(/[&<>"]/g,function(m){return{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[m];});}
  function initials(n){return (n||"?").trim().charAt(0).toUpperCase();}
 
  async function api(path, method, body){
    var opts={method:method,headers:{}};
    if(token) opts.headers["X-Iris-Token"]=token;
    if(body){opts.headers["Content-Type"]="application/json";opts.body=JSON.stringify(body);}
    var r=await fetch(path,opts);
    var data={}; try{data=await r.json();}catch(e){}
    if(!r.ok) throw new Error(data.error||("Request failed ("+r.status+")"));
    return data;
  }
 
  async function doAuth(path){
    var errEl=$("#loginErr");
    errEl.style.color="var(--muted)";
    errEl.textContent="Working...";
    var email=$("#em").value.trim(), pw=$("#pw").value, name=$("#nm").value.trim();
    console.log("[IRIS] auth request", path, "email:", email);
    try{
      var res=await api(path,"POST",{name:name,email:email,password:pw});
      console.log("[IRIS] auth OK", res);
      token=res.token;
      $("#whoName").textContent=(res.name||email)+(res.role==="admin"?" (admin)":"");
      $("#login").hidden=true; $("#app").hidden=false;
      errEl.textContent="";
      await loadMe();
      loadContacts();
      startStatusPolling();
    }catch(err){
      console.log("[IRIS] auth FAILED:", err.message);
      errEl.style.color="var(--crit)";
      errEl.textContent=err.message;
    }
  }
  $("#signinBtn").addEventListener("click",function(){ doAuth("/api/login"); });
  $("#signupBtn").addEventListener("click",function(){ doAuth("/api/signup"); });
 
  $("#logoutBtn").addEventListener("click",function(){
    token=null; $("#app").hidden=true; $("#login").hidden=false;
    $("#pw").value="";
  });
 
  $("#tabs").addEventListener("click",function(e){
    var b=e.target.closest("button[data-tab]"); if(!b) return;
    document.querySelectorAll("#tabs button").forEach(function(x){x.setAttribute("aria-current",x===b);});
    $("#tab-overview").hidden=(b.dataset.tab!=="overview");
    $("#tab-contacts").hidden=(b.dataset.tab!=="contacts");
    $("#tab-recordings").hidden=(b.dataset.tab!=="recordings");
    $("#tab-accounts").hidden=(b.dataset.tab!=="accounts");
    if(b.dataset.tab==="recordings") loadRecordings();
    if(b.dataset.tab==="accounts") loadAccounts();
  });
 
  // ---- who am I + role-based UI ----
  async function loadMe(){
    try{ me=await api("/api/me","GET"); }catch(err){ me=null; }
    applyRole();
  }
  function applyRole(){
    $("#tabRecordings").hidden = !canRec();
    $("#tabAccounts").hidden = !isAdmin();
    // viewers can't add contacts at all; admin add is further gated by setup mode
    $("#addBtn").hidden = !isAdmin();
  }
 
  // ---- accounts (admin only) ----
  async function loadAccounts(){
    var el=$("#acctList");
    try{
      var res=await api("/api/accounts","GET");
      el.innerHTML=(res.accounts||[]).map(function(a){
        if(a.role==="admin"){
          return '<div class="contact"><div class="avatar">'+initials(a.name)+'</div>'
            +'<div class="info"><div class="nm">'+esc(a.name)+' <span class="prio p1">ADMIN</span></div>'
            +'<div class="ph">'+esc(a.email)+'</div></div></div>';
        }
        var checked=a.can_view_recordings?"checked":"";
        return '<div class="contact"><div class="avatar">'+initials(a.name)+'</div>'
          +'<div class="info"><div class="nm">'+esc(a.name)+'</div><div class="ph">'+esc(a.email)+'</div></div>'
          +'<label style="display:flex;align-items:center;gap:6px;font-size:12px;color:var(--muted)">'
          +'<input type="checkbox" data-recacct="'+a.id+'" '+checked+' style="width:auto"> recordings</label>'
          +'<button class="icon-btn danger" data-delacct="'+a.id+'">Remove</button></div>';
      }).join("");
    }catch(err){ el.innerHTML='<div class="empty">'+esc(err.message)+'</div>'; }
  }
  $("#addAcctBtn").addEventListener("click",function(){
    $("#aName").value="";$("#aEmail").value="";$("#aPass").value="";$("#aRec").checked=false;
    $("#aContact").checked=false;$("#aPhone").value="";$("#aPhoneWrap").hidden=true;
    $("#acctErr").textContent="";$("#acctForm").hidden=false;$("#aName").focus();
  });
  $("#aContact").addEventListener("change",function(){ $("#aPhoneWrap").hidden=!this.checked; });
  $("#cancelAcct").addEventListener("click",function(){ $("#acctForm").hidden=true; });
  $("#saveAcct").addEventListener("click",async function(){
    $("#acctErr").textContent="";
    try{
      var res=await api("/api/accounts","POST",{
        name:$("#aName").value.trim(), email:$("#aEmail").value.trim(),
        password:$("#aPass").value, can_view_recordings:$("#aRec").checked,
        add_as_contact:$("#aContact").checked, phone:$("#aPhone").value.trim() });
      $("#acctForm").hidden=true; loadAccounts();
      if(res.contact_note){ alert(res.contact_note); if($("#tab-contacts")) loadContacts(); }
    }catch(err){ $("#acctErr").textContent=err.message; }
  });
  $("#acctList").addEventListener("change",async function(e){
    var t=e.target.closest("[data-recacct]"); if(!t) return;
    try{ await api("/api/accounts/update","POST",{id:parseInt(t.dataset.recacct,10),can_view_recordings:t.checked}); }
    catch(err){ alert(err.message); loadAccounts(); }
  });
  $("#acctList").addEventListener("click",async function(e){
    var d=e.target.closest("[data-delacct]"); if(!d) return;
    if(!confirm("Remove this person's access?")) return;
    try{ await api("/api/accounts/delete","POST",{id:parseInt(d.dataset.delacct,10)}); loadAccounts(); }
    catch(err){ alert(err.message); }
  });
 
  async function loadRecordings(){
    var el=$("#clipList");
    try{
      var res=await api("/api/recordings","GET");
      var list=res.recordings||[];
      if(!list.length){ el.innerHTML='<div class="empty">No recordings yet. Say &ldquo;start recording&rdquo; to the device to make one.</div>'; return; }
      el.innerHTML=list.map(function(c){
        var name=c.file?c.file.split("/").pop():"";
        var player=name
          ? '<video controls preload="metadata" style="width:100%;border-radius:10px;margin-top:10px;background:#000" '
            +'src="/api/recordings/file?name='+encodeURIComponent(name)+'&token='+encodeURIComponent(token)+'"></video>'
          : '<div class="muted" style="font-size:12px;margin-top:8px">No video file for this clip.</div>';
        var del = (name && isAdmin())
          ? '<button class="icon-btn danger" data-delclip="'+esc(name)+'" style="margin-top:10px">Delete</button>'
          : '';
        return '<div class="block" style="margin-top:12px">'
          +'<div style="display:flex;justify-content:space-between;align-items:flex-start;gap:10px">'
          +'<div><div class="nm">'+esc(c.title||"Clip")+'</div>'
          +'<div class="ph">'+esc(c.when||"")+' &middot; '+esc(c.length||"")+' &middot; '+esc(c.trigger||"")+'</div></div>'
          + del + '</div>'
          +player+'</div>';
      }).join("");
    }catch(err){ el.innerHTML='<div class="empty">'+esc(err.message)+'</div>'; }
  }
  $("#refreshClips").addEventListener("click",loadRecordings);
  $("#clipList").addEventListener("click",async function(e){
    var b=e.target.closest("[data-delclip]"); if(!b) return;
    if(!confirm("Delete this recording? This can't be undone.")) return;
    try{ await api("/api/recordings/delete","POST",{name:b.dataset.delclip}); loadRecordings(); }
    catch(err){ alert(err.message); }
  });
 
  async function loadContacts(){
    try{
      var res=await api("/api/contacts","GET");
      renderContacts(res.contacts||[]);
    }catch(err){ $("#contactList").innerHTML='<div class="empty">'+esc(err.message)+'</div>'; }
  }
 
  // ---- live device status (Overview tiles + edit lock) ----
  var statusTimer=null;
  function dot(color){ return '<span class="dot" style="background:'+color+'"></span>'; }
  var _map=null,_marker=null;
  function updateMap(loc){
    var foot=$("#mapFoot");
    if(typeof L==="undefined"){ if(foot) foot.textContent="Map needs an internet connection to load."; return; }
    try{
      if(!_map){
        _map=L.map("map",{zoomControl:true}).setView([loc.lat,loc.lon],15);
        L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png",{maxZoom:19,attribution:"&copy; OpenStreetMap"}).addTo(_map);
        var ico=L.divIcon({className:"",html:'<div class="iris-marker"></div>',iconSize:[16,16],iconAnchor:[8,8]});
        _marker=L.marker([loc.lat,loc.lon],{icon:ico}).addTo(_map);
      } else {
        _marker.setLatLng([loc.lat,loc.lon]); _map.panTo([loc.lat,loc.lon],{animate:true});
      }
      setTimeout(function(){ try{_map.invalidateSize();}catch(e){} },120);
      if(foot) foot.textContent="Centered on "+loc.lat.toFixed(5)+", "+loc.lon.toFixed(5)+" · accuracy ±"+Math.round(loc.accuracy)+" m";
    }catch(e){}
  }
  function applyStatus(s){
    var fresh = s && s.updated && (Date.now()/1000 - s.updated < 8);
    var hero=$("#hero");
    if(hero){
      hero.classList.toggle("off", !fresh);
      if(fresh){
        hero.style.setProperty("--hero-glow","var(--ok-dim)");
        hero.style.setProperty("--hero-c","var(--ok)");
        $("#heroStat").textContent = s.recording ? "Recording in progress" : "Everything looks good";
        $("#heroSub").textContent = "Device online"+(typeof s.battery==="number" ? " · battery "+s.battery+"%" : "")+" · updated just now";
      } else {
        hero.style.setProperty("--hero-glow","rgba(148,167,189,.10)");
        hero.style.setProperty("--hero-c","var(--faint)");
        $("#heroStat").textContent = "Device is offline";
        $("#heroSub").textContent = "IRIS isn't running right now. It'll show here the moment it's on.";
      }
    }
    $("#tBattery").textContent = (s && typeof s.battery==="number") ? (s.battery+"%") : "—";
    $("#tCamera").innerHTML = (s && s.camera_on) ? dot("var(--ok)")+"On" : dot("var(--faint)")+"Off";
    $("#tRecording").innerHTML = (s && s.recording) ? dot("var(--crit)")+"Recording" : dot("var(--faint)")+"Idle";
    var loc = s && s.location;
    if(loc && typeof loc.lat==="number"){
      $("#tLocation").textContent = loc.lat.toFixed(5)+", "+loc.lon.toFixed(5)+" (±"+Math.round(loc.accuracy)+"m)";
      $("#tLocTag").textContent = loc.live ? "GPS" : "MOCK";
      $("#tLocTag").style.color = loc.live ? "var(--ok)" : "var(--warn)";
      $("#mapTag").textContent = loc.live ? "LIVE GPS" : "MOCK";
      $("#mapTag").style.color = loc.live ? "var(--ok)" : "var(--warn)";
      updateMap(loc);
    } else {
      $("#tLocation").textContent = fresh ? "no GPS fix" : "—";
      $("#tLocTag").textContent = "—"; $("#tLocTag").style.color = "var(--faint)";
    }
    // Editing is only allowed in setup mode. If there's no app status at all, treat as editable.
    var locked = fresh ? !s.editing_allowed : false;
    $("#editLock").hidden = !(locked && isAdmin());    // only the admin edits, so only show it to them
    $("#addBtn").disabled = locked;
    $("#addBtn").style.opacity = locked ? "0.4" : "";
    $("#addBtn").style.pointerEvents = locked ? "none" : "";
    // The "also add as emergency contact" option needs setup mode: keep it
    // visible but unclickable, with a note, when editing is locked.
    var ac=$("#aContact");
    if(ac){
      ac.disabled = locked;
      ac.parentElement.style.opacity = locked ? "0.55" : "";
      $("#aContactNote").hidden = !locked;
      if(locked){ ac.checked=false; $("#aPhoneWrap").hidden=true; }
    }
  }
  async function pollStatus(){
    try{ applyStatus(await api("/api/status","GET")); }
    catch(err){ applyStatus(null); }
  }
  function startStatusPolling(){
    pollStatus();
    if(statusTimer) clearInterval(statusTimer);
    statusTimer=setInterval(pollStatus, 2000);
  }
  function renderContacts(list){
    var el=$("#contactList");
    if(!list.length){ el.innerHTML='<div class="empty">No contacts yet. Add the first person IRIS should call.</div>'; return; }
    el.innerHTML=list.map(function(x){
      var actions = isAdmin()
        ? '<button class="icon-btn" data-edit="'+x.id+'">Edit</button>'
          +'<button class="icon-btn danger" data-del="'+x.id+'">Remove</button>'
        : '';
      var pcls = x.priority===1 ? "p1" : (x.priority===2 ? "p2" : "p3");
      return '<div class="contact"><div class="avatar">'+initials(x.name)+'</div>'
        +'<div class="info"><div class="nm">'+esc(x.name)+'</div><div class="ph mono">'+esc(x.email||x.phone||"")+'</div></div>'
        +'<span class="prio '+pcls+'">#'+x.priority+'</span>'
        + actions +'</div>';
    }).join("");
    window._contacts=list;
  }
 
  function openForm(c){
    editingId=c?c.id:null;
    $("#formTitle").textContent=c?"Edit contact":"Add contact";
    $("#cName").value=c?c.name:""; $("#cEmail").value=c?(c.email||""):""; $("#cPhone").value=c?c.phone:""; $("#cPrio").value=c?c.priority:"1";
    $("#formErr").textContent=""; $("#contactForm").hidden=false; $("#cName").focus();
  }
  $("#addBtn").addEventListener("click",function(){ openForm(null); });
  $("#cancelContact").addEventListener("click",function(){ $("#contactForm").hidden=true; });
  $("#saveContact").addEventListener("click",async function(){
    var name=$("#cName").value.trim(), email=$("#cEmail").value.trim(), phone=$("#cPhone").value.trim(), prio=parseInt($("#cPrio").value,10);
    $("#formErr").textContent="";
    if(!name||!email){ $("#formErr").textContent="Name and email are required."; return; }
    try{
      await api("/api/contacts","POST",{id:editingId,name:name,email:email,phone:phone,priority:prio});
      $("#contactForm").hidden=true; loadContacts();
    }catch(err){ $("#formErr").textContent=err.message; }
  });
  $("#contactList").addEventListener("click",async function(e){
    var ed=e.target.closest("[data-edit]"), del=e.target.closest("[data-del]");
    if(ed){ var c=(window._contacts||[]).filter(function(x){return x.id==ed.dataset.edit;})[0]; if(c) openForm(c); }
    if(del){ try{ await api("/api/contacts/delete","POST",{id:parseInt(del.dataset.del,10)}); loadContacts(); }catch(err){} }
  });
})();
</script>
</body>
</html>
"""
 
 
# ============================================================
# HTTP handler
# ============================================================
 
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):          # keep the terminal quiet
        pass
 
    # -- small helpers -------------------------------------------------
    def _send_json(self, obj, status=200):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
 
    def _read_body(self) -> dict:
        length = int(self.headers.get("Content-Length", 0) or 0)
        if not length:
            return {}
        try:
            return json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            return {}
 
    def _auth_account(self, token: str | None = None) -> dict | None:
        """The signed-in account for this request (or None)."""
        if token is None:
            token = self.headers.get("X-Iris-Token", "")
        account_id = SESSIONS.get(token)
        if account_id is None:
            return None
        return _find_by_id(account_id)
 
    def _is_admin(self, account: dict | None) -> bool:
        return bool(account) and account.get("role") == "admin"
 
    def _can_view_recordings(self, account: dict | None) -> bool:
        return bool(account) and (
            account.get("role") == "admin" or account.get("can_view_recordings"))
 
    # -- routes --------------------------------------------------------
    def do_GET(self):
        if self.path == "/favicon.ico":        # browsers always ask; answer quietly
            self.send_response(204)
            self.end_headers()
            return
        if self.path == "/" or self.path.startswith("/?"):
            body = PAGE.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store, must-revalidate")
            self.end_headers()
            self.wfile.write(body)
            return
        account = self._auth_account()
        if self.path == "/api/me":
            if account is None:
                return self._send_json({"error": "Please sign in first."}, 401)
            return self._send_json(_public_account(account))
        if self.path == "/api/contacts":
            if account is None:
                return self._send_json({"error": "Please sign in first."}, 401)
            return self._send_json({"contacts": _load_contacts()})
        if self.path == "/api/status":
            if account is None:
                return self._send_json({"error": "Please sign in first."}, 401)
            return self._send_json(_read_status())
        if self.path == "/api/accounts":                 # admin: list everyone
            if not self._is_admin(account):
                return self._send_json({"error": "Admins only."}, 403)
            return self._send_json({"accounts": [_public_account(a) for a in _load_accounts()]})
        if self.path == "/api/recordings":
            if not self._can_view_recordings(account):
                return self._send_json(
                    {"error": "You don't have access to recordings."}, 403)
            try:
                clips = recording.list_recordings()
            except Exception:
                clips = []
            return self._send_json({"recordings": clips})
        if self.path.startswith("/api/recordings/file"):
            return self._serve_video()
        self._send_json({"error": "Not found"}, 404)
 
    # -- stream a recorded video so the browser can play it ------------
    def _serve_video(self):
        query = parse_qs(urlparse(self.path).query)
        # The <video> tag can't send our auth header, so the token rides in
        # the query string instead.
        token = (query.get("token") or [""])[0]
        if not self._can_view_recordings(self._auth_account(token)):
            return self._send_json({"error": "You don't have access to recordings."}, 403)
        name = os.path.basename((query.get("name") or [""])[0])
        if not name:
            return self._send_json({"error": "No file named."}, 400)
 
        video_dir = recording.VIDEO_DIR.resolve()
        path = (video_dir / name).resolve()
        # Only serve files that really live inside the recordings folder.
        if video_dir not in path.parents or not path.is_file():
            return self._send_json({"error": "Recording not found."}, 404)
 
        size = path.stat().st_size
        rng = self.headers.get("Range", "")
        start, end = 0, size - 1
        partial = False
        if rng.startswith("bytes="):
            partial = True
            s, _, e = rng[len("bytes="):].partition("-")
            try:
                start = int(s) if s else 0
                end = int(e) if e else size - 1
            except ValueError:
                start, end = 0, size - 1
            start = max(0, start)
            end = min(end, size - 1)
 
        length = end - start + 1
        self.send_response(206 if partial else 200)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        if partial:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        try:
            with open(path, "rb") as f:
                f.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = f.read(min(65536, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass        # the browser closed the video stream; that's fine
 
    def do_POST(self):
        data = self._read_body()
 
        if self.path == "/api/signup":
            # Only the FIRST account can be made this way, and it's the admin.
            name = str(data.get("name", "")).strip()
            email = str(data.get("email", "")).strip()
            password = str(data.get("password", ""))
            if not name or not email or len(password) < 6:
                return self._send_json(
                    {"error": "Enter a name, email, and a password of 6+ characters."}, 400)
            if _load_accounts():
                return self._send_json(
                    {"error": "This device already has an admin. Ask them to add you."}, 400)
            account = _create_account(name, email, password,
                                      role="admin", can_view_recordings=True)
            return self._send_json({"token": _new_session(account["id"]),
                                    "name": account["name"], "role": "admin"})
 
        if self.path == "/api/login":
            email = str(data.get("email", "")).strip().lower()
            password = str(data.get("password", ""))
            account = _find_by_email(email)
            if account is None:
                return self._send_json({"error": "Wrong email or password."}, 401)
            ok = _hash_password(password, account.get("salt", "")) == account.get("hash")
            if not ok:
                return self._send_json({"error": "Wrong email or password."}, 401)
            return self._send_json({"token": _new_session(account["id"]),
                                    "name": account["name"], "role": account.get("role")})
 
        # everything below needs a signed-in session
        account = self._auth_account()
        if account is None:
            return self._send_json({"error": "Please sign in first."}, 401)
 
        # --- account management (admin only) -----------------------------
        if self.path in ("/api/accounts", "/api/accounts/update", "/api/accounts/delete"):
            if not self._is_admin(account):
                return self._send_json({"error": "Admins only."}, 403)
            return self._handle_accounts(self.path, data, account)
 
        # Editing or deleting contacts: admin only, AND only in setup mode.
        if self.path in ("/api/contacts", "/api/contacts/delete"):
            if not self._is_admin(account):
                return self._send_json({"error": "Only the admin can change contacts."}, 403)
            if not _editing_allowed():
                return self._send_json(
                    {"error": "Editing is locked. On the device, hold Camera + Talk "
                              "to enter setup mode, then edit contacts."}, 403)
 
        # Deleting recordings: admin only.
        if self.path == "/api/recordings/delete" and not self._is_admin(account):
            return self._send_json({"error": "Only the admin can delete recordings."}, 403)
 
        if self.path == "/api/contacts":
            name = str(data.get("name", "")).strip()
            phone = emergency_calls._normalize_phone(data.get("phone", "")) or ""
            email = str(data.get("email", "")).strip()
            if not name or not (email or phone):
                return self._send_json(
                    {"error": "Enter a name and at least an email (phone is optional)."}, 400)
            try:
                priority = int(data.get("priority", 1))
            except (TypeError, ValueError):
                priority = 1
            priority = max(1, min(MAX_CONTACTS, priority))   # call order, 1..5
 
            contacts = _load_contacts()
            cid = data.get("id")
            if cid:                                  # edit existing
                for c in contacts:
                    if c["id"] == cid:
                        c.update(name=name, phone=phone, email=email, priority=priority)
                        break
                else:
                    cid = None
            if not cid:                              # add new
                if len(contacts) >= MAX_CONTACTS:
                    return self._send_json(
                        {"error": f"You can have at most {MAX_CONTACTS} emergency contacts."}, 400)
                next_id = max([c["id"] for c in contacts], default=0) + 1
                contacts.append({"id": next_id, "name": name, "phone": phone,
                                 "email": email, "priority": priority})
            _save_contacts(contacts)
            return self._send_json({"ok": True, "contacts": _load_contacts()})
 
        if self.path == "/api/contacts/delete":
            cid = data.get("id")
            contacts = [c for c in _load_contacts() if c["id"] != cid]
            _save_contacts(contacts)
            return self._send_json({"ok": True, "contacts": contacts})
 
        if self.path == "/api/recordings/delete":
            result = recording.delete_recording(str(data.get("name", "")))
            status = 200 if result.get("status") == "deleted" else 400
            return self._send_json(result, status)
 
        self._send_json({"error": "Not found"}, 404)
 
    # -- admin: add / change / remove family accounts ------------------
    def _handle_accounts(self, path, data, admin):
        if path == "/api/accounts":                      # create a viewer
            name = str(data.get("name", "")).strip()
            email = str(data.get("email", "")).strip()
            password = str(data.get("password", ""))
            if not name or not email or len(password) < 6:
                return self._send_json(
                    {"error": "Enter a name, email, and a password of 6+ characters."}, 400)
            if _find_by_email(email) is not None:
                return self._send_json({"error": "An account with that email already exists."}, 400)
            acct = _create_account(name, email, password, role="viewer",
                                   can_view_recordings=bool(data.get("can_view_recordings")))
            result = {"ok": True, "account": _public_account(acct)}
            # Optional: also add this person to the emergency contacts list.
            if data.get("add_as_contact"):
                result["contact_note"] = _try_add_contact(
                    name, data.get("phone", ""), data.get("email", ""))
            return self._send_json(result)
 
        if path == "/api/accounts/update":               # toggle recordings access
            aid = data.get("id")
            accounts = _load_accounts()
            for a in accounts:
                if a.get("id") == aid:
                    if a.get("role") == "admin":
                        return self._send_json({"error": "The admin's access can't be changed."}, 400)
                    if "can_view_recordings" in data:
                        a["can_view_recordings"] = bool(data["can_view_recordings"])
                    _save_accounts(accounts)
                    return self._send_json({"ok": True, "account": _public_account(a)})
            return self._send_json({"error": "Account not found."}, 404)
 
        if path == "/api/accounts/delete":               # remove a viewer
            aid = data.get("id")
            if aid == admin.get("id"):
                return self._send_json({"error": "You can't delete your own admin account."}, 400)
            target = _find_by_id(aid)
            if target and target.get("role") == "admin":
                return self._send_json({"error": "The admin account can't be deleted."}, 400)
            _save_accounts([a for a in _load_accounts() if a.get("id") != aid])
            for tok, sid in list(SESSIONS.items()):      # log that person out
                if sid == aid:
                    del SESSIONS[tok]
            return self._send_json({"ok": True})
 
        return self._send_json({"error": "Not found"}, 404)
 
 
def _lan_ip() -> str:
    """This machine's address on the local network (for same-WiFi access)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))     # no data sent; just picks the WiFi interface
        return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"
    finally:
        s.close()
 
 
def main():
    _ensure_dir()
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    lan = _lan_ip()
    print("=" * 60)
    print("  IRIS setup website is running.")
    print(f"  On THIS device:      http://localhost:{PORT}")
    print(f"  On the same WiFi:    http://{lan}:{PORT}")
    print(f"  Contacts are saved to: {CONTACTS_PATH}")
    print("  Press Ctrl+C to stop.")
    print("=" * 60, flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
        server.shutdown()
 
 
if __name__ == "__main__":
    main()
 