"""Optional secret-link gate for Deep-Live-Cam Web.

Set DLC_ACCESS_KEY before starting the server and the app only opens through a
secret link:  https://<host>/?key=<DLC_ACCESS_KEY>

- Opening that link once stores an HttpOnly cookie (30 days) and redirects to
  the same page without the key in the address bar.
- Every other request (page, API, static files, WebSocket) without the cookie
  gets a plain 403. There is no login form.
- DLC_ACCESS_KEY=auto makes run.py create a random key once and keep it in
  <data dir>/access_key.txt, so the link survives restarts.

Without DLC_ACCESS_KEY the app stays open, as before, for a trusted LAN. Set it
before exposing the server to the internet (for example through a Cloudflare
Tunnel): the tunnel connects from 127.0.0.1, so "local only" checks would let
everyone in.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import secrets
from typing import Optional
from urllib.parse import parse_qsl, urlencode

COOKIE = "dlc_key"
MAX_AGE = 30 * 24 * 3600
KEY_FILE = "access_key.txt"


def resolve_key(data_dir: str) -> Optional[str]:
    """Return the access key from DLC_ACCESS_KEY ("auto" = load or create one in data_dir)."""
    raw = os.environ.get("DLC_ACCESS_KEY", "").strip()
    if not raw:
        return None
    if raw.lower() != "auto":
        return raw
    path = os.path.join(data_dir, KEY_FILE)
    try:
        with open(path, "r", encoding="utf-8") as f:
            key = f.read().strip()
        if key:
            return key
    except OSError:
        pass
    key = secrets.token_urlsafe(24)
    os.makedirs(data_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(key + "\n")
    return key


def _token(key: str) -> str:
    # The cookie holds an HMAC of the key, never the key itself.
    return hmac.new(key.encode("utf-8"), b"deep-live-cam-web/v1", hashlib.sha256).hexdigest()


def _cookie_value(headers: list) -> str:
    for k, v in headers:
        if k == b"cookie":
            for part in v.decode("latin-1").split(";"):
                name, _, val = part.strip().partition("=")
                if name == COOKIE:
                    return val
    return ""


def _header(headers: list, name: bytes) -> str:
    for k, v in headers:
        if k == name:
            return v.decode("latin-1")
    return ""


DENIED = """<!doctype html><html lang="th"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><meta name="robots" content="noindex">
<title>403</title></head>
<body style="margin:0;min-height:100vh;display:grid;place-items:center;background:#0b0d10;color:#a3abb5;
font:15px/1.6 'Segoe UI','Leelawadee UI','Noto Sans Thai',system-ui,sans-serif;text-align:center">
<p>ต้องเปิดผ่านลิงก์ที่ได้รับเท่านั้น</p></body></html>""".encode("utf-8")


class AccessKeyGate:
    """Pure ASGI middleware: covers HTTP and WebSocket alike."""

    def __init__(self, app, key: str):
        self.app = app
        self.key = key
        self.token = _token(key)

    async def __call__(self, scope, receive, send):
        kind = scope.get("type")
        if kind not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        headers = scope.get("headers", [])
        if hmac.compare_digest(_cookie_value(headers), self.token):
            return await self.app(scope, receive, send)
        if kind == "websocket":
            await send({"type": "websocket.close", "code": 1008})  # handshake refused (HTTP 403)
            return
        query = parse_qsl(scope.get("query_string", b"").decode("latin-1"), keep_blank_values=True)
        given = next((v for k, v in query if k == "key"), "")
        if given and hmac.compare_digest(given.encode("utf-8"), self.key.encode("utf-8")):
            # Valid secret link: store the cookie and drop the key from the address bar.
            proto = _header(headers, b"x-forwarded-proto") or scope.get("scheme", "http")
            secure = "; Secure" if proto == "https" else ""
            cookie = f"{COOKIE}={self.token}; Path=/; Max-Age={MAX_AGE}; HttpOnly; SameSite=Lax{secure}"
            rest = urlencode([(k, v) for k, v in query if k != "key"])
            path = scope.get("path", "/")
            if not path.startswith("/") or path.startswith("//"):
                path = "/"
            location = path + ("?" + rest if rest else "")
            await send({"type": "http.response.start", "status": 303, "headers": [
                (b"location", location.encode("utf-8")), (b"set-cookie", cookie.encode("latin-1")),
                (b"content-length", b"0"), (b"cache-control", b"no-store"),
                (b"referrer-policy", b"no-referrer"),
            ]})
            await send({"type": "http.response.body", "body": b""})
            return
        path = scope.get("path", "/")
        if path.startswith("/api/"):
            body, ctype = b'{"error":"forbidden"}', b"application/json"
        else:
            body, ctype = DENIED, b"text/html; charset=utf-8"
        await send({"type": "http.response.start", "status": 403, "headers": [
            (b"content-type", ctype), (b"content-length", str(len(body)).encode()), (b"cache-control", b"no-store"),
        ]})
        await send({"type": "http.response.body", "body": body})
