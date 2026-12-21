"""Optional password gate for Deep-Live-Cam Web.

Set the environment variable DLC_PASSWORD before starting the server and every
page, API call and WebSocket asks for that password first (one login per
browser, kept in an HttpOnly cookie for 30 days). Without DLC_PASSWORD the app
stays open, as before, for use on a trusted LAN.

Needed before the app is reachable from the internet (for example through a
Cloudflare Tunnel): the tunnel connects from 127.0.0.1, so "local only" checks
would let everyone in.
"""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import html
import os
from typing import Optional
from urllib.parse import parse_qs, quote

COOKIE = "dlc_auth"
MAX_AGE = 30 * 24 * 3600
# Paths that must work before login.
OPEN_PATHS = ("/login", "/favicon.ico")


def _safe_next(nxt: str) -> str:
    """Only same-site paths: refuse //host and /\\host (browsers treat both as another site)."""
    if not nxt.startswith("/") or nxt.startswith("//") or nxt.startswith("/\\") or any(c in nxt for c in "\r\n"):
        return "/"
    return nxt


def password_from_env() -> Optional[str]:
    pw = os.environ.get("DLC_PASSWORD", "")
    return pw if pw else None


def _token(password: str) -> str:
    # The cookie holds an HMAC of the password, never the password itself.
    return hmac.new(password.encode("utf-8"), b"deep-live-cam-web/v1", hashlib.sha256).hexdigest()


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


LOGIN_PAGE = """<!doctype html>
<html lang="th"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex">
<title>เข้าสู่ระบบ · Deep-Live-Cam</title>
<style>
:root {{ color-scheme: dark; }}
body {{ margin: 0; min-height: 100dvh; display: grid; place-items: center; background: #0b0d10; color: #eef1f4;
  font: 15px/1.55 "Segoe UI", "Leelawadee UI", "Noto Sans Thai", system-ui, sans-serif; }}
form {{ width: min(92vw, 340px); display: grid; gap: 12px; padding: 24px; background: #12151a; border-radius: 14px; }}
h1 {{ margin: 0 0 4px; font-size: 18px; font-weight: 650; }}
label {{ font-size: 13px; color: #a3abb5; font-weight: 600; }}
input {{ font: inherit; color: inherit; min-height: 44px; padding: 8px 12px; border-radius: 10px;
  background: #0b0d10; border: 1px solid rgba(255,255,255,.13); }}
input:focus-visible, button:focus-visible {{ outline: 2px solid #ff4d8d; outline-offset: 2px; }}
button {{ font: inherit; font-weight: 600; min-height: 44px; border: 0; border-radius: 10px; color: #fff;
  background: #e0115f; cursor: pointer; }}
button:hover {{ background: #c8104f; }}
.err {{ margin: 0; font-size: 13px; color: #ff7a7a; }}
</style></head>
<body>
<form method="post" action="/login">
  <h1>Deep-Live-Cam</h1>
  <label for="pw">รหัสผ่าน</label>
  <input id="pw" name="password" type="password" autocomplete="current-password" required autofocus>
  {error}
  <input type="hidden" name="next" value="{next}">
  <button type="submit">เข้าสู่ระบบ</button>
</form>
</body></html>"""


class PasswordGate:
    """Pure ASGI middleware: covers HTTP and WebSocket alike."""

    def __init__(self, app, password: str):
        self.app = app
        self.password = password
        self.token = _token(password)

    def _authed(self, scope) -> bool:
        return hmac.compare_digest(_cookie_value(scope.get("headers", [])), self.token)

    async def __call__(self, scope, receive, send):
        kind = scope.get("type")
        if kind not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        path = scope.get("path", "/")
        if self._authed(scope):
            return await self.app(scope, receive, send)
        if kind == "websocket":
            # Refuse the handshake (HTTP 403) without a valid cookie.
            await send({"type": "websocket.close", "code": 1008})
            return
        if path == "/login":
            return await self._login(scope, receive, send)
        if path in OPEN_PATHS:
            return await self.app(scope, receive, send)
        if path.startswith("/api/"):
            return await self._send(send, 401, b'{"error":"login required"}', "application/json")
        return await self._redirect(send, "/login?next=" + quote(_safe_next(path)))

    async def _login(self, scope, receive, send):
        if scope.get("method") == "POST":
            body = b""
            while True:
                msg = await receive()
                body += msg.get("body", b"")
                if len(body) > 4096:
                    return await self._send(send, 413, b"too large", "text/plain")
                if not msg.get("more_body"):
                    break
            form = parse_qs(body.decode("utf-8", "replace"))
            given = (form.get("password") or [""])[0]
            nxt = _safe_next((form.get("next") or ["/"])[0])
            if hmac.compare_digest(given.encode("utf-8"), self.password.encode("utf-8")):
                proto = _header(scope.get("headers", []), b"x-forwarded-proto") or scope.get("scheme", "http")
                secure = "; Secure" if proto == "https" else ""
                cookie = f"{COOKIE}={self.token}; Path=/; Max-Age={MAX_AGE}; HttpOnly; SameSite=Lax{secure}"
                return await self._redirect(send, nxt, cookie)
            await asyncio.sleep(1.0)  # slow down password guessing
            page = LOGIN_PAGE.format(error='<p class="err" role="alert">รหัสผ่านไม่ถูกต้อง</p>', next=html.escape(nxt))
            return await self._send(send, 401, page.encode("utf-8"), "text/html; charset=utf-8")
        qs = parse_qs(scope.get("query_string", b"").decode("latin-1"))
        nxt = _safe_next((qs.get("next") or ["/"])[0])
        page = LOGIN_PAGE.format(error="", next=html.escape(nxt))
        return await self._send(send, 200, page.encode("utf-8"), "text/html; charset=utf-8")

    @staticmethod
    async def _send(send, status: int, body: bytes, ctype: str):
        await send({"type": "http.response.start", "status": status, "headers": [
            (b"content-type", ctype.encode()), (b"content-length", str(len(body)).encode()),
            (b"cache-control", b"no-store"),
        ]})
        await send({"type": "http.response.body", "body": body})

    @staticmethod
    async def _redirect(send, location: str, cookie: str = ""):
        headers = [(b"location", location.encode("utf-8")), (b"content-length", b"0"), (b"cache-control", b"no-store")]
        if cookie:
            headers.append((b"set-cookie", cookie.encode("latin-1")))
        await send({"type": "http.response.start", "status": 303, "headers": headers})
        await send({"type": "http.response.body", "body": b""})
