"""Open Deep-Live-Cam Web to the internet with a secret link (Cloudflare quick tunnel).

Starts the web server with DLC_ACCESS_KEY=auto (a random key kept in
webapp/data/access_key.txt), starts `cloudflared tunnel --url ...`, waits for
the https://<words>.trycloudflare.com address and prints the full secret link.
Ctrl+C stops both.

The trycloudflare address changes every time this starts; the key does not.
Delete webapp/data/access_key.txt to make a new key (old links stop working).

cloudflared is looked up on PATH, then in <repo>/tools/cloudflared.exe.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import threading
import time

WEBAPP_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(WEBAPP_DIR)
URL_RE = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")


def find_cloudflared() -> str | None:
    found = shutil.which("cloudflared")
    if found:
        return found
    for name in ("cloudflared.exe", "cloudflared-windows-amd64.exe", "cloudflared"):
        p = os.path.join(REPO_DIR, "tools", name)
        if os.path.isfile(p):
            return p
    # winget's default per-machine install folder
    p = os.path.join(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"), "cloudflared", "cloudflared.exe")
    return p if os.path.isfile(p) else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=8000, help="local HTTP port (default 8000)")
    ap.add_argument("--https-port", type=int, default=8443)
    args, passthrough = ap.parse_known_args()

    cf = find_cloudflared()
    if not cf:
        print("[public] cloudflared not found. Install it:  winget install Cloudflare.cloudflared", flush=True)
        print(f"[public] or put cloudflared.exe in {os.path.join(REPO_DIR, 'tools')}", flush=True)
        return 1

    env = dict(os.environ)
    env.setdefault("DLC_ACCESS_KEY", "auto")
    server = subprocess.Popen(
        [sys.executable, os.path.join(WEBAPP_DIR, "run.py"), "--no-open",
         "--port", str(args.port), "--https-port", str(args.https_port), *passthrough],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
    )
    key_box: dict = {}

    def pump_server() -> None:
        assert server.stdout is not None
        for line in server.stdout:
            m = re.search(r"\?key=(\S+)", line)
            if m and "key" not in key_box:
                key_box["key"] = m.group(1)
                line = line.replace(m.group(1), "<secret>")  # keep the key out of shared logs
            print(line, end="", flush=True)

    threading.Thread(target=pump_server, daemon=True).start()

    tunnel = subprocess.Popen(
        [cf, "tunnel", "--no-autoupdate", "--url", f"http://localhost:{args.port}"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
    )
    url_box: dict = {}

    def pump_tunnel() -> None:
        assert tunnel.stdout is not None
        for line in tunnel.stdout:
            m = URL_RE.search(line)
            if m and "url" not in url_box:
                url_box["url"] = m.group(0)
            if "ERR" in line:
                print("[tunnel] " + line.strip(), flush=True)

    threading.Thread(target=pump_tunnel, daemon=True).start()

    try:
        deadline = time.time() + 90
        while time.time() < deadline and not ("url" in url_box and "key" in key_box):
            if server.poll() is not None or tunnel.poll() is not None:
                break
            time.sleep(0.3)
        if "url" in url_box and "key" in key_box:
            print("\n" + "=" * 64, flush=True)
            print("  Secret link (share only with people you trust):", flush=True)
            print(f"  {url_box['url']}/?key={key_box['key']}", flush=True)
            print("  This address changes every time public.py starts. Ctrl+C to stop.", flush=True)
            print("=" * 64 + "\n", flush=True)
        else:
            print("[public] Tunnel or server did not start in time; see messages above.", flush=True)
        while server.poll() is None and tunnel.poll() is None:
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        for p in (tunnel, server):
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    p.kill()
    return 0


if __name__ == "__main__":
    sys.exit(main())
