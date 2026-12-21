"""Launcher for Deep-Live-Cam Web.

Runs an HTTP server (:8000) and, unless --no-https, an HTTPS server (:8443)
with a locally generated self-signed certificate. Browsers only allow camera
access (getUserMedia) on https:// or localhost, so phones on the same Wi-Fi
open the HTTPS URL (printed as a QR code in the web UI).

Usage:
    python webapp/run.py [--port 8000] [--https-port 8443] [--no-https]
                         [--threads 4] [--det-size 320]
                         [--provider auto|dml|cuda|tensorrt|coreml|openvino|cpu]
                         [--swap-mode auto] [--no-open]

Run with the repo's venv:
    .venv\\Scripts\\python.exe webapp\\run.py      (Windows)
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as _dt
import ipaddress
import os
import socket
import sys
import threading
import time
import webbrowser

WEBAPP_DIR = os.path.dirname(os.path.abspath(__file__))
if WEBAPP_DIR not in sys.path:
    sys.path.insert(0, WEBAPP_DIR)


# --------------------------------------------------------------------------
# Network helpers
# --------------------------------------------------------------------------
def lan_ipv4() -> list[str]:
    ips: list[str] = []

    def add(ip: str) -> None:
        try:
            addr = ipaddress.ip_address(ip)
        except ValueError:
            return
        if addr.version != 4 or addr.is_loopback or addr.is_link_local or addr.is_unspecified:
            return
        if ip not in ips:
            ips.append(ip)

    # Primary outbound interface (UDP connect sends no packets).
    for target in (("8.8.8.8", 80), ("1.1.1.1", 80)):
        s = None
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.settimeout(0.3)
            s.connect(target)
            add(s.getsockname()[0])
        except OSError:
            pass
        finally:
            if s is not None:
                with contextlib.suppress(Exception):
                    s.close()
    # Other local interfaces (Wi-Fi + Ethernet + VPN-less adapters).
    with contextlib.suppress(Exception):
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            add(str(info[4][0]))
    # Prefer private LAN ranges first.
    ips.sort(key=lambda ip: (0 if ipaddress.ip_address(ip).is_private else 1, ip))
    return ips


def _bind_available(host: str, port: int) -> bool:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        s.bind((host, port))
        return True
    except OSError:
        return False
    finally:
        with contextlib.suppress(Exception):
            s.close()


# --------------------------------------------------------------------------
# Self-signed certificate (cryptography)
# --------------------------------------------------------------------------
def ensure_cert(cert_dir: str, lan_ips: list[str]) -> tuple[str, str, bool]:
    """Create/reuse a self-signed cert with SANs for localhost, the machine
    hostname and all LAN IPv4 addresses. Returns (cert_path, key_path, new)."""
    os.makedirs(cert_dir, exist_ok=True)
    cert_path = os.path.join(cert_dir, "cert.pem")
    key_path = os.path.join(cert_dir, "key.pem")
    host = socket.gethostname() or "localhost"
    want_ips = sorted({"127.0.0.1", *lan_ips}, key=lambda s: ipaddress.ip_address(s))

    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

    now = _dt.datetime.now(_dt.timezone.utc)

    if os.path.isfile(cert_path) and os.path.isfile(key_path):
        try:
            with open(cert_path, "rb") as fh:
                old = x509.load_pem_x509_certificate(fh.read())
            san = old.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
            old_ips = {str(ip) for ip in san.get_values_for_type(x509.IPAddress)}
            old_dns = set(san.get_values_for_type(x509.DNSName))
            fresh = old.not_valid_after_utc > now + _dt.timedelta(days=7)
            if fresh and set(want_ips).issubset(old_ips) and host in old_dns:
                return cert_path, key_path, False
        except Exception:
            pass

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = issuer = x509.Name([
        x509.NameAttribute(NameOID.ORGANIZATION_NAME, "Deep-Live-Cam Web (local)"),
        x509.NameAttribute(NameOID.COMMON_NAME, host or "localhost"),
    ])
    sans: list[x509.GeneralName] = [x509.DNSName("localhost")]
    if host and host != "localhost":
        sans.append(x509.DNSName(host))
    for ip in want_ips:
        sans.append(x509.IPAddress(ipaddress.ip_address(ip)))
    sans.append(x509.IPAddress(ipaddress.ip_address("::1")))

    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - _dt.timedelta(days=1))
        .not_valid_after(now + _dt.timedelta(days=365))
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(x509.SubjectAlternativeName(sans), critical=False)
        .add_extension(
            x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False
        )
        .sign(key, hashes.SHA256())
    )
    with open(cert_path, "wb") as fh:
        fh.write(cert.public_bytes(serialization.Encoding.PEM))
    with open(key_path, "wb") as fh:
        fh.write(
            key.private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.TraditionalOpenSSL,
                serialization.NoEncryption(),
            )
        )
    return cert_path, key_path, True


# --------------------------------------------------------------------------
# QR code (SVG string for the phone URL)
# --------------------------------------------------------------------------
def make_qr_svg(url: str) -> str:
    if not url:
        return ""
    try:
        import qrcode
        import qrcode.image.svg

        qr = qrcode.QRCode(
            version=None,
            error_correction=qrcode.constants.ERROR_CORRECT_M,
            box_size=10,
            border=2,
            image_factory=qrcode.image.svg.SvgPathImage,
        )
        qr.add_data(url)
        qr.make(fit=True)
        img = qr.make_image(fill_color="#0b1220", back_color="#ffffff")
        svg = img.to_string(encoding="unicode")
        return svg
    except Exception as exc:  # noqa: BLE001
        print(f"[web] QR generation failed: {exc}", flush=True)
        return ""


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(Exception):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Deep-Live-Cam Web server (real-time face swap in the browser)")
    ap.add_argument("--host", default="0.0.0.0", help="bind address (default 0.0.0.0 so phones on the LAN can connect)")
    ap.add_argument("--port", type=int, default=8000, help="HTTP port (default 8000)")
    ap.add_argument("--https-port", type=int, default=8443, help="HTTPS port (default 8443)")
    ap.add_argument("--no-https", action="store_true", help="run HTTP only (camera on phones will not work)")
    ap.add_argument("--threads", type=int, default=4, help="ONNX Runtime intra-op threads for detection/CPU (default 4)")
    ap.add_argument("--det-size", type=int, default=320, choices=[256, 320, 384, 448, 512, 640], help="SCRFD pixel budget as an equivalent square side; input is aspect-matched to the frame (default 320 -> ~448x256 on 16:9)")
    ap.add_argument("--provider", default="auto", choices=["auto", "dml", "cuda", "tensorrt", "coreml", "openvino", "cpu"], help="inference provider (auto: CUDA on NVIDIA when onnxruntime-gpu is installed, else DirectML/CPU; tensorrt: fastest on NVIDIA, first start builds an engine cache)")
    ap.add_argument("--swap-mode", default="auto", choices=["auto", "sync", "async"], help="swap scheduling mode (default auto)")
    ap.add_argument("--data-dir", default=None, help="folder for saved source face / emap / certs (default webapp/data)")
    ap.add_argument("--no-open", action="store_true", help="do not open the browser automatically")
    args = ap.parse_args(argv)
    # engine.py picks the onnxruntime build (vendored DirectML vs the venv's
    # onnxruntime-gpu) at import time, so it must know the provider first.
    os.environ["DLC_WEB_PROVIDER"] = args.provider

    import cv2  # noqa: F401  (imported early so failures show up before servers start)

    import server as srv
    import engine as eng

    settings = srv.WebSettings(
        port=args.port,
        https_port=args.https_port,
        https=not args.no_https,
        threads=args.threads,
        det_size=args.det_size,
        provider=args.provider,
        swap_mode=args.swap_mode,
    )

    ips = lan_ipv4()
    lan = ips[0] if ips else "127.0.0.1"

    https_enabled = settings.https and args.host not in ("127.0.0.1", "localhost")
    if settings.https and not https_enabled:
        # Explicit localhost bind: HTTPS is useful for local camera testing too.
        https_enabled = True

    cert_path = key_path = None
    if https_enabled:
        data_dir = args.data_dir or eng.DATA_DIR
        cert_dir = os.path.join(data_dir, "certs")
        try:
            cert_path, key_path, new_cert = ensure_cert(cert_dir, ips)
            print(f"[web] TLS certificate {'created' if new_cert else 'loaded'}: {cert_path}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[web] HTTPS unavailable (certificate error: {exc}); continuing with HTTP only", flush=True)
            https_enabled = False

    if https_enabled and not _bind_available(args.host, args.https_port):
        print(f"[web] HTTPS port {args.https_port} is busy; continuing with HTTP only on :{args.port}", flush=True)
        https_enabled = False

    host_part = "localhost" if args.host in ("0.0.0.0", "127.0.0.1", "::") else args.host
    urls = {
        "local_http": f"http://{host_part}:{args.port}",
        "lan_http": f"http://{lan}:{args.port}",
        "local_https": f"https://{host_part}:{args.https_port}" if https_enabled else None,
        "lan_https": f"https://{lan}:{args.https_port}" if https_enabled else None,
    }
    phone_url = urls["lan_https"] or urls["lan_http"]

    engine = eng.FaceSwapEngine(
        threads=args.threads,
        det_size=args.det_size,
        provider=args.provider,
        data_dir=args.data_dir,
        swap_mode=args.swap_mode,
    )
    app = srv.create_app(engine, settings)
    ctx = app.state.ctx
    access_key = getattr(app.state, "access_key", None)
    if access_key:
        print(f"[web] Secret link ON: open http://localhost:{args.port}/?key={access_key}", flush=True)
    else:
        print("[web] Secret link OFF: set DLC_ACCESS_KEY before exposing this server to the internet", flush=True)
    ctx.urls = urls
    if access_key and phone_url:
        # Phones on the LAN need the key too; only people already inside see this QR.
        phone_url = phone_url.rstrip("/") + "/?key=" + access_key
    ctx.phone_url = phone_url
    ctx.qr_svg = make_qr_svg(phone_url)

    import uvicorn

    if not _bind_available(args.host, args.port):
        print(f"[web] ERROR: HTTP port {args.port} is already in use. Try --port {args.port + 1}", flush=True)
        return 2

    ws_kwargs = dict(ws_max_size=8 * 1024 * 1024, timeout_keep_alive=20)
    http_cfg = uvicorn.Config(app, host=args.host, port=args.port, log_level="warning", **ws_kwargs)
    http_server = uvicorn.Server(http_cfg)

    https_server = None
    https_thread = None
    if https_enabled:
        https_cfg = uvicorn.Config(
            app, host=args.host, port=args.https_port, ssl_certfile=cert_path, ssl_keyfile=key_path,
            log_level="warning", **ws_kwargs,
        )
        https_server = uvicorn.Server(https_cfg)

        def _run_https() -> None:
            try:
                https_server.run()
            except SystemExit:
                pass
            except Exception as exc:  # noqa: BLE001
                print(f"[web] HTTPS server stopped: {exc}", flush=True)

        https_thread = threading.Thread(target=_run_https, name="dlc-web-https", daemon=True)
        https_thread.start()

    models = eng.find_models()
    missing = eng.missing_models()
    print("", flush=True)
    print("  Deep-Live-Cam Web", flush=True)
    print("  ------------------------------------------------------------", flush=True)
    print(f"  คอมพิวเตอร์ : {urls['local_https'] or urls['local_http']}", flush=True)
    print(f"  ในเครือข่าย : {urls['lan_https'] or urls['lan_http']}", flush=True)
    print(f"  มือถือ (LAN): {phone_url}", flush=True)
    print(f"  โมเดล swap  : {os.path.basename(models.get('swap_fp16') or models.get('swap') or '?')}"
          + (" + fp16" if models.get("swap_fp16") and models.get("swap") else ""), flush=True)
    print(f"  Provider    : {args.provider} (threads={args.threads}, det={args.det_size}, swap-mode={args.swap_mode})", flush=True)
    if missing:
        print(f"  โมเดลที่ขาด : {', '.join(missing)}", flush=True)
    print("  กด Ctrl+C เพื่อหยุดเซิร์ฟเวอร์", flush=True)
    print("", flush=True)

    if not args.no_open:
        def _open() -> None:
            time.sleep(1.2)
            with contextlib.suppress(Exception):
                webbrowser.open(urls["local_http"])
        threading.Thread(target=_open, daemon=True).start()

    try:
        http_server.run()
    except KeyboardInterrupt:
        pass
    except SystemExit:
        pass
    finally:
        if https_server is not None:
            https_server.should_exit = True
        if https_thread is not None:
            https_thread.join(timeout=3.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
