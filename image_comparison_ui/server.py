"""Local HTTP server for the interactive image comparison & similarity UI."""

from __future__ import annotations

import argparse
import base64
import csv
import json
import mimetypes
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from .metrics import PROJECT_ROOT, ModelRegistry, compare_images

STATIC_DIR = Path(__file__).resolve().parent / "static"
TEST_PAIRS_CSV = PROJECT_ROOT / "pair_verification" / "data" / "test_pairs.csv"
ALLOWED_SAMPLE_ROOTS = (
    (PROJECT_ROOT / "Dataset").resolve(),
    (PROJECT_ROOT / "external_dataset").resolve(),
)
MAX_BODY_BYTES = 32 * 1024 * 1024  # 32 MB


def _decode_b64_image(payload: str) -> bytes:
    if "," in payload and payload.lstrip().startswith("data:"):
        payload = payload.split(",", 1)[1]
    return base64.b64decode(payload, validate=True)


def _resolve_sample_path(rel_path: str) -> Path | None:
    candidate = (PROJECT_ROOT / rel_path).resolve()
    for root in ALLOWED_SAMPLE_ROOTS:
        try:
            if candidate.is_relative_to(root) and candidate.is_file():
                return candidate
        except ValueError:
            continue
    return None


def _collect_curated_samples(limit: int = 12) -> list[dict[str, Any]]:
    if not TEST_PAIRS_CSV.exists():
        return []
    samples: list[dict[str, Any]] = []
    seen_categories: set[tuple[int, str, str]] = set()
    try:
        with TEST_PAIRS_CSV.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                p1 = row.get("image1", "").replace("\\", "/")
                p2 = row.get("image2", "").replace("\\", "/")
                t1 = row.get("transformation1", "unknown")
                t2 = row.get("transformation2", "unknown")
                label = int(row.get("label", 0))
                cat = (label, t1, t2)
                if cat in seen_categories:
                    continue
                if _resolve_sample_path(p1) is None or _resolve_sample_path(p2) is None:
                    continue
                seen_categories.add(cat)
                tag = "Same Identity" if label == 1 else "Different Identity"
                samples.append({
                    "title": f"{tag}: {t1} vs {t2}",
                    "label": label,
                    "transformation1": t1,
                    "transformation2": t2,
                    "image1": p1,
                    "image2": p2,
                })
                if len(samples) >= limit:
                    break
    except Exception:
        return []
    return samples


class ComparisonServerState:
    """Thread-safe shared state for the HTTP server."""

    def __init__(self, load_block12: bool = True):
        self.registry = ModelRegistry(load_block12=load_block12)
        self.lock = threading.Lock()
        self.models_ready = False
        self.warmup_error: str | None = None
        self.samples = _collect_curated_samples()

    def warmup(self) -> None:
        try:
            with self.lock:
                self.registry.get()
                self.models_ready = True
        except Exception as exc:
            self.warmup_error = str(exc)


def make_handler(state: ComparisonServerState):
    class RequestHandler(BaseHTTPRequestHandler):
        server_version = "AIRobustCompareUI/1.0"

        def log_message(self, format: str, *args: Any) -> None:
            # Keep console logs clean for normal requests.
            return

        def _send_json(self, status: int, data: dict[str, Any]) -> None:
            body = json.dumps(data).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_file(self, path: Path, content_type: str | None = None) -> None:
            data = path.read_bytes()
            ctype = content_type or mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                index_file = STATIC_DIR / "index.html"
                if not index_file.exists():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "UI asset missing"})
                    return
                self._send_file(index_file, "text/html; charset=utf-8")
                return

            if parsed.path == "/api/status":
                self._send_json(HTTPStatus.OK, {
                    "models_ready": state.models_ready,
                    "warmup_error": state.warmup_error,
                    "device": str(state.registry.device),
                    "checkpoints": state.registry.available_checkpoints,
                    "samples_available": len(state.samples) > 0,
                    "samples": state.samples,
                })
                return

            if parsed.path == "/api/sample_image":
                qs = parse_qs(parsed.query)
                rel_path = qs.get("path", [""])[0]
                resolved = _resolve_sample_path(rel_path)
                if resolved is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Sample image not found"})
                    return
                self._send_file(resolved)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path != "/api/compare":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return

            try:
                content_length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length"})
                return

            if content_length <= 0 or content_length > MAX_BODY_BYTES:
                self._send_json(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    {"error": f"Request body must be between 1 byte and {MAX_BODY_BYTES // (1024 * 1024)} MB."},
                )
                return

            try:
                raw_body = self.rfile.read(content_length)
                payload = json.loads(raw_body.decode("utf-8"))
                img_a_bytes = _decode_b64_image(payload["image_a_b64"])
                img_b_bytes = _decode_b64_image(payload["image_b_b64"])
                include_block12 = bool(payload.get("include_block12", True))
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid image payload: {exc}"})
                return

            try:
                with state.lock:
                    result = compare_images(
                        img_a_bytes,
                        img_b_bytes,
                        registry=state.registry,
                        include_block12=include_block12,
                    )
                    state.models_ready = True
                self._send_json(HTTPStatus.OK, result)
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

    return RequestHandler


def serve(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True, load_block12: bool = True) -> None:
    state = ComparisonServerState(load_block12=load_block12)
    threading.Thread(target=state.warmup, daemon=True).start()

    server = ThreadingHTTPServer((host, port), make_handler(state))
    url = f"http://{host}:{port}"
    print(f"Image Comparison UI running at {url} (device: {state.registry.device})")
    print("Press Ctrl+C to stop.")
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Image Comparison UI.")
    finally:
        server.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch interactive image comparison UI.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser")
    parser.add_argument(
        "--no-block12",
        action="store_true",
        help="Skip preloading Block-12 partially fine-tuned DINOv2 checkpoint (~333 MB)",
    )
    args = parser.parse_args()
    serve(host=args.host, port=args.port, open_browser=not args.no_browser, load_block12=not args.no_block12)


if __name__ == "__main__":
    main()
