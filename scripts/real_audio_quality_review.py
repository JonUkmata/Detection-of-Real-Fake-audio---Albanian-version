"""Serve the Common Voice pilot quality review on Windows or another local machine."""

import argparse
from collections import Counter
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

from scripts.audit_common_voice import discover_root, normalized_text, read_tsv, sha256
from scripts.prepare_real_audio_listening_review import DEFAULT_OUTPUT, PROJECT_ROOT, validate_manifest


def load_pilot(project_root: Path, manifest_path: Path) -> tuple[dict, dict[str, Path]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    payload = validate_manifest(manifest)
    root = discover_root(project_root / "data/raw/common_voice_27_sq")
    validated = root / "validated.tsv"
    if sha256(validated) != payload["source_sha256"].get(validated.relative_to(project_root).as_posix()):
        raise ValueError("validated.tsv differs from the original pilot input.")
    clips = (root / "clips").resolve()
    _, source_rows = read_tsv(validated)
    source = {row["path"]: row for row in source_rows}
    recordings = []
    audio_paths = {}
    for item in payload["recordings"]:
        path = (project_root / item["audio_path"]).resolve()
        row = source.get(path.name)
        if path.parent != clips or path.suffix.lower() != ".mp3" or not path.is_file():
            raise ValueError(f"Missing or invalid pilot audio path: {path.name}")
        if not row or not row["sentence_id"].strip() or row["sentence"] != item["original_text"]:
            raise ValueError(f"The pilot transcript or sentence ID could not be verified: {path.name}")
        audio_url = "/audio/" + item["recording_id"]
        audio_paths[audio_url] = path
        recordings.append({
            "recording_id": item["recording_id"],
            "clip_id": path.name,
            "sentence_id": row["sentence_id"],
            "text": row["sentence"],
            "audio": audio_url,
        })
    text_counts = Counter(normalized_text(row["text"]) for row in recordings)
    if len(set(audio_paths.values())) != 51 or Counter(text_counts.values()) != {1: 49, 2: 1}:
        raise ValueError("Expected 51 distinct recordings, including two readings of one of the 50 texts.")
    return {"manifest_sha256": manifest["sha256"], "recordings": recordings}, audio_paths


def make_server(port: int) -> ThreadingHTTPServer:
    payload, audio_paths = load_pilot(PROJECT_ROOT, DEFAULT_OUTPUT / "manifest.json")
    page = Path(__file__).with_suffix(".html").read_bytes()
    manifest = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def handle(self):
            try:
                super().handle()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass  # Navigating away can cancel a browser request.

        def send_content(self, status, content_type, content, **headers):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            for name, value in headers.items():
                self.send_header(name.replace("_", "-"), value)
            self.end_headers()
            if self.command == "GET":
                self.wfile.write(content)

        def do_GET(self):
            if self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}":
                self.send_error(HTTPStatus.FORBIDDEN)
                return
            path = urlsplit(self.path).path
            if path == "/":
                self.send_content(200, "text/html; charset=utf-8", page)
            elif path == "/manifest.json":
                self.send_content(200, "application/json; charset=utf-8", manifest)
            elif path in audio_paths:
                self.send_audio(audio_paths[path])
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        do_HEAD = do_GET

        def send_audio(self, path):
            try:
                content = path.read_bytes()
            except OSError:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            requested = self.headers.get("Range")
            if requested is None:
                self.send_content(200, "audio/mpeg", content, Accept_Ranges="bytes")
                return
            # Single byte ranges support the browser's metadata and seeking requests.
            match = re.fullmatch(r"bytes=(\d{0,20})-(\d{0,20})", requested)
            size = len(content)
            if match and any(match.groups()):
                first, last = match.groups()
                start = int(first) if first else max(0, size - int(last))
                end = min(int(last), size - 1) if first and last else size - 1
                if start <= end:
                    self.send_content(206, "audio/mpeg", content[start:end + 1],
                                      Accept_Ranges="bytes", Content_Range=f"bytes {start}-{end}/{size}")
                    return
            self.send_content(416, "text/plain", b"", Content_Range=f"bytes */{size}")

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8767)
    args = parser.parse_args()
    try:
        with make_server(args.port) as server:
            print(f"http://127.0.0.1:{server.server_port}/", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Nisja e faqes dështoi: {error}\n")


if __name__ == "__main__":
    main()
