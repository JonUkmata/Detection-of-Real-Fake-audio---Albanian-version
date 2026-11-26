"""Serve the local CosyVoice3 batch and its separate listening review."""

import argparse
import csv
import hashlib
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import re
import tempfile
from threading import Lock
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data" / "interim"
PILOT = INTERIM / "cosyvoice3_albanian_pilot"
BATCH = PILOT / "local_cpu_batch_001"
NAME = "cosyvoice3_albanian_local_cpu_batch_001_review"
REVIEW_FILE = PILOT / f"{NAME}.json"
HTML = Path(__file__).with_suffix(".html")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def load_batch():
    report_bytes = (BATCH / "result.json").read_bytes()
    report = json.loads(report_bytes)
    samples = report["samples"]
    manifest = read_csv(PILOT / "voice_assignment.csv")
    selected = read_csv(INTERIM / "mms_tts_pilot_candidates" / "selected_texts.csv")
    texts = {row["candidate_id"]: row["original_text"] for row in selected}
    ids = [row["text_id"] for row in manifest]
    if (
        report["status"] != "complete"
        or len(ids) != 50
        or len(set(ids)) != 50
        or "mms-short-012" not in ids
        or len(selected) != 50
        or set(texts) != set(ids)
        or [row["text_id"] for row in samples] != ids
        or {file.name for file in BATCH.glob("*.wav")} != {f"{key}.wav" for key in ids}
    ):
        raise ValueError("Raporti, manifesti, tekstet dhe WAV-et duhet të përmbajnë të njëjtat 50 ID.")

    rows = []
    audio = {}
    for sample, assignment in zip(samples, manifest):
        key = sample["text_id"]
        filename = f"{key}.wav"
        if (
            not re.fullmatch(r"mms-(short|medium|long)-\d{3}", key)
            or sample["status"] != "verified"
            or sample["path"] != filename
            or sample["text"] != texts[key]
            or sample["voice"] != assignment["voice"]
        ):
            raise ValueError(f"Teksti, zëri ose rruga nuk përputhet për {key}.")
        path = BATCH / filename
        if hashlib.sha256(path.read_bytes()).hexdigest() != sample["sha256"]:
            raise ValueError(f"SHA-256 i WAV-it nuk përputhet për {key}.")
        url = f"/audio/{filename}"
        audio[url] = path
        rows.append({"text_id": key, "text": texts[key], "audio": url})
    return rows, audio, hashlib.sha256(report_bytes).hexdigest()


class Review:
    def __init__(self, rows, fingerprint, path):
        self.rows = rows
        self.ids = {row["text_id"] for row in rows}
        self.fingerprint = fingerprint
        self.path = path
        self.lock = Lock()
        self.entries = {}
        if path.exists():
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved["batch_sha256"] != fingerprint or not saved["entries"].keys() <= self.ids:
                raise ValueError("Skedari i vlerësimeve i përket një batch-i tjetër.")
            self.entries = saved["entries"]

    def snapshot(self):
        with self.lock:
            return [
                {**row, **self.entries.get(row["text_id"], {"rating": None, "notes": ""})}
                for row in self.rows
            ]

    def update(self, body):
        if not isinstance(body, dict) or not isinstance(body.get("text_id"), str):
            raise ValueError("Kërkohet një ID mostre.")
        key = body["text_id"]
        changes = {name: value for name, value in body.items() if name != "text_id"}
        if key not in self.ids or not changes or not changes.keys() <= {"rating", "notes"}:
            raise ValueError("ID ose fushë vlerësimi e panjohur.")
        if "rating" in changes and (type(changes["rating"]) is not int or changes["rating"] not in (0, 1, 2)):
            raise ValueError("Vlerësimi duhet të jetë 0, 1 ose 2.")
        if "notes" in changes and not isinstance(changes["notes"], str):
            raise ValueError("Shënimet duhet të jenë tekst.")

        with self.lock:
            entry = {**self.entries.get(key, {"rating": None, "notes": ""}), **changes}
            updated = {**self.entries, key: entry}
            self.write(updated)
            self.entries = updated

    def write(self, entries):
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=self.path.parent, suffix=".tmp", delete=False,
        ) as file:
            temp = Path(file.name)
            try:
                json.dump({"batch_sha256": self.fingerprint, "entries": entries},
                          file, ensure_ascii=False, indent=2)
                file.write("\n")
            except BaseException:
                file.close()
                temp.unlink()
                raise
        try:
            os.replace(temp, self.path)
        finally:
            temp.unlink(missing_ok=True)

    def export(self):
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, ("text_id", "rating", "notes"),
                                quoting=csv.QUOTE_ALL, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(self.snapshot())
        return stream.getvalue().encode("utf-8-sig")


def make_server(port, review_file=REVIEW_FILE):
    rows, audio, fingerprint = load_batch()
    review = Review(rows, fingerprint, review_file)
    html = HTML.read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def write_response(self, status, content_type, body, **headers):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            for name, value in headers.items():
                self.send_header(name.replace("_", "-"), value)
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass  # Browser may move to another sample before a transfer finishes.

        def write_json(self, status, body):
            self.write_response(status, "application/json; charset=utf-8",
                                json.dumps(body, ensure_ascii=False).encode("utf-8"))

        def local_host(self):
            expected = f"127.0.0.1:{self.server.server_port}"
            if self.headers.get("Host") == expected:
                return True
            self.send_error(HTTPStatus.FORBIDDEN)
            return False

        def do_GET(self):
            if not self.local_host():
                return
            route = urlsplit(self.path).path
            if route == "/":
                self.write_response(200, "text/html; charset=utf-8", html)
            elif route == "/api/review":
                self.write_json(200, {"samples": review.snapshot(), "batch_sha256": review.fingerprint})
            elif route == "/export.csv":
                self.write_response(200, "text/csv; charset=utf-8", review.export(),
                                    Content_Disposition=f'attachment; filename="{NAME}.csv"')
            elif route in audio:
                self.write_audio(audio[route].read_bytes())
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def write_audio(self, content):
            header = self.headers.get("Range")
            if header is None:
                self.write_response(200, "audio/wav", content, Accept_Ranges="bytes")
                return
            match = re.fullmatch(r"bytes=(\d{0,15})-(\d{0,15})", header)
            size = len(content)
            if match and any(match.groups()):
                first, last = match.groups()
                start = int(first) if first else max(0, size - int(last))
                end = min(int(last), size - 1) if first and last else size - 1
                if 0 <= start <= end:
                    self.write_response(206, "audio/wav", content[start:end + 1],
                                        Accept_Ranges="bytes", Content_Range=f"bytes {start}-{end}/{size}")
                    return
            self.write_response(416, "text/plain", b"", Content_Range=f"bytes */{size}")

        def do_POST(self):
            if not self.local_host():
                return
            if self.path != "/api/review":
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            origin = self.headers.get("Origin")
            if origin and origin != f"http://{self.headers['Host']}":
                self.send_error(HTTPStatus.FORBIDDEN)
                return
            if self.headers.get_content_type() != "application/json":
                self.send_error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
                return
            try:
                length = int(self.headers["Content-Length"] or "0")
                if not 0 < length <= 262144:
                    raise ValueError("Madhësi e pavlefshme për vlerësimin.")
                review.update(json.loads(self.rfile.read(length)))
            except ValueError as error:
                self.write_json(400, {"error": str(error)})
                return
            except OSError:
                self.write_json(500, {"error": "Shkrimi i skedarit të vlerësimeve dështoi."})
                return
            self.write_json(200, {"saved": True})

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    with make_server(args.port) as server:
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
