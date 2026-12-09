import csv
from http.client import HTTPConnection
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch

from scripts.audit_common_voice import sha256
from scripts.prepare_real_audio_listening_review import manifest_hash
from scripts.real_audio_quality_review import load_pilot, make_server


class PilotQualityReviewTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        relative = Path("data/raw/common_voice_27_sq")
        source = self.root / relative
        clips = source / "clips"
        clips.mkdir(parents=True)
        for name in ("train.tsv", "dev.tsv", "test.tsv"):
            (source / name).touch()
        self.validated = source / "validated.tsv"
        recordings = []
        with self.validated.open("w", encoding="utf-8", newline="") as stream:
            output = csv.writer(stream, delimiter="\t", quoting=csv.QUOTE_NONE)
            output.writerow(("client_id", "path", "sentence_id", "sentence"))
            for index in range(51):
                clip = f"clip-{index}.mp3"
                group = min(index, 49)
                text = f"Fjalia {group}."
                if index == 50:
                    text = text.lower()
                output.writerow((f"speaker-{index}", clip, f"sentence-{index}", text))
                (clips / clip).write_bytes(b"0123456789")
                recordings.append({
                    "recording_id": f"recording-{index}", "candidate_id": f"text-{group}",
                    "audio_path": (relative / "clips" / clip).as_posix(), "original_text": text,
                })
        payload = {
            "schema_version": 1, "recordings": recordings,
            "source_sha256": {(relative / "validated.tsv").as_posix(): sha256(self.validated)},
        }
        self.manifest = self.root / "manifest.json"
        self.manifest.write_text(
            json.dumps({"sha256": manifest_hash(payload), "payload": payload}), encoding="utf-8",
        )

    def test_both_clips_keep_distinct_ids_and_their_source_sentence_ids(self):
        payload, clips = load_pilot(self.root, self.manifest)
        records = payload["recordings"]
        self.assertEqual(len(records), 51)
        first, second = records[-2:]
        self.assertEqual(first["text"].casefold(), second["text"].casefold())
        self.assertEqual(first["sentence_id"], "sentence-49")
        self.assertEqual(second["sentence_id"], "sentence-50")
        for key in ("clip_id", "recording_id", "audio"):
            self.assertNotEqual(first[key], second[key])
        self.assertEqual(clips[second["audio"]].name, second["clip_id"])

    def test_rejects_a_changed_source_manifest(self):
        with self.validated.open("ab") as stream:
            stream.write(b"\n")
        with self.assertRaisesRegex(ValueError, "original pilot input"):
            load_pilot(self.root, self.manifest)

    def test_served_page_manifest_and_audio_routes_work_together(self):
        with patch("scripts.real_audio_quality_review.PROJECT_ROOT", self.root), patch(
            "scripts.real_audio_quality_review.DEFAULT_OUTPUT", self.root,
        ):
            server = make_server(0)
        with server:
            worker = Thread(target=server.serve_forever)
            worker.start()
            connection = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
            try:
                connection.request("GET", "/")
                response = connection.getresponse()
                self.assertEqual(response.status, 200)
                self.assertEqual(response.getheader("Content-Type"), "text/html; charset=utf-8")
                page = response.read().decode("utf-8")
                self.assertIn('fetch("/manifest.json")', page)
                self.assertIn('<audio id="player"', page)
                connection.request("GET", "/manifest.json")
                response = connection.getresponse()
                self.assertEqual(response.status, 200)
                payload = json.loads(response.read())
                self.assertEqual(len(payload["recordings"]), 51)
                route = payload["recordings"][0]["audio"]
                connection.request("GET", route, headers={"Range": "bytes=2-5"})
                response = connection.getresponse()
                self.assertEqual((response.status, response.read()), (206, b"2345"))
                self.assertEqual(response.getheader("Content-Range"), "bytes 2-5/10")
                connection.request("GET", route, headers={"Range": "bytes=10-"})
                response = connection.getresponse()
                self.assertEqual((response.status, response.read()), (416, b""))
                connection.request("GET", "/data/raw/common_voice_27_sq/clips/clip-0.mp3")
                response = connection.getresponse()
                self.assertEqual(response.status, 404)
                response.read()
            finally:
                connection.close()
                server.shutdown()
                worker.join()


if __name__ == "__main__":
    unittest.main()
