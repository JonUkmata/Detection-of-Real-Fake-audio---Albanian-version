"""Check the offline page's references to its local pilot assets."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import unittest
from urllib.parse import urljoin


PAGE = Path(__file__).resolve().parents[1] / "scripts/llafazani_listening_review.html"


class LlafazaniListeningReviewTests(unittest.TestCase):
    def test_original_clip_manifest_is_preserved(self):
        manifest = re.search(
            rb'<script id="clips" type="application/json">(.*?)</script>', PAGE.read_bytes()
        )
        self.assertIsNotNone(manifest)
        self.assertEqual(
            hashlib.sha256(manifest[1]).hexdigest(),
            "289b7d993458b46de59949e855c7e3ba545bd3e909a55de573d5b71d725a9cac",
        )

    def test_clip_urls_resolve_to_the_ignored_local_directory(self):
        html = PAGE.read_text(encoding="utf-8")
        clips = json.loads(
            html.split('<script id="clips" type="application/json">', 1)[1].split("</script>", 1)[0]
        )
        source = re.search(r"audio\.src = '([^']+)' \+ clip\.file;", html)
        self.assertIsNotNone(source)
        wav_directory = PAGE.parents[1] / "data/interim/llafazani_listening_review/wav"
        self.assertEqual(len(clips), 50)
        self.assertEqual(Counter(clip["voice"] for clip in clips), {"agon": 25, "dardan": 25})
        for index, clip in enumerate(clips, start=1):
            with self.subTest(clip=clip["pilot_id"]):
                name = f'{index:02}_{clip["pilot_id"]}_{clip["voice"]}.wav'
                self.assertEqual(
                    urljoin(PAGE.as_uri(), source[1] + clip["file"]),
                    (wav_directory / name).as_uri(),
                )


if __name__ == "__main__":
    unittest.main()
