"""Prepare and resume the Gemini listening pilot and its extension."""

import argparse
from array import array
import base64
import csv
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import msvcrt
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import sleep, time
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener
import wave

from scripts.api_credentials import CredentialError, require_api_key
from scripts.audit_common_voice import normalized_text


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data/interim/gemini_multivoice_pilot_001"
MANIFEST = ROOT / "data/manifests/final_split_5000_v1.jsonl"
MANIFEST_SHA256 = "97c66b7755eef65b8ad4b5b9865c68c270de786f63e475b4b927204ecff7e896"
MODEL = "gemini-3.8-flash-lite-tts"
ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/interactions"
INSTRUCTION = ("Lexoje tekstin në shqip, me ritëm natyral dhe ton neutral. "
               "Respekto pikësimin dhe lexo vetëm tekstin e dhënë.")
VOICES = ("Kore", "Puck", "Charon", "Aoede", "Algenib")
EXTENSION_VOICES = (
    "Fenrir", "Leda", "Orus", "Callirrhoe", "Autonoe", "Iapetus", "Umbriel",
    "Algieba", "Erinome", "Rasalgethi", "Laomedeia", "Achernar", "Alnilam",
    "Schedar", "Pulcherrima", "Achird", "Zubenelgenubi", "Vindemiatrix",
    "Sadachbia", "Sadaltager",
)
EXTENSION_SENTENCES = ("gemini-listen-01", "gemini-listen-03", "gemini-listen-04")
EXTENSION_DIR = "extension_001"
COMBINED_AUTHOR_CSV = "gemini-multivoice-zgjerim-vleresime-autori.csv"
SENTENCES = (
    ("Çdo mëngjes pi një filxhan çaj të ngrohtë.", "Çdo mëngjes mbush një filxhan me çaj mali."),
    ("Në çantë kam një çelës të vogël.", "Në çantën time mbaj një çelës të verdhë."),
    ("Çfarë të pëlqen të bësh kur bie shi?", "Çfarë të pëlqen të lexosh kur bie shi?"),
    ("Kur të kthehesh në shtëpi, mbylle derën dhe çoje çantën në dhomë.",
     "Kur të arrish në shtëpi, çoje çantën në dhomë dhe lëre çelësin mbi tavolinë."),
)
PRICING = {
    "source": "https://aistudio.google.com/docs/pricing#gemini-3.8-flash-lite-tts",
    "standard_paid_usd_per_million_text_input": 0.50,
    "standard_paid_usd_per_million_audio_output": 6.00,
    "valid_through": "2026-12-31",
}
MIN_INTERVAL = 13


def json_bytes(data):
    return (json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def read_json(path):
    return json.loads(path.read_bytes())


def atomic_write(path, content):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(content)
    temporary.replace(path)


def configuration():
    raw = MANIFEST.read_bytes()
    digest = sha256(raw).hexdigest()
    if digest != MANIFEST_SHA256:
        raise ValueError("The v1 manifest digest differs from the approved version.")
    manifest = [json.loads(line) for line in raw.splitlines()]
    existing = {normalized_text(row["sentence"]) for row in manifest}
    if len(manifest) != 5000 or len(existing) != len(manifest):
        raise ValueError("Expected 5,000 unique normalized v1 texts.")
    rows = []
    for i, (original, alternate) in enumerate(SENTENCES, 1):
        text = alternate if normalized_text(original) in existing else original
        if normalized_text(text) in existing or not all(char in text.casefold() for char in "çë"):
            raise ValueError(f"Sentence {i} does not meet the text exclusion and coverage criteria.")
        rows.append({"id": f"gemini-listen-{i:02d}", "text": text, "requested_text": original,
                     "replaced": text != original})
        existing.add(normalized_text(text))
    return {"model": MODEL, "endpoint": ENDPOINT, "instruction": INSTRUCTION, "voices": VOICES,
            "v1_manifest_sha256": digest, "v1_texts_checked": len(manifest), "sentences": rows}


def planned_clips(config):
    return [
        {"id": f"{row['id']}-{voice}", "sentence_id": row["id"], "text": row["text"],
         "voice": voice, "model": MODEL}
        for row in config["sentences"] for voice in config["voices"]
    ]


def write_review(path, sentences, plan, completed, digest, ratings=None):
    groups = []
    for row in sentences:
        clips = []
        for clip in plan:
            if clip["sentence_id"] != row["id"]:
                continue
            meta = completed.get(clip["id"])
            clips.append({"id": clip["id"], "voice": clip["voice"],
                          "audio": meta["audio"] if meta else None,
                          "sha256": meta["sha256"] if meta else None})
        groups.append({"id": row["id"], "text": row["text"], "clips": clips})
    data = json.dumps({"config_sha256": digest, "sentences": groups, "ratings": ratings or {}}, ensure_ascii=False)
    template = Path(__file__).with_name("gemini_multivoice_review.html").read_text(encoding="utf-8")
    atomic_write(path, template.replace("__PILOT_DATA__", data.replace("<", "\\u003c")).encode())


def extension_configuration(original):
    selected = [row for row in original.config["sentences"] if row["id"] in EXTENSION_SENTENCES]
    if tuple(row["id"] for row in selected) != EXTENSION_SENTENCES:
        raise ValueError("The three extension sentences do not match the original configuration.")
    return {**original.config, "sentences": selected, "voices": EXTENSION_VOICES,
            "original_config_sha256": original.digest}


def read_author_ratings(path, completed):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        ratings = {}
        for row in csv.DictReader(stream):
            clip = completed[f"{row['sentence_id']}-{row['voice']}"]
            if (row["wav_sha256"] != clip["sha256"] or row["text"] != clip["text"]
                    or row["pronunciation_0_2"] not in ("0", "1", "2")
                    or row["text_match"] not in ("po", "jo", "e paqartë")):
                raise ValueError(f"Invalid author rating for {clip['id']}.")
            key = f"{clip['id']}:{clip['sha256']}"
            if key in ratings:
                raise ValueError(f"Duplicate author rating for {clip['id']}.")
            ratings[key] = {"pronunciation": row["pronunciation_0_2"], "match": row["text_match"],
                            "note": row["note"]}
    return ratings


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def make_request(clip, key):
    # Reuse the archived pilot's single-speaker Interactions request shape.
    body = {
        "model": MODEL,
        "input": [{"type": "user_input", "content": [{
            "type": "text", "text": clip["text"],
            "annotations": [{"type": "speech_metadata", "style": INSTRUCTION}],
        }]}],
        "response_format": {"type": "audio"},
        "generation_config": {"speech_config": [{"voice": clip["voice"]}]},
    }
    request = Request(ENDPOINT, data=json_bytes(body), method="POST",
                      headers={"Content-Type": "application/json", "x-goog-api-key": key})
    with build_opener(NoRedirect).open(request, timeout=120) as response:
        return json.load(response)


def reported_usage(reply):
    usage = reply.get("usage")
    if not isinstance(usage, dict):
        return {}
    recorded = {name: usage[name] for name in (
        "total_input_tokens", "total_output_tokens", "total_tokens", "total_cached_tokens",
        "total_thought_tokens", "total_tool_use_tokens",
    ) if type(usage.get(name)) is int and usage[name] >= 0}
    for field in ("input_tokens_by_modality", "output_tokens_by_modality"):
        if isinstance(usage.get(field), list):
            recorded[field] = [
                {"modality": part["modality"], "tokens": part["tokens"]}
                for part in usage[field] if isinstance(part, dict)
                and part.get("modality") in ("text", "audio")
                and type(part.get("tokens")) is int and part["tokens"] >= 0
            ]
    return recorded


def charge(usage):
    if "total_input_tokens" not in usage or "total_output_tokens" not in usage:
        return None
    output = usage.get("output_tokens_by_modality", [])
    audio = sum(part["tokens"] for part in output if part["modality"] == "audio")
    if not output:
        audio = usage["total_output_tokens"]
    return (PRICING["standard_paid_usd_per_million_text_input"] * usage["total_input_tokens"]
            + PRICING["standard_paid_usd_per_million_audio_output"] * audio) / 1_000_000


def decode_reply(reply):
    if reply.get("status") != "completed":
        raise ValueError("Interaction did not complete.")
    parts = [part for step in reply.get("steps", []) if step.get("type") == "model_output"
             for part in step.get("content", []) if part.get("type") == "audio"]
    if len(parts) != 1 or parts[0].get("mime_type", "audio/wav").lower() != "audio/wav":
        raise ValueError("Expected one WAV from Gemini.")
    return base64.b64decode(parts[0]["data"], validate=True)


def verify_wav(raw):
    """Decode and verify the original pilot's PCM16 WAV format."""
    with wave.open(BytesIO(raw), "rb") as reader:
        channels, width, rate = reader.getnchannels(), reader.getsampwidth(), reader.getframerate()
        frames = reader.getnframes()
        if (channels, width, rate) != (1, 2, 24000) or frames <= 0:
            raise ValueError("Expected a nonempty mono PCM16 WAV at 24 kHz.")
        pcm = reader.readframes(frames)
    if len(pcm) != frames * width:
        raise ValueError("WAV sample data is truncated.")
    samples = array("h")
    samples.frombytes(pcm)
    if sys.byteorder != "little":
        samples.byteswap()
    if min(samples) == max(samples):
        raise ValueError("WAV has no varying audio signal.")
    return {"sample_rate_hz": rate, "channels": channels, "frames": frames,
            "duration_seconds": frames / rate, "sha256": sha256(raw).hexdigest()}


class Pilot:
    min_interval = MIN_INTERVAL

    def __init__(self, config, output, verify_wav):
        self.config = config
        self.output = output
        self.verify_wav = verify_wav
        self.plan = planned_clips(config)
        content = json_bytes(config)
        self.digest = sha256(content).hexdigest()
        output.mkdir(parents=True, exist_ok=True)
        path = output / "configuration.json"
        if path.exists():
            if path.read_bytes() != content:
                raise ValueError("The existing pilot configuration differs.")
        else:
            atomic_write(path, content)
        self.events = output / "progress.jsonl"
        self.history = [json.loads(line) for line in self.events.read_bytes().splitlines()] if self.events.exists() else []
        self.completed = {}
        for clip in self.plan:
            directory = output / clip["id"]
            if directory.exists():
                meta = read_json(directory / "metadata.json")
                checks = verify_wav((directory / "audio.wav").read_bytes())
                expected = {**clip, **checks, "config_sha256": self.digest,
                            "audio": f"{clip['id']}/audio.wav"}
                if any(meta.get(k) != v for k, v in expected.items()):
                    raise ValueError(f"Saved WAV or metadata mismatch: {clip['id']}.")
                self.completed[clip["id"]] = meta

    def record(self, event, clip, **details):
        row = {"event": event, "utc": datetime.now(timezone.utc).isoformat(),
               "unix": time(), "id": clip["id"], **details}
        with self.events.open("ab") as stream:
            stream.write((json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode())
            stream.flush()
            os.fsync(stream.fileno())
        self.history.append(row)

    def write_page(self):
        if not (self.output / EXTENSION_DIR / "configuration.json").exists():
            write_review(self.output / "index.html", self.config["sentences"],
                         self.plan, self.completed, self.digest)

    def review(self, status):
        self.write_page()
        responses = [event for event in self.history if event["event"] == "response"]
        estimates = [charge(event["usage"]) for event in responses]
        summary = {
            "status": status, "planned_clips": len(self.plan), "verified_clips": len(self.completed),
            "verified_by_voice": {voice: sum(row["voice"] == voice for row in self.completed.values())
                                  for voice in self.config["voices"]},
            "requests_attempted": sum(event["event"] == "request" for event in self.history),
            "responses_without_cost_data": estimates.count(None),
            "input_tokens_reported": sum(event["usage"].get("total_input_tokens", 0) for event in responses),
            "output_tokens_reported": sum(event["usage"].get("total_output_tokens", 0) for event in responses),
            "estimated_paid_cost_usd": round(sum(value for value in estimates if value is not None), 9),
            "pricing": PRICING, "config_sha256": self.digest, "clips": list(self.completed.values()),
        }
        atomic_write(self.output / "summary.json", json_bytes(summary))
        return summary

    def generate(self, key, probe):
        pending = [clip for clip in self.plan if clip["id"] not in self.completed]
        if probe and self.completed:
            return "probe_already_verified"
        started = [event["unix"] for event in self.history if event["event"] == "request"]
        last_request = max(started, default=0)
        retry_at = max((event.get("retry_at", 0) for event in self.history), default=0)
        if time() < retry_at:
            return "quota_wait"
        for clip in (pending[:1] if probe else pending):
            sleep(max(0, last_request + self.min_interval - time()))
            last_request = time()
            self.record("request", clip)
            try:
                reply = make_request(clip, key)
            except HTTPError as error:
                delay = error.headers.get("Retry-After", "") if error.headers else ""
                self.record("http_error", clip, http_status=error.code,
                            retry_at=time() + (min(int(delay), 86400) if delay.isdecimal() else 60)
                            if error.code == 429 else 0)
                error.close()
                return f"http_{error.code}"
            except (URLError, OSError, ValueError):
                self.record("request_failed", clip)
                return "request_failed"
            usage = reported_usage(reply) if isinstance(reply, dict) else {}
            self.record("response", clip, usage=usage)
            try:
                raw = decode_reply(reply)
                checks = self.verify_wav(raw)
                metadata = {**clip, **checks, "usage": usage, "config_sha256": self.digest,
                            "audio": f"{clip['id']}/audio.wav"}
                with TemporaryDirectory(prefix=".clip-", dir=self.output) as temp:
                    stage = Path(temp) / "clip"
                    stage.mkdir()
                    saved = stage / "audio.wav"
                    saved.write_bytes(raw)
                    if self.verify_wav(saved.read_bytes()) != checks:
                        raise ValueError("Verification failed after writing WAV.")
                    (stage / "metadata.json").write_bytes(json_bytes(metadata))
                    stage.rename(self.output / clip["id"])
            except (AttributeError, EOFError, KeyError, TypeError, ValueError, OSError, wave.Error):
                self.record("verification_failed", clip)
                return "verification_failed"
            self.completed[clip["id"]] = metadata
            self.record("verified", clip, sha256=metadata["sha256"])
            self.review("running")
            print(f"{len(self.completed)}/{len(self.plan)} verified · {clip['sentence_id']} · {clip['voice']}", flush=True)
        return "probe_verified" if probe else "complete"


class Extension(Pilot):
    min_interval = 8

    def __init__(self, original, verify_wav):
        if len(original.completed) != 20:
            raise ValueError("The 20 original clips must verify before extending the pilot.")
        self.original = original
        self.ratings = read_author_ratings(original.output / "gemini-multivoice-vleresime.csv",
                                          original.completed)
        super().__init__(extension_configuration(original), original.output / EXTENSION_DIR, verify_wav)

    def write_page(self):
        completed = {
            **self.original.completed,
            **{key: {**row, "audio": f"{EXTENSION_DIR}/{row['audio']}"} for key, row in self.completed.items()},
        }
        combined_csv = self.original.output / COMBINED_AUTHOR_CSV
        ratings = self.ratings
        if combined_csv.exists():
            ratings = {**ratings, **read_author_ratings(combined_csv, completed)}
        write_review(self.original.output / "index.html", self.original.config["sentences"],
                     self.original.plan + self.plan, completed, self.original.digest, ratings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "probe", "run", "extend-prepare", "extend"))
    args = parser.parse_args()
    prepare = args.mode in {"prepare", "extend-prepare"}
    config = configuration()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / ".lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        pilot = Pilot(config, OUTPUT, verify_wav)
        if args.mode.startswith("extend"):
            pilot = Extension(pilot, verify_wav)
        status = "partial" if pilot.history else "prepared"
        try:
            if len(pilot.completed) == len(pilot.plan):
                status = "complete"
            elif not prepare:
                status = pilot.generate(require_api_key("GEMINI_API_KEY"), args.mode == "probe")
        except CredentialError as error:
            print(error, flush=True)
            status = "missing_credential"
        summary = pilot.review(status)
    print(f"{summary['status']}: {summary['verified_clips']}/{summary['planned_clips']}; "
          f"estimated paid cost USD {summary['estimated_paid_cost_usd']:.6f}", flush=True)
    return int(not prepare and status not in {"probe_verified", "probe_already_verified", "complete"})


if __name__ == "__main__":
    raise SystemExit(main())
