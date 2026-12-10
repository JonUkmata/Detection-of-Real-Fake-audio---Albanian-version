"""Freeze, generate and audit the 1,350-item Gemini train batch."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal
from email.utils import parsedate_to_datetime
from hashlib import sha256
import json
import msvcrt
import os
from pathlib import Path
import random
import re
from tempfile import TemporaryDirectory
from time import sleep, time
from urllib.error import HTTPError, URLError
import wave

from scripts.api_credentials import require_api_key
from scripts.audit_common_voice import normalized_text
from scripts.run_gemini_multivoice_pilot import (
    ENDPOINT, EXTENSION_VOICES, INSTRUCTION, MANIFEST, MANIFEST_SHA256, MODEL,
    PRICING, ROOT, VOICES, atomic_write, charge, decode_reply, json_bytes,
    make_request, read_json, reported_usage, verify_wav,
)


OUTPUT = ROOT / "data/interim/gemini_train_001"
NEW_VOICES = ("Zephyr", "Enceladus", "Despina", "Gacrux", "Sulafat")
ALL_VOICES = VOICES + EXTENSION_VOICES + NEW_VOICES
SEED = 42
INTERVAL = 8
# Published model ceilings and standard paid rates reserve the next request.
MAX_REQUEST_COST = Decimal("0.1024")
JOINED = "data/interim/v1_cnn_001/audio_manifest.jsonl"
SOURCES = {
    JOINED:
        "661dce4ac43b4f8f518f7927292ae4aca46f4de434a37b7adb424990046cbe6b",
    "data/interim/gemini_multivoice_pilot_001/configuration.json":
        "16beab4359474a47a7eab00017e70657b436e4a3164b64902b6beabbe4fa1740",
    "data/interim/gemini_multivoice_pilot_001/summary.json":
        "450777c2b4240b294666a5e5c59a3b6acf5decc1ca474aae133df730e2058c33",
    "data/interim/gemini_multivoice_pilot_001/extension_001/summary.json":
        "3683ac348ff9f1f78fa623cac1f43f1aabebe23ab9e221869b5c373b32425a39",
}


def digest(raw):
    return sha256(raw).hexdigest()


def pinned_bytes(path, expected):
    raw = path.read_bytes()
    if digest(raw) != expected:
        raise ValueError(f"Archive differs: {path.name}")
    return raw


def rank(purpose, sentence_id):
    return digest(f"{SEED}|{purpose}|{sentence_id}".encode())


def select_train(v1, paired):
    if len(v1) != 4000 or len(paired) != 3600 or len(set(v1) - paired.keys()) != 400:
        raise ValueError("Expected 4,000 train IDs, of which 3,600 have synthetic pairs.")
    if len({row["real_audio_path"] for row in v1.values()}) != 4000:
        raise ValueError("The v1 train real-audio references are not unique.")
    unpaired = set(v1) - paired.keys()
    selected = set(unpaired)
    source_counts = Counter(paired.values())
    quotas = {"CosyVoice3": 317, "Llafazani": 317, "MMS-TTS": 316}
    if source_counts != dict.fromkeys(quotas, 1200):
        raise ValueError("The three existing synthetic train sources must each have 1,200 IDs.")
    for source, quota in quotas.items():
        pool = (key for key, generator in paired.items() if generator == source)
        selected.update(sorted(pool, key=lambda key: rank("select", key))[:quota])
    length_order = sorted(selected, key=lambda key: (
        len(v1[key]["normalized_text"].split()), rank("length-tie", key),
    ))
    planned = []
    rng = random.Random(SEED)
    for start in range(0, len(length_order), len(ALL_VOICES)):
        voices = list(ALL_VOICES)
        rng.shuffle(voices)
        for key, voice in zip(length_order[start:start + len(voices)], voices, strict=True):
            row = v1[key]
            planned.append({
                "id": key, "sentence_id": key, "text": row["sentence"], "split": "train",
                "voice": voice, "model": MODEL, "normalized_text": row["normalized_text"],
                "word_count": len(row["normalized_text"].split()), "speaker_id": row["speaker_id"],
                "real_audio_path": row["real_audio_path"], "existing_generator": paired.get(key),
            })
    probes = []
    for voice in NEW_VOICES:
        candidates = [row for row in planned if row["voice"] == voice]
        picked = min(candidates, key=lambda row: (abs(row["word_count"] - 7), rank("probe", row["id"])))
        picked["technical_probe"] = True
        probes.append(picked)
    remaining = [row for row in planned if row not in probes]
    for row in remaining:
        row["technical_probe"] = False
    return probes + sorted(remaining, key=lambda row: rank("request-order", row["id"]))


def build_manifest():
    v1 = list(map(json.loads, pinned_bytes(MANIFEST, MANIFEST_SHA256).splitlines()))
    if (Counter(row["split"] for row in v1) != {"train": 4000, "validation": 500, "test": 500}
            or len({row["sentence_id"] for row in v1}) != 5000
            or len({row["normalized_text"] for row in v1}) != 5000
            or any(normalized_text(row["sentence"]) != row["normalized_text"] for row in v1)):
        raise ValueError("The frozen v1 split or normalized identities do not match.")
    train = {row["sentence_id"]: row for row in v1 if row["split"] == "train"}
    raw = {path: pinned_bytes(ROOT / path, checksum) for path, checksum in SOURCES.items()}
    joined = list(map(json.loads, raw[JOINED].splitlines()))
    pairs = {}
    for row in joined:
        if row["split"] == "train":
            pairs.setdefault(row["sentence_id"], []).append(row)
    already_synthetic = {}
    for key, pair in pairs.items():
        real = [row for row in pair if row["source"] == "Common Voice" and row["label"] == "njeri"]
        synthetic = [row for row in pair if row["source"] == row["pair_generator"] and row["label"] == "AI"]
        if (len(pair) != 2 or len(real) != 1 or len(synthetic) != 1
                or real[0]["path"] != train[key]["real_audio_path"]
                or any(row["text"] != train[key]["sentence"] for row in pair)):
            raise ValueError(f"Unexpected existing train pair: {key}")
        already_synthetic[key] = synthetic[0]["source"]
    rows = select_train(train, already_synthetic)
    pilot_config = json.loads(raw["data/interim/gemini_multivoice_pilot_001/configuration.json"])
    forbidden = {row["normalized_text"] for row in v1 if row["split"] != "train"}
    forbidden.update(normalized_text(row[key]) for row in pilot_config["sentences"] for key in ("text", "requested_text"))
    if (len(rows) != 1350 or len({row["id"] for row in rows}) != 1350
            or len({row["normalized_text"] for row in rows}) != 1350
            or len({row["real_audio_path"] for row in rows}) != 1350
            or Counter(row["voice"] for row in rows) != dict.fromkeys(ALL_VOICES, 45)
            or any(row["normalized_text"] in forbidden or not (ROOT / row["real_audio_path"]).is_file() for row in rows)):
        raise ValueError("Gemini quotas, file references or split exclusion did not verify.")
    pilot_rows = [
        clip for path, content in raw.items() if path.startswith("data/interim/gemini_multivoice") and path.endswith("summary.json")
        for clip in json.loads(content)["clips"]
    ]
    if len(pilot_rows) != 80 or {row["voice"] for row in pilot_rows} != set(VOICES + EXTENSION_VOICES):
        raise ValueError("Expected 80 verified pilot WAVs across 25 voices.")
    word_ratio = (sum(row["word_count"] for row in rows)
                  / sum(len(normalized_text(row["text"]).split()) for row in pilot_rows))
    pilot_cost = sum(charge(row["usage"]) for row in pilot_rows)
    return rows, {
        "v1_manifest_sha256": MANIFEST_SHA256, "pinned_sources": SOURCES, "seed": SEED,
        "selection": "all 400 unpaired; seeded ranks within the three previously paired sources",
        "voice_balance": "one of each voice per consecutive block of 30 length-ranked sentences",
        "split": "train", "model": MODEL, "endpoint": ENDPOINT, "instruction": INSTRUCTION,
        "approved_voices": list(ALL_VOICES), "listened_pilot_voices": list(VOICES + EXTENSION_VOICES),
        "pricing": PRICING, "pilot_estimate_usd_by_clips": round(pilot_cost * 1350 / 80, 6),
        "pilot_estimate_usd_by_words": round(pilot_cost * word_ratio, 6),
        "combined_train_unique_real_expected": 4000, "combined_train_synthetic_expected": 4950,
    }


def save_frozen(path, content):
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"Frozen input changed: {path.name}")
    else:
        atomic_write(path, content)


def retry_delay(header, now):
    if not header:
        return 60
    if header.isdecimal():
        return int(header)
    try:
        return max(0, parsedate_to_datetime(header).timestamp() - now)
    except (TypeError, ValueError, OverflowError):
        return 60


def quota_details(error, key):
    """Keep only structured quota and delay fields from a rate-limit response."""
    info = {}
    header = error.headers.get("Retry-After", "").strip() if error.headers else ""
    if header.isdecimal():
        info["retry_after"] = header
    elif header:
        try:
            info["retry_after"] = parsedate_to_datetime(header).isoformat()
        except (TypeError, ValueError, OverflowError):
            pass
    try:
        envelope = json.loads(error.read(65536))
        body = envelope.get("error", {})
    except (AttributeError, OSError, ValueError):
        return info
    if not isinstance(body, dict):
        return info
    violations = []
    for detail in body.get("details") or []:
        if not isinstance(detail, dict):
            continue
        kind = detail.get("@type")
        if kind == "type.googleapis.com/google.rpc.RetryInfo":
            delay = detail.get("retryDelay")
            if isinstance(delay, str) and re.fullmatch(r"[0-9]{1,8}(?:\.[0-9]{1,9})?s", delay):
                info["retry_info"] = delay
        elif kind == "type.googleapis.com/google.rpc.QuotaFailure":
            for violation in detail.get("violations") or []:
                if not isinstance(violation, dict):
                    continue
                item = {}
                for field in ("quotaMetric", "quotaId", "quotaValue"):
                    value = violation.get(field)
                    if type(value) is int and field == "quotaValue":
                        item[field] = value
                    elif (isinstance(value, str) and key not in value
                          and re.fullmatch(r"[A-Za-z0-9_.:/-]{1,200}", value)):
                        item[field] = value
                if item:
                    violations.append(item)
    message = body.get("message", "")
    if not violations and isinstance(message, str):
        for metric, limit in re.findall(
                r"Quota exceeded for metric:\s*([A-Za-z0-9_./-]+),\s*limit:\s*([0-9]+)", message):
            if key not in metric:
                violations.append({"quotaMetric": metric, "quotaValue": int(limit)})
    if violations:
        info["quota_violations"] = violations
    return info


class Batch:
    def __init__(self, output, rows, config, verify_wav):
        self.output, self.rows, self.verify_wav = output, rows, verify_wav
        content = b"".join((json.dumps(row, ensure_ascii=False) + "\n").encode() for row in rows)
        self.manifest_sha256 = digest(content)
        self.config = {**config, "manifest_sha256": self.manifest_sha256}
        self.config_sha256 = digest(json_bytes(self.config))
        save_frozen(output / "manifest.jsonl", content)
        save_frozen(output / "manifest.sha256", (self.manifest_sha256 + "  manifest.jsonl\n").encode())
        save_frozen(output / "configuration.json", json_bytes(self.config))
        self.clips = output / "clips"
        self.clips.mkdir(exist_ok=True)
        self.log = output / "progress.jsonl"
        self.events = [json.loads(line) for line in self.log.read_bytes().splitlines()] if self.log.exists() else []
        self.completed = {}
        self.audit()

    def identity(self, row):
        return {**row, "manifest_sha256": self.manifest_sha256, "config_sha256": self.config_sha256}

    def audit(self):
        expected = {row["id"]: row for row in self.rows}
        verified = {}
        for directory in self.clips.iterdir():
            if not directory.is_dir() or directory.is_symlink() or directory.name not in expected:
                raise ValueError(f"Unexpected published clip: {directory.name}")
            row = expected[directory.name]
            metadata = read_json(directory / "metadata.json")
            raw = (directory / "audio.wav").read_bytes()
            fields = {**self.identity(row), **self.verify_wav(raw),
                      "audio": f"clips/{row['id']}/audio.wav"}
            if any(metadata.get(key) != value for key, value in fields.items()):
                raise ValueError(f"Published clip differs from its assignment: {row['id']}")
            verified[row["id"]] = metadata
        self.completed = verified

    def record(self, event, row, **details):
        item = {"event": event, "unix": time(), "utc": datetime.now(timezone.utc).isoformat(),
                "id": row["id"], "voice": row["voice"], **details}
        with self.log.open("ab") as stream:
            stream.write((json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n").encode())
            stream.flush()
            os.fsync(stream.fileno())
        self.events.append(item)

    def spending(self):
        requests = sum(e["event"] == "request" for e in self.events)
        unbilled = sum(e["event"] == "http_error" and 400 <= e["http_status"] < 500 for e in self.events)
        usage = [e["usage"] for e in self.events if e["event"] == "response"]
        prices = [Decimal(str(value)) for row in usage if (value := charge(row)) is not None]
        return sum(prices, Decimal(0)), max(0, requests - unbilled - len(prices)), usage

    def report(self, status, audited=False):
        estimated, unknown, usage = self.spending()
        by_voice = Counter(row["voice"] for row in self.completed.values())
        result = {
            "status": status, "audited": audited, "manifest_sha256": self.manifest_sha256,
            "config_sha256": self.config_sha256, "verified": len(self.completed), "planned": len(self.rows),
            "verified_by_voice": {voice: by_voice[voice] for voice in ALL_VOICES},
            "failed_requests": [e for e in self.events if e["event"] in ("http_error", "request_failed", "verification_failed")],
            "unpriced_attempts_reserved": unknown,
            "requests_attempted": sum(e["event"] == "request" for e in self.events),
            "input_tokens_reported": sum(item.get("total_input_tokens", 0) for item in usage),
            "output_tokens_reported": sum(item.get("total_output_tokens", 0) for item in usage),
            "estimated_paid_cost_usd": round(float(estimated), 9),
            "technical_probes_verified": [row["voice"] for row in self.completed.values() if row["technical_probe"]],
            "utc": datetime.now(timezone.utc).isoformat(),
        }
        atomic_write(self.output / "summary.json", json_bytes(result))

    def generate(self, key, budget, *, probe_now=False):
        if (self.output / "batch_api_probe_001" / "hold.json").exists():
            return "paused_for_batch_api_probe"
        last_request = max((e["unix"] for e in self.events if e["event"] == "request"), default=0)
        deferred = max((e.get("retry_at", 0) for e in self.events), default=0)
        skip_previous_wait = probe_now
        for row in self.rows:
            if row["id"] in self.completed:
                continue
            for attempt in range(4):
                estimated, unknown, _ = self.spending()
                if estimated + (unknown + 1) * MAX_REQUEST_COST > budget:
                    return "budget_guard"
                delay = max(0, last_request + INTERVAL - time(),
                            0 if skip_previous_wait else deferred - time())
                if delay > 600:
                    return "deferred_retry_after"
                if delay > INTERVAL:
                    print(f"Retry-After: waiting {delay:.1f} seconds.", flush=True)
                sleep(delay)
                last_request = time()
                if skip_previous_wait:
                    deferred = 0
                    skip_previous_wait = False
                self.record("request", row)
                try:
                    reply = make_request(row, key)
                except HTTPError as error:
                    code = error.code
                    header = error.headers.get("Retry-After") if error.headers else None
                    details = quota_details(error, key) if code == 429 else {}
                    error.close()
                    if code in (429, 503):
                        now = time()
                        header_delay = retry_delay(header, now) if header else 0
                        info_delay = float(details.get("retry_info", "0s")[:-1])
                        deferred = max(deferred, now + (max(header_delay, info_delay) or 60))
                    self.record("http_error", row, http_status=code,
                                retry_at=deferred if code in (429, 503) else 0, **details)
                    if probe_now and code == 429:
                        return "deferred_retry_after"
                    self.report(f"http_{code}")
                    if code in (429, 503) and attempt < 3:
                        continue
                    return f"http_{code}"
                except (URLError, OSError, ValueError):
                    self.record("request_failed", row)
                    return "request_failed"
                usage = reported_usage(reply) if isinstance(reply, dict) else {}
                self.record("response", row, usage=usage)
                try:
                    raw = decode_reply(reply)
                    checks = self.verify_wav(raw)
                    metadata = {**self.identity(row), **checks, "usage": usage,
                                "audio": f"clips/{row['id']}/audio.wav"}
                    with TemporaryDirectory(prefix=".clip-", dir=self.output) as temporary:
                        stage = Path(temporary) / "clip"
                        stage.mkdir()
                        wav = stage / "audio.wav"
                        wav.write_bytes(raw)
                        if self.verify_wav(wav.read_bytes()) != checks:
                            raise ValueError("Saved WAV verification differs.")
                        (stage / "metadata.json").write_bytes(json_bytes(metadata))
                        stage.rename(self.clips / row["id"])
                except (AttributeError, EOFError, KeyError, TypeError, ValueError, OSError, wave.Error):
                    self.record("verification_failed", row)
                    return "verification_failed"
                self.completed[row["id"]] = metadata
                self.record("verified", row, sha256=metadata["sha256"])
                self.report("running")
                print(f"{len(self.completed)}/{len(self.rows)} verified | {row['voice']} | {row['id']}", flush=True)
                break
        return "complete"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "run", "audit"))
    parser.add_argument("--budget-usd", type=Decimal, help="Verified available Prepay amount without auto-reload.")
    parser.add_argument("--probe-now", action="store_true",
                        help="Try the next clip now and stop the run on HTTP 429.")
    args = parser.parse_args()
    if args.mode == "run" and (args.budget_usd is None or not args.budget_usd.is_finite() or args.budget_usd <= 0):
        parser.error("Run requires a positive confirmed --budget-usd.")
    if args.mode == "run" and datetime.now(timezone.utc).date().isoformat() > PRICING["valid_through"]:
        parser.error("Update the pricing and per-request reserve before generation.")
    rows, config = build_manifest()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / ".lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        batch = Batch(OUTPUT, rows, config, verify_wav)
        status = "complete" if len(batch.completed) == len(rows) else "prepared"
        if args.mode == "run" and status != "complete":
            status = batch.generate(require_api_key("GEMINI_API_KEY"), args.budget_usd, probe_now=args.probe_now)
        elif args.mode == "audit" and status != "complete":
            status = "partial"
        batch.audit()
        batch.report(status, audited=True)
    estimated, _, _ = batch.spending()
    print(f"{status}: {len(batch.completed)}/1350 verified; reported standard cost USD {estimated:.6f}")
    print(f"Manifest SHA-256: {batch.manifest_sha256}")
    print(f"Pilot estimates USD {config['pilot_estimate_usd_by_clips']:.4f} by clips / "
          f"{config['pilot_estimate_usd_by_words']:.4f} by words.")
    return int(args.mode == "run" and status != "complete")


if __name__ == "__main__":
    raise SystemExit(main())
