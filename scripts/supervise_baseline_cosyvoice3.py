"""Watch a local CosyVoice3 worker, recover interruptions, and record the audited result."""

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
from time import sleep

import psutil

from scripts.run_baseline_cosyvoice3 import LOG, RATE, REPORT
from scripts.run_baseline_mms_tts import SPLIT_COUNTS, baseline_rows, write_json
from scripts.run_baseline_tts_probe import (
    MANIFEST_HASH, OUTPUT, PROJECT_ROOT, PYTHON, inspect_wav, read_json, sha256,
)


SUPERVISOR_LOG = OUTPUT / "cosyvoice3_supervisor.jsonl"
AUDIT = OUTPUT / "cosyvoice3_final_audit.json"


def record(event, **details):
    line = json.dumps({"event": event, "utc": datetime.now(timezone.utc).isoformat(),
                       **details}, ensure_ascii=True, allow_nan=False)
    with SUPERVISOR_LOG.open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")
    print(line, flush=True)


def last_worker_event():
    with LOG.open(encoding="utf-8") as stream:
        events = [json.loads(line) for line in stream if line.strip()]
    return events[-1]


def monitor(pid):
    for retry in range(3):
        try:
            process = psutil.Process(pid)
            process.wait()
        except psutil.NoSuchProcess:
            # The final log record also establishes the outcome when the process
            # exits before the supervisor attaches.
            pass
        last = last_worker_event()
        kind = last["event"]
        if kind == "complete":
            report = audit()
            update_notes(report)
            record("finalized", report_sha256=sha256(REPORT), verified=500)
            return
        if kind == "incomplete" or (
            kind == "stopped" and
            not (last.get("error_type") == "PermissionError" and "WinError 32" in last.get("error", ""))
        ):
            record("needs_attention", last_worker_event=last)
            raise SystemExit(1)
        if retry == 2:
            record("needs_attention", last_worker_event=last, reason="Transient restart attempts exhausted.")
            raise SystemExit(1)
        record("recovering", last_worker_event=last, restart=retry + 1)
        sleep(15)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        with (
            (OUTPUT / f"cosyvoice3_terminal_{stamp}.log").open("xb") as stdout,
            (OUTPUT / f"cosyvoice3_stderr_{stamp}.log").open("xb") as stderr,
        ):
            worker = subprocess.Popen(
                [str(PYTHON["cosyvoice3"]), "-B", "-u", "-m", "scripts.run_baseline_cosyvoice3"],
                cwd=PROJECT_ROOT, stdout=stdout, stderr=stderr,
            )
        pid = worker.pid
        record("restarted", pid=pid, restart=retry + 1)


def audit():
    report = read_json(REPORT)
    rows = {row["text_id"]: row for row in baseline_rows()}
    samples = report["samples"]
    if (report["status"] != "complete" or report["manifest_sha256"] != MANIFEST_HASH
            or report["missing_ids"] or report["failed_ids"]
            or len(samples) != 500 or {item["text_id"] for item in samples} != rows.keys()
            or len({item["path"] for item in samples}) != 500
            or Counter(item["origin"] for item in samples) != {"pilot": 20, "probe": 3, "generated": 477}
            or Counter(item["split"] for item in samples) != SPLIT_COUNTS):
        raise ValueError("CosyVoice3 report does not match the full baseline.")
    for item in samples:
        text_id = item["text_id"]
        wav = PROJECT_ROOT / item["path"]
        row = rows[text_id]
        if item["split"] != row["split"]:
            raise ValueError(f"Split mismatch for {text_id}.")
        metrics = inspect_wav(wav, RATE)
        if any(metrics[key] != item[key] for key in metrics):
            raise ValueError(f"WAV report checksum or duration differs for {text_id}.")
        if item["origin"] == "pilot":
            if wav.stem != row["pilot_text_id"]:
                raise ValueError(f"Pilot text ID differs for {text_id}.")
        else:
            sidecar = read_json(wav.with_suffix(".json"))
            if (any(sidecar[key] != item[key] for key in ("text_id", "split", "path", "voice", "sha256"))
                    or sidecar["configuration"] != report["configuration"]
                    or sidecar["text"] != row["sentence"]):
                raise ValueError(f"Sidecar provenance differs for {text_id}.")
    probe = read_json(OUTPUT / "verification.json")["files_before_and_after_rerun"]
    for relative, expected in probe.items():
        path = PROJECT_ROOT / relative
        if sha256(path) != expected["sha256"] or path.stat().st_mtime_ns != expected["mtime_ns"]:
            raise ValueError(f"Probe changed: {relative}")
    write_json(AUDIT, {
        "status": "verified", "report_sha256": sha256(REPORT),
        "manifest_sha256": MANIFEST_HASH, "decoded_and_rehashed": 500,
        "probe_unchanged": True, "missing_ids": [], "failed_ids": [],
    })
    return report


def duration_label(seconds):
    minutes, second = divmod(round(seconds), 60)
    hour, minute = divmod(minutes, 60)
    return f"{hour} h {minute} min {second} s"


def replace_notes(path, before, after):
    if path.read_bytes() != before:
        raise RuntimeError(f"Documentation changed while preparing the update: {path}")
    temporary = path.with_suffix(".cosyvoice3.tmp")
    with temporary.open("xb") as stream:
        stream.write(after.encode("utf-8"))
    temporary.replace(path)


def update_notes(report):
    state = PROJECT_ROOT / "PROJECT_STATE.md"
    experiments = PROJECT_ROOT.parent / "thesis-notes/experiments(6) (1).md"
    report_hash = sha256(REPORT)
    duration = duration_label(report["elapsed_seconds"])
    retries = sum(report["retries_by_id"].values())
    restarts = report["restarts"]
    state_bytes = state.read_bytes()
    state_text = state_bytes.decode("utf-8")
    if report_hash not in state_text:
        newline = "\r\n" if "\r\n" in state_text else "\n"
        marker = newline + "## Current Task" + newline
        if marker not in state_text:
            raise ValueError("Cannot locate the Project State insertion point.")
        section = f"""## CosyVoice3 baseline batch

- Completed the local CosyVoice3 baseline with the pinned manifest and verified
  probe settings. Reused 20 pilot WAVs and 3 probe WAVs from train. Generated and
  verified 477 WAVs (327 train, 75 validation, 75 test). The final baseline has one
  verified WAV per text (350/75/75) with zero missing or failed IDs.
- Used the pinned pilot revisions, CPU float32, seed 1986, speed 1.0,
  temperature 0.8, top-p 0.8 and top-k 25. WAVs are mono float32 at 24 kHz.
  Female/Male counts were 175/175 in train, 38/37 in validation and 37/38 in test.
- The batch took {duration} with {retries} per-ID retries and {restarts} worker
  restarts. A separate audit decoded and re-hashed all 500 WAVs. The manifest
  and probe bytes stayed unchanged.
- The local report is `data/interim/baseline_tts_batch_001/cosyvoice3_baseline_report.json`.
  SHA-256 `{report_hash}`. The adjacent `cosyvoice3_progress.jsonl` records
  starts, attempts, timestamps and terminal status. The independent audit is
  `cosyvoice3_final_audit.json`.

"""
        insertion = newline + section.replace("\n", newline) + marker.lstrip("\r\n")
        replace_notes(state, state_bytes, state_text.replace(marker, insertion, 1))
    experiments_bytes = experiments.read_bytes()
    experiments_text = experiments_bytes.decode("utf-8")
    if report_hash not in experiments_text:
        note = f"""
---

<a id="baseline-cosyvoice3"></a>
## Batch-i CosyVoice3 i baseline-it

Batch-i lokal përdori manifestin e fiksuar dhe konfigurimin e provës me tri fjali. U ripërdorën 20 WAV-e të pilotit dhe 3 WAV-e të provës nga `train`. U gjeneruan dhe u verifikuan 477 WAV-e të reja, përkatësisht 327 `train`, 75 `validation` dhe 75 `test`. U ruajtën CPU float32, seed 1986, speed 1.0, temperature 0.8, top-p 0.8 dhe top-k 25. WAV-et janë mono float32 në 24 kHz. Zërat Female/Male u ndanë 175/175, 38/37 dhe 37/38.

Ekzekutimi zgjati {duration}, me {retries} riprovime për ID dhe {restarts} rinisje të procesit. Auditi i pavarur dekodoi dhe rillogariti SHA-256 për të 500 WAV-et. Çdo fjali ka nga një WAV të verifikuar dhe nuk ka ID të munguara ose të dështuara. Raporti `data/interim/baseline_tts_batch_001/cosyvoice3_baseline_report.json` ruan ID-të, shtigjet dhe hash-et. SHA-256 i raportit është `{report_hash}`.
"""
        newline = "\r\n" if "\r\n" in experiments_text else "\n"
        replace_notes(experiments, experiments_bytes, experiments_text.rstrip() + newline
                      + note.replace("\n", newline))


if __name__ == "__main__":
    try:
        monitor(int(sys.argv[1]))
    except Exception as error:
        record("needs_attention", error_type=type(error).__name__, error=str(error))
        raise
