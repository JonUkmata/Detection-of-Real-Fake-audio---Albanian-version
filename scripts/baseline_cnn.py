"""Run the fixed, train-only baseline CNN smoke test on the CPU."""

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from scripts.audio_features import load_mono_16khz, log_mel, pad_log_mels
from scripts.audit_common_voice import sha256


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INTERIM = Path("data/interim")
MANIFEST = INTERIM / "provisional_split_1500_001/manifest.jsonl"
MANIFEST_SHA256 = "d1f6a7d08056fc0ea76a0bfc34c528b280b518e588eaed5ad58ed618581925f8"
MMS_BATCH = INTERIM / "mms_tts_pilot_batch_001"
COSY_BATCH = INTERIM / "cosyvoice3_albanian_pilot/local_cpu_batch_001"
PILOT_COUNT = 20
SEED = 42
BATCH_SIZE = 12
LEARNING_RATE = 0.001


@dataclass(frozen=True)
class AudioSample:
    path: Path
    source: str
    label: int


@dataclass(frozen=True)
class TrainingResult:
    losses: tuple[float, ...]
    samples_seen: int
    changed_parameter_tensors: int
    parameter_tensors: int
    parameter_count: int
    max_parameter_change: float


def select_pilot_train_audio(root: Path = PROJECT_ROOT) -> list[AudioSample]:
    """Use the pinned train rows and the two pilot batch layouts verified in TD-014."""
    manifest = root / MANIFEST
    if sha256(manifest) != MANIFEST_SHA256:
        raise ValueError("The provisional split manifest does not match its pinned SHA-256.")

    with manifest.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    pilot_rows = [
        row for row in rows
        if row["split"] == "train" and row["baseline"] and row["pilot_text_id"]
    ]
    pilot_ids = {row["pilot_text_id"] for row in pilot_rows}
    if len(pilot_rows) != PILOT_COUNT or len(pilot_ids) != PILOT_COUNT:
        raise ValueError(f"Expected {PILOT_COUNT} distinct pilot IDs in baseline train.")

    samples = []
    for row in pilot_rows:
        pilot_id = row["pilot_text_id"]
        samples.extend((
            AudioSample(root / row["real_audio_path"], "Common Voice", 0),
            AudioSample(root / MMS_BATCH / pilot_id / "audio.wav", "MMS-TTS", 1),
            AudioSample(root / COSY_BATCH / f"{pilot_id}.wav", "CosyVoice3", 1),
        ))
    return samples


def prepare_training_batch(
    samples: list[AudioSample],
) -> tuple[torch.Tensor, torch.Tensor, Counter[tuple[str, int]]]:
    spectrograms = []
    decoded = Counter()
    for sample in samples:
        waveform, source_rate = load_mono_16khz(sample.path)
        spectrograms.append(log_mel(waveform))
        decoded[sample.source, source_rate] += 1

    features = pad_log_mels(spectrograms)
    if not np.isfinite(features).all():
        raise ValueError("At least one log-Mel feature is nonfinite.")
    labels = torch.tensor([sample.label for sample in samples], dtype=torch.float32)
    return torch.from_numpy(features), labels, decoded


class SmallCNN(nn.Sequential):
    """Two convolution blocks and one logit for the real/synthetic label."""

    def __init__(self) -> None:
        super().__init__(
            nn.Conv2d(1, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(16, 1),
        )


def train_one_pass(
    features: torch.Tensor, labels: torch.Tensor, *, batch_size: int = BATCH_SIZE
) -> TrainingResult:
    """Shuffle once, run forward/backward/Adam steps and verify weight changes."""
    torch.manual_seed(SEED)
    model = SmallCNN().cpu()
    initial = [parameter.detach().clone() for parameter in model.parameters()]
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.BCEWithLogitsLoss()
    order = torch.randperm(len(labels), generator=torch.Generator().manual_seed(SEED))
    losses = []
    samples_seen = 0
    for indices in order.split(batch_size):
        optimizer.zero_grad(set_to_none=True)
        logits = model(features[indices]).squeeze(1)
        loss = loss_fn(logits, labels[indices])
        if not torch.isfinite(loss):
            raise ValueError(f"Nonfinite loss at step {len(losses) + 1}.")
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        samples_seen += len(indices)

    changes = [
        (parameter.detach() - before).abs().max().item()
        for before, parameter in zip(initial, model.parameters(), strict=True)
    ]
    if not np.isfinite(changes).all() or max(changes) == 0:
        raise ValueError("The optimizer did not produce finite, updated parameters.")
    return TrainingResult(
        tuple(losses), samples_seen, sum(change > 0 for change in changes),
        len(changes), sum(parameter.numel() for parameter in initial), max(changes),
    )


def print_input_summary(
    features: torch.Tensor, labels: torch.Tensor, decoded: Counter[tuple[str, int]]
) -> None:
    print(f"Decoded audio: {sum(decoded.values())}")
    for (source, rate), count in sorted(decoded.items()):
        print(f"  {source}: {count} at {rate} Hz -> mono 16000 Hz")
    synthetic = int(labels.sum().item())
    print(f"Labels: {len(labels) - synthetic} real / {synthetic} synthetic")
    print(f"Finite log-Mel batch (N, C, Mel, frames): {tuple(features.shape)}")


def print_training_summary(result: TrainingResult) -> None:
    print(f"CPU optimizer steps: {len(result.losses)}; samples seen: {result.samples_seen}")
    print("Finite loss per step:", ", ".join(f"{loss:.8f}" for loss in result.losses))
    print(
        f"Updated parameter tensors: {result.changed_parameter_tensors}/"
        f"{result.parameter_tensors} ({result.parameter_count} scalar parameters in total)"
    )
    print(f"Maximum absolute parameter change: {result.max_parameter_change:.8f}")


def main() -> None:
    torch.set_num_threads(2)
    features, labels, decoded = prepare_training_batch(select_pilot_train_audio())
    print_input_summary(features, labels, decoded)
    print_training_summary(train_one_pass(features, labels))


if __name__ == "__main__":
    main()
