"""Train the baseline CNN and select its checkpoint and threshold on validation."""

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from functools import partial
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
from tempfile import mkdtemp
from time import perf_counter

import numpy as np
import torch
from torch import nn

from scripts.audio_features import (
    DB_FLOOR, HOP_LENGTH, N_FFT, N_MELS, SAMPLE_RATE,
    load_mono_16khz, log_mel, pad_log_mels,
)
from scripts.baseline_cnn import AudioSample, SmallCNN


MANIFEST = Path("data/interim/baseline_audio_1500_001/audio_manifest.jsonl")
MANIFEST_SHA256 = "10314d8645bf15420923678dd20d61a3a8cd9477358779f202fc9a1ecd1618dd"
SOURCE_LABELS = {"Common Voice": "njeri", "MMS-TTS": "AI", "CosyVoice3": "AI"}
SPLIT_COUNTS = {"train": 350, "validation": 75, "test": 75}
LABEL_ORDER = ["njeri", "AI"]


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 42
    epochs: int = 8
    batch_size: int = 24
    learning_rate: float = 0.001
    cpu_threads: int = 4
    mel_frames: int = 1301


def load_audio_manifest(root: Path, manifest_path: Path = MANIFEST) -> tuple[dict, dict, str]:
    """Read test metadata for counts and split checks, and return only train/validation audio."""
    manifest_bytes = (root / manifest_path).read_bytes()
    digest = hashlib.sha256(manifest_bytes).hexdigest()
    if digest != MANIFEST_SHA256:
        raise ValueError("Baseline audio manifest does not match the pinned SHA-256.")

    counts = {split: Counter() for split in SPLIT_COUNTS}
    samples: dict[str, list[AudioSample]] = {"train": [], "validation": []}
    paths: set[Path] = set()
    sentence_groups = defaultdict(list)
    for line in manifest_bytes.splitlines():
        row = json.loads(line)
        split, source, label = row["split"], row["source"], row["label"]
        path = Path(row["path"])
        if (
            split not in counts or SOURCE_LABELS.get(source) != label
            or path.is_absolute() or path.anchor or ".." in path.parts or path in paths
        ):
            raise ValueError(f"Invalid baseline audio row: {row['path']}")
        paths.add(path)
        counts[split][source] += 1
        sentence_groups[row["sentence_id"]].append((split, source, row["text_id"]))
        if split in samples:
            samples[split].append(AudioSample(root / path, source, int(label == "AI")))

    for split, count in SPLIT_COUNTS.items():
        if counts[split] != {source: count for source in SOURCE_LABELS}:
            raise ValueError(f"Incorrect source counts in {split}: {counts[split]}")
    text_ids = set()
    for group in sentence_groups.values():
        if (
            len(group) != len(SOURCE_LABELS)
            or {source for _, source, _ in group} != SOURCE_LABELS.keys()
            or len({(split, text_id) for split, _, text_id in group}) != 1
            or group[0][2] in text_ids
        ):
            raise ValueError("Each sentence must have one WAV/MP3 per source within a single split.")
        text_ids.add(group[0][2])
    return samples, counts, digest


def _make_batches(samples: list[AudioSample], frames: int, batch_size: int, *, include_lengths=False,
                  mel_cache: dict[Path, np.ndarray] | None = None):
    spectrograms = []
    for sample in samples:
        mel = mel_cache.get(sample.path) if mel_cache is not None else None
        if mel is None:
            waveform, _ = load_mono_16khz(sample.path)
            mel = log_mel(waveform)
            if mel_cache is not None:
                mel_cache[sample.path] = mel
        if mel.shape[1] > frames:
            raise ValueError(f"Log-Mel would need truncation: {sample.path}")
        if not np.isfinite(mel).all():
            raise ValueError(f"Nonfinite log-Mel: {sample.path}")
        spectrograms.append(mel)
    labels = torch.tensor([sample.label for sample in samples], dtype=torch.float32)
    lengths = torch.tensor([mel.shape[-1] for mel in spectrograms]) if include_lengths else None

    def batches(order: torch.Tensor):
        for indices in order.split(batch_size):
            features = pad_log_mels([spectrograms[index] for index in indices.tolist()], frames=frames)
            batch = torch.from_numpy(features).contiguous(memory_format=torch.channels_last), labels[indices]
            yield batch if lengths is None else (*batch, lengths[indices])

    return labels, batches


def select_threshold(scores: np.ndarray, labels: np.ndarray, sources: list[str]) -> dict:
    """Maximize validation balanced accuracy; ties favor proximity to 0.5, then lower threshold."""
    if scores.ndim != 1 or scores.shape != labels.shape or len(sources) != len(scores):
        raise ValueError("Expected aligned one-dimensional scores, labels, and sources.")
    if set(labels.tolist()) != {0, 1} or not np.all((scores > 0) & (scores < 1)):
        raise ValueError("Expected both labels and probabilities strictly between zero and one.")
    positive = labels == 1
    n_positive = int(positive.sum())
    n_negative = len(labels) - n_positive
    unique = np.unique(scores)
    midpoints = unique[:-1] + (unique[1:] - unique[:-1]) / 2
    candidates = np.unique(np.concatenate(([0.0, 0.5, 1.0], unique, midpoints)))

    def counts(threshold: float) -> tuple[int, int]:
        prediction = scores >= threshold
        return int((~prediction & ~positive).sum()), int((prediction & positive).sum())

    def rank(threshold: float) -> tuple[int, float, float]:
        tn, tp = counts(threshold)
        return tn * n_positive + tp * n_negative, -abs(threshold - 0.5), -threshold

    threshold = float(max(candidates, key=rank))
    tn, tp = counts(threshold)
    prediction = scores >= threshold
    synthetic_sources = {"MMS-TTS", "CosyVoice3"} | {
        source for source, is_positive in zip(sources, positive, strict=True) if is_positive
    }
    fn_by_source = Counter(
        source for source, missed in zip(sources, ~prediction & positive, strict=True) if missed
    )
    return {
        "threshold": threshold,
        "balanced_accuracy": (tn * n_positive + tp * n_negative) / (2 * n_positive * n_negative),
        "accuracy": (tn + tp) / len(labels),
        "human_recall": tn / n_negative,
        "ai_recall": tp / n_positive,
        "confusion_matrix": [[tn, n_negative - tn], [n_positive - tp, tp]],
        "synthetic_as_human": {source: fn_by_source[source] for source in sorted(synthetic_sources)},
    }


def train_baseline(
    root: Path, config: TrainingConfig, output_dir: Path,
    manifest_path: Path = MANIFEST,
    *, sample_weights: dict[Path, float] | None = None, manifest_loader=None, epoch_callback=None,
    model_factory=SmallCNN, include_lengths=False, mel_cache: dict[Path, np.ndarray] | None = None,
    train_batch_factory=None,
) -> tuple[dict, Path]:
    """Train on the fixed train split and save the highest-ranked validation checkpoint."""
    if min(config.epochs, config.batch_size, config.cpu_threads, config.mel_frames) < 1:
        raise ValueError("Training counts must be positive.")
    if not 0 < config.learning_rate < float("inf"):
        raise ValueError("Learning rate must be finite and positive.")
    loader = load_audio_manifest if manifest_loader is None else manifest_loader
    samples, counts, digest = loader(root, manifest_path)
    train_weights = None
    if sample_weights is not None:
        if sample_weights.keys() != {sample.path for sample in samples["train"]}:
            raise ValueError("Sample weights must cover exactly the train paths.")
        train_weights = torch.tensor([sample_weights[sample.path] for sample in samples["train"]])
        if not torch.isfinite(train_weights).all() or not (train_weights > 0).all():
            raise ValueError("Train weights must be finite and positive.")
    torch.set_num_threads(config.cpu_threads)
    torch.manual_seed(config.seed)
    torch.use_deterministic_algorithms(True)
    order_rng = torch.Generator().manual_seed(config.seed)
    model = model_factory().cpu().to(memory_format=torch.channels_last)
    initial_state = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        initial_state.update(name.encode("utf-8") + b"\0")
        initial_state.update(tensor.contiguous().numpy().tobytes())
    epoch_order_hashes = []
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    loss_fn = nn.BCEWithLogitsLoss()

    print("Preparing log-Mel features for train and validation.", flush=True)
    make_batches = _make_batches
    if include_lengths or mel_cache is not None:
        make_batches = partial(_make_batches, include_lengths=include_lengths, mel_cache=mel_cache)
    if train_batch_factory is None:
        train_labels, train_batches = make_batches(samples["train"], config.mel_frames, config.batch_size)
    else:
        train_labels, train_batches = train_batch_factory(samples["train"], config)
    val_labels, val_batches = make_batches(samples["validation"], config.mel_frames, config.batch_size)
    val_order = torch.arange(len(val_labels))
    val_sources = [sample.source for sample in samples["validation"]]

    history = []
    best = None
    best_weights = {}
    training_started = perf_counter()
    for epoch in range(1, config.epochs + 1):
        model.train()
        train_loss = 0.0
        loss_weight_sum = 0.0
        order = torch.randperm(len(train_labels), generator=order_rng)
        epoch_order_hashes.append(hashlib.sha256(order.numpy().tobytes()).hexdigest())
        batches = train_batches(order) if train_batch_factory is None else train_batches(order, epoch)
        for (features, labels, *model_args), indices in zip(batches, order.split(config.batch_size), strict=True):
            optimizer.zero_grad(set_to_none=True)
            logits = model(features, *model_args).squeeze(1)
            if train_weights is None:
                loss = loss_fn(logits, labels)
                batch_weight_sum = len(labels)
            else:
                weights = train_weights[indices]
                per_sample_loss = nn.functional.binary_cross_entropy_with_logits(
                    logits, labels, reduction="none"
                )
                batch_weight_sum = weights.sum().item()
                loss = torch.dot(weights, per_sample_loss) / batch_weight_sum
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite train loss in epoch {epoch}.")
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * batch_weight_sum
            loss_weight_sum += batch_weight_sum

        model.eval()
        val_loss = 0.0
        scores = []
        with torch.inference_mode():
            for features, labels, *model_args in val_batches(val_order):
                logits = model(features, *model_args).squeeze(1)
                loss = loss_fn(logits, labels)
                if not torch.isfinite(loss):
                    raise ValueError(f"Nonfinite validation loss in epoch {epoch}.")
                val_loss += loss.item() * len(labels)
                scores.append(torch.sigmoid(logits.double()))
        metrics = select_threshold(torch.cat(scores).numpy(), val_labels.numpy(), val_sources)
        epoch_result = {
            "epoch": epoch,
            "train_loss": train_loss / loss_weight_sum,
            "validation_loss": val_loss / len(val_labels),
            **metrics,
        }
        history.append(epoch_result)
        rank = (epoch_result["balanced_accuracy"], -epoch_result["validation_loss"], -epoch)
        if best is None or rank > (best["balanced_accuracy"], -best["validation_loss"], -best["epoch"]):
            best = epoch_result
            best_weights = {name: weight.detach().clone() for name, weight in model.state_dict().items()}
        timing = ""
        if train_weights is not None:
            elapsed = perf_counter() - training_started
            remaining = elapsed / epoch * (config.epochs - epoch)
            epoch_result.update(elapsed_training_seconds=elapsed, estimated_remaining_seconds=remaining)
            timing = f" | elapsed {elapsed:.1f}s | remaining ~{remaining:.1f}s"
        print(
            f"Epoch {epoch:02} | train loss {epoch_result['train_loss']:.5f} | "
            f"validation loss {epoch_result['validation_loss']:.5f} | "
            f"balanced accuracy {metrics['balanced_accuracy']:.4f} | threshold {metrics['threshold']:.6f}{timing}",
            flush=True,
        )
        if epoch_callback is not None:
            epoch_callback(epoch_result)

    if hashlib.sha256((root / manifest_path).read_bytes()).hexdigest() != digest:
        raise ValueError("Audio manifest changed during training.")
    result = {
        "model": type(model).__name__,
        "device": "cpu",
        "configuration": asdict(config),
        "initial_state_sha256": initial_state.hexdigest(),
        "train_epoch_order_sha256": epoch_order_hashes,
        "optimizer": "Adam",
        "loss": "BCEWithLogitsLoss" if train_weights is None else "sample-weighted BCEWithLogitsLoss (train only)",
        "runtime": {"python": platform.python_version(), **{
            name: version(name) for name in ("torch", "numpy", "librosa", "soundfile", "scipy")
        }},
        "preprocessing": {"sample_rate_hz": SAMPLE_RATE, "n_mels": N_MELS,
                          "n_fft": N_FFT, "hop_length": HOP_LENGTH, "db_floor": DB_FLOOR},
        "manifest": manifest_path.as_posix(),
        "manifest_sha256": digest,
        "split_counts_by_source": counts,
        "decoded_counts": {split: len(group) for split, group in samples.items()},
        "test_audio_decoded": 0,
        "label_order": LABEL_ORDER,
        "positive_label": "AI",
        "decision_rule": "sigmoid(logit) >= threshold",
        "threshold_selection": "maximize validation balanced accuracy, then nearer 0.5, then lower threshold",
        "checkpoint_selection": "maximize validation balanced accuracy, then lowest validation BCE, then earliest epoch",
        "selected": best,
        "history": history,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = Path(mkdtemp(prefix="run_", dir=output_dir))
    torch.save({**result, "model_state_dict": best_weights}, run_dir / "checkpoint.pt")
    (run_dir / "training_history.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result, run_dir
