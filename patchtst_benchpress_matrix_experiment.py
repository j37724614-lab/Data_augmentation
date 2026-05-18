#!/usr/bin/env python3
"""Run the requested Benchpress PatchTST augmentation experiment as a job matrix.

The matrix has 13 jobs:
- 1 original-data baseline on fold 0.
- 2 augmentation methods x 6 held-out subject folds.

Subject groups are split by subject id, so reps from the same subject never
appear in more than one of train/validation/test for a job.

For this experiment, wrist_bending_backward samples are skipped. Augmentation is
applied only to the pretraining split. Validation and test splits stay as
original data.
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import json
import math
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.metrics import accuracy_score, f1_score, multilabel_confusion_matrix
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:
    SummaryWriter = None

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchpress_fid_data import (
    NOTEBOOK_FEATURE_NAMES,
    VAE_FEATURE_NAMES,
    aug_jitter,
    aug_window_warp,
    load_clip_matrix,
    natural_key,
    reorder_notebook_to_vae,
    sort_clip_files,
)
from models import PatchTSTClassifier
from PatchTST_train import get_warmup_cosine_scheduler
from dataset.tools.Benchpress_tool.predict import (
    remove_outliers_and_interpolate,
    variation_acceleration_normalize,
    variation_normalize,
    variation_ratio_normalize,
    z_score_normalize,
)
from tools import multilabel_confusion_matrix_mix, plot_custom_confusion_matrix, set_seed


SOURCE_LABELS = [
    "correct",
    "elbows_flaring",
    "scapular_protraction",
    "tilting_to_the_left",
    "tilting_to_the_right",
]

ERROR_LABELS = [
    "tilting_to_the_left",
    "tilting_to_the_right",
    "scapular_protraction",
    "elbows_flaring",
]

METHODS = ["jitter", "window_warp"]

PATCH_FEATURE_NAMES = [
    "bar_x",
    "bar_y",
    "left_elbow",
    "right_elbow",
    "left_shoulder",
    "right_shoulder",
    "left_shoulder_y",
    "right_shoulder_y",
    "left_torso-arm",
    "right_torso-arm",
    "left_dist",
    "right_dist",
]

VAE_TO_PATCH = [VAE_FEATURE_NAMES.index(name) for name in PATCH_FEATURE_NAMES]
VAE_TO_NOTEBOOK = [VAE_FEATURE_NAMES.index(name) for name in NOTEBOOK_FEATURE_NAMES]

_WORKER_SAMPLES: list["BenchpressSample"] | None = None
_WORKER_ALLOWED_INDICES: list[int] | None = None
_WORKER_METHOD: str | None = None
_WORKER_NUM_VARIANTS: int | None = None
_WORKER_BASE_SEED: int | None = None
PROGRESS_LOCK = threading.RLock()


def spread_process_affinity_from_parent() -> None:
    if not hasattr(os, "sched_getaffinity") or not hasattr(os, "sched_setaffinity"):
        return
    try:
        parent_affinity = os.sched_getaffinity(os.getppid())
        if parent_affinity:
            os.sched_setaffinity(0, parent_affinity)
    except OSError:
        return


@dataclass(frozen=True)
class BenchpressSample:
    sample_id: str
    label_name: str
    class_name: str
    label_vec: tuple[int, int, int, int]
    subject_group: str
    raw_vae: np.ndarray


class MatrixDataset(Dataset):
    def __init__(self, features: np.ndarray, labels: np.ndarray):
        self.features = torch.as_tensor(features, dtype=torch.float32)
        self.labels = torch.as_tensor(labels, dtype=torch.float32)

    def __len__(self) -> int:
        return int(self.features.shape[0])

    def __getitem__(self, idx: int):
        return self.features[idx], self.labels[idx], idx


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=Path("/cats/dataset/BenchpressDataset"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/patchtst_benchpress_matrix_experiment"),
    )
    parser.add_argument("--target-len", type=int, default=100)
    parser.add_argument("--num-variants", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--augmentation-workers",
        type=int,
        default=4,
        help="Number of CPU processes for augmentation generation. Use 1 for sequential generation.",
    )
    parser.add_argument(
        "--augmentation-chunk-size",
        type=int,
        default=10,
        help="Number of original samples per augmentation worker task.",
    )
    parser.add_argument(
        "--refresh-augmentation-cache",
        action="store_true",
        help="Regenerate augmentation cache even if a matching cache file exists.",
    )
    parser.add_argument(
        "--cache-only",
        action="store_true",
        help="Only generate reusable augmentation cache files for augmented jobs, then exit.",
    )
    parser.add_argument(
        "--prefetch-only",
        action="store_true",
        help="Generate reusable augmentation cache files without changing global experiment status.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-epochs", type=int, default=150)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument(
        "--no-tensorboard",
        action="store_true",
        help="Disable TensorBoard event logging.",
    )
    parser.add_argument("--job-index", type=int, default=None, help="Run one matrix job by index.")
    parser.add_argument("--prepare-only", action="store_true", help="Only build matrix/split manifests.")
    parser.add_argument(
        "--write-model-graph-only",
        action="store_true",
        help="Only write the PatchTST model graph to TensorBoard, then exit.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max-samples", type=int, default=0, help="Debug only: limit loaded samples.")
    return parser.parse_args()


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_path.replace(path)


def now_text() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def subject_group_name(subject: str) -> str:
    match = re.search(r"subject_?\d+", subject)
    return match.group(0) if match else subject


def label_vector(label_name: str) -> tuple[int, int, int, int]:
    vec = [0, 0, 0, 0]
    if label_name in ERROR_LABELS:
        vec[ERROR_LABELS.index(label_name)] = 1
    return tuple(vec)


def class_name_for_training(label_name: str) -> str:
    return label_name


def resample_matrix(matrix: np.ndarray, target_len: int) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=float)
    if matrix.shape[0] == target_len:
        return matrix.copy()
    old_x = np.linspace(0.0, 1.0, matrix.shape[0])
    new_x = np.linspace(0.0, 1.0, target_len)
    out = np.empty((target_len, matrix.shape[1]), dtype=float)
    for col in range(matrix.shape[1]):
        out[:, col] = np.interp(new_x, old_x, matrix[:, col])
    return out


def sanitize_feature_matrix(matrix: np.ndarray) -> np.ndarray:
    return np.nan_to_num(np.asarray(matrix, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)


def iter_label_clips(dataset_dir: Path, label: str):
    label_dir = dataset_dir / label
    if not label_dir.is_dir():
        return

    subjects = sorted((path for path in label_dir.iterdir() if path.is_dir()), key=lambda p: natural_key(p.name))
    for subject_path in subjects:
        lateral_dir = subject_path / "coordinate_dataset" / "lateral_view"
        rear_dir = subject_path / "coordinate_dataset" / "rear_view"
        top_dir = subject_path / "coordinate_dataset" / "top_view"
        if not lateral_dir.is_dir() or not rear_dir.is_dir() or not top_dir.is_dir():
            continue

        filenames = sort_clip_files([path.name for path in lateral_dir.glob("*.txt")])
        for filename in filenames:
            if (rear_dir / filename).exists() and (top_dir / filename).exists():
                yield subject_path, filename


def normalize_raw_vae_to_patch48(raw_vae: np.ndarray) -> np.ndarray:
    raw_patch = np.asarray(raw_vae, dtype=float)[:, VAE_TO_PATCH]
    norm_48 = np.zeros((raw_patch.shape[0], len(PATCH_FEATURE_NAMES) * 4), dtype=np.float32)
    for col_idx in range(len(PATCH_FEATURE_NAMES)):
        col_data = remove_outliers_and_interpolate(raw_patch[:, col_idx])
        norm_48[:, col_idx * 4 + 0] = variation_normalize(col_data)
        norm_48[:, col_idx * 4 + 1] = variation_acceleration_normalize(col_data)
        norm_48[:, col_idx * 4 + 2] = variation_ratio_normalize(col_data)
        norm_48[:, col_idx * 4 + 3] = z_score_normalize(col_data)
    return np.nan_to_num(norm_48, nan=0.0, posinf=0.0, neginf=0.0)


def load_samples(dataset_dir: Path, target_len: int, max_samples: int = 0) -> list[BenchpressSample]:
    samples: list[BenchpressSample] = []
    for label in SOURCE_LABELS:
        for subject_path, filename in iter_label_clips(dataset_dir, label):
            _frames, raw_notebook = load_clip_matrix(subject_path, filename)
            raw_notebook = resample_matrix(raw_notebook, target_len)
            raw_vae = reorder_notebook_to_vae(raw_notebook)
            clip_stem = Path(filename).stem
            samples.append(
                BenchpressSample(
                    sample_id=f"{label}_{subject_path.name}_{clip_stem}",
                    label_name=label,
                    class_name=class_name_for_training(label),
                    label_vec=label_vector(label),
                    subject_group=subject_group_name(subject_path.name),
                    raw_vae=sanitize_feature_matrix(raw_vae).astype(np.float32),
                )
            )
            if max_samples > 0 and len(samples) >= max_samples:
                return samples
    return samples


def split_subject_folds(samples: list[BenchpressSample], seed: int, n_folds: int = 6) -> list[list[int]]:
    rng = random.Random(seed)
    grouped: dict[str, list[int]] = {}
    for idx, sample in enumerate(samples):
        grouped.setdefault(sample.subject_group, []).append(idx)

    subjects = list(grouped)
    rng.shuffle(subjects)
    subjects.sort(key=lambda sub: len(grouped[sub]), reverse=True)

    folds: list[list[int]] = [[] for _ in range(n_folds)]
    fold_counts = [0 for _ in range(n_folds)]
    for subject in subjects:
        fold_idx = min(range(n_folds), key=lambda i: fold_counts[i])
        folds[fold_idx].extend(grouped[subject])
        fold_counts[fold_idx] += len(grouped[subject])

    return [sorted(fold) for fold in folds]


def split_train_val_by_subject(
    samples: list[BenchpressSample],
    candidate_indices: list[int],
    seed: int,
    val_ratio: float = 0.1,
) -> tuple[list[int], list[int]]:
    rng = random.Random(seed)
    grouped: dict[str, list[int]] = {}
    for idx in candidate_indices:
        grouped.setdefault(samples[idx].subject_group, []).append(idx)

    subjects = list(grouped)
    rng.shuffle(subjects)
    target_val = max(1, int(round(len(candidate_indices) * val_ratio)))
    val_subjects: set[str] = set()
    val_count = 0
    for subject in sorted(subjects, key=lambda sub: len(grouped[sub]), reverse=True):
        if val_count >= target_val:
            break
        val_subjects.add(subject)
        val_count += len(grouped[subject])

    val_indices = sorted(idx for sub in val_subjects for idx in grouped[sub])
    train_indices = sorted(idx for sub in grouped if sub not in val_subjects for idx in grouped[sub])
    return train_indices, val_indices


def build_jobs() -> list[dict[str, Any]]:
    jobs = [{"job_index": 0, "method": "original", "fold": 0}]
    job_index = 1
    for method in METHODS:
        for fold in range(6):
            jobs.append({"job_index": job_index, "method": method, "fold": fold})
            job_index += 1
    return jobs


def save_matrix_and_split_manifests(
    output_dir: Path,
    samples: list[BenchpressSample],
    folds: list[list[int]],
    jobs: list[dict[str, Any]],
) -> None:
    rows = []
    for fold_idx, indices in enumerate(folds):
        for idx in indices:
            sample = samples[idx]
            rows.append(
                {
                    "fold": fold_idx,
                    "sample_index": idx,
                    "sample_id": sample.sample_id,
                    "label": sample.label_name,
                    "class_name": sample.class_name,
                    "subject_group": sample.subject_group,
                }
            )
    pd.DataFrame(rows).to_csv(output_dir / "subject_folds.csv", index=False)
    pd.DataFrame(jobs).to_csv(output_dir / "job_matrix.csv", index=False)


def init_progress(output_dir: Path, jobs: list[dict[str, Any]], overwrite: bool) -> dict[str, Any]:
    progress_path = output_dir / "progress.json"
    if progress_path.exists() and not overwrite:
        return json.loads(progress_path.read_text(encoding="utf-8"))
    payload = {
        "status": "created",
        "started_at": None,
        "updated_at": now_text(),
        "total_jobs": len(jobs),
        "completed_jobs": 0,
        "current_job_index": None,
        "jobs": [
            {
                **job,
                "status": "pending",
                "phase": "pending",
                "epoch": 0,
                "best_val_f1": None,
                "test_f1": None,
                "test_accuracy": None,
            }
            for job in jobs
        ],
    }
    atomic_write_json(progress_path, payload)
    return payload


def save_progress(output_dir: Path, progress: dict[str, Any]) -> None:
    with PROGRESS_LOCK:
        progress["updated_at"] = now_text()
        progress["completed_jobs"] = sum(1 for job in progress["jobs"] if job["status"] == "completed")
        atomic_write_json(output_dir / "progress.json", progress)


def mark_job_failed(
    output_dir: Path,
    progress: dict[str, Any],
    job_index: int,
    exc: BaseException,
) -> None:
    progress["jobs"][job_index].update(
        {
            "status": "failed",
            "phase": "failed",
            "error_type": type(exc).__name__,
            "error_message": str(exc),
        }
    )
    save_progress(output_dir, progress)


def spawner_weighted_first_batch(
    x: np.ndarray,
    labels: np.ndarray,
    rng: np.random.Generator,
    first_weight: float = 0.9,
    sigma: float = 0.05,
) -> np.ndarray:
    random_points = rng.integers(low=1, high=x.shape[1] - 1, size=x.shape[0], endpoint=False)
    window = int(np.ceil(x.shape[1] / 10.0))
    orig_steps = np.arange(x.shape[1])
    ret = np.zeros_like(x)
    for idx, pat in enumerate(x):
        choices = np.where((labels == labels[idx]) & (np.arange(labels.shape[0]) != idx))[0]
        if choices.size == 0:
            ret[idx] = pat
            continue
        random_sample = x[int(rng.choice(choices))]
        path1 = dtw(pat[: random_points[idx]], random_sample[: random_points[idx]], RETURN_PATH, "symmetric", window)
        path2 = dtw(
            pat[random_points[idx] :],
            random_sample[random_points[idx] :],
            RETURN_PATH,
            "symmetric",
            window,
        )
        combined = np.concatenate(
            (
                np.vstack(path1),
                np.vstack((path2[0] + random_points[idx], path2[1] + random_points[idx])),
            ),
            axis=1,
        )
        mixed = first_weight * pat[combined[0]] + (1.0 - first_weight) * random_sample[combined[1]]
        for dim in range(x.shape[2]):
            ret[idx, :, dim] = np.interp(
                orig_steps,
                np.linspace(0, x.shape[1] - 1.0, num=mixed.shape[0]),
                mixed[:, dim],
            )
    return ret + rng.normal(loc=0.0, scale=sigma, size=ret.shape)


def choose_pool_indices(
    samples: list[BenchpressSample],
    target_idx: int,
    allowed_indices: list[int],
    rng: np.random.Generator,
    positive_pool_size: int = 12,
    negative_pool_size: int = 12,
) -> tuple[list[int], list[int]]:
    target_label = samples[target_idx].class_name
    positives = [idx for idx in allowed_indices if idx != target_idx and samples[idx].class_name == target_label]
    negatives = [idx for idx in allowed_indices if samples[idx].class_name != target_label]
    rng.shuffle(positives)
    rng.shuffle(negatives)
    return positives[:positive_pool_size], negatives[:negative_pool_size]


def augment_one(
    samples: list[BenchpressSample],
    target_idx: int,
    allowed_indices: list[int],
    method: str,
    rng: np.random.Generator,
) -> np.ndarray:
    target_vae = samples[target_idx].raw_vae
    target_notebook = target_vae[:, VAE_TO_NOTEBOOK]

    if method == "jitter":
        augmented_notebook = aug_jitter(target_notebook, rng)
    elif method == "window_warp":
        augmented_notebook = aug_window_warp(target_notebook, rng)
    else:
        raise ValueError(f"Unknown method: {method}")

    augmented_vae = reorder_notebook_to_vae(augmented_notebook)
    return sanitize_feature_matrix(augmented_vae).astype(np.float32)


def build_original_arrays(samples: list[BenchpressSample], indices: list[int]) -> tuple[np.ndarray, np.ndarray]:
    features = np.stack([normalize_raw_vae_to_patch48(samples[idx].raw_vae) for idx in indices], axis=0)
    labels = np.asarray([samples[idx].label_vec for idx in indices], dtype=np.float32)
    return features, labels


def augmentation_cache_path(output_dir: Path, job: dict[str, Any], num_variants: int, seed: int) -> Path:
    method = str(job["method"])
    fold = int(job["fold"])
    job_index = int(job["job_index"])
    filename = f"job_{job_index:02d}_{method}_fold{fold}_v{num_variants}_seed{seed}_train_augmented.npz"
    return output_dir / "augmentation_cache" / filename


def acquire_cache_lock(cache_path: Path):
    lock_path = cache_path.with_suffix(cache_path.suffix + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_file = lock_path.open("w", encoding="utf-8")
    fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
    return lock_file


def release_cache_lock(lock_file) -> None:
    try:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
    finally:
        lock_file.close()


def augmentation_metadata(
    samples: list[BenchpressSample],
    target_indices: list[int],
    allowed_indices: list[int],
    method: str,
    num_variants: int,
    seed: int,
) -> dict[str, Any]:
    return {
        # Bump whenever feature generation changes so stale augmentation caches
        # are regenerated instead of silently reusing incompatible features.
        "version": 4,
        "label_policy": "wrist_bending_backward_skipped",
        "method": method,
        "num_variants": num_variants,
        "seed": seed,
        "target_len": 100,
        "feature_dim": len(PATCH_FEATURE_NAMES) * 4,
        "target_sample_ids": [samples[idx].sample_id for idx in target_indices],
        "allowed_sample_ids": [samples[idx].sample_id for idx in allowed_indices],
    }


def load_augmented_cache(cache_path: Path, expected_metadata: dict[str, Any]) -> tuple[np.ndarray, np.ndarray] | None:
    if not cache_path.exists():
        return None
    try:
        with np.load(cache_path, allow_pickle=False) as data:
            metadata = json.loads(str(data["metadata"]))
            comparable_keys = [
                "version",
                "label_policy",
                "method",
                "num_variants",
                "seed",
                "target_len",
                "feature_dim",
                "target_sample_ids",
                "allowed_sample_ids",
            ]
            if any(metadata.get(key) != expected_metadata.get(key) for key in comparable_keys):
                return None
            return np.asarray(data["features"], dtype=np.float32), np.asarray(data["labels"], dtype=np.float32)
    except Exception as exc:
        print(f"Could not read augmentation cache {cache_path}: {exc}")
        return None


def augmented_cache_ready(cache_path: Path, expected_metadata: dict[str, Any]) -> bool:
    if not cache_path.exists():
        return False
    try:
        with np.load(cache_path, allow_pickle=False) as data:
            metadata = json.loads(str(data["metadata"]))
            comparable_keys = [
                "version",
                "label_policy",
                "method",
                "num_variants",
                "seed",
                "target_len",
                "feature_dim",
                "target_sample_ids",
                "allowed_sample_ids",
            ]
            return not any(metadata.get(key) != expected_metadata.get(key) for key in comparable_keys)
    except Exception:
        return False


def save_augmented_cache(
    cache_path: Path,
    features: np.ndarray,
    labels: np.ndarray,
    metadata: dict[str, Any],
) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(".tmp.npz")
    np.savez(
        tmp_path,
        features=features.astype(np.float32, copy=False),
        labels=labels.astype(np.float32, copy=False),
        metadata=json.dumps(metadata, ensure_ascii=False),
    )
    tmp_path.replace(cache_path)


def init_augmentation_worker(
    samples: list[BenchpressSample],
    allowed_indices: list[int],
    method: str,
    num_variants: int,
    base_seed: int,
) -> None:
    spread_process_affinity_from_parent()
    global _WORKER_SAMPLES, _WORKER_ALLOWED_INDICES, _WORKER_METHOD, _WORKER_NUM_VARIANTS, _WORKER_BASE_SEED
    _WORKER_SAMPLES = samples
    _WORKER_ALLOWED_INDICES = allowed_indices
    _WORKER_METHOD = method
    _WORKER_NUM_VARIANTS = num_variants
    _WORKER_BASE_SEED = base_seed


def augment_chunk_worker(chunk_id: int, target_indices: list[int]) -> tuple[int, np.ndarray, np.ndarray]:
    if (
        _WORKER_SAMPLES is None
        or _WORKER_ALLOWED_INDICES is None
        or _WORKER_METHOD is None
        or _WORKER_NUM_VARIANTS is None
        or _WORKER_BASE_SEED is None
    ):
        raise RuntimeError("augmentation worker was not initialized")

    samples = _WORKER_SAMPLES
    total = len(target_indices) * _WORKER_NUM_VARIANTS
    features = np.zeros((total, 100, len(PATCH_FEATURE_NAMES) * 4), dtype=np.float32)
    labels = np.zeros((total, len(ERROR_LABELS)), dtype=np.float32)
    rng = np.random.default_rng(_WORKER_BASE_SEED + chunk_id * 1000003)
    cursor = 0
    for sample_idx in target_indices:
        for _ in range(_WORKER_NUM_VARIANTS):
            augmented_raw = augment_one(samples, sample_idx, _WORKER_ALLOWED_INDICES, _WORKER_METHOD, rng)
            features[cursor] = normalize_raw_vae_to_patch48(augmented_raw)
            labels[cursor] = np.asarray(samples[sample_idx].label_vec, dtype=np.float32)
            cursor += 1
    return chunk_id, features, labels


def chunked_indices(indices: list[int], chunk_size: int) -> list[list[int]]:
    chunk_size = max(1, chunk_size)
    return [indices[start : start + chunk_size] for start in range(0, len(indices), chunk_size)]


def build_augmented_arrays_parallel(
    output_dir: Path,
    progress: dict[str, Any],
    job: dict[str, Any],
    split_name: str,
    samples: list[BenchpressSample],
    target_indices: list[int],
    allowed_indices: list[int],
    method: str,
    num_variants: int,
    seed: int,
    augmentation_workers: int,
    augmentation_chunk_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    job_index = int(job["job_index"])
    total = len(target_indices) * num_variants
    chunks = chunked_indices(target_indices, augmentation_chunk_size)
    features = np.zeros((total, 100, len(PATCH_FEATURE_NAMES) * 4), dtype=np.float32)
    labels = np.zeros((total, len(ERROR_LABELS)), dtype=np.float32)
    completed_samples = 0
    next_row_by_chunk = [0]
    for chunk in chunks[:-1]:
        next_row_by_chunk.append(next_row_by_chunk[-1] + len(chunk) * num_variants)

    progress["jobs"][job_index]["phase"] = f"augment_{split_name}_parallel"
    progress["jobs"][job_index]["augmentation_done"] = 0
    progress["jobs"][job_index]["augmentation_total"] = total
    progress["jobs"][job_index]["augmentation_workers"] = augmentation_workers
    save_progress(output_dir, progress)

    with ProcessPoolExecutor(
        max_workers=augmentation_workers,
        initializer=init_augmentation_worker,
        initargs=(samples, allowed_indices, method, num_variants, seed),
    ) as executor:
        futures = {
            executor.submit(augment_chunk_worker, chunk_id, chunk): chunk_id
            for chunk_id, chunk in enumerate(chunks)
        }
        for future in as_completed(futures):
            chunk_id, chunk_features, chunk_labels = future.result()
            row_start = next_row_by_chunk[chunk_id]
            row_end = row_start + chunk_features.shape[0]
            features[row_start:row_end] = chunk_features
            labels[row_start:row_end] = chunk_labels
            completed_samples += chunk_features.shape[0]
            progress["jobs"][job_index]["phase"] = f"augment_{split_name}_parallel"
            progress["jobs"][job_index]["augmentation_done"] = completed_samples
            progress["jobs"][job_index]["augmentation_total"] = total
            save_progress(output_dir, progress)
    return features, labels


def _build_augmented_arrays_unlocked(
    output_dir: Path,
    progress: dict[str, Any],
    job: dict[str, Any],
    split_name: str,
    samples: list[BenchpressSample],
    target_indices: list[int],
    allowed_indices: list[int],
    method: str,
    num_variants: int,
    seed: int,
    cache_path: Path | None = None,
    refresh_cache: bool = False,
    augmentation_workers: int = 1,
    augmentation_chunk_size: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    job_index = int(job["job_index"])
    metadata = augmentation_metadata(samples, target_indices, allowed_indices, method, num_variants, seed)
    if cache_path is not None and not refresh_cache:
        cached = load_augmented_cache(cache_path, metadata)
        if cached is not None:
            features, labels = cached
            progress["jobs"][job_index]["phase"] = f"augment_{split_name}_cache_hit"
            progress["jobs"][job_index]["augmentation_done"] = int(features.shape[0])
            progress["jobs"][job_index]["augmentation_total"] = int(features.shape[0])
            progress["jobs"][job_index]["augmentation_cache"] = str(cache_path)
            save_progress(output_dir, progress)
            return features, labels

    if augmentation_workers > 1:
        features, labels = build_augmented_arrays_parallel(
            output_dir,
            progress,
            job,
            split_name,
            samples,
            target_indices,
            allowed_indices,
            method,
            num_variants,
            seed,
            augmentation_workers,
            augmentation_chunk_size,
        )
        if cache_path is not None:
            progress["jobs"][job_index]["phase"] = f"augment_{split_name}_cache_write"
            progress["jobs"][job_index]["augmentation_cache"] = str(cache_path)
            save_progress(output_dir, progress)
            save_augmented_cache(cache_path, features, labels, metadata)
        return features, labels

    total = len(target_indices) * num_variants
    features = np.zeros((total, 100, len(PATCH_FEATURE_NAMES) * 4), dtype=np.float32)
    labels = np.zeros((total, len(ERROR_LABELS)), dtype=np.float32)
    rng = np.random.default_rng(seed)
    cursor = 0
    for local_idx, sample_idx in enumerate(target_indices):
        for _ in range(num_variants):
            augmented_raw = augment_one(samples, sample_idx, allowed_indices, method, rng)
            features[cursor] = normalize_raw_vae_to_patch48(augmented_raw)
            labels[cursor] = np.asarray(samples[sample_idx].label_vec, dtype=np.float32)
            cursor += 1
        if local_idx % 10 == 0 or local_idx + 1 == len(target_indices):
            progress["jobs"][job_index]["phase"] = f"augment_{split_name}"
            progress["jobs"][job_index]["augmentation_done"] = cursor
            progress["jobs"][job_index]["augmentation_total"] = total
            save_progress(output_dir, progress)
    if cache_path is not None:
        progress["jobs"][job_index]["phase"] = f"augment_{split_name}_cache_write"
        progress["jobs"][job_index]["augmentation_cache"] = str(cache_path)
        save_progress(output_dir, progress)
        save_augmented_cache(cache_path, features, labels, metadata)
    return features, labels


def build_augmented_arrays(
    output_dir: Path,
    progress: dict[str, Any],
    job: dict[str, Any],
    split_name: str,
    samples: list[BenchpressSample],
    target_indices: list[int],
    allowed_indices: list[int],
    method: str,
    num_variants: int,
    seed: int,
    cache_path: Path | None = None,
    refresh_cache: bool = False,
    augmentation_workers: int = 1,
    augmentation_chunk_size: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    lock_file = acquire_cache_lock(cache_path) if cache_path is not None else None
    try:
        return _build_augmented_arrays_unlocked(
            output_dir,
            progress,
            job,
            split_name,
            samples,
            target_indices,
            allowed_indices,
            method,
            num_variants,
            seed,
            cache_path=cache_path,
            refresh_cache=refresh_cache,
            augmentation_workers=augmentation_workers,
            augmentation_chunk_size=augmentation_chunk_size,
        )
    finally:
        if lock_file is not None:
            release_cache_lock(lock_file)


def compute_loader_metrics(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    y_true: list[list[int]] = []
    y_pred: list[list[int]] = []
    y_prob: list[list[float]] = []
    total_loss = 0.0
    with torch.no_grad():
        for inputs, labels, _ in loader:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            outputs = model(inputs)
            total_loss += float(criterion(outputs, labels).item())
            probs = torch.sigmoid(outputs).cpu().numpy()
            preds = (probs > 0.5).astype(int)
            y_true.extend(labels.cpu().numpy().astype(int).tolist())
            y_pred.extend(preds.tolist())
            y_prob.extend(probs.tolist())

    return {
        "loss": total_loss / max(1, len(loader)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "per_class_f1": f1_score(y_true, y_pred, average=None, zero_division=0).tolist(),
        "y_true": np.asarray(y_true, dtype=np.int32),
        "y_pred": np.asarray(y_pred, dtype=np.int32),
        "y_prob": np.asarray(y_prob, dtype=np.float32),
    }


def evaluate_and_save(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: torch.nn.Module,
    save_path: Path,
    result_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    model.load_state_dict(torch.load(save_path, map_location=device))
    model.to(device)
    model.eval()
    y_true: list[list[int]] = []
    y_pred: list[list[int]] = []
    y_prob: list[list[float]] = []
    total_loss = 0.0
    total_time = 0.0
    with torch.no_grad():
        for inputs, labels, _ in loader:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            start = time.time()
            outputs = model(inputs)
            total_time += time.time() - start
            total_loss += float(criterion(outputs, labels).item())
            probs = torch.sigmoid(outputs).cpu().numpy()
            preds = (probs > 0.5).astype(int)
            y_true.extend(labels.cpu().numpy().astype(int).tolist())
            y_pred.extend(preds.tolist())
            y_prob.extend(probs.tolist())

    result_dir.mkdir(parents=True, exist_ok=True)
    cm = multilabel_confusion_matrix(y_true, y_pred)
    fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(12, 10))
    for class_idx, ax in enumerate(axes.flatten()):
        disp = ConfusionMatrixDisplay(confusion_matrix=cm[class_idx], display_labels=["False", "True"])
        disp.plot(include_values=True, cmap="Blues", ax=ax, xticks_rotation="horizontal", values_format="d")
        ax.set_title(ERROR_LABELS[class_idx])
    plt.tight_layout()
    plt.savefig(result_dir / "confusion_matrix_binary.png", dpi=200)
    plt.close()

    mix_names = ["Correct", *ERROR_LABELS]
    mix_cm = multilabel_confusion_matrix_mix(y_true, y_pred, len(ERROR_LABELS))
    plot_custom_confusion_matrix(mix_cm, mix_names, str(result_dir / "confusion_matrix_mix.png"))

    metrics = {
        "loss": total_loss / max(1, len(loader)),
        "f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "per_class_f1": f1_score(y_true, y_pred, average=None, zero_division=0).tolist(),
        "avg_time_per_sample": total_time / max(1, len(y_true)),
        "y_true": y_true,
        "y_pred": y_pred,
        "y_prob": y_prob,
    }
    (result_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return metrics


def _is_finite_array(values: np.ndarray) -> bool:
    return values.size > 0 and bool(np.isfinite(values).all())


def _is_finite_tensor(values: torch.Tensor) -> bool:
    return values.numel() > 0 and bool(torch.isfinite(values).all().item())


def write_model_graph_only(args: argparse.Namespace, output_dir: Path) -> None:
    if SummaryWriter is None:
        raise RuntimeError(
            "TensorBoard is not installed in this Python environment. "
            "Install it with `pip install tensorboard`."
        )
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = PatchTSTClassifier(input_dim=48, num_classes=4, input_len=args.target_len).to(device)
    tb_dir = output_dir / "tensorboard" / "model_graph"
    writer = SummaryWriter(log_dir=str(tb_dir))
    try:
        writer.add_graph(model, torch.zeros(1, args.target_len, 48, device=device))
        writer.flush()
    finally:
        writer.close()
    print(f"Wrote TensorBoard model graph to {tb_dir}")


def augmented_cache_context(
    args: argparse.Namespace,
    output_dir: Path,
    samples: list[BenchpressSample],
    folds: list[list[int]],
    job: dict[str, Any],
) -> tuple[list[int], int, Path, dict[str, Any]]:
    fold = int(job["fold"])
    test_indices = folds[fold]
    candidate_indices = sorted(set(range(len(samples))) - set(test_indices))
    pretrain_indices, _ = split_train_val_by_subject(samples, candidate_indices, args.seed + fold)
    aug_seed = args.seed + int(job["job_index"]) * 1009
    cache_path = augmentation_cache_path(output_dir, job, args.num_variants, aug_seed)
    metadata = augmentation_metadata(
        samples,
        pretrain_indices,
        pretrain_indices,
        str(job["method"]),
        args.num_variants,
        aug_seed,
    )
    return pretrain_indices, aug_seed, cache_path, metadata


def prepare_augmented_cache_for_job(
    args: argparse.Namespace,
    output_dir: Path,
    progress: dict[str, Any],
    samples: list[BenchpressSample],
    folds: list[list[int]],
    job: dict[str, Any],
) -> None:
    job_index = int(job["job_index"])
    method = str(job["method"])
    if method == "original":
        return

    pretrain_indices, aug_seed, cache_path, metadata = augmented_cache_context(args, output_dir, samples, folds, job)
    if not args.refresh_augmentation_cache and augmented_cache_ready(cache_path, metadata):
        progress["jobs"][job_index].update(
            {
                "status": "prefetched",
                "phase": "prefetched_cache_hit",
                "augmentation_done": len(pretrain_indices) * args.num_variants,
                "augmentation_total": len(pretrain_indices) * args.num_variants,
                "augmentation_cache": str(cache_path),
            }
        )
        save_progress(output_dir, progress)
        return

    progress["jobs"][job_index].update(
        {
            "status": "prefetching",
            "phase": "prefetch_prepare",
            "pretrain_original_samples": len(pretrain_indices),
            "augmentation_cache": str(cache_path),
        }
    )
    save_progress(output_dir, progress)

    try:
        features, labels = build_augmented_arrays(
            output_dir,
            progress,
            job,
            "prefetch",
            samples,
            pretrain_indices,
            pretrain_indices,
            method,
            args.num_variants,
            aug_seed,
            cache_path=cache_path,
            refresh_cache=args.refresh_augmentation_cache,
            augmentation_workers=args.augmentation_workers,
            augmentation_chunk_size=args.augmentation_chunk_size,
        )
        total = int(features.shape[0])
        del features, labels
        progress["jobs"][job_index].update(
            {
                "status": "prefetched",
                "phase": "prefetched",
                "train_samples": total,
                "augmentation_done": total,
                "augmentation_total": total,
                "augmentation_cache": str(cache_path),
            }
        )
        save_progress(output_dir, progress)
    except Exception as exc:
        progress["jobs"][job_index].update(
            {
                "status": "prefetch_failed",
                "phase": "prefetch_failed",
                "prefetch_error": repr(exc),
            }
        )
        save_progress(output_dir, progress)
        raise


def start_prefetch_thread(
    args: argparse.Namespace,
    output_dir: Path,
    progress: dict[str, Any],
    samples: list[BenchpressSample],
    folds: list[list[int]],
    job: dict[str, Any] | None,
    prefetch_threads: dict[int, threading.Thread],
) -> threading.Thread | None:
    if job is None or str(job["method"]) == "original":
        return None
    job_index = int(job["job_index"])
    existing = prefetch_threads.get(job_index)
    if existing is not None and existing.is_alive():
        return existing

    thread = threading.Thread(
        target=prepare_augmented_cache_for_job,
        args=(args, output_dir, progress, samples, folds, job),
        name=f"prefetch_job_{job_index:02d}",
        daemon=False,
    )
    thread.start()
    prefetch_threads[job_index] = thread
    return thread


def wait_for_prefetch_thread(
    output_dir: Path,
    progress: dict[str, Any],
    job: dict[str, Any],
    prefetch_threads: dict[int, threading.Thread],
) -> None:
    job_index = int(job["job_index"])
    thread = prefetch_threads.get(job_index)
    if thread is None:
        return
    if thread.is_alive():
        progress["jobs"][job_index]["phase"] = "waiting_prefetch"
        save_progress(output_dir, progress)
        thread.join()
    else:
        thread.join()
    prefetch_threads.pop(job_index, None)


def train_one_job(
    args: argparse.Namespace,
    output_dir: Path,
    progress: dict[str, Any],
    samples: list[BenchpressSample],
    folds: list[list[int]],
    job: dict[str, Any],
    prefetch_job: dict[str, Any] | None = None,
    prefetch_threads: dict[int, threading.Thread] | None = None,
) -> dict[str, Any]:
    job_index = int(job["job_index"])
    method = str(job["method"])
    fold = int(job["fold"])
    job_dir = output_dir / f"job_{job_index:02d}_{method}_fold{fold}"
    result_dir = job_dir / "results"
    save_path = job_dir / "PatchTST_model.pth"
    metrics_path = result_dir / "metrics.json"
    if metrics_path.exists() and not args.overwrite:
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        progress["jobs"][job_index].update(
            {
                "status": "completed",
                "phase": "skipped_existing",
                "test_f1": metrics["f1"],
                "test_accuracy": metrics["accuracy"],
            }
        )
        save_progress(output_dir, progress)
        return metrics

    progress["status"] = "running"
    progress["started_at"] = progress["started_at"] or now_text()
    progress["current_job_index"] = job_index
    progress["jobs"][job_index].update({"status": "running", "phase": "split"})
    save_progress(output_dir, progress)

    set_seed(args.seed + job_index)
    job_dir.mkdir(parents=True, exist_ok=True)

    test_indices = folds[fold]
    candidate_indices = sorted(set(range(len(samples))) - set(test_indices))
    pretrain_indices, val_indices = split_train_val_by_subject(samples, candidate_indices, args.seed + fold)

    progress["jobs"][job_index].update(
        {
            "pretrain_original_samples": len(pretrain_indices),
            "val_original_samples": len(val_indices),
            "test_original_samples": len(test_indices),
        }
    )
    save_progress(output_dir, progress)

    if method == "original":
        train_x, train_y = build_original_arrays(samples, pretrain_indices)
    else:
        aug_seed = args.seed + job_index * 1009
        cache_path = augmentation_cache_path(output_dir, job, args.num_variants, aug_seed)
        train_x, train_y = build_augmented_arrays(
            output_dir,
            progress,
            job,
            "train",
            samples,
            pretrain_indices,
            pretrain_indices,
            method,
            args.num_variants,
            aug_seed,
            cache_path=cache_path,
            refresh_cache=args.refresh_augmentation_cache,
            augmentation_workers=args.augmentation_workers,
            augmentation_chunk_size=args.augmentation_chunk_size,
        )
    val_x, val_y = build_original_arrays(samples, val_indices)
    test_x, test_y = build_original_arrays(samples, test_indices)

    if prefetch_job is not None and prefetch_threads is not None:
        start_prefetch_thread(args, output_dir, progress, samples, folds, prefetch_job, prefetch_threads)

    progress["jobs"][job_index].update(
        {
            "phase": "train",
            "train_samples": int(train_x.shape[0]),
            "val_samples": int(val_x.shape[0]),
            "test_samples": int(test_x.shape[0]),
        }
    )
    save_progress(output_dir, progress)

    train_loader = DataLoader(
        MatrixDataset(train_x, train_y),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        MatrixDataset(val_x, val_y),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        MatrixDataset(test_x, test_y),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = PatchTSTClassifier(input_dim=48, num_classes=4, input_len=args.target_len).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.0003)
    criterion = torch.nn.BCEWithLogitsLoss()
    scheduler = get_warmup_cosine_scheduler(optimizer, warmup_epochs=5, max_epochs=100, min_lr_ratio=0.0)
    writer = None
    if not args.no_tensorboard:
        if SummaryWriter is None:
            raise RuntimeError(
                "TensorBoard is not installed in this Python environment. "
                "Install it with `pip install tensorboard` or rerun with `--no-tensorboard`."
            )
        tb_dir = output_dir / "tensorboard" / f"job_{job_index:02d}_{method}_fold{fold}"
        writer = SummaryWriter(log_dir=str(tb_dir))
        writer.add_text("job/method", method, 0)
        writer.add_text("job/fold", str(fold), 0)
        writer.add_scalar("data/train_samples", int(train_x.shape[0]), 0)
        writer.add_scalar("data/val_samples", int(val_x.shape[0]), 0)
        writer.add_scalar("data/test_samples", int(test_x.shape[0]), 0)
        writer.add_text("config/batch_size", str(args.batch_size), 0)
        writer.add_text("config/num_variants", str(args.num_variants), 0)
        writer.add_text("config/patience", str(args.patience), 0)
        writer.add_text("config/max_epochs", str(args.num_epochs), 0)
    best_f1 = -1.0
    patience_counter = 0
    history: list[dict[str, float]] = []
    try:
        for epoch in range(args.num_epochs):
            model.train()
            total_loss = 0.0
            y_true: list[list[int]] = []
            y_pred: list[list[int]] = []
            pbar = tqdm(
                train_loader,
                desc=f"Job {job_index}/{len(progress['jobs']) - 1} {method} fold{fold} Epoch {epoch + 1}/{args.num_epochs}",
            )
            for inputs, labels, _ in pbar:
                inputs = inputs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                if not torch.isfinite(outputs).all():
                    raise RuntimeError(f"Job {job_index} produced non-finite model outputs at epoch {epoch + 1}.")
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Job {job_index} produced non-finite loss at epoch {epoch + 1}.")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                total_loss += float(loss.item())
                preds = (torch.sigmoid(outputs).detach().cpu().numpy() > 0.5).astype(int)
                y_true.extend(labels.detach().cpu().numpy().astype(int).tolist())
                y_pred.extend(preds.tolist())

            scheduler.step()
            train_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
            train_accuracy = float(accuracy_score(y_true, y_pred))
            train_per_class_f1 = f1_score(y_true, y_pred, average=None, zero_division=0).tolist()
            val_metrics = compute_loader_metrics(model, val_loader, criterion, device)
            val_f1 = float(val_metrics["macro_f1"])
            avg_loss = total_loss / max(1, len(train_loader))
            lr = float(scheduler.get_last_lr()[0])
            if not math.isfinite(avg_loss):
                raise RuntimeError(f"Job {job_index} produced non-finite average training loss at epoch {epoch + 1}.")
            if not math.isfinite(val_f1):
                raise RuntimeError(f"Job {job_index} produced non-finite validation F1 at epoch {epoch + 1}.")
            history.append({"epoch": epoch + 1, "train_loss": avg_loss, "train_f1": train_f1, "val_f1": val_f1})

            improved = val_f1 > best_f1
            if improved:
                best_f1 = val_f1
                patience_counter = 0
                torch.save(model.state_dict(), save_path)
            else:
                patience_counter += 1

            if writer is not None:
                writer.add_scalar("loss/train", avg_loss, epoch + 1)
                writer.add_scalar("loss/val", float(val_metrics["loss"]), epoch + 1)
                writer.add_scalar("f1/train", train_f1, epoch + 1)
                writer.add_scalar("f1/val", val_f1, epoch + 1)
                writer.add_scalar("accuracy/train", train_accuracy, epoch + 1)
                writer.add_scalar("accuracy/val", float(val_metrics["accuracy"]), epoch + 1)
                writer.add_scalar("early_stopping/best_val_f1", best_f1, epoch + 1)
                writer.add_scalar("early_stopping/patience_counter", patience_counter, epoch + 1)
                writer.add_scalar("lr", lr, epoch + 1)
                for class_idx, class_name in enumerate(ERROR_LABELS):
                    writer.add_scalar(f"f1_by_class/train/{class_name}", train_per_class_f1[class_idx], epoch + 1)
                    writer.add_scalar(
                        f"f1_by_class/val/{class_name}",
                        float(val_metrics["per_class_f1"][class_idx]),
                        epoch + 1,
                    )
                    val_prob = val_metrics["y_prob"][:, class_idx]
                    if _is_finite_array(val_prob):
                        writer.add_pr_curve(
                            f"pr_curve/val/{class_name}",
                            val_metrics["y_true"][:, class_idx],
                            val_prob,
                            epoch + 1,
                        )
                for name, param in model.named_parameters():
                    weight_values = param.detach().cpu()
                    if _is_finite_tensor(weight_values):
                        writer.add_histogram(f"weights/{name}", weight_values, epoch + 1)
                        writer.add_scalar(f"weight_norm/{name}", float(weight_values.norm().item()), epoch + 1)
                    if param.grad is not None:
                        grad_values = param.grad.detach().cpu()
                        if _is_finite_tensor(grad_values):
                            writer.add_histogram(f"gradients/{name}", grad_values, epoch + 1)
                            writer.add_scalar(f"gradient_norm/{name}", float(grad_values.norm().item()), epoch + 1)
                writer.flush()

            progress["jobs"][job_index].update(
                {
                    "phase": "train",
                    "epoch": epoch + 1,
                    "train_loss": avg_loss,
                    "train_f1": train_f1,
                    "val_f1": val_f1,
                    "best_val_f1": max(best_f1, val_f1),
                }
            )
            save_progress(output_dir, progress)

            print(
                f"Job {job_index} Epoch {epoch + 1}: "
                f"loss={avg_loss:.4f}, train_f1={train_f1:.4f}, val_f1={val_f1:.4f}, "
                f"lr={lr:.6f}"
            )
            if not improved and patience_counter >= args.patience:
                print(f"Job {job_index}: early stopping")
                break

        result_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(history).to_csv(result_dir / "training_history.csv", index=False)
        metrics = evaluate_and_save(model, test_loader, criterion, save_path, result_dir, device)
        if writer is not None:
            writer.add_scalar("test/f1", metrics["f1"], len(history))
            writer.add_scalar("test/accuracy", metrics["accuracy"], len(history))
            writer.add_scalar("test/loss", metrics["loss"], len(history))
            test_y_true = np.asarray(metrics["y_true"], dtype=np.int32)
            test_y_prob = np.asarray(metrics["y_prob"], dtype=np.float32)
            for class_idx, class_name in enumerate(ERROR_LABELS):
                writer.add_scalar(
                    f"f1_by_class/test/{class_name}",
                    float(metrics["per_class_f1"][class_idx]),
                    len(history),
                )
                test_prob = test_y_prob[:, class_idx]
                if _is_finite_array(test_prob):
                    writer.add_pr_curve(
                        f"pr_curve/test/{class_name}",
                        test_y_true[:, class_idx],
                        test_prob,
                        len(history),
                    )
            writer.add_image(
                "confusion_matrix/binary",
                plt.imread(result_dir / "confusion_matrix_binary.png"),
                len(history),
                dataformats="HWC",
            )
            writer.add_image(
                "confusion_matrix/mix",
                plt.imread(result_dir / "confusion_matrix_mix.png"),
                len(history),
                dataformats="HWC",
            )
            writer.flush()
    finally:
        if writer is not None:
            writer.close()
    progress["jobs"][job_index].update(
        {
            "status": "completed",
            "phase": "completed",
            "best_val_f1": best_f1,
            "test_f1": metrics["f1"],
            "test_accuracy": metrics["accuracy"],
            "model_path": str(save_path),
            "result_dir": str(result_dir),
        }
    )
    save_progress(output_dir, progress)
    return metrics


def cache_one_job(
    args: argparse.Namespace,
    output_dir: Path,
    progress: dict[str, Any],
    samples: list[BenchpressSample],
    folds: list[list[int]],
    job: dict[str, Any],
) -> None:
    job_index = int(job["job_index"])
    method = str(job["method"])
    if method == "original":
        return

    fold = int(job["fold"])
    test_indices = folds[fold]
    candidate_indices = sorted(set(range(len(samples))) - set(test_indices))
    pretrain_indices, val_indices = split_train_val_by_subject(samples, candidate_indices, args.seed + fold)
    aug_seed = args.seed + job_index * 1009
    cache_path = augmentation_cache_path(output_dir, job, args.num_variants, aug_seed)

    progress["status"] = "caching"
    progress["current_job_index"] = job_index
    progress["jobs"][job_index].update(
        {
            "status": "caching",
            "phase": "cache_prepare",
            "pretrain_original_samples": len(pretrain_indices),
            "val_original_samples": len(val_indices),
            "test_original_samples": len(test_indices),
            "augmentation_cache": str(cache_path),
        }
    )
    save_progress(output_dir, progress)

    features, _ = build_augmented_arrays(
        output_dir,
        progress,
        job,
        "train",
        samples,
        pretrain_indices,
        pretrain_indices,
        method,
        args.num_variants,
        aug_seed,
        cache_path=cache_path,
        refresh_cache=args.refresh_augmentation_cache,
        augmentation_workers=args.augmentation_workers,
        augmentation_chunk_size=args.augmentation_chunk_size,
    )
    progress["jobs"][job_index].update(
        {
            "status": "cached",
            "phase": "cached",
            "train_samples": int(features.shape[0]),
            "augmentation_cache": str(cache_path),
        }
    )
    save_progress(output_dir, progress)


def write_summary(output_dir: Path, progress: dict[str, Any]) -> None:
    rows = []
    for job in progress["jobs"]:
        if job.get("status") != "completed":
            continue
        rows.append(
            {
                "job_index": job["job_index"],
                "method": job["method"],
                "fold": job["fold"],
                "f1": job.get("test_f1"),
                "accuracy": job.get("test_accuracy"),
                "best_val_f1": job.get("best_val_f1"),
                "result_dir": job.get("result_dir"),
            }
        )
    if not rows:
        return
    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "patchtst_comparison_by_job.csv", index=False)

    grouped_rows = []
    for method, gdf in df.groupby("method", sort=False):
        grouped_rows.append(
            {
                "method": method,
                "runs": len(gdf),
                "f1_mean": float(gdf["f1"].mean()),
                "f1_std": float(gdf["f1"].std(ddof=0)) if len(gdf) > 1 else 0.0,
                "accuracy_mean": float(gdf["accuracy"].mean()),
                "accuracy_std": float(gdf["accuracy"].std(ddof=0)) if len(gdf) > 1 else 0.0,
            }
        )
    grouped = pd.DataFrame(grouped_rows)
    grouped.to_csv(output_dir / "patchtst_comparison_summary.csv", index=False)

    lines = ["| method | runs | F1 mean | F1 std | Accuracy mean | Accuracy std |", "|---|---:|---:|---:|---:|---:|"]
    for row in grouped_rows:
        lines.append(
            "| {method} | {runs} | {f1_mean:.4f} | {f1_std:.4f} | {accuracy_mean:.4f} | {accuracy_std:.4f} |".format(
                **row
            )
        )
    (output_dir / "patchtst_comparison_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.write_model_graph_only:
        write_model_graph_only(args, output_dir)
        return

    print(f"[{now_text()}] Loading Benchpress samples from {args.dataset_dir}")
    samples = load_samples(args.dataset_dir.resolve(), args.target_len, max_samples=args.max_samples)
    expected = 5780 if args.max_samples <= 0 else args.max_samples
    if len(samples) != expected:
        print(f"Warning: loaded {len(samples)} samples; expected {expected}.")
    folds = split_subject_folds(samples, args.seed, n_folds=6)
    jobs = build_jobs()
    save_matrix_and_split_manifests(output_dir, samples, folds, jobs)

    progress = init_progress(output_dir, jobs, overwrite=args.overwrite)
    progress["dataset_samples"] = len(samples)
    progress["fold_sizes"] = [len(fold) for fold in folds]
    save_progress(output_dir, progress)

    if args.prepare_only:
        print(f"Prepared matrix at {output_dir / 'job_matrix.csv'}")
        print(f"Prepared progress at {output_dir / 'progress.json'}")
        return

    selected_jobs = jobs if args.job_index is None else [jobs[args.job_index]]
    if args.cache_only:
        for job in selected_jobs:
            cache_one_job(args, output_dir, progress, samples, folds, job)
        progress["status"] = "cache_ready"
        progress["current_job_index"] = None
        save_progress(output_dir, progress)
        print(f"Augmentation cache root: {output_dir / 'augmentation_cache'}")
        return

    if args.prefetch_only:
        for job in selected_jobs:
            prepare_augmented_cache_for_job(args, output_dir, progress, samples, folds, job)
        print(f"Prefetch cache root: {output_dir / 'augmentation_cache'}")
        return

    prefetch_threads: dict[int, threading.Thread] = {}
    for position, job in enumerate(selected_jobs):
        wait_for_prefetch_thread(output_dir, progress, job, prefetch_threads)
        next_prefetch_job = next(
            (candidate for candidate in selected_jobs[position + 1 :] if str(candidate["method"]) != "original"),
            None,
        )
        try:
            metrics = train_one_job(
                args,
                output_dir,
                progress,
                samples,
                folds,
                job,
                prefetch_job=next_prefetch_job,
                prefetch_threads=prefetch_threads,
            )
        except Exception as exc:
            mark_job_failed(output_dir, progress, int(job["job_index"]), exc)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(
                f"Failed job {job['job_index']} ({job['method']} fold {job['fold']}): "
                f"{type(exc).__name__}: {exc}"
            )
            write_summary(output_dir, progress)
            continue
        print(
            f"Finished job {job['job_index']} ({job['method']} fold {job['fold']}): "
            f"F1={metrics['f1']:.4f}, Accuracy={metrics['accuracy']:.4f}"
        )
        write_summary(output_dir, progress)

    for job_index, thread in list(prefetch_threads.items()):
        if thread.is_alive():
            progress["jobs"][job_index]["phase"] = "waiting_prefetch_shutdown"
            save_progress(output_dir, progress)
            thread.join()
        prefetch_threads.pop(job_index, None)

    if all(job.get("status") == "completed" for job in progress["jobs"]):
        progress["status"] = "completed"
        progress["finished_at"] = now_text()
        save_progress(output_dir, progress)
    write_summary(output_dir, progress)
    print(f"Summary: {output_dir / 'patchtst_comparison_summary.csv'}")


if __name__ == "__main__":
    main()
