#!/usr/bin/env python3
"""Compute frame-level Fréchet distances for benchpress augmentation outputs.

Expected directory layout under `--root`:

    <root>/
      <sample_id>/
        original.csv
        <method_a>/augmented.csv
        <method_b>/augmented.csv

Each CSV is interpreted as a frame-by-feature matrix. This script computes:
1. Per-sample FID between `original.csv` and each method's `augmented.csv`
2. Pooled FID across every sample directory under the root

This is a Fréchet distance over processed feature distributions, not image
Inception FID.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.linalg import LinAlgError
from scipy.linalg import sqrtm


EPS = 1e-6


@dataclass(frozen=True)
class PairResult:
    sample_id: str
    method: str
    num_original_frames: int
    num_augmented_frames: int
    fid_raw: float
    fid_standardized: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("outputs/benchpress_augmentation_test"),
        help="Root directory containing sample subdirectories with original.csv",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional JSON output path. Defaults to <root>/fid_summary.json",
    )
    parser.add_argument(
        "--csv-out",
        type=Path,
        default=None,
        help="Optional CSV output path. Defaults to <root>/fid_summary.csv",
    )
    return parser.parse_args()


def discover_sample_dirs(root: Path) -> list[Path]:
    return sorted(path for path in root.iterdir() if path.is_dir() and (path / "original.csv").exists())


def discover_methods(sample_dir: Path) -> list[str]:
    methods: list[str] = []
    for child in sorted(path for path in sample_dir.iterdir() if path.is_dir()):
        if (child / "augmented.csv").exists():
            methods.append(child.name)
    return methods


def load_matrix(csv_path: Path) -> np.ndarray:
    matrix = pd.read_csv(csv_path).to_numpy(dtype=float)
    if matrix.ndim != 2:
        raise ValueError(f"Expected 2D matrix in {csv_path}")
    if matrix.shape[0] < 2 or matrix.shape[1] < 1:
        raise ValueError(f"Need at least 2 frames and 1 feature in {csv_path}")
    if not np.isfinite(matrix).all():
        raise ValueError(f"Non-finite values found in {csv_path}")
    return matrix


def zscore_with_reference(reference: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    mean = np.mean(reference, axis=0, keepdims=True)
    std = np.std(reference, axis=0, keepdims=True)
    std = np.where(std < 1e-8, 1.0, std)
    return (matrix - mean) / std


def covariance(matrix: np.ndarray) -> np.ndarray:
    cov = np.cov(matrix, rowvar=False)
    if np.ndim(cov) == 0:
        cov = np.array([[float(cov)]], dtype=float)
    return np.asarray(cov, dtype=float)


def symmetric_matrix_sqrt(matrix: np.ndarray) -> np.ndarray:
    symmetric = (matrix + matrix.T) / 2.0
    values, vectors = np.linalg.eigh(symmetric)
    values = np.clip(values, 0.0, None)
    return (vectors * np.sqrt(values)) @ vectors.T


def trace_sqrt_product(sigma_real: np.ndarray, sigma_fake: np.ndarray, eps: float) -> float:
    eye = np.eye(sigma_real.shape[0], dtype=float)
    for attempt in range(6):
        jitter = eps * (10**attempt)
        offset = eye * jitter
        cov_prod = (sigma_real + offset) @ (sigma_fake + offset)
        try:
            covmean = sqrtm(cov_prod)
        except LinAlgError:
            continue
        if np.iscomplexobj(covmean):
            if not np.allclose(np.imag(covmean), 0.0, atol=1e-6):
                continue
            covmean = np.real(covmean)
        return float(np.trace(covmean))

    offset = eye * eps
    sqrt_real = symmetric_matrix_sqrt(sigma_real + offset)
    middle = sqrt_real @ (sigma_fake + offset) @ sqrt_real
    return float(np.trace(symmetric_matrix_sqrt(middle)))


def frechet_distance(real: np.ndarray, fake: np.ndarray, eps: float = EPS) -> float:
    if real.ndim != 2 or fake.ndim != 2:
        raise ValueError("FID expects 2D arrays: [num_samples, feature_dim]")
    if real.shape[1] != fake.shape[1]:
        raise ValueError(f"Feature dims must match, got {real.shape[1]} and {fake.shape[1]}")
    if real.shape[0] < 2 or fake.shape[0] < 2:
        raise ValueError("Need at least 2 samples in each set to estimate covariance")

    mu_real = np.mean(real, axis=0)
    mu_fake = np.mean(fake, axis=0)
    sigma_real = covariance(real)
    sigma_fake = covariance(fake)

    delta = mu_real - mu_fake
    covmean_trace = trace_sqrt_product(sigma_real, sigma_fake, eps)
    fid = float(delta @ delta + np.trace(sigma_real + sigma_fake) - 2.0 * covmean_trace)
    return max(fid, 0.0)


def compute_pair(sample_id: str, method: str, original: np.ndarray, augmented: np.ndarray) -> PairResult:
    original_z = zscore_with_reference(original, original)
    augmented_z = zscore_with_reference(original, augmented)
    return PairResult(
        sample_id=sample_id,
        method=method,
        num_original_frames=int(original.shape[0]),
        num_augmented_frames=int(augmented.shape[0]),
        fid_raw=frechet_distance(original, augmented),
        fid_standardized=frechet_distance(original_z, augmented_z),
    )


def pair_result_to_dict(result: PairResult) -> dict[str, object]:
    return {
        "sample_id": result.sample_id,
        "method": result.method,
        "num_original_frames": result.num_original_frames,
        "num_augmented_frames": result.num_augmented_frames,
        "fid_raw": result.fid_raw,
        "fid_standardized": result.fid_standardized,
    }


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    sample_dirs = discover_sample_dirs(root)
    if not sample_dirs:
        raise FileNotFoundError(f"No sample directories with original.csv found under {root}")

    methods = discover_methods(sample_dirs[0])
    if not methods:
        raise FileNotFoundError(f"No augmentation method directories found under {sample_dirs[0]}")

    per_sample_results: list[PairResult] = []
    pooled_original_parts: list[np.ndarray] = []
    pooled_augmented_parts: dict[str, list[np.ndarray]] = {method: [] for method in methods}

    for sample_dir in sample_dirs:
        sample_id = sample_dir.name
        original = load_matrix(sample_dir / "original.csv")
        pooled_original_parts.append(original)

        for method in methods:
            augmented_path = sample_dir / method / "augmented.csv"
            if not augmented_path.exists():
                continue
            augmented = load_matrix(augmented_path)
            per_sample_results.append(compute_pair(sample_id, method, original, augmented))
            pooled_augmented_parts[method].append(augmented)

    pooled_original = np.concatenate(pooled_original_parts, axis=0)
    pooled_original_z = zscore_with_reference(pooled_original, pooled_original)

    pooled_results: list[dict[str, object]] = []
    for method in methods:
        if not pooled_augmented_parts[method]:
            continue
        pooled_augmented = np.concatenate(pooled_augmented_parts[method], axis=0)
        pooled_augmented_z = zscore_with_reference(pooled_original, pooled_augmented)
        pooled_results.append(
            {
                "method": method,
                "num_original_frames": int(pooled_original.shape[0]),
                "num_augmented_frames": int(pooled_augmented.shape[0]),
                "num_samples_compared": len(pooled_augmented_parts[method]),
                "fid_raw": frechet_distance(pooled_original, pooled_augmented),
                "fid_standardized": frechet_distance(pooled_original_z, pooled_augmented_z),
            }
        )

    json_out = (args.json_out or (root / "fid_summary.json")).resolve()
    csv_out = (args.csv_out or (root / "fid_summary.csv")).resolve()

    payload = {
        "metric": "frame_level_fid",
        "feature_space": "frame-by-feature benchpress matrix",
        "notes": [
            "Each frame is treated as one sample.",
            "fid_standardized uses z-score normalization from the original distribution before FID.",
            "This is a Fréchet distance over feature distributions, not image Inception FID.",
        ],
        "root": str(root),
        "num_sample_dirs": len(sample_dirs),
        "methods": methods,
        "pooled_results": pooled_results,
        "per_sample_results": [pair_result_to_dict(result) for result in per_sample_results],
    }

    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(csv_out, [pair_result_to_dict(result) for result in per_sample_results])

    print(f"JSON written: {json_out}")
    print(f"CSV written: {csv_out}")
    print("Pooled results (smaller is closer to original):")
    for result in sorted(pooled_results, key=lambda item: item["fid_standardized"]):
        print(
            f"{result['method']:>14} | "
            f"fid_raw={result['fid_raw']:.6f} | "
            f"fid_standardized={result['fid_standardized']:.6f} | "
            f"samples={result['num_samples_compared']}"
        )


if __name__ == "__main__":
    main()
