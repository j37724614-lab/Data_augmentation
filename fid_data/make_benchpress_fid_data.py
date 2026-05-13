#!/usr/bin/env python3
"""Create CSV inputs for VAE-encoder FID from the Benchpress raw dataset."""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fid_data.benchpress_fid_data import (
    VAE_FEATURE_NAMES,
    aug_jitter,
    aug_scaling,
    aug_window_warp,
    load_clip_matrix,
    natural_key,
    reorder_notebook_to_vae,
    sort_clip_files,
)


DEFAULT_LABELS = ["correct"]

DEFAULT_METHODS = ["jitter", "window_warp", "scaling"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("fitness_action_recognition/BenchpressDataset"),
        help="Raw BenchpressDataset root",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/benchpress_augmentation_test"),
        help="FID input root to create",
    )
    parser.add_argument("--labels", nargs="+", default=DEFAULT_LABELS)
    parser.add_argument("--methods", nargs="+", default=DEFAULT_METHODS, choices=DEFAULT_METHODS)
    parser.add_argument(
        "--max-clips-per-label",
        type=int,
        default=10,
        help="Maximum clips to export per label. Use 0 for all clips.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def iter_label_clips(dataset_dir: Path, label: str):
    label_dir = dataset_dir / label
    if not label_dir.is_dir():
        return

    for subject_path in sorted((p for p in label_dir.iterdir() if p.is_dir()), key=lambda p: natural_key(p.name)):
        lateral_dir = subject_path / "coordinate_dataset" / "lateral_view"
        rear_dir = subject_path / "coordinate_dataset" / "rear_view"
        top_dir = subject_path / "coordinate_dataset" / "top_view"
        if not lateral_dir.is_dir() or not rear_dir.is_dir() or not top_dir.is_dir():
            continue

        filenames = sort_clip_files([p.name for p in lateral_dir.glob("*.txt")])
        for filename in filenames:
            if (rear_dir / filename).exists() and (top_dir / filename).exists():
                yield subject_path, filename


def write_matrix_csv(path: Path, matrix: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(matrix, columns=VAE_FEATURE_NAMES).to_csv(path, index=False)


def write_manifest(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    dataset_dir = args.dataset_dir.resolve()
    output_root = args.output_root.resolve()
    rng = np.random.default_rng(args.seed)

    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    if output_root.exists():
        if not args.overwrite:
            raise FileExistsError(f"Output root already exists: {output_root}. Use --overwrite to replace it.")
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    manifest_rows: list[dict[str, object]] = []
    skipped = 0

    for label in args.labels:
        exported_for_label = 0
        max_clips = None if args.max_clips_per_label == 0 else args.max_clips_per_label
        for subject_path, filename in iter_label_clips(dataset_dir, label):
            if max_clips is not None and exported_for_label >= max_clips:
                break

            clip_stem = Path(filename).stem
            sample_id = f"{label}_{subject_path.name}_{clip_stem}"
            sample_dir = output_root / sample_id

            try:
                frames, original_notebook = load_clip_matrix(subject_path, filename)
                original = reorder_notebook_to_vae(original_notebook)
                write_matrix_csv(sample_dir / "original.csv", original)

                if "jitter" in args.methods:
                    jitter = reorder_notebook_to_vae(aug_jitter(original_notebook, rng))
                    write_matrix_csv(sample_dir / "jitter" / "augmented.csv", jitter)

                if "scaling" in args.methods:
                    scaling = reorder_notebook_to_vae(aug_scaling(original_notebook, rng))
                    write_matrix_csv(sample_dir / "scaling" / "augmented.csv", scaling)

                if "window_warp" in args.methods:
                    window_warp = reorder_notebook_to_vae(aug_window_warp(original_notebook, rng))
                    write_matrix_csv(sample_dir / "window_warp" / "augmented.csv", window_warp)

                manifest_rows.append(
                    {
                        "sample_id": sample_id,
                        "label": label,
                        "subject": subject_path.name,
                        "clip": filename,
                        "frame_start": int(frames[0]),
                        "frame_end": int(frames[-1]),
                        "num_original_frames": int(original.shape[0]),
                        "methods": ",".join(args.methods),
                    }
                )
                exported_for_label += 1
            except Exception as exc:
                skipped += 1
                print(f"skip {label}/{subject_path.name}/{filename}: {exc}")

    write_manifest(output_root / "manifest.csv", manifest_rows)

    print(f"FID data root: {output_root}")
    print(f"Exported samples: {len(manifest_rows)}")
    print(f"Skipped clips: {skipped}")
    print(f"Manifest: {output_root / 'manifest.csv'}")


if __name__ == "__main__":
    main()
