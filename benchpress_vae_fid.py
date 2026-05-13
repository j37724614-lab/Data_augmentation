#!/usr/bin/env python3
"""Compute FID in the latent space of the VAE Encoder from vae.py.

Expected directory layout under `--root`:

    <root>/
      <sample_id>/
        original.csv
        <method_a>/augmented.csv
        <method_b>/augmented.csv

Each CSV is interpreted as a frame-by-feature matrix. The matrix is encoded with
`vae.Encoder` before FID is computed:

    (frames, features) -> Encoder -> (flow_dim, embedding_dim)

This mirrors image FID's "extract features first, then compute Frechet distance"
pattern, but uses the project VAE encoder instead of InceptionV3.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml

from benchpress_fid import (
    discover_methods,
    discover_sample_dirs,
    frechet_distance,
    load_matrix,
    write_csv,
)
from vae import Encoder


@dataclass(frozen=True)
class EncodedPairResult:
    sample_id: str
    method: str
    num_original_frames: int
    num_augmented_frames: int
    num_original_latent_samples: int
    num_augmented_latent_samples: int
    latent_dim: int
    fid_vae: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("outputs/benchpress_augmentation_test"),
        help="Root directory containing sample subdirectories with original.csv",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/benchpress.yaml"),
        help="YAML config used to build the VAE encoder",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=Path("models/benchpress/final_model.pth"),
        help="VAE checkpoint containing encoder.* weights",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional JSON output path. Defaults to <root>/vae_fid_summary.json",
    )
    parser.add_argument(
        "--csv-out",
        type=Path,
        default=None,
        help="Optional CSV output path. Defaults to <root>/vae_fid_summary.csv",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Torch device, for example cpu or cuda",
    )
    return parser.parse_args()


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def build_encoder(config: dict, weights_path: Path, device: torch.device) -> Encoder:
    encoder = Encoder(
        in_channels=config["input_dim"],
        num_hiddens=config["vae"]["block_hidden_size"],
        num_residual_layers=config["vae"]["num_residual_layers"],
        num_residual_hiddens=config["vae"]["res_hidden_size"],
        embedding_dim=config["vae"]["embedding_dim"],
        flow_dim=config["flow_dim"],
    )

    checkpoint = torch.load(weights_path, map_location="cpu")
    state_dict = checkpoint.get("state_dict", checkpoint.get("model_state_dict", checkpoint)) if isinstance(checkpoint, dict) else checkpoint
    encoder_state = {
        key.removeprefix("encoder."): value
        for key, value in state_dict.items()
        if key.startswith("encoder.")
    }
    if not encoder_state:
        raise ValueError(f"No encoder.* weights found in {weights_path}")

    missing, unexpected = encoder.load_state_dict(encoder_state, strict=False)
    if missing or unexpected:
        raise ValueError(
            f"Encoder weights did not match cleanly. missing={missing}, unexpected={unexpected}"
        )

    encoder.to(device)
    encoder.eval()
    return encoder


def encode_matrix(matrix: np.ndarray, encoder: Encoder, input_dim: int, device: torch.device) -> np.ndarray:
    if matrix.shape[1] != input_dim:
        raise ValueError(f"Encoder expects {input_dim} features, got {matrix.shape[1]}")

    tensor = torch.as_tensor(matrix.T[None, :, :], dtype=torch.float32, device=device)
    with torch.no_grad():
        latent = encoder(tensor)

    latent_np = latent.squeeze(0).transpose(0, 1).detach().cpu().numpy()
    if latent_np.ndim != 2:
        raise ValueError(f"Expected encoded feature matrix to be 2D, got {latent_np.shape}")
    if latent_np.shape[0] < 2:
        raise ValueError("Need at least 2 encoded samples to estimate covariance")
    if not np.isfinite(latent_np).all():
        raise ValueError("Non-finite values found in encoded features")
    return latent_np


def compute_encoded_pair(
    sample_id: str,
    method: str,
    original: np.ndarray,
    augmented: np.ndarray,
    encoder: Encoder,
    input_dim: int,
    device: torch.device,
) -> tuple[EncodedPairResult, np.ndarray, np.ndarray]:
    original_features = encode_matrix(original, encoder, input_dim, device)
    augmented_features = encode_matrix(augmented, encoder, input_dim, device)
    result = EncodedPairResult(
        sample_id=sample_id,
        method=method,
        num_original_frames=int(original.shape[0]),
        num_augmented_frames=int(augmented.shape[0]),
        num_original_latent_samples=int(original_features.shape[0]),
        num_augmented_latent_samples=int(augmented_features.shape[0]),
        latent_dim=int(original_features.shape[1]),
        fid_vae=frechet_distance(original_features, augmented_features),
    )
    return result, original_features, augmented_features


def encoded_result_to_dict(result: EncodedPairResult) -> dict[str, object]:
    return {
        "sample_id": result.sample_id,
        "method": result.method,
        "num_original_frames": result.num_original_frames,
        "num_augmented_frames": result.num_augmented_frames,
        "num_original_latent_samples": result.num_original_latent_samples,
        "num_augmented_latent_samples": result.num_augmented_latent_samples,
        "latent_dim": result.latent_dim,
        "fid_vae": result.fid_vae,
    }


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    config_path = args.config.resolve()
    weights_path = args.weights.resolve()
    device = torch.device(args.device)

    config = load_config(config_path)
    encoder = build_encoder(config, weights_path, device)

    sample_dirs = discover_sample_dirs(root)
    if not sample_dirs:
        raise FileNotFoundError(f"No sample directories with original.csv found under {root}")

    methods = discover_methods(sample_dirs[0])
    if not methods:
        raise FileNotFoundError(f"No augmentation method directories found under {sample_dirs[0]}")

    per_sample_results: list[EncodedPairResult] = []
    pooled_original_parts: list[np.ndarray] = []
    pooled_augmented_parts: dict[str, list[np.ndarray]] = {method: [] for method in methods}

    for sample_dir in sample_dirs:
        sample_id = sample_dir.name
        original = load_matrix(sample_dir / "original.csv")
        original_features = encode_matrix(original, encoder, config["input_dim"], device)
        pooled_original_parts.append(original_features)

        for method in methods:
            augmented_path = sample_dir / method / "augmented.csv"
            if not augmented_path.exists():
                continue
            augmented = load_matrix(augmented_path)
            result, _, augmented_features = compute_encoded_pair(
                sample_id,
                method,
                original,
                augmented,
                encoder,
                config["input_dim"],
                device,
            )
            per_sample_results.append(result)
            pooled_augmented_parts[method].append(augmented_features)

    pooled_original = np.concatenate(pooled_original_parts, axis=0)
    pooled_results: list[dict[str, object]] = []
    for method in methods:
        if not pooled_augmented_parts[method]:
            continue
        pooled_augmented = np.concatenate(pooled_augmented_parts[method], axis=0)
        pooled_results.append(
            {
                "method": method,
                "num_original_latent_samples": int(pooled_original.shape[0]),
                "num_augmented_latent_samples": int(pooled_augmented.shape[0]),
                "num_samples_compared": len(pooled_augmented_parts[method]),
                "latent_dim": int(pooled_original.shape[1]),
                "fid_vae": frechet_distance(pooled_original, pooled_augmented),
            }
        )

    json_out = (args.json_out or (root / "vae_fid_summary.json")).resolve()
    csv_out = (args.csv_out or (root / "vae_fid_summary.csv")).resolve()

    payload = {
        "metric": "vae_encoder_fid",
        "feature_space": "vae.Encoder latent sequence",
        "notes": [
            "Each latent position is treated as one sample.",
            "The encoder replaces image FID's InceptionV3 feature extractor.",
            "This is a Frechet distance over VAE latent features, not image Inception FID.",
        ],
        "root": str(root),
        "config": str(config_path),
        "weights": str(weights_path),
        "device": str(device),
        "num_sample_dirs": len(sample_dirs),
        "methods": methods,
        "pooled_results": pooled_results,
        "per_sample_results": [encoded_result_to_dict(result) for result in per_sample_results],
    }

    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(csv_out, [encoded_result_to_dict(result) for result in per_sample_results])

    print(f"JSON written: {json_out}")
    print(f"CSV written: {csv_out}")
    print("Pooled VAE-encoder FID results (smaller is closer to original):")
    for result in sorted(pooled_results, key=lambda item: item["fid_vae"]):
        print(
            f"{result['method']:>14} | "
            f"fid_vae={result['fid_vae']:.6f} | "
            f"samples={result['num_samples_compared']} | "
            f"latent_samples={result['num_augmented_latent_samples']}"
        )


if __name__ == "__main__":
    main()
