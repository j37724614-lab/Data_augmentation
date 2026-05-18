"""Extracted Benchpress raw-feature and augmentation helpers for FID data.

This module contains the notebook code needed to build raw 12-feature matrices
and apply the `jitter` / `window_warp` / `scaling` augmentations without executing
`bechpress.ipynb`.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd


NOTEBOOK_FEATURE_NAMES = [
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

VAE_FEATURE_NAMES = [
    "bar_x",
    "bar_y",
    "left_shoulder_y",
    "right_shoulder_y",
    "left_dist",
    "right_dist",
    "left_elbow",
    "left_shoulder",
    "right_elbow",
    "right_shoulder",
    "left_torso-arm",
    "right_torso-arm",
]

ANGLE_SPECS = [
    ("rear_view", "left_elbow"),
    ("rear_view", "right_elbow"),
    ("rear_view", "left_shoulder"),
    ("rear_view", "right_shoulder"),
    ("top_view", "left_torso-arm"),
    ("top_view", "right_torso-arm"),
]

ANGLE_FEATURES = {
    "left_elbow",
    "right_elbow",
    "left_shoulder",
    "right_shoulder",
    "left_torso-arm",
    "right_torso-arm",
}
DIST_FEATURES = {"left_dist", "right_dist"}
PIXEL_FEATURES = {"bar_x", "bar_y", "left_shoulder_y", "right_shoulder_y"}

DEFAULT_RAW_FEATURE_KALMAN_JITTER_VALUE_DISTS = {
    "bar_x": (0.0, 0.923265),
    "bar_y": (0.0, 4.273385),
    "left_elbow": (0.0, 1.084100),
    "right_elbow": (0.0, 1.756253),
    "left_shoulder": (0.0, 0.721365),
    "right_shoulder": (0.0, 0.715035),
    "left_shoulder_y": (0.0, 0.601832),
    "right_shoulder_y": (0.0, 0.613141),
    "left_torso-arm": (0.0, 0.993558),
    "right_torso-arm": (0.0, 1.049237),
    "left_dist": (0.0, 0.567098),
    "right_dist": (0.0, 0.583354),
}

DEFAULT_RAW_FEATURE_KALMAN_JITTER_VALUE_CLAMPS = {
    "bar_x": (-1.241951, 1.503323),
    "bar_y": (-7.863081, 5.719690),
    "left_elbow": (-1.287540, 1.956151),
    "right_elbow": (-1.300017, 1.931230),
    "left_shoulder": (-1.382413, 0.903070),
    "right_shoulder": (-1.346777, 0.898567),
    "left_shoulder_y": (-1.062330, 0.848549),
    "right_shoulder_y": (-1.074419, 0.878517),
    "left_torso-arm": (-0.526267, 0.651826),
    "right_torso-arm": (-0.529044, 0.656322),
    "left_dist": (-0.863426, 0.761539),
    "right_dist": (-0.848387, 0.742940),
}

DEFAULT_WINDOW_WARP_PHASE_LENGTH_DISTS = {
    "rise": (28.741522, 10.552252),
    "plateau": (7.903979, 5.608958),
    "fall": (23.164706, 9.515274),
}


def natural_key(text: str) -> tuple[object, ...]:
    parts = re.split(r"(\d+)", text)
    return tuple(int(part) if part.isdigit() else part for part in parts)


def sort_clip_files(files: list[str]) -> list[str]:
    return sorted(files, key=natural_key)


def read_bar_dict(lat_path: str | Path) -> dict[int, list[float]]:
    bar_dict: dict[int, list[float]] = {}
    with Path(lat_path).open("r", encoding="utf-8") as handle:
        for line in handle:
            vals = [float(v) for v in line.strip().split(",") if v.strip()]
            if len(vals) >= 3:
                bar_dict[int(vals[0])] = [vals[1], vals[2]]
    return bar_dict


def read_rear_ske_dict(rear_path: str | Path) -> dict[int, list[float]]:
    rear_ske_dict: dict[int, list[float]] = {}
    with Path(rear_path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith("Frame"):
                parts = line.split(":")
                frame_idx = int(parts[0].replace("Frame", "").strip())
                vals = [float(x) for x in re.findall(r"[-+]?\d*\.\d+|\d+", parts[1])]
                if len(vals) >= 12:
                    rear_ske_dict[frame_idx] = vals[:12]
            else:
                vals = [float(v) for v in line.split(",") if v.strip()]
                if len(vals) >= 13:
                    rear_ske_dict[int(vals[0])] = vals[1:13]
    return rear_ske_dict


def read_top_ske_dict(top_path: str | Path) -> dict[int, list[float]]:
    top_ske_dict: dict[int, list[float]] = {}

    def parse_keypoints(vals: list[float], offset: int = 0) -> list[float]:
        r_sho_x, r_sho_y = vals[offset + 0], vals[offset + 1]
        l_sho_x, l_sho_y = vals[offset + 2], vals[offset + 3]
        r_hip_x, r_hip_y = vals[offset + 4], vals[offset + 5]
        l_hip_x, l_hip_y = vals[offset + 6], vals[offset + 7]
        r_elb_x, r_elb_y = vals[offset + 8], vals[offset + 9]
        l_elb_x, l_elb_y = vals[offset + 10], vals[offset + 11]
        r_wri_x, r_wri_y = vals[offset + 12], vals[offset + 13]
        l_wri_x, l_wri_y = vals[offset + 14], vals[offset + 15]
        return [
            l_sho_x,
            l_sho_y,
            r_sho_x,
            r_sho_y,
            l_hip_x,
            l_hip_y,
            r_hip_x,
            r_hip_y,
            l_elb_x,
            l_elb_y,
            r_elb_x,
            r_elb_y,
            l_wri_x,
            l_wri_y,
            r_wri_x,
            r_wri_y,
        ]

    with Path(top_path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith("Frame"):
                parts = line.split(":")
                frame_idx = int(parts[0].replace("Frame", "").strip())
                vals = [float(x) for x in re.findall(r"[-+]?\d*\.\d+|\d+", parts[1])]
                if len(vals) >= 16:
                    top_ske_dict[frame_idx] = parse_keypoints(vals, offset=0)
            else:
                vals = [float(v) for v in line.split(",") if v.strip()]
                if len(vals) >= 17:
                    top_ske_dict[int(vals[0])] = parse_keypoints(vals, offset=1)
    return top_ske_dict


def load_angle_dicts(angle_base: str | Path, filename: str) -> dict[str, dict[int, float]]:
    angle_base = Path(angle_base)
    angle_dicts: dict[str, dict[int, float]] = {}
    for view, feature in ANGLE_SPECS:
        path = angle_base / view / feature / filename
        values: dict[int, float] = {}
        if path.exists():
            with path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    parts = line.strip().split(",")
                    if len(parts) >= 2:
                        values[int(parts[0])] = float(parts[1])
        angle_dicts[feature] = values
    return angle_dicts


def angle_between_points(a, b, c) -> float:
    a, b, c = np.asarray(a, dtype=float), np.asarray(b, dtype=float), np.asarray(c, dtype=float)
    ab = a - b
    cb = c - b
    norm_ab = np.linalg.norm(ab)
    norm_cb = np.linalg.norm(cb)
    if norm_ab == 0 or norm_cb == 0:
        return np.nan
    cosv = np.clip(np.dot(ab, cb) / (norm_ab * norm_cb), -1.0, 1.0)
    angle_deg = np.degrees(np.arccos(cosv))
    return float(angle_deg if angle_deg <= 180 else 360 - angle_deg)


def angle_line_to_line(p1, p2, p3, p4) -> float:
    v1 = np.asarray(p2, dtype=float) - np.asarray(p1, dtype=float)
    v2 = np.asarray(p4, dtype=float) - np.asarray(p3, dtype=float)
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 == 0 or n2 == 0:
        return np.nan
    cosv = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
    angle_deg = np.degrees(np.arccos(cosv))
    return float(angle_deg if angle_deg <= 90 else 180 - angle_deg)


def distance_point_to_line(p, p1, p2) -> float:
    p = np.asarray(p, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    p2 = np.asarray(p2, dtype=float)
    line_vec = p2 - p1
    line_len = np.linalg.norm(line_vec)
    if line_len == 0:
        return float(np.linalg.norm(p - p1))
    cross = line_vec[0] * (p1[1] - p[1]) - line_vec[1] * (p1[0] - p[0])
    return float(abs(cross) / line_len)


def clean_raw_feature_matrix(matrix: np.ndarray) -> np.ndarray:
    df = pd.DataFrame(matrix, columns=NOTEBOOK_FEATURE_NAMES)
    df = df.interpolate(limit_direction="both").ffill().bfill()
    return df.to_numpy(dtype=float)


def build_raw_12_feature_matrix(
    bar_dict: dict[int, list[float]],
    rear_ske_dict: dict[int, list[float]],
    top_ske_dict: dict[int, list[float]],
    angle_dicts: dict[str, dict[int, float]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    common_frames = sorted(set(bar_dict) & set(rear_ske_dict) & set(top_ske_dict))
    if not common_frames:
        raise ValueError("No common frames across bar/rear/top raw inputs.")

    angle_dicts = angle_dicts or {}
    rows = []
    used_frames = []

    for frame in common_frames:
        bar_d = bar_dict[frame]
        rear_d = rear_ske_dict[frame]
        top_d = top_ske_dict[frame]
        if len(bar_d) < 2 or len(rear_d) < 12 or len(top_d) < 16:
            continue

        bar_x, bar_y = bar_d[0], bar_d[1]
        rl_sho, rr_sho = rear_d[0:2], rear_d[2:4]
        rl_elb, rr_elb = rear_d[4:6], rear_d[6:8]
        rl_wri, rr_wri = rear_d[8:10], rear_d[10:12]

        left_elbow = angle_dicts.get("left_elbow", {}).get(frame, np.nan)
        right_elbow = angle_dicts.get("right_elbow", {}).get(frame, np.nan)
        left_shoulder = angle_dicts.get("left_shoulder", {}).get(frame, np.nan)
        right_shoulder = angle_dicts.get("right_shoulder", {}).get(frame, np.nan)

        if not np.isfinite(left_elbow):
            left_elbow = angle_between_points(rl_wri, rl_elb, rl_sho)
        if not np.isfinite(right_elbow):
            right_elbow = angle_between_points(rr_wri, rr_elb, rr_sho)
        if not np.isfinite(left_shoulder):
            left_shoulder = angle_line_to_line(rl_sho, rr_sho, rl_sho, rl_elb)
        if not np.isfinite(right_shoulder):
            right_shoulder = angle_line_to_line(rr_sho, rl_sho, rr_sho, rr_elb)

        left_shoulder_y = rl_sho[1]
        right_shoulder_y = rr_sho[1]

        tl_sho, tr_sho = top_d[0:2], top_d[2:4]
        tl_hip, tr_hip = top_d[4:6], top_d[6:8]
        tl_elb, tr_elb = top_d[8:10], top_d[10:12]
        tl_wri, tr_wri = top_d[12:14], top_d[14:16]

        left_torso_arm = angle_dicts.get("left_torso-arm", {}).get(frame, np.nan)
        right_torso_arm = angle_dicts.get("right_torso-arm", {}).get(frame, np.nan)
        if not np.isfinite(left_torso_arm):
            left_torso_arm = angle_between_points(tl_hip, tl_sho, tl_elb)
        if not np.isfinite(right_torso_arm):
            right_torso_arm = angle_between_points(tr_hip, tr_sho, tr_elb)

        left_dist = distance_point_to_line(tl_wri, tl_sho, tr_sho)
        right_dist = distance_point_to_line(tr_wri, tl_sho, tr_sho)

        rows.append(
            [
                bar_x,
                bar_y,
                left_elbow,
                right_elbow,
                left_shoulder,
                right_shoulder,
                left_shoulder_y,
                right_shoulder_y,
                left_torso_arm,
                right_torso_arm,
                left_dist,
                right_dist,
            ]
        )
        used_frames.append(frame)

    if not rows:
        raise ValueError("No valid raw 12-feature rows could be built.")

    return np.asarray(used_frames, dtype=int), clean_raw_feature_matrix(np.asarray(rows, dtype=float))


def reorder_notebook_to_vae(matrix: np.ndarray) -> np.ndarray:
    df = pd.DataFrame(matrix, columns=NOTEBOOK_FEATURE_NAMES)
    return df.loc[:, VAE_FEATURE_NAMES].to_numpy(dtype=float)


def clip_feature_ranges(matrix: np.ndarray) -> np.ndarray:
    out = np.asarray(matrix, dtype=float).copy()
    for idx, feature_name in enumerate(NOTEBOOK_FEATURE_NAMES):
        if feature_name in ANGLE_FEATURES:
            out[:, idx] = np.clip(out[:, idx], 0.0, 180.0)
        elif feature_name in DIST_FEATURES or feature_name in PIXEL_FEATURES:
            out[:, idx] = np.maximum(out[:, idx], 0.0)
    return out


def aug_jitter(matrix: np.ndarray, rng: np.random.Generator, k: float = 1.0) -> np.ndarray:
    x = np.asarray(matrix, dtype=float)
    means = []
    stds = []
    clamps = []
    for feature_name in NOTEBOOK_FEATURE_NAMES:
        mean, std = DEFAULT_RAW_FEATURE_KALMAN_JITTER_VALUE_DISTS[feature_name]
        means.append(mean)
        stds.append(max(0.0, float(std) * float(k)))
        clamps.append(DEFAULT_RAW_FEATURE_KALMAN_JITTER_VALUE_CLAMPS[feature_name])

    noise = rng.normal(
        loc=np.asarray(means, dtype=float).reshape(1, -1),
        scale=np.asarray(stds, dtype=float).reshape(1, -1),
        size=x.shape,
    )
    for idx, clamp in enumerate(clamps):
        noise[:, idx] = np.clip(noise[:, idx], clamp[0], clamp[1])
    return clip_feature_ranges(x + noise)


def aug_scaling(
    matrix: np.ndarray,
    rng: np.random.Generator,
    ratio_mean: float = 1.0,
    ratio_std: float = 0.03,
    ratio_clip: tuple[float, float] = (0.95, 1.05),
) -> np.ndarray:
    """Scale each feature's within-clip amplitude around its own mean.

    This is intentionally local: every feature keeps the current clip's center
    value and receives only a small range change, so the augmented sequence
    remains close to the original motion.
    """
    x = np.asarray(matrix, dtype=float)
    out = x.copy()
    low, high = ratio_clip

    for idx, _feature_name in enumerate(NOTEBOOK_FEATURE_NAMES):
        values = x[:, idx]
        current_range = float(np.nanmax(values) - np.nanmin(values))
        if not np.isfinite(current_range) or current_range <= 1e-8:
            continue

        ratio = float(rng.normal(ratio_mean, ratio_std))
        ratio = float(np.clip(ratio, low, high))
        center = float(np.nanmean(values))
        out[:, idx] = center + (values - center) * ratio

    return clip_feature_ranges(out)


def moving_average_1d(y: np.ndarray, window: int = 7) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    window = int(window)
    if window <= 1 or y.size < 3:
        return y.copy()
    if window % 2 == 0:
        window += 1
    window = min(window, y.size if y.size % 2 == 1 else y.size - 1)
    if window <= 1:
        return y.copy()
    pad = window // 2
    padded = np.pad(y, (pad, pad), mode="edge")
    kernel = np.ones(window, dtype=float) / float(window)
    return np.convolve(padded, kernel, mode="valid")


def bar_y_phase_windows(
    matrix: np.ndarray,
    bar_y_col: int = 1,
    plateau_ratio: float = 0.02,
    smooth_window: int = 7,
    min_phase_ratio: float = 0.03,
    low_band_ratio: float = 0.03,
) -> list[tuple[str, int, int]]:
    x = np.asarray(matrix, dtype=float)
    t_len = x.shape[0]
    if t_len < 6 or x.shape[1] <= bar_y_col:
        return [("all", 0, t_len)]

    bar_y = x[:, bar_y_col]
    if not np.isfinite(bar_y).all():
        bar_y = pd.Series(bar_y).interpolate(limit_direction="both").ffill().bfill().to_numpy()

    y = moving_average_1d(bar_y, window=smooth_window)
    y_min = float(np.nanmin(y))
    y_max = float(np.nanmax(y))
    y_range = y_max - y_min
    if not np.isfinite(y_range) or y_range <= 1e-8:
        return [("all", 0, t_len)]

    threshold = y_max - plateau_ratio * y_range
    high_idx = np.where(y >= threshold)[0]
    if len(high_idx) == 0:
        peak = int(np.nanargmax(y))
        plateau_start = max(1, peak - max(1, t_len // 12))
        plateau_end = min(t_len - 1, peak + max(1, t_len // 12))
    else:
        plateau_start = int(high_idx[0])
        plateau_end = int(high_idx[-1]) + 1

    min_len = max(3, int(t_len * min_phase_ratio))
    plateau_start = int(np.clip(plateau_start, min_len, t_len - 2 * min_len))
    plateau_end = int(np.clip(plateau_end, plateau_start + min_len, t_len - min_len))

    rise_start = 0
    if plateau_start > min_len:
        pre_y = y[:plateau_start]
        pre_low = float(np.nanmin(pre_y))
        low_threshold = pre_low + low_band_ratio * y_range
        low_candidates = np.where(pre_y <= low_threshold)[0]
        if len(low_candidates) > 0:
            candidate = int(low_candidates[-1])
            if candidate < plateau_start - min_len:
                rise_start = candidate + 1

    fall_end = t_len
    if t_len - plateau_end > min_len:
        post_y = y[plateau_end:]
        post_low = float(np.nanmin(post_y))
        low_threshold = post_low + low_band_ratio * y_range
        low_candidates = np.where(post_y <= low_threshold)[0]
        if len(low_candidates) > 0:
            candidate = plateau_end + int(low_candidates[0]) + 1
            if candidate > plateau_end + min_len:
                fall_end = candidate

    windows = [
        ("rise", rise_start, plateau_start),
        ("plateau", plateau_start, plateau_end),
        ("fall", plateau_end, fall_end),
    ]
    valid = [(name, start, end) for name, start, end in windows if end - start >= min_len]
    return valid or [("all", 0, t_len)]


def phase_length_dist_lookup(phase_name: str) -> tuple[float, float] | None:
    dist = DEFAULT_WINDOW_WARP_PHASE_LENGTH_DISTS.get(phase_name)
    if dist is None:
        return None
    return float(dist[0]), float(dist[1])


def resample_sequence(seq: np.ndarray, new_len: int) -> np.ndarray:
    seq = np.asarray(seq, dtype=float)
    if len(seq) == new_len:
        return seq.copy()
    old_x = np.linspace(0.0, 1.0, len(seq))
    new_x = np.linspace(0.0, 1.0, new_len)
    out = np.empty((new_len, seq.shape[1]), dtype=float)
    for col in range(seq.shape[1]):
        out[:, col] = np.interp(new_x, old_x, seq[:, col])
    return out


def aug_window_warp(
    matrix: np.ndarray,
    rng: np.random.Generator,
    plateau_ratio: float = 0.02,
    target_len_std_clip: float = 2.0,
    target_len_min: int = 3,
) -> np.ndarray:
    x = np.asarray(matrix, dtype=float)
    t_len = x.shape[0]
    if t_len < 6:
        return x.copy()

    phase_windows = bar_y_phase_windows(x, plateau_ratio=plateau_ratio)
    phase_name, start, end = phase_windows[int(rng.integers(0, len(phase_windows)))]
    width = int(end - start)

    dist = phase_length_dist_lookup(phase_name)
    if dist is not None and phase_name != "all":
        mean_len, std_len = dist
        sampled = float(rng.normal(mean_len, std_len)) if std_len > 0 else mean_len
        if target_len_std_clip is not None and std_len > 0:
            sampled = float(
                np.clip(
                    sampled,
                    mean_len - target_len_std_clip * std_len,
                    mean_len + target_len_std_clip * std_len,
                )
            )
        new_width = max(int(target_len_min), int(round(sampled)))
    else:
        scale = float(rng.uniform(0.85, 1.15))
        new_width = max(int(target_len_min), int(round(width * scale)))

    warped = resample_sequence(x[start:end], new_width)
    warped_full = np.concatenate([x[:start], warped, x[end:]], axis=0)

    # Keep the final clip length identical to the original clip. The selected
    # phase is still locally compressed/stretched, and this final resampling
    # maps the full sequence back to the original frame count for pairwise FID.
    if warped_full.shape[0] != t_len:
        warped_full = resample_sequence(warped_full, t_len)
    return clip_feature_ranges(warped_full)


def load_clip_matrix(subject_path: str | Path, filename: str) -> tuple[np.ndarray, np.ndarray]:
    subject_path = Path(subject_path)
    coordinate_base = subject_path / "coordinate_dataset"
    angle_base = subject_path / "angle_dataset"
    bar_dict = read_bar_dict(coordinate_base / "lateral_view" / filename)
    rear_ske_dict = read_rear_ske_dict(coordinate_base / "rear_view" / filename)
    top_ske_dict = read_top_ske_dict(coordinate_base / "top_view" / filename)
    angle_dicts = load_angle_dicts(angle_base, filename)
    return build_raw_12_feature_matrix(bar_dict, rear_ske_dict, top_ske_dict, angle_dicts)
