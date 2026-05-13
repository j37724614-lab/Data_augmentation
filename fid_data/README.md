# Benchpress FID Data

This folder contains code extracted from `bechpress.ipynb` for preparing FID
inputs without reopening the notebook.

It creates this layout:

```text
outputs/benchpress_augmentation_test/
  <sample_id>/
    original.csv
    jitter/
      augmented.csv
    window_warp/
      augmented.csv
    scaling/
      augmented.csv
  manifest.csv
```

The CSV feature order is the VAE encoder order from `config/benchpress.yaml`:

```text
bar_x, bar_y, left_shoulder_y, right_shoulder_y,
left_dist, right_dist, left_elbow, left_shoulder,
right_elbow, right_shoulder, left_torso-arm, right_torso-arm
```

## Flow

```mermaid
flowchart TD
    Note0["Goal: compare jitter, window_warp, and scaling with VAE-encoder FID"]

    A[bechpress.ipynb] --> B[Extract reusable code]
    B --> C[fid_data/benchpress_fid_data.py]
    Note0 -.-> A
    CNote["Contains raw txt readers, 12-feature builder, aug_jitter, aug_window_warp, and aug_scaling"] -.-> C

    C --> D[Read BenchpressDataset raw txt]
    D --> E[Build original 12 features]
    E --> F[Reorder to VAE feature order]
    FNote["Feature order must match config/benchpress.yaml before using vae.py Encoder"] -.-> F

    F --> G[original.csv]

    E --> H[aug_jitter]
    H --> I[jitter/augmented.csv]
    HNote["Adds Gaussian noise based on Kalman residual statistics"] -.-> H

    E --> J[aug_window_warp]
    J --> K[window_warp/augmented.csv]
    JNote["Warps one semantic phase, then resamples the full clip back to the original frame count"] -.-> J

    E --> X[aug_scaling]
    X --> Y[scaling/augmented.csv]
    XNote["Scales each feature around the current clip mean with ratio ~ Normal(1.0, 0.03), clipped to 0.95-1.05"] -.-> X

    G --> L[outputs/benchpress_augmentation_test]
    I --> L
    K --> L
    Y --> L
    LNote["FID input folder: each sample has original.csv and method/augmented.csv"] -.-> L

    L --> M[benchpress_vae_fid.py]

    M --> N[Load Encoder from vae.py]
    N --> O[Load models/benchpress/final_model.pth]
    NNote["This replaces image FID's InceptionV3 feature extractor"] -.-> N

    G --> P[Original latent features]
    I --> Q[Jitter latent features]
    K --> R[Window-warp latent features]
    Y --> Z[Scaling latent features]
    PNote["CSV matrices are encoded into latent features before FID"] -.-> P

    P --> S[Compute Frechet Distance]
    Q --> S
    R --> S
    Z --> S
    SNote["Same FID formula: mean, covariance, matrix square root, trace"] -.-> S

    S --> T[vae_fid_summary.csv]
    S --> U[vae_fid_summary.json]

    T --> V[Compare fid_vae]
    U --> V

    V --> W[jitter vs window_warp vs scaling]
    WNote["Smaller fid_vae means the augmentation is closer to original in VAE latent space"] -.-> W
```

## 1. Generate FID Input Data

From `/home/jeter/data_augmentation`:

```bash
python fid_data/make_benchpress_fid_data.py \
  --dataset-dir fitness_action_recognition/BenchpressDataset \
  --output-root outputs/benchpress_augmentation_test \
  --labels correct \
  --methods jitter window_warp scaling \
  --max-clips-per-label 10 \
  --seed 42 \
  --overwrite
```

Use `--max-clips-per-label 0` to export all clips.

The default label is `correct` because the current `jitter`, `window_warp`, and
`scaling` settings are intended for correct clips. Keeping FID evaluation on
`correct` avoids mixing label-distribution differences into the augmentation
distance.

`scaling` uses a conservative local range change per feature:

```text
ratio ~ Normal(1.0, 0.03)
ratio = clip(ratio, 0.95, 1.05)
x_aug = mean(x) + (x - mean(x)) * ratio
```

So each feature keeps the same center as the original clip, and only the motion
amplitude changes by at most about 5%.

## 2. Run VAE-Encoder FID

```bash
python benchpress_vae_fid.py \
  --root outputs/benchpress_augmentation_test \
  --config config/benchpress.yaml \
  --weights models/benchpress/final_model.pth \
  --device cpu
```

Outputs:

```text
outputs/benchpress_augmentation_test/vae_fid_summary.csv
outputs/benchpress_augmentation_test/vae_fid_summary.json
```
