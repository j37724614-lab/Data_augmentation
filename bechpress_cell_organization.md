# bechpress.ipynb Cell 整理與分類

來源：`/home/jeter/data_augmentation/bechpress.ipynb`  
用途：把目前 notebook 的 18 個 cells 依功能分類，方便知道哪些要跑、哪些只是統計或檢查。

## 總覽

目前 notebook 可以分成 6 大類：

| 類別 | Cell | 用途 | 平常是否需要跑 |
|---|---:|---|---|
| A. 初始化與核心函式 | 1-2 | import、路徑、讀檔、augmentation、raw 12 features、plot/helper 全部定義 | 必跑 |
| B. 估計 scaling 參數 | 3-5 | 統計 correct clips 的 raw range 與 shoulder-normalized range | 只有要重估 scaling 時跑 |
| C. 估計 jitter 參數 | 6-9 | 用 Kalman residual 統計 jitter noise，並視覺化 residual | 只有要重估 jitter 時跑 |
| D. 估計 window_warp 參數 | 10-12 | 統計 rise/plateau/fall phase 長度 | 只有要重估 window_warp 時跑 |
| E. 產生 augmented raw dataset | 13-14 | 對原始 raw dataset 寫出 augmentation 版本 | 要產生 raw dataset 時跑 |
| F. 視覺化與格式檢查 | 15-18 | 比較單一 clip augmentation 前後、輸出 MP4、roundtrip 檢查 | debug/檢查時跑 |

## 建議執行流程

### 只想使用既有 augmentation 參數

```text
Cell 1-2 初始化
-> Cell 13-14 產生 augmented dataset
-> Cell 15-16 視覺化檢查
```

### 要重新估 jitter

```text
Cell 1-2 初始化
-> Cell 5-6 統計 Kalman residual jitter
-> Cell 7-8 檢查 residual 圖
-> Cell 13-14 產生 augmented dataset
```

### 要重新估 scaling

```text
Cell 1-2 初始化
-> Cell 3-4 統計 feature raw min/range
-> Cell 5 統計 shoulder-normalized scaling range
-> Cell 13-14 產生 augmented dataset
```

### 要重新估 window_warp

```text
Cell 1-2 初始化
-> Cell 9-10 統計 phase 長度
-> Cell 11 看 phase distribution 圖
-> Cell 13-14 產生 augmented dataset
```

### 只想看單一 clip augmentation 合不合理

```text
Cell 1-2 初始化
-> Cell 15-16 視覺化 raw 12 features 與 MP4
```

## Cell-by-Cell 詳細分類

### Cell 1 Markdown：Notebook 總說明

- 類別：A. 初始化與核心函式
- 用途：說明 notebook 是 Benchpress raw dataset augmentation pipeline。
- 是否必跑：不需要執行，但要閱讀。
- 重點：
  - 主流程不產生 CSV。
  - 建議先跑初始化，再跑 augmentation 或視覺化。

### Cell 2 Code：初始化 + 全部函式定義

- 類別：A. 初始化與核心函式
- 是否必跑：必跑。
- 主要內容：
  - 載入外部 tool modules。
  - 定義 raw dataset path。
  - 定義 `pre_process()`。
  - 定義所有 augmentation：
    - `aug_none`
    - `aug_jitter`
    - `aug_scaling`
    - `aug_magwarp`
    - `aug_timewarp`
    - `aug_window_slice`
    - `aug_window_warp`
    - `aug_time_stretch_and_noise`
    - `aug_frft`
  - 定義 `AUGMENTATION_METHODS`。
  - 定義 raw txt readers：
    - `read_bar_dict`
    - `read_rear_ske_dict`
    - `read_top_ske_dict`
    - `load_angle_dicts`
  - 定義 raw dataset 寫回函式：
    - `write_augmented_clip`
    - `augment_dataset_raw`
  - 定義 phase 統計：
    - `collect_phase_length_records`
    - `estimate_window_warp_phase_scale_ranges`
  - 定義 raw 12 features：
    - `RAW_12_FEATURE_NAMES`
    - `build_raw_12_feature_matrix`
    - `plot_raw_12_features`
    - `plot_raw_before_after`

建議：

- 這個 cell 太大，是 notebook 最雜亂的核心。
- 如果之後要整理 code，應該優先拆成 `.py`：
  - `raw_io.py`
  - `augmentations.py`
  - `feature_builder.py`
  - `phase_stats.py`
  - `visualization.py`

### Cell 3 Markdown：Cell 2A 說明

- 類別：B. 估計 scaling 參數
- 用途：說明後面 Cell 4 會統計 correct clips 的 raw feature 分布。
- 是否必跑：不用。

### Cell 4 Code：統計 correct clips 的 raw feature min/range

- 類別：B. 估計 scaling 參數
- 是否必跑：只有要重新估 scaling 分布時才跑。
- 主要函式：
  - `collect_raw_feature_stat_records`
- 主要輸出：
  - `raw_feature_stat_summary`
  - `RAW_FEATURE_MIN_DISTS`
  - `RAW_FEATURE_MIN_CLAMPS`
  - `RAW_FEATURE_RANGE_DISTS`
  - `RAW_FEATURE_RANGE_CLAMPS`
- 用途：
  - 給 `aug_scaling()` 使用。
  - 估計每個 feature 的自然 range。

目前 notebook 已跑過的結果：

- raw feature stat clips：`1190`
- unique subject persons：`114`
- skipped：`0`

### Cell 5 Code：統計 shoulder-normalized scaling range

- 類別：B. 估計 scaling 參數
- 是否必跑：建議之後要做 scaling augmentation 時跑。
- 主要輸出：
  - `scaling_norm_range_records`
  - `scaling_norm_range_summary`
  - `SCALING_NORM_RANGE_DISTS`
  - `SCALING_NORM_RANGE_CLAMPS`
- 用途：
  - 取代舊的 raw pixel range 統計。
  - PIXEL / DIST feature 使用 `feature_range / shoulder_width`。
  - ANGLE feature 保持 raw angle range。
  - 讓 scaling 的 std 代表動作幅度自然變化，而不是 body size / camera scale。
- 會輸出 CSV：
  - `scaling_norm_range_records.csv`
  - `scaling_norm_range_summary.csv`

### Cell 6 Markdown：Cell 2B 說明

- 類別：C. 估計 jitter 參數
- 用途：說明後面 Cell 7 會用 Kalman residual 估 jitter distribution。
- 是否必跑：不用。

### Cell 7 Code：統計 Kalman residual jitter distribution

- 類別：C. 估計 jitter 參數
- 是否必跑：只有要重新估 jitter noise 時才跑。
- 主要函式：
  - `collect_kalman_jitter_value_records`
- 主要輸出：
  - `kalman_jitter_value_summary`
  - `RAW_FEATURE_KALMAN_JITTER_VALUE_DISTS`
  - `RAW_FEATURE_KALMAN_JITTER_VALUE_CLAMPS`
- 用途：
  - 給 `aug_jitter()` 使用。
  - noise 定義來自：

```text
residual = original - kalman_filtered
```

### Cell 8 Markdown：Cell 2C 說明

- 類別：C. 估計 jitter 參數
- 用途：說明後面 Cell 9 會視覺化單一 clip 的 Kalman residual。
- 是否必跑：不用。

### Cell 9 Code：視覺化單一 clip 的 Kalman residual

- 類別：C. 估計 jitter 參數 / F. 視覺化
- 是否必跑：debug jitter 時才跑。
- 主要設定：
  - `KALMAN_VIEW_LABEL`
  - `KALMAN_VIEW_SUBJECT`
  - `KALMAN_VIEW_CLIP`
  - `KALMAN_VIEW_PROCESS_VAR`
  - `KALMAN_VIEW_MEASUREMENT_VAR`
- 用途：
  - 檢查 residual 是否像合理 tracking jitter。
  - 畫 original、Kalman filtered、residual。

### Cell 10 Markdown：phase 自然變異說明

- 類別：D. 估計 window_warp 參數
- 用途：說明後面 Cell 11 會統計 `rise / plateau / fall`。
- 是否必跑：不用。

### Cell 11 Code：統計 phase 長度，產生 window_warp 參數

- 類別：D. 估計 window_warp 參數
- 是否必跑：只有要重新估 window_warp phase 分布時才跑。
- 主要輸出：
  - `phase_length_records`
  - `phase_length_summary`
  - `WINDOW_WARP_PHASE_SCALE_RANGES`
  - `WINDOW_WARP_PHASE_LENGTH_DISTS`
- 用途：
  - 給 `aug_window_warp()` 使用。
  - 統計每個 phase 的自然長度分布。

目前 notebook 已跑過的結果：

```python
WINDOW_WARP_PHASE_LENGTH_DISTS = {
    "rise": (28.741522491349482, 10.552252458295433),
    "plateau": (7.903979238754325, 5.608957999673577),
    "fall": (23.16470588235294, 9.515274011945674),
}
```

### Cell 12 Code：phase length distribution 視覺化

- 類別：D. 估計 window_warp 參數 / F. 視覺化
- 是否必跑：想看 phase 分布圖時才跑。
- 用途：
  - 畫 rise / plateau / fall 長度分布。
  - 印出 Normal distributions。

### Cell 13 Markdown：Cell 3 說明

- 類別：E. 產生 augmented raw dataset
- 用途：說明 Cell 14 會真正產生 augmented raw dataset。
- 是否必跑：不用。

### Cell 14 Code：執行 raw dataset augmentation

- 類別：E. 產生 augmented raw dataset
- 是否必跑：要產生 raw augmented dataset 時才跑。
- 主要設定：
  - `DATASET_DIR`
  - `AUGMENTATION`
  - `OUTPUT_DATASET_DIR`
- 主要呼叫：

```python
augment_dataset_raw(...)
```

目前 notebook 範例：

```python
AUGMENTATION = "jitter"
max_clips=5
```

注意：

- `max_clips=5` 只是測試。
- 要跑完整資料要改成 `max_clips=None`。

### Cell 15 Markdown：Cell 4 說明

- 類別：F. 視覺化與格式檢查
- 用途：說明 Cell 16 會比較單一 clip augmentation 前後 12 features。
- 是否必跑：不用。

### Cell 16 Code：單一 clip 原始 vs augmentation 視覺化

- 類別：F. 視覺化與格式檢查
- 是否必跑：檢查 augmentation 合理性時跑。
- 主要設定：
  - `SELECT_LABEL`
  - `SELECT_SUBJECT`
  - `SELECT_CLIP`
  - `AUG_METHOD_FOR_RAW_VIEW`
  - `AUG_RAW_VIEW_SEED`
  - `WINDOW_WARP_PLATEAU_RATIO`
- 主要輸出：
  - 原始 12-feature plot
  - augmentation 後 12-feature plot
  - phase windows
  - feature min/max/range 統計
  - Min-Max normalized std
  - raw-view MP4
- MP4 輸出範例：

```text
benchpress_raw_view_mp4/<label>/<subject>/<clip>/original/*.mp4
benchpress_raw_view_mp4/<label>/<subject>/<clip>/augmented/*.mp4
```

### Cell 17 Markdown：Cell 5 Optional 說明

- 類別：F. 視覺化與格式檢查
- 用途：說明 Cell 18 是 raw txt 寫檔格式 roundtrip 檢查。
- 是否必跑：不用。

### Cell 18 Code：檢查 raw augmentation 寫檔格式

- 類別：F. 視覺化與格式檢查
- 是否必跑：只有懷疑 raw txt 寫出格式有問題時才跑。
- 主要設定：
  - `CHECK_AUGMENTATION`
  - `SINGLE_CLIP_OUT`
- 輸出範例：

```text
wrote: /tmp/benchpress_aug_check/correct/subject_1_exp1
roundtrip frames: bar=44, rear=44, top=44
```

## 建議重構方向

目前最雜的是 Cell 2，因為它把所有東西都塞在同一個 cell。建議之後拆成：

```text
benchpress_raw_io.py
  read_bar_dict
  read_rear_ske_dict
  read_top_ske_dict
  load_angle_dicts
  write_augmented_clip

benchpress_features.py
  build_raw_12_feature_matrix
  angle/distance helpers

benchpress_augmentations.py
  aug_jitter
  aug_scaling
  aug_window_warp
  other augmentations

benchpress_stats.py
  collect_raw_feature_stat_records
  collect_kalman_jitter_value_records
  collect_phase_length_records

benchpress_visualization.py
  plot_raw_12_features
  plot_raw_before_after
  raw-view MP4 helpers
```

現在 FID 流程已經部分完成這個方向：

```text
fid_data/benchpress_fid_data.py
fid_data/make_benchpress_fid_data.py
benchpress_vae_fid.py
```
