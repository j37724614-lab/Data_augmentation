# bechpress.ipynb 接手筆記

產生日期：2026-05-13  
來源 notebook：`bechpress.ipynb`

## 目的

這份 notebook 是 Benchpress raw dataset 的資料增強流程。它直接讀取原始 `coordinate_dataset` 與 `angle_dataset` 的 `.txt`，對每個 clip 的 raw time-series 做 augmentation，再用原本 raw dataset 的目錄與檔案格式寫回，不會在主流程產生 CSV。

主要用途：

- 初始化 benchpress raw dataset 前處理與 augmentation 函式。
- 統計 `correct` clips 的 raw feature 分布，供 jitter/scaling/window warp 使用。
- 產生 augmented raw dataset。
- 視覺化單一 clip augmentation 前後的 12 個 raw features。
- 檢查 augmented raw `.txt` 是否能 roundtrip 讀回。

## 主要路徑

- 原始 notebook：`/home/jeter/data_augmentation/bechpress.ipynb`
- 原始 dataset 預設位置：`/home/jeter/data_augmentation/fitness_action_recognition/BenchpressDataset`
- 測試輸出範例：`/home/jeter/data_augmentation/fitness_action_recognition/BenchpressDataset_aug_jitter`
- raw-view MP4 輸出範例：`/home/jeter/data_augmentation/benchpress_raw_view_mp4`
- 已存在的統計輸出：
  - `raw_feature_min_range_records.csv`
  - `raw_feature_min_range_summary.csv`

## 建議執行順序

1. 先跑 Cell 1：初始化、載入工具、定義所有函式。
2. 若要重新估計 scaling/jitter/window warp 分布，跑 Cell 2A、2B、2C、phase 統計相關 cells。
3. 跑 Cell 3 產生 augmented raw dataset。
4. 跑 Cell 4 比較原始與 augmentation 後的 12 features。
5. 只有要檢查寫檔格式時，才跑 Cell 5 Optional。

notebook 自己的註解說目前主流程不產生 CSV。

## Cell 摘要

| Cell | 類型 | 內容 |
|---:|---|---|
| 1 | Markdown | notebook 總覽與建議執行順序 |
| 2 | Code | 初始化、讀寫 raw txt、定義 augmentation、dataset 批次處理、phase 統計、12-feature 建構與視覺化 |
| 3 | Markdown | Cell 2A 說明：統計 correct clips 的 raw feature 分布 |
| 4 | Code | 收集 raw feature statistics，產生 range/min distributions 與 clamps |
| 5 | Markdown | Cell 2B 說明：用 Kalman residual 統計 jitter distribution |
| 6 | Code | 收集 frame-level Kalman residual，產生 jitter value distributions 與 clamps |
| 7 | Markdown | Cell 2C 說明：視覺化單一 clip 的 Kalman filter residual |
| 8 | Code | 畫原始值、Kalman filtered 值、residual |
| 9 | Markdown | phase 自然變異統計說明 |
| 10 | Code | 統計 rise / plateau / fall 長度，產生 window warp 參數 |
| 11 | Code | phase length distribution 視覺化 |
| 12 | Markdown | Cell 3 說明：產生 augmented raw dataset |
| 13 | Code | 呼叫 `augment_dataset_raw()` |
| 14 | Markdown | Cell 4 說明：比較原始 frame 上 12 features 的 augmentation 差異 |
| 15 | Code | 單 clip 視覺化、feature stats、MP4 輸出 |
| 16 | Markdown | Cell 5 Optional 說明：檢查 raw augmentation 寫檔格式 |
| 17 | Code | 寫單一 clip 到 `/tmp` 後 roundtrip 讀回 |

## 核心資料特徵

`RAW_12_FEATURE_NAMES`：

```python
[
    "bar_x", "bar_y",
    "left_elbow", "right_elbow",
    "left_shoulder", "right_shoulder",
    "left_shoulder_y", "right_shoulder_y",
    "left_torso-arm", "right_torso-arm",
    "left_dist", "right_dist",
]
```

這 12 個 feature 是直接從 raw bar / rear skeleton / top skeleton / angle txt 建出來，不經過 `extract_and_normalize()`，所以不會補間成 100 frames。

`build_raw_12_feature_matrix()` 的邏輯：

- 找 bar、rear、top 三種 raw input 的共同 frame。
- bar feature 取 `bar_x`, `bar_y`。
- rear view 取 elbow angle、shoulder angle、shoulder y。
- top view 取 torso-arm angle 與 wrist 到 torso line 的距離。
- angle dataset 有值時優先使用 angle dataset；缺值才從 skeleton 座標即時計算。

## 支援的 augmentation 方法

`AUGMENTATION_METHODS`：

```python
{
    "none": aug_none,
    "jitter": aug_jitter,
    "scaling": aug_scaling,
    "magwarp": aug_magwarp,
    "timewarp": aug_timewarp,
    "window_slice": aug_window_slice,
    "window_warp": aug_window_warp,
    "time_noise": aug_time_stretch_and_noise,
    "frft": aug_frft,
}
```

重點方法：

- `jitter`：依每個 feature 的 Kalman residual distribution 直接加 Gaussian noise。raw 12 features 有專用分布；非 12-feature layout 會 fallback 到舊版 Min-Max normalized jitter。
- `scaling`：依 correct clips 的 feature range distribution 抽 target range，再以 feature mean 為 anchor 做 range scaling。
- `window_warp`：用 `bar_y` 趨勢切出 `rise / plateau / fall`，隨機選一段 phase 後重採樣該段長度。若有 phase length statistics，會從常態分布抽 target phase length。
- `timewarp` / `magwarp` / `window_slice` / `time_noise` / `frft`：一般 time-series augmentation。

## 主要函式

- `pre_process(video_path)`：對單支影片跑 interpolation、bar Hampel、rear/top skeleton Hampel、angle data、autocutting。
- `read_bar_dict(lat_path)`：讀 lateral bar coordinate txt。
- `read_rear_ske_dict(rear_path)`：讀 rear skeleton txt。
- `read_top_ske_dict(top_path)`：讀 top skeleton txt。
- `load_angle_dicts(angle_base, filename)`：讀 rear/top angle txt。
- `augment_raw_inputs(bar_dict, rear_ske_dict, top_ske_dict, angle_dicts, method)`：把 raw dict 對齊成矩陣、套 augmentation、再轉回 raw dict。
- `write_augmented_clip(output_subject_path, filename, ...)`：依原 dataset 格式寫回 coordinate/angle txt。
- `augment_dataset_raw(dataset_dir, output_dir, augmentation_method, copy_videos=False, overwrite=False, max_clips=None)`：批次產生 augmented raw dataset。
- `collect_raw_feature_stat_records(...)`：統計 raw feature clip-level 分布。
- `collect_kalman_jitter_value_records(...)`：統計 Kalman residual values。
- `collect_phase_length_records(...)`：統計 rise/plateau/fall phase 長度。
- `build_raw_12_feature_matrix(...)`：從 raw dict 建出 `(frames, matrix)`。
- `plot_raw_12_features(...)`、`plot_raw_before_after(...)`：視覺化 raw 12 features。

## Label 設定

`LABEL_MAP` 只列出四個錯誤動作：

```python
{
    "tilting_to_the_left": [1, 0, 0, 0],
    "tilting_to_the_right": [0, 1, 0, 0],
    "scapular_protraction": [0, 0, 1, 0],
    "elbows_flaring": [0, 0, 0, 1],
}
```

`correct` 在統計 cells 中被大量使用，主要用來估計自然分布。

## 目前 notebook 已跑出的重要結果

### Raw feature statistics

Cell 2A 輸出：

- raw feature stat clips：`1190`
- unique subject persons：`114`
- max clips per subject：`None`
- clip selection：`first`
- skipped clips/subjects：`0`

每個 feature 的統計 n 顯示為 `1524`。notebook 產生了：

- `RAW_FEATURE_MIN_DISTS`
- `RAW_FEATURE_MIN_CLAMPS`
- `RAW_FEATURE_RANGE_DISTS`
- `RAW_FEATURE_RANGE_CLAMPS`

預設 `DEFAULT_RAW_FEATURE_RANGE_DISTS` 來自 all correct clips：

```python
{
    "bar_x": (77.384220, 44.589891),
    "bar_y": (342.414152, 50.878564),
    "left_elbow": (64.132306, 16.974509),
    "right_elbow": (63.009126, 16.952922),
    "left_shoulder": (50.151052, 10.495870),
    "right_shoulder": (48.040907, 11.737042),
    "left_shoulder_y": (30.260630, 7.830267),
    "right_shoulder_y": (30.026371, 8.246897),
    "left_torso-arm": (22.220172, 12.689132),
    "right_torso-arm": (21.977125, 12.760765),
    "left_dist": (26.647603, 15.458555),
    "right_dist": (26.382196, 15.347781),
}
```

### Kalman jitter statistics

`DEFAULT_RAW_FEATURE_KALMAN_JITTER_VALUE_DISTS`：

```python
{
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
```

mean 被設為 `0.0`，代表 jitter 預設是 zero-mean，不製造系統性偏移。

### Phase length statistics

Cell phase 統計輸出：

- phase records：`5780 clips`
- unique subject persons：`127`
- max clips per subject：`None`
- clip selection：`first`
- plateau ratio：`0.02`
- skipped clips/subjects：`0`

`WINDOW_WARP_PHASE_LENGTH_DISTS`：

```python
{
    "rise": (28.741522491349482, 10.552252458295433),
    "plateau": (7.903979238754325, 5.608957999673577),
    "fall": (23.16470588235294, 9.515274011945674),
}
```

`WINDOW_WARP_PHASE_SCALE_RANGES`：

```python
{
    "rise": (0.643871166267296, 1.356128833732704),
    "plateau": (0.6, 1.4),
    "fall": (0.6015569617648955, 1.3984430382351045),
}
```

## 產生 augmented raw dataset

Cell 3 目前設定類似：

```python
DATASET_DIR = "/home/jeter/data_augmentation/fitness_action_recognition/BenchpressDataset"
AUGMENTATION = "jitter"
OUTPUT_DATASET_DIR = "/home/jeter/data_augmentation/fitness_action_recognition/BenchpressDataset_aug_jitter"

augment_dataset_raw(
    DATASET_DIR,
    OUTPUT_DATASET_DIR,
    augmentation_method=AUGMENTATION,
    copy_videos=False,
    overwrite=False,
    max_clips=5,
)
```

目前 notebook 輸出顯示只測試處理了 `max_clips=5`：

```text
Reached max_clips=5; stopping early.
Augmented 5 clips -> /home/jeter/data_augmentation/fitness_action_recognition/BenchpressDataset_aug_jitter
Skipped subjects/clips: 0
```

要跑完整 dataset 時，把 `max_clips=5` 改成 `max_clips=None`，並確認 `output_dir` 不存在，或明確設定 `overwrite=True`。

## 單 clip 視覺化範例

Cell 4 目前選擇：

- label：`correct`
- subject：`subject_5_exp1`
- clip：`1.txt`
- augmentation：`jitter`
- random seed：`25`
- plateau ratio：`0.02`

輸出摘要：

```text
Original raw frames: 44
Original frame range: 163 -> 206
Original raw 12-feature shape: (44, 12)
Augmented raw 12-feature shape: (44, 12)
Augmentation: jitter
```

產生的 MP4：

```text
/home/jeter/data_augmentation/benchpress_raw_view_mp4/correct/subject_5_exp1/1/original/lateral.mp4
/home/jeter/data_augmentation/benchpress_raw_view_mp4/correct/subject_5_exp1/1/original/rear.mp4
/home/jeter/data_augmentation/benchpress_raw_view_mp4/correct/subject_5_exp1/1/original/top.mp4
/home/jeter/data_augmentation/benchpress_raw_view_mp4/correct/subject_5_exp1/1/augmented/lateral.mp4
/home/jeter/data_augmentation/benchpress_raw_view_mp4/correct/subject_5_exp1/1/augmented/rear.mp4
/home/jeter/data_augmentation/benchpress_raw_view_mp4/correct/subject_5_exp1/1/augmented/top.mp4
```

## 寫檔格式檢查

Cell 5 Optional 會把單一 augmented clip 寫到：

```text
/tmp/benchpress_aug_check/correct/subject_1_exp1
```

目前 roundtrip 結果：

```text
wrote: /tmp/benchpress_aug_check/correct/subject_1_exp1
roundtrip frames: bar=44, rear=44, top=44
```

代表寫出的 raw coordinate txt 可以被目前的 reader 讀回。

## 下次快速修改點

- 換 augmentation 方法：改 Cell 3 的 `AUGMENTATION`，可用值見 `AUGMENTATION_METHODS`。
- 完整產生 dataset：把 Cell 3 的 `max_clips` 改成 `None`。
- 避免覆蓋舊資料：保持 `overwrite=False`；若確定要重跑才改 `overwrite=True`。
- 重新估計 scaling 分布：跑 Cell 2A。
- 重新估計 jitter 分布：跑 Cell 2B。
- 重新估計 window warp phase 分布：跑 phase 統計 cell。
- 想檢查 augmentation 是否合理：跑 Cell 4，看 12 features 與 MP4。

