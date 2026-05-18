#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'USAGE'
Run the full Benchpress PatchTST matrix experiment.

Usage:
  ./run_patchtst_benchpress_full.sh --dataset-dir /path/to/BenchpressDataset [options]

Required on a new workstation:
  --dataset-dir PATH            BenchpressDataset root.

Common options:
  --output-dir PATH             Output directory. Default: outputs/patchtst_benchpress_matrix_experiment
  --python PATH                 Python executable with project dependencies installed.
  --seed N                      Default: 42
  --num-variants N              Augmented variants per original sample. Default: 10
  --batch-size N                Default: 64
  --num-workers N               Torch DataLoader workers. Default: 4
  --augmentation-workers N      CPU workers for augmentation. Default: 6
  --augmentation-chunk-size N   Original samples per augmentation task. Default: 2
  --num-epochs N                Default: 150
  --patience N                  Default: 8
  --dashboard-host HOST         Default: 127.0.0.1
  --dashboard-port PORT         Default: 8765
  --job-index N                 Run one job only.
  --overwrite                   Re-run jobs even when metrics already exist.
  --refresh-augmentation-cache  Regenerate augmentation cache.
  --prepare-only                Only build manifests/progress files.
  --no-dashboard                Do not start the live dashboard.
  -h, --help                    Show this help.

Environment variables with the same uppercase names can also be used, for example:
  DATASET_DIR=/data/BenchpressDataset AUGMENTATION_WORKERS=8 ./run_patchtst_benchpress_full.sh
USAGE
}

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

DATASET_DIR="${DATASET_DIR:-}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/patchtst_benchpress_matrix_experiment}"
PYTHON_BIN="${PYTHON_BIN:-}"

SEED="${SEED:-42}"
NUM_VARIANTS="${NUM_VARIANTS:-10}"
BATCH_SIZE="${BATCH_SIZE:-64}"
NUM_WORKERS="${NUM_WORKERS:-4}"
AUGMENTATION_WORKERS="${AUGMENTATION_WORKERS:-6}"
AUGMENTATION_CHUNK_SIZE="${AUGMENTATION_CHUNK_SIZE:-2}"
NUM_EPOCHS="${NUM_EPOCHS:-150}"
PATIENCE="${PATIENCE:-8}"
DASHBOARD_HOST="${DASHBOARD_HOST:-127.0.0.1}"
DASHBOARD_PORT="${DASHBOARD_PORT:-8765}"
JOB_INDEX="${JOB_INDEX:-}"
START_DASHBOARD=1

EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset-dir)
      DATASET_DIR="${2:?missing value for --dataset-dir}"
      shift 2
      ;;
    --output-dir)
      OUTPUT_DIR="${2:?missing value for --output-dir}"
      shift 2
      ;;
    --python|--python-bin)
      PYTHON_BIN="${2:?missing value for --python}"
      shift 2
      ;;
    --seed)
      SEED="${2:?missing value for --seed}"
      shift 2
      ;;
    --num-variants)
      NUM_VARIANTS="${2:?missing value for --num-variants}"
      shift 2
      ;;
    --batch-size)
      BATCH_SIZE="${2:?missing value for --batch-size}"
      shift 2
      ;;
    --num-workers)
      NUM_WORKERS="${2:?missing value for --num-workers}"
      shift 2
      ;;
    --augmentation-workers)
      AUGMENTATION_WORKERS="${2:?missing value for --augmentation-workers}"
      shift 2
      ;;
    --augmentation-chunk-size)
      AUGMENTATION_CHUNK_SIZE="${2:?missing value for --augmentation-chunk-size}"
      shift 2
      ;;
    --num-epochs)
      NUM_EPOCHS="${2:?missing value for --num-epochs}"
      shift 2
      ;;
    --patience)
      PATIENCE="${2:?missing value for --patience}"
      shift 2
      ;;
    --dashboard-host)
      DASHBOARD_HOST="${2:?missing value for --dashboard-host}"
      shift 2
      ;;
    --dashboard-port)
      DASHBOARD_PORT="${2:?missing value for --dashboard-port}"
      shift 2
      ;;
    --job-index)
      JOB_INDEX="${2:?missing value for --job-index}"
      shift 2
      ;;
    --overwrite|--refresh-augmentation-cache|--prepare-only)
      EXTRA_ARGS+=("$1")
      shift
      ;;
    --no-dashboard)
      START_DASHBOARD=0
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -z "${DATASET_DIR}" ]]; then
  if [[ -d "/cats/dataset/BenchpressDataset" ]]; then
    DATASET_DIR="/cats/dataset/BenchpressDataset"
  else
    echo "ERROR: --dataset-dir is required on this workstation." >&2
    echo "Example: ./run_patchtst_benchpress_full.sh --dataset-dir /data/BenchpressDataset" >&2
    exit 2
  fi
fi

if [[ ! -d "${DATASET_DIR}" ]]; then
  echo "ERROR: dataset directory does not exist: ${DATASET_DIR}" >&2
  exit 2
fi

if [[ -z "${PYTHON_BIN}" ]]; then
  if [[ -n "${CONDA_PREFIX:-}" && -x "${CONDA_PREFIX}/bin/python" ]]; then
    PYTHON_BIN="${CONDA_PREFIX}/bin/python"
  elif command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python3)"
  elif command -v python >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python)"
  else
    echo "ERROR: Python was not found. Pass --python /path/to/python." >&2
    exit 2
  fi
fi

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "ERROR: Python is not executable: ${PYTHON_BIN}" >&2
  exit 2
fi

for required_file in \
  patchtst_benchpress_matrix_experiment.py \
  patchtst_progress_dashboard.py \
  PatchTST_train.py \
  models.py \
  make_benchpress_fid_data.py \
  benchpress_fid_data.py
do
  if [[ ! -f "${required_file}" ]]; then
    echo "ERROR: required file is missing from repo root: ${required_file}" >&2
    exit 2
  fi
done

"${PYTHON_BIN}" - <<'PY'
missing = []
for module in ("numpy", "pandas", "torch", "sklearn", "matplotlib", "tqdm"):
    try:
        __import__(module)
    except Exception:
        missing.append(module)
if missing:
    raise SystemExit(
        "ERROR: Python environment is missing required packages: "
        + ", ".join(missing)
        + "\nActivate the correct environment or pass --python /path/to/python."
    )
PY

mkdir -p "${OUTPUT_DIR}"
PROGRESS_PATH="${OUTPUT_DIR}/progress.json"

if [[ "${START_DASHBOARD}" -eq 1 ]]; then
  if ! pgrep -f "patchtst_progress_dashboard.py .*${PROGRESS_PATH}" >/dev/null 2>&1; then
    setsid -f "${PYTHON_BIN}" -u patchtst_progress_dashboard.py \
      --progress "${PROGRESS_PATH}" \
      --host "${DASHBOARD_HOST}" \
      --port "${DASHBOARD_PORT}" \
      > "${OUTPUT_DIR}/dashboard.log" 2>&1 < /dev/null
  fi
fi

RUN_ARGS=(
  --dataset-dir "${DATASET_DIR}"
  --output-dir "${OUTPUT_DIR}"
  --seed "${SEED}"
  --num-variants "${NUM_VARIANTS}"
  --batch-size "${BATCH_SIZE}"
  --num-workers "${NUM_WORKERS}"
  --augmentation-workers "${AUGMENTATION_WORKERS}"
  --augmentation-chunk-size "${AUGMENTATION_CHUNK_SIZE}"
  --num-epochs "${NUM_EPOCHS}"
  --patience "${PATIENCE}"
)

if [[ -n "${JOB_INDEX}" ]]; then
  RUN_ARGS+=(--job-index "${JOB_INDEX}")
fi
RUN_ARGS+=("${EXTRA_ARGS[@]}")

echo "Repo: ${ROOT_DIR}"
echo "Python: ${PYTHON_BIN}"
echo "Dataset: ${DATASET_DIR}"
echo "Output: ${OUTPUT_DIR}"
if [[ "${START_DASHBOARD}" -eq 1 ]]; then
  echo "Dashboard: http://${DASHBOARD_HOST}:${DASHBOARD_PORT}/"
fi

exec "${PYTHON_BIN}" -u patchtst_benchpress_matrix_experiment.py "${RUN_ARGS[@]}"
