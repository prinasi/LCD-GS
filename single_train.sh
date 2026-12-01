#!/usr/bin/env bash
set -euo pipefail

# Train one or more HDR-3DGS scenes and print a comparable metric table.
# Only the synthetic and real scenes defined under config/ are accepted.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_ROOT="config"
MODEL_PATH=""
MODEL_PATH_EXPLICIT=0
DATA_ROOT="${DATA_ROOT:-}"
SOURCE_PATH=""
IMAGES="exr"
SKIP_EXISTING=1
PYTHON_BIN="${PYTHON:-python3}"
FPS_WARMUP=2
FPS_REPEATS=5
FPS_VIEWS=8
SKIP_RENDER_SAVE=0
DEFAULT_REPRESENTATION="lcdgs"
DEFAULT_ACTIVATION="exp"
SH_DEGREE=3
LUMINANCE_SH_DEGREE=0
LUMINANCE_WARMUP_ITERS=0

usage() {
    cat <<EOF
Usage:
  bash $0 <scene-or-target> [<scene-or-target> ...] <gpu_id> [options]

Examples:
  bash $0 bear 0
  bash $0 sofa sponza 3
  bash $0 synthetic/all 0 --model_path results/hdr3dgs
  bash $0 real/desk 1 --model_path /data/experiments/hdr3dgs/desk
  bash $0 all 0 --test_iterations 30000

  DATA_ROOT=/data/data_hdr bash $0 real/all 0
  bash $0 real/myscene 0 --source_path /data/captures/myscene

Options:
  --model_path PATH    Exact output directory for one scene; output root for */all (default: output/abl/<representation>-<activation>)
  --data_root PATH     Directory containing synthetic/ and real/; scene data is read from
                       PATH/<synthetic|real>/<scene> instead of the config's source_path
                       (default: \$DATA_ROOT when set, otherwise the config's source_path)
  --source_path PATH   Dataset directory for a single scene (overrides --data_root and the config)
  --retrain            Train even when metrics_summary.json already exists
  --python PATH        Python executable (default: python3 or \$PYTHON)
  --fps_warmup N       Warmup passes before FPS timing (default: 2)
  --fps_repeats N      Timed FPS repeats for averaging (default: 5)
  --fps_views N        Number of test views used for FPS timing (default: 8)
  --skip_render_save   Do not save full EXR test-set renders during eval_fps.py
  --disable_tonemap_loss
                       Train loss in linear space instead of tonemapped space
  -h, --help           Show this help

All remaining options are forwarded to train.py (and to eval_fps.py, which ignores
train.py-only ones). For a single scene, --model_path is used unchanged. For */all,
results are written to <model_path>/<synthetic|real>/<scene>/metrics_summary.json.
Completed scenes are skipped by default and still included in the summary.
The script may be called from any directory; relative --model_path, --data_root and
--source_path are resolved against the calling directory, and the config's
source_path against the repository. A scene that fails is reported and the
remaining scenes still run; the exit status is non-zero if any scene failed.
EOF
}

die() {
    echo "Error: $*" >&2
    exit 1
}

normalize_representation() {
    case "${1,,}" in
        3dgs)
            printf '3dgs\n'
            ;;
        lcdgs)
            printf 'lcdgs\n'
            ;;
        *)
            die "Unknown representation '$1'. Expected one of: 3dgs, lcdgs"
            ;;
    esac
}

normalize_activation() {
    case "${1,,}" in
        exp|softplus|relu)
            printf '%s\n' "${1,,}"
            ;;
        *)
            die "Unknown activation '$1'. Expected one of: exp, softplus, relu"
            ;;
    esac
}

if [[ $# -eq 1 && ( "$1" == -h || "$1" == --help ) ]]; then
    usage
    exit 0
fi

# Positional arguments precede options. The last one is the GPU identifier;
# every preceding positional argument is a scene/target.
POSITIONAL_ARGS=()
while [[ $# -gt 0 && "$1" != -* ]]; do
    POSITIONAL_ARGS+=("$1")
    shift
done
[[ ${#POSITIONAL_ARGS[@]} -ge 2 ]] || { usage >&2; exit 2; }
GPU="${POSITIONAL_ARGS[-1]}"
TARGETS=("${POSITIONAL_ARGS[@]:0:${#POSITIONAL_ARGS[@]}-1}")

TRAIN_ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --model_path|-m)
            [[ $# -ge 2 ]] || die "Missing value for $1"
            MODEL_PATH="$2"
            MODEL_PATH_EXPLICIT=1
            shift 2
            ;;
        --model_path=*)
            MODEL_PATH="${1#*=}"
            MODEL_PATH_EXPLICIT=1
            shift
            ;;
        --data_root)
            [[ $# -ge 2 ]] || die "Missing value for $1"
            DATA_ROOT="$2"
            shift 2
            ;;
        --data_root=*)
            DATA_ROOT="${1#*=}"
            shift
            ;;
        --source_path|-s)
            [[ $# -ge 2 ]] || die "Missing value for $1"
            SOURCE_PATH="$2"
            shift 2
            ;;
        --source_path=*)
            SOURCE_PATH="${1#*=}"
            shift
            ;;
        --retrain)
            SKIP_EXISTING=0
            shift
            ;;
        --python)
            [[ $# -ge 2 ]] || die "Missing value for --python"
            PYTHON_BIN="$2"
            shift 2
            ;;
        --fps_warmup)
            [[ $# -ge 2 ]] || die "Missing value for --fps_warmup"
            FPS_WARMUP="$2"
            shift 2
            ;;
        --fps_repeats)
            [[ $# -ge 2 ]] || die "Missing value for --fps_repeats"
            FPS_REPEATS="$2"
            shift 2
            ;;
        --fps_views)
            [[ $# -ge 2 ]] || die "Missing value for --fps_views"
            FPS_VIEWS="$2"
            shift 2
            ;;
        --skip_render_save)
            SKIP_RENDER_SAVE=1
            shift
            ;;
        --disable_tonemap_loss)
            TRAIN_ARGS+=(--use_tonemap_loss False)
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            TRAIN_ARGS+=("$1")
            shift
            ;;
    esac
done

command -v "$PYTHON_BIN" >/dev/null 2>&1 || die "Python executable not found: $PYTHON_BIN"

# Run from the repository so config/, train.py and the configs' relative source_path resolve,
# but keep user-supplied relative paths relative to the directory the script was called from.
absolute_path() {
    if [[ "$1" == /* ]]; then printf '%s\n' "$1"; else printf '%s\n' "$PWD/$1"; fi
}
if [[ "$MODEL_PATH_EXPLICIT" -eq 1 ]]; then MODEL_PATH="$(absolute_path "$MODEL_PATH")"; fi
if [[ -n "$SOURCE_PATH" ]]; then SOURCE_PATH="$(absolute_path "$SOURCE_PATH")"; fi
if [[ -n "$DATA_ROOT" ]]; then
    DATA_ROOT="$(absolute_path "$DATA_ROOT")"
    [[ -d "$DATA_ROOT" ]] || die "Dataset root not found: $DATA_ROOT (expected synthetic/ and real/ inside)"
fi
cd "$SCRIPT_DIR"

for ((i = 0; i < ${#TRAIN_ARGS[@]}; ++i)); do
    option="${TRAIN_ARGS[$i]}"
    case "${option%%=*}" in
        --images|-i)
            if [[ "$option" == *=* ]]; then
                IMAGES="${option#*=}"
            else
                (( i + 1 < ${#TRAIN_ARGS[@]} )) || die "Missing value for $option"
                IMAGES="${TRAIN_ARGS[$((i + 1))]}"
            fi
            ;;
        --representation|--activation|--sh_degree|--luminance_sh_degree|--luminance_warmup_iters)
            if [[ "$option" == *=* ]]; then
                value="${option#*=}"
            else
                (( i + 1 < ${#TRAIN_ARGS[@]} )) || die "Missing value for $option"
                value="${TRAIN_ARGS[$((i + 1))]}"
            fi
            case "${option%%=*}" in
                --representation) DEFAULT_REPRESENTATION="$(normalize_representation "$value")" ;;
                --activation) DEFAULT_ACTIVATION="$(normalize_activation "$value")" ;;
                --sh_degree) SH_DEGREE="$value" ;;
                --luminance_sh_degree) LUMINANCE_SH_DEGREE="$value" ;;
                --luminance_warmup_iters) LUMINANCE_WARMUP_ITERS="$value" ;;
            esac
            ;;
    esac
done

if [[ "$MODEL_PATH_EXPLICIT" -eq 0 ]]; then
    MODEL_PATH="output/abl/${DEFAULT_REPRESENTATION}-${DEFAULT_ACTIVATION}"
    if [[ "$SH_DEGREE" != 3 || "$LUMINANCE_SH_DEGREE" != 0 || "$LUMINANCE_WARMUP_ITERS" != 0 ]]; then
        MODEL_PATH+="-sh${SH_DEGREE}-lum${LUMINANCE_SH_DEGREE}-warmup${LUMINANCE_WARMUP_ITERS}"
    fi
fi

SYNTHETIC_SCENES=()
REAL_SCENES=()
while IFS= read -r config_file; do
    SYNTHETIC_SCENES+=("$(basename "${config_file%.yaml}")")
done < <(find "$CONFIG_ROOT" -maxdepth 1 -type f -name '*.yaml' -print | sort)
while IFS= read -r config_file; do
    REAL_SCENES+=("$(basename "${config_file%.yaml}")")
done < <(find "$CONFIG_ROOT/real" -maxdepth 1 -type f -name '*.yaml' -print | sort)

[[ ${#SYNTHETIC_SCENES[@]} -gt 0 ]] || die "No synthetic configs found under $CONFIG_ROOT"
[[ ${#REAL_SCENES[@]} -gt 0 ]] || die "No real configs found under $CONFIG_ROOT/real"

declare -a DATASETS=()
declare -a SCENES=()
add_scene() {
    DATASETS+=("$1")
    SCENES+=("$2")
}

for TARGET in "${TARGETS[@]}"; do
    case "$TARGET" in
        all)
            for scene in "${SYNTHETIC_SCENES[@]}"; do add_scene synthetic "$scene"; done
            for scene in "${REAL_SCENES[@]}"; do add_scene real "$scene"; done
            ;;
        synthetic/all)
            for scene in "${SYNTHETIC_SCENES[@]}"; do add_scene synthetic "$scene"; done
            ;;
        real/all)
            for scene in "${REAL_SCENES[@]}"; do add_scene real "$scene"; done
            ;;
        synthetic/*|real/*)
            dataset="${TARGET%%/*}"
            scene="${TARGET#*/}"
            [[ -n "$scene" && "$scene" != */* ]] || die "Invalid target: $TARGET"
            if [[ "$dataset" == real ]]; then
                [[ -f "$CONFIG_ROOT/real/$scene.yaml" ]] || die "No config for $TARGET"
            else
                [[ -f "$CONFIG_ROOT/$scene.yaml" ]] || die "No config for $TARGET"
            fi
            add_scene "$dataset" "$scene"
            ;;
        *)
            [[ -f "$CONFIG_ROOT/$TARGET.yaml" ]] || die "Unknown synthetic scene '$TARGET'. Use synthetic/<scene>, real/<scene>, or all."
            add_scene synthetic "$TARGET"
            ;;
    esac
done

if [[ -n "$SOURCE_PATH" && "${#SCENES[@]}" -ne 1 ]]; then
    die "--source_path selects the data of one scene; use --data_root (or DATA_ROOT) for several scenes"
fi
if [[ -n "$SOURCE_PATH" ]]; then
    echo "Data: $SOURCE_PATH"
elif [[ -n "$DATA_ROOT" ]]; then
    echo "Data root: $DATA_ROOT"
else
    echo "Data: source_path of each config (relative to $SCRIPT_DIR)"
fi

FAILED=()
SUMMARY_FILE="$(mktemp "${TMPDIR:-/tmp}/hdr3dgs_metrics.XXXXXX")"
trap 'rm -f "$SUMMARY_FILE"' EXIT
printf 'Dataset\tScene\tRepresentation\tActivation\tPSNR\tSSIM\tLPIPS\tFPS\tTraining Memory (MiB)\tTraining Time (s)\tPrimitives\tOutput\n' > "$SUMMARY_FILE"

for index in "${!SCENES[@]}"; do
    dataset="${DATASETS[$index]}"
    scene="${SCENES[$index]}"
    if [[ "$dataset" == real ]]; then
        config_file="$CONFIG_ROOT/real/$scene.yaml"
    else
        config_file="$CONFIG_ROOT/$scene.yaml"
    fi
    if [[ "$MODEL_PATH_EXPLICIT" -eq 1 && "${#SCENES[@]}" -eq 1 ]]; then
        # Keep train.py's --model_path semantics for an individual scene.
        model_path="$MODEL_PATH"
    else
        # Batch runs need one directory per dataset/scene, including duplicate names such as desk.
        model_path="$MODEL_PATH/$dataset/$scene"
    fi

    metrics_path="$model_path/metrics_summary.json"
    point_cloud_dir="$model_path/point_cloud"
    latest_point_cloud=""
    if [[ -d "$point_cloud_dir" ]]; then
        latest_point_cloud="$(find "$point_cloud_dir" -mindepth 1 -maxdepth 1 -type d -name 'iteration_*' | sort | tail -n 1)"
    fi

    need_train=1
    need_eval=1
    if [[ -f "$metrics_path" ]]; then
        if [[ "$SKIP_EXISTING" -eq 1 ]]; then
            if "$PYTHON_BIN" - "$metrics_path" <<'PY'
import json
import sys
with open(sys.argv[1], encoding='utf-8') as f:
    metrics = json.load(f)
required = [
    "psnr", "ssim", "lpips", "fps",
    "training_time_s", "training_memory_peak_mib", "primitives",
]
sys.exit(0 if all(metrics.get(key) is not None for key in required) else 1)
PY
            then
                echo "==> Skipping completed $dataset/$scene ($metrics_path has training and eval metrics)"
                need_train=0
                need_eval=0
            else
                echo "==> Reusing trained model for $dataset/$scene and completing missing metrics"
                need_train=0
                need_eval=1
            fi
        fi
    elif [[ -n "$latest_point_cloud" ]]; then
        echo "==> Reusing existing trained point cloud for $dataset/$scene from $(basename "$latest_point_cloud")"
        need_train=0
        need_eval=1
    fi

    # Dataset of this scene: --source_path, then DATA_ROOT/<dataset>/<scene>, then the config.
    SCENE_ARGS=()
    if [[ -n "$SOURCE_PATH" ]]; then
        source_path="$SOURCE_PATH"
    elif [[ -n "$DATA_ROOT" ]]; then
        source_path="$DATA_ROOT/$dataset/$scene"
    else
        source_path="$(sed -n -e 's/[[:space:]]*#.*$//' -e 's/^source_path:[[:space:]]*//p' "$config_file" | head -n 1)"
        source_path="${source_path%"${source_path##*[![:space:]]}"}"
        source_path="${source_path#[\"\']}"
        source_path="${source_path%[\"\']}"
    fi
    if [[ -n "$SOURCE_PATH" || -n "$DATA_ROOT" ]]; then
        SCENE_ARGS=(--source_path "$source_path")
    fi

    if [[ "$need_train" -eq 1 || "$need_eval" -eq 1 ]] \
        && [[ ! -d "$source_path/sparse/0" || ! -d "$source_path/$IMAGES" ]]; then
        echo "Error: $dataset/$scene needs sparse/0 and $IMAGES/ under '$source_path'" >&2
        FAILED+=("$dataset/$scene")
        need_train=0
        need_eval=0
    fi

    if [[ "$need_train" -eq 1 ]]; then
        echo "==> Training $dataset/$scene ($source_path)"
        if CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON_BIN" train.py --config "$config_file" --model_path "$model_path" --eval --test_iterations -1 --gpu_id "$GPU" "${SCENE_ARGS[@]}" "${TRAIN_ARGS[@]}"; then
            need_eval=1
        else
            echo "Error: training failed for $dataset/$scene" >&2
            FAILED+=("$dataset/$scene")
            need_eval=0
        fi
    fi

    if [[ "$need_eval" -eq 1 ]]; then
        echo "==> Evaluating $dataset/$scene"
        EVAL_ARGS=(
            --config "$config_file"
            --model_path "$model_path"
            --iteration -1
            --fps_warmup "$FPS_WARMUP"
            --fps_repeats "$FPS_REPEATS"
            --fps_views "$FPS_VIEWS"
        )
        if [[ "$SKIP_RENDER_SAVE" -eq 1 ]]; then
            EVAL_ARGS+=(--skip_render_save)
        fi
        if CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON_BIN" eval_fps.py "${EVAL_ARGS[@]}" "${SCENE_ARGS[@]}" "${TRAIN_ARGS[@]}"; then
            echo "==> Summarizing $dataset/$scene"
            CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON_BIN" metrics.py --model_paths "$model_path"
        else
            echo "Error: evaluation failed for $dataset/$scene" >&2
            FAILED+=("$dataset/$scene")
        fi
    fi

    if [[ -f "$metrics_path" ]]; then
        "$PYTHON_BIN" - "$metrics_path" "$dataset" "$scene" "$model_path" >> "$SUMMARY_FILE" <<'PY'
import json
import sys

metrics_path, dataset, scene, output = sys.argv[1:]
with open(metrics_path, encoding="utf-8") as f:
    metrics = json.load(f)
def value(key, precision):
    item = metrics.get(key)
    return "N/A" if item is None else format(item, precision)
print("\t".join([
    dataset, scene,
    str(metrics.get("representation", "N/A")),
    str(metrics.get("activation", "N/A")),
    value("psnr", ".4f"), value("ssim", ".4f"), value("lpips", ".4f"),
    value("fps", ".2f"), value("training_memory_peak_mib", ".1f"),
    value("training_time_s", ".2f"), str(metrics.get("primitives", "N/A")), output,
]))
PY
    else
        printf '%s\t%s\tN/A\tN/A\tN/A\tN/A\tN/A\tN/A\tN/A\tN/A\tN/A\t%s\n' "$dataset" "$scene" "$model_path" >> "$SUMMARY_FILE"
        echo "Warning: no metrics summary produced for $dataset/$scene" >&2
    fi
done

# Append unweighted per-scene means. Each metric excludes unavailable values.
"$PYTHON_BIN" - "$SUMMARY_FILE" <<'PY'
import math
import sys

summary_path = sys.argv[1]
with open(summary_path, encoding="utf-8") as f:
    rows = [line.rstrip("\n").split("\t") for line in f if line.strip()]

header, data_rows = rows[0], rows[1:]
mean_row = ["Mean", "all scenes", "mixed", "mixed"] + ["N/A"] * (len(header) - 4)
for column in range(4, 11):
    values = []
    for row in data_rows:
        try:
            value = float(row[column])
        except (IndexError, ValueError):
            continue
        if math.isfinite(value):
            values.append(value)
    if values:
        precision = 0 if column == 10 else (1 if column == 8 else (2 if column in (7, 9) else 4))
        mean_row[column] = f"{sum(values) / len(values):.{precision}f}"
mean_row[-1] = f"{len(data_rows)} scene(s)"

with open(summary_path, "a", encoding="utf-8") as f:
    f.write("\t".join(mean_row) + "\n")
PY

echo
if command -v column >/dev/null 2>&1; then
    column -t -s $'\t' "$SUMMARY_FILE"
else
    cat "$SUMMARY_FILE"
fi

if [[ ${#FAILED[@]} -gt 0 ]]; then
    echo "Failed: ${FAILED[*]}" >&2
    exit 1
fi
