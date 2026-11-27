#!/bin/bash
# =============================================================================
# Download VLM model weights from HuggingFace Hub to a local directory.
# =============================================================================
# Reads model definitions and the default output directory from config file.
#
# Usage:
#   # Download all registered models (output dir from config)
#   bash setup/download_vlms.sh
#
#   # Download specific models only
#   bash setup/download_vlms.sh --models kimikvl_a3b qwen3vl_8b internvl35_8b
#
#   # Override output directory
#   bash setup/download_vlms.sh --output_dir /scratch/weights
#
#   # List available model keys
#   bash setup/download_vlms.sh --list
#
#   # Force re-download even if files exist
#   bash setup/download_vlms.sh --models qwen3vl_30b_a3b --no-resume
#
# Available Model Keys & Stored Subdirectory Paths:
#   Default output directory: /path/to/weights
#
#   VLM Models:
#     - qwen25_vl_7b      -> /path/to/weights/qwen25_vl_7b
#     - qwen36            -> /path/to/weights/qwen36
#     - keyevl            -> /path/to/weights/keyevl
#     - internvl35        -> /path/to/weights/internvl35
#     - internvl          -> /path/to/weights/internvl
#     - llava_ov          -> /path/to/weights/llava_ov
#     - ovis              -> /path/to/weights/ovis
#     - qwen3vl_8b        -> /path/to/weights/qwen3vl_8b
#     - qwen3vl_30b_a3b   -> /path/to/weights/qwen3vl_30b_a3b
#     - kimikvl_a3b       -> /path/to/weights/kimikvl_a3b
#     - internvl35_8b     -> /path/to/weights/internvl35_8b
#     - qwen38_27b        -> /path/to/weights/qwen38_27b
# =============================================================================

set -euo pipefail

# Determine script and project paths
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# ── Argument Parsing ──────────────────────────────────────────────────────────
CONFIG_PATH=""
OUTPUT_DIR=""
MODELS=()
LIST=false
RESUME=true

while [[ $# -gt 0 ]]; do
    case "$1" in
        --config)
            CONFIG_PATH="$2"
            shift 2
            ;;
        --output_dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --models)
            shift
            while [[ $# -gt 0 && ! "$1" =~ ^-- ]]; do
                MODELS+=("$1")
                shift
            done
            ;;
        --list)
            LIST=true
            shift
            ;;
        --resume)
            RESUME=true
            shift
            ;;
        --no-resume)
            RESUME=false
            shift
            ;;
        -h|--help)
            echo "Download VLM model weights from HuggingFace Hub."
            echo ""
            echo "Usage:"
            echo "  bash setup/download_vlms.sh [options]"
            echo ""
            echo "Options:"
            echo "  --config <path>       Path to config.yaml (default: auto-discovered)"
            echo "  --output_dir <dir>    Root directory to store downloaded weights"
            echo "  --models [keys...]    Model keys to download (default: all)"
            echo "  --list                List all available model keys and exit"
            echo "  --resume              Resume partial downloads (default: True)"
            echo "  --no-resume           Force re-download even if files exist"
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 1
            ;;
    esac
done


# ── Model & Path Discovery ──────────────────────────────────────────────────
# Default static list of VLM models
STATIC_KEYS=(
    "qwen25_vl_7b"
    "qwen36"
    "keyevl"
    "internvl35"
    "internvl"
    "llava_ov"
    "ovis"
    "qwen3vl_8b"
    "qwen3vl_30b_a3b"
    "kimikvl_a3b"
    "internvl35_8b"
    "qwen38_27b"
)
STATIC_IDS=(
    "Qwen/Qwen2.5-VL-7B-Instruct"
    "Qwen/Qwen3.6-35B-A3B"
    "Kwai-Keye/Keye-VL-1_5-8B"
    "OpenGVLab/InternVL3_5-8B"
    "OpenGVLab/InternVL2_5-8B"
    "llava-hf/llava-onevision-qwen2-7b-ov-hf"
    "AIDC-AI/Ovis2.5-9B"
    "Qwen/Qwen3-VL-8B-Instruct"
    "Qwen/Qwen3-VL-30B-A3B-Instruct"
    "moonshotai/Kimi-VL-A3B-Instruct"
    "OpenGVLab/InternVL3_5-8B"
    "Qwen/Qwen3.8-27B"
)

# Lists for dynamically discovered models from YAML configs
YAML_MODELS_KEYS=()
YAML_MODELS_IDS=()

if command -v python3 &> /dev/null; then
    eval "$(python3 -c "
import yaml, pathlib, sys
cfg_path = sys.argv[1]
project_root = pathlib.Path(sys.argv[2])

# Try loading models from custom or default perception config
paths = []
if cfg_path:
    paths.append(pathlib.Path(cfg_path))
paths.extend([
    project_root / 'configs/all_models/perception.yaml',
    project_root / 'configs/generation/generation_utd.yaml',
    project_root / 'configs/evaluation/evaluation_utd.yaml'
])

for p in paths:
    if p.exists():
        try:
            cfg = yaml.safe_load(p.read_text()) or {}
            # Check vlm key (only VLM models)
            vlm = cfg.get('vlm', {})
            if isinstance(vlm, dict):
                for k, v in vlm.items():
                    if isinstance(v, dict) and 'model_id' in v:
                        print(f'YAML_MODELS_KEYS+=(\"{k}\")')
                        print(f'YAML_MODELS_IDS+=(\"{v[\"model_id\"]}\")')
        except Exception:
            pass
" "$CONFIG_PATH" "$PROJECT_ROOT" 2>/dev/null)"
fi

# Merge static and dynamic lists, preserving uniqueness
ALL_KEYS=()
ALL_IDS=()

add_model() {
    local key="$1"
    local hf_id="$2"
    for existing_key in "${ALL_KEYS[@]}"; do
        if [ "$existing_key" = "$key" ]; then
            return 0
        fi
    done
    ALL_KEYS+=("$key")
    ALL_IDS+=("$hf_id")
}

# Load static defaults
for i in "${!STATIC_KEYS[@]}"; do
    add_model "${STATIC_KEYS[$i]}" "${STATIC_IDS[$i]}"
done

# Load dynamically discovered models
for i in "${!YAML_MODELS_KEYS[@]}"; do
    add_model "${YAML_MODELS_KEYS[$i]}" "${YAML_MODELS_IDS[$i]}"
done

# Resolve default output directory
resolve_default_output() {
    local cfg_path="$1"
    local root_path="$2"
    local default_dir="./model_weights"
    if command -v python3 &> /dev/null; then
        local resolved
        resolved=$(python3 -c "
import yaml, pathlib, sys
cfg_path = sys.argv[1]
project_root = pathlib.Path(sys.argv[2])

if cfg_path:
    paths = [pathlib.Path(cfg_path)]
else:
    paths = [
        project_root / 'configs/evaluation/evaluation_utd.yaml',
        project_root / 'configs/evaluation/evaluation_pragya.yaml',
        project_root / 'configs/generation/generation_utd.yaml',
        project_root / 'configs/generation/generation_pragya.yaml'
    ]
for p in paths:
    if p.exists():
        try:
            cfg = yaml.safe_load(p.read_text())
            if 'model_dir' in cfg:
                print(cfg['model_dir'])
                break
            elif 'model_weights' in cfg:
                print(cfg['model_weights'])
                break
        except:
            pass
" "$cfg_path" "$root_path" 2>/dev/null)
        if [ -n "$resolved" ]; then
            default_dir="$resolved"
        fi
    fi
    echo "$default_dir"
}

DEFAULT_OUTPUT=$(resolve_default_output "$CONFIG_PATH" "$PROJECT_ROOT")

if [ -z "$OUTPUT_DIR" ]; then
    OUTPUT_DIR="$DEFAULT_OUTPUT"
fi

# Resolve relative paths against project root
if [[ "${OUTPUT_DIR}" != /* ]]; then
    OUTPUT_DIR="${PROJECT_ROOT}/${OUTPUT_DIR}"
fi

# ── List Mode ─────────────────────────────────────────────────────────────────
if [ "$LIST" = true ]; then
    echo ""
    echo "VLM model keys:"
    echo "  ------------------------------------------------------------"
    printf "  %-20s %s\n" "Key" "HuggingFace Model ID"
    echo "  ------------------------------------------------------------"
    
    vlm_count=0
    
    for i in "${!ALL_KEYS[@]}"; do
        key="${ALL_KEYS[$i]}"
        hf_id="${ALL_IDS[$i]}"
        
        printf "  %-20s %s\n" "$key" "$hf_id"
        vlm_count=$((vlm_count + 1))
    done
    echo "  ------------------------------------------------------------"
    echo "  Total: $vlm_count VLM models"
    echo ""
    echo "  Default output directory: $DEFAULT_OUTPUT"
    echo ""
    exit 0
fi

# ── Download Execution ────────────────────────────────────────────────────────
# Determine which models to download
TO_DOWNLOAD_KEYS=()
TO_DOWNLOAD_IDS=()

if [ ${#MODELS[@]} -gt 0 ]; then
    # Verify each requested model key
    for req_key in "${MODELS[@]}"; do
        found=false
        for i in "${!ALL_KEYS[@]}"; do
            if [ "${ALL_KEYS[$i]}" = "$req_key" ]; then
                TO_DOWNLOAD_KEYS+=("$req_key")
                TO_DOWNLOAD_IDS+=("${ALL_IDS[$i]}")
                found=true
                break
            fi
        done
        if [ "$found" = false ]; then
            echo -e "\e[31m[ERROR]\e[0m Unknown model key: $req_key"
            echo "Available keys: ${ALL_KEYS[*]}"
            exit 1
        fi
    done
else
    # Download all
    TO_DOWNLOAD_KEYS=("${ALL_KEYS[@]}")
    TO_DOWNLOAD_IDS=("${ALL_IDS[@]}")
fi

echo "============================================================"
echo "  Downloading ${#TO_DOWNLOAD_KEYS[@]} model(s) to ${OUTPUT_DIR}"
echo "============================================================"
echo ""

SUCCEEDED=()
FAILED=()

for i in "${!TO_DOWNLOAD_KEYS[@]}"; do
    key="${TO_DOWNLOAD_KEYS[$i]}"
    hf_id="${TO_DOWNLOAD_IDS[$i]}"
    local_dir="$OUTPUT_DIR/$key"
    
    # Check if already downloaded (skip if resume is true)
    if [ "$RESUME" = true ] && [ -d "$local_dir" ] && [ "$(ls -A "$local_dir" 2>/dev/null)" ]; then
        echo "------------------------------------------------------------"
        echo "Checking '$key' ($hf_id) -> $local_dir"
        echo "  [INFO] Already exists and not empty. Skipping download."
        echo "------------------------------------------------------------"
        echo ""
        SUCCEEDED+=("$key")
        continue
    fi
    
    # Check if hf CLI or huggingface-cli is available (only when we actually need to download)
    if ! command -v hf &> /dev/null && ! command -v huggingface-cli &> /dev/null; then
        echo -e "\e[31m[ERROR]\e[0m Neither 'hf' nor 'huggingface-cli' was found."
        echo "Please install the Hugging Face Hub CLI:"
        echo "  pip install \"huggingface_hub[cli]\""
        exit 1
    fi

    # Determine HF command
    HF_CMD="hf"
    if ! command -v hf &> /dev/null && command -v huggingface-cli &> /dev/null; then
        HF_CMD="huggingface-cli"
    fi
    
    echo "------------------------------------------------------------"
    echo "Downloading '$key' ($hf_id) -> $local_dir"
    echo "------------------------------------------------------------"
    
    # If no-resume and local directory exists, remove it
    if [ "$RESUME" = false ] && [ -d "$local_dir" ]; then
        echo "  [INFO] --no-resume specified. Clearing existing directory: $local_dir"
        rm -rf "$local_dir"
    fi
    
    mkdir -p "$local_dir"
    
    # Call HF command
    if "$HF_CMD" download "$hf_id" --local-dir "$local_dir"; then
        echo -e "  \e[32mOK\e[0m  '$key' downloaded successfully"
        SUCCEEDED+=("$key")
    else
        echo -e "  \e[31mFAIL\e[0m  Failed to download '$key'"
        FAILED+=("$key")
    fi
    echo ""
done

# Print Summary
echo "============================================================"
echo "Download summary: ${#SUCCEEDED[@]} succeeded, ${#FAILED[@]} failed"
if [ ${#SUCCEEDED[@]} -gt 0 ]; then
    echo -e "  \e[32mOK\e[0m    $(echo "${SUCCEEDED[@]}" | tr ' ' ',')"
fi
if [ ${#FAILED[@]} -gt 0 ]; then
    echo -e "  \e[31mFAIL\e[0m  $(echo "${FAILED[@]}" | tr ' ' ',')"
fi
echo "Weights stored in: $OUTPUT_DIR"
echo "============================================================"
echo ""

if [ ${#FAILED[@]} -gt 0 ]; then
    exit 1
else
    exit 0
fi
