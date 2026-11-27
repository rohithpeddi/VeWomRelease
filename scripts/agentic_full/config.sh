# Paths and knobs for the full frozen-agenda run on the cluster. Sourced by every script in this folder.
# Override any of them in the environment before sourcing (e.g. RUN=$HOME/OUTPUTS/agentic_full_val).

H=$HOME
export CODE=${CODE:-$H/CODE/agentic_snapshot9/VideoWorldModelsOOD}   # frozen code snapshot (never edit a live one)
export RUN=${RUN:-$H/OUTPUTS/agentic_full}                           # everything this run writes
export V=$H/OUTPUTS/VideoWorldOOD
export C=$V/VideoWorldOODCache                                       # originals + anchors + open-cell caches
export G=$H/OUTPUTS/VideoGeneration                                  # Cosmos3 generations
export SEGS=$H/DATASETS/VideoWorldOOD/segments                       # original segment mp4s
export FRAMES=$H/DATASETS/VideoWorldOOD/frames
export MODEL_DIR=${MODEL_DIR:-$H/WEIGHTS/qwen38_27b}
export SERVED=qwen38_27b
export CONDA_SH=/apps/anaconda3/2025.06/etc/profile.d/conda.sh
export ENV_EVAL=${ENV_EVAL:-vewom_eval}                              # evaluator, transformers 5.14, vLLM 0.25.1

# vLLM server per GPU. 32k context: the Planner prompt (manifests + inventory) plus its 6,144-token
# answer must fit; Qwen3.8-27B in bf16 leaves ~18 GB of KV cache at 0.90 on an A100-80GB.
export MAX_MODEL_LEN=${MAX_MODEL_LEN:-32768}
export MAX_NUM_SEQS=${MAX_NUM_SEQS:-32}
export GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.90}
# runner processes per server: each spends roughly half of a candidate on CPU work (cache loading,
# frame grids, checks), so ~12 keep 6-8 requests in flight per GPU
export WORKERS_PER_GPU=${WORKERS_PER_GPU:-12}
export OMP_PER_WORKER=${OMP_PER_WORKER:-1}

# calibration = the Cosmos3 24 fps anchors, exactly as the r4.1 pilot used them
# (~/tmp/agentic5/cal/<ds>/ceiling links into $C/anchors/ceiling/<ds>)
export ANCHOR_CACHE=$C/anchors
export ANCHOR_VIDEOS=$V/anchors

activate_eval () {
    # shellcheck disable=SC1090
    source "$CONDA_SH" || { echo "FATAL: no $CONDA_SH"; return 1; }
    conda activate "$ENV_EVAL" || { echo "FATAL: conda activate $ENV_EVAL failed"; return 1; }
    export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}
    export VEWOM_ENV=evaluation CUDA_HOME=/usr/local/cuda-13.0 PATH=/usr/local/cuda-13.0/bin:$PATH
    export PYTHONPATH=$CODE PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
}

dsdir_closed () { case "$1" in oops) echo OOPS;; captaincook) echo CaptainCook;; *) echo "$1";; esac; }
