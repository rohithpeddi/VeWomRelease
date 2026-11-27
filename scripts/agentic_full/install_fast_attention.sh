#!/usr/bin/env bash
# Fast kernels for the Qwen3.5/3.6-family linear-attention layers in the TRANSFORMERS path
# (the run17 logs: "The fast path is not available ... Falling back to torch implementation").
# Only the --model-backend hf path uses them; the vLLM server ships its own kernels, so the full
# run does not depend on this. Installed with --no-deps so torch / triton / vLLM stay untouched.
#
#   bash install_fast_attention.sh download   # LOGIN node, after authenticating the cluster proxy
#                                             # (lynx; see the cluster notes). Light: pip download only.
#   bash install_fast_attention.sh install    # COMPUTE node (qsub -I ... ngpus=1): builds causal-conv1d
#                                             # with nvcc (minutes of CPU), never on a login node
#   bash install_fast_attention.sh check      # anywhere: what transformers sees
set -uo pipefail
source "$(dirname "$(readlink -f "$0")")/config.sh"
WHEELS=$HOME/tmp/fastattn_wheels
CMD=${1:?download|install|check}
activate_eval || exit 1

check () {
    python - <<'EOF'
import importlib
for mod in ("fla", "causal_conv1d"):
    try:
        m = importlib.import_module(mod)
        print(f"{mod:14s} {getattr(m, '__version__', 'installed')}")
    except Exception as e:  # noqa: BLE001
        print(f"{mod:14s} MISSING ({type(e).__name__}: {e})")
try:
    from transformers.utils import import_utils as iu
    for f in ("is_flash_linear_attention_available", "is_causal_conv1d_available"):
        fn = getattr(iu, f, None)
        print(f"{f:40s} {fn() if fn else 'n/a in this transformers'}")
except Exception as e:  # noqa: BLE001
    print("transformers check failed:", e)
EOF
}

case "$CMD" in
download)
    case "$(hostname)" in login*) ;; *) echo "run 'download' on a login node (only they reach the proxy)"; exit 1;; esac
    [ -n "${https_proxy:-}${HTTPS_PROXY:-}" ] || echo "WARNING: no https_proxy set; authenticate the cluster proxy first"
    mkdir -p "$WHEELS"
    pip download --no-deps --dest "$WHEELS" flash-linear-attention fla-core causal-conv1d
    ls -la "$WHEELS"
    ;;
install)
    case "$(hostname)" in login*) echo "REFUSING: 'install' compiles CUDA code; run it inside a compute job"; exit 1;; esac
    [ -d "$WHEELS" ] || { echo "run 'download' first"; exit 1; }
    pip install --no-deps --no-index --find-links "$WHEELS" fla-core flash-linear-attention || exit 1
    CAUSAL_CONV1D_FORCE_BUILD=TRUE MAX_JOBS=${MAX_JOBS:-8} \
        pip install --no-deps --no-build-isolation --no-index --find-links "$WHEELS" causal-conv1d \
        || echo "causal-conv1d build FAILED (torch $(python -c 'import torch;print(torch.__version__, torch.version.cuda)')); fla alone still covers the attention kernels"
    check
    ;;
check) check ;;
*) echo "usage: $0 download|install|check"; exit 2 ;;
esac
