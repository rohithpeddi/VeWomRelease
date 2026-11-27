#!/usr/bin/env python3
"""
Download a sentence-embedding model into the WEIGHTS folder.

Fetches a Hugging Face embedding model into ``<model_dir>/<key>`` so the
metrics script (``scripts/evaluate_textual_anticipation.py``) can load it
fully offline on a GPU compute node — download on a node with internet access before running offline on compute nodes.

The local folder name is the static ``--key`` (default derived from the repo
id), matching the project's "VLM folder = key" convention, so
``--st-model <model_dir>/<key>`` is stable regardless of the HF repo id.

Default model: **Qwen/Qwen3-Embedding-4B** — a 2025 top-of-MTEB embedding
model, Apache-2.0 (not gated), instruction-aware, and loadable straight
through sentence-transformers.  Swap with ``--repo-id`` for a smaller/larger
one (e.g. ``Qwen/Qwen3-Embedding-0.6B`` for speed, ``-8B`` for max quality,
or ``mixedbread-ai/mxbai-embed-large-v1`` for a lightweight BERT encoder).

Example usage::

    python scripts/download_embedding_model.py \
        --model-dir /path/to/weights

    # smaller / different model
    python scripts/download_embedding_model.py \
        --model-dir /home/.../WEIGHTS --repo-id Qwen/Qwen3-Embedding-0.6B

Verifies the download loads under sentence-transformers when available
(``--no-verify`` to skip, e.g. if ST isn't installed in this env yet).
"""

import argparse
import os
import sys
from pathlib import Path

DEFAULT_REPO = "Qwen/Qwen3-Embedding-4B"
# Files never needed for inference — skip to save time/space.
IGNORE_PATTERNS = ["*.pt", "*.pth", "*.onnx", "onnx/*", "*.bin.index.json.bak"]


def _default_key(repo_id: str) -> str:
    """Static local folder name derived from the repo id (lowercased leaf)."""
    return repo_id.split("/")[-1].lower()


def main():
    p = argparse.ArgumentParser(
        description="Download a sentence-embedding model into WEIGHTS/<key>.")
    p.add_argument("--model-dir", required=True,
                   help="WEIGHTS root (models land in <model-dir>/<key>).")
    p.add_argument("--repo-id", default=DEFAULT_REPO,
                   help=f"HF repo id (default: {DEFAULT_REPO}).")
    p.add_argument("--key", default=None,
                   help="Local folder name under model-dir "
                        "(default: lowercased repo leaf).")
    p.add_argument("--revision", default=None, help="Optional git revision/tag.")
    p.add_argument("--no-verify", action="store_true",
                   help="Skip the sentence-transformers load check.")
    args = p.parse_args()

    key = args.key or _default_key(args.repo_id)
    dest = Path(args.model_dir) / key
    dest.mkdir(parents=True, exist_ok=True)

    print(f"\n{'=' * 60}")
    print("  Embedding model download")
    print(f"{'=' * 60}")
    print(f"  Repo id     : {args.repo_id}")
    print(f"  Revision    : {args.revision or 'main'}")
    print(f"  Local key   : {key}")
    print(f"  Destination : {dest}")
    print(f"  Proxy       : {os.environ.get('https_proxy', '(none)')}")
    print(f"{'=' * 60}\n")

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("ERROR: huggingface_hub not installed in this env.")
        sys.exit(1)

    path = snapshot_download(
        repo_id=args.repo_id,
        revision=args.revision,
        local_dir=str(dest),
        ignore_patterns=IGNORE_PATTERNS,
        max_workers=8,
    )
    print(f"\nDownloaded to: {path}")

    total = sum(f.stat().st_size for f in dest.rglob("*") if f.is_file())
    print(f"On-disk size : {total / 1e9:.2f} GB")

    if args.no_verify:
        print("\nSkipping load verification (--no-verify).")
        print(f"\nUse with:  --st-model {dest}")
        return

    print("\nVerifying the model loads under sentence-transformers…")
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        print("NOTE: sentence-transformers not in this env — skipping load "
              "check. Install it in the env that runs the metrics, then load "
              f"--st-model {dest}.")
        return

    try:
        model = SentenceTransformer(str(dest), trust_remote_code=True,
                                    model_kwargs={"torch_dtype": "auto"},
                                    device="cpu")
        v = model.encode(["a glass falls and shatters",
                          "the cup drops and breaks"],
                         normalize_embeddings=True, convert_to_numpy=True)
        sim = float(v[0] @ v[1])
        print(f"  OK — embedding dim {v.shape[1]}, sample cosine {sim:.3f}")
        print(f"\nReady.  Use with:  --st-model {dest}")
    except Exception as exc:  # pragma: no cover
        print(f"  Load check failed (download is fine, loader/env issue): {exc}")
        print(f"  You can still point --st-model at {dest}.")


if __name__ == "__main__":
    main()
