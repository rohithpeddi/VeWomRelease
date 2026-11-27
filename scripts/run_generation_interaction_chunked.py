#!/usr/bin/env python3
"""
Setting 2 — Interaction-Anticipation Chunked Generation.

Uses the INTERACTION ANTICIPATIONS (``GlobalPrediction
.interaction_anticipation.frames`` — timestamped verb / primary_object /
tool_object / destination / final_state tuples) to break the future
generation into chunks: each chunk gets its own narrated prompt built from
the interactions whose ``timestamp_sec`` falls inside the chunk's post-PNR
window, and (with ``--chunk-policy interaction``) the chunk boundaries are
placed at interaction phase changes, snapped to latent-frame-aligned
frame counts.

Interaction clauses are also emitted as IntentAlign ``events`` so the
``intent_align`` plugin (when enabled in a variant) can align cross-attention
to the anticipated actions.

Thin wrapper around ``run_generation_anticipation_guided.py`` with
``conditioning=interaction_chunked`` pinned; all other flags are shared.

Usage::

    python scripts/run_generation_interaction_chunked.py \
        configs/generation/generation_anticipation_guided.yaml \
        --chunk-policy interaction \
        --variants baseline,tedio+bachvid,all
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.run_generation_anticipation_guided import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(forced_conditioning="interaction_chunked"))
