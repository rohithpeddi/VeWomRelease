#!/usr/bin/env python3
"""
Setting 3 — Scene-Graph Narrated Chunked Generation.

Combines the INTERACTION ANTICIPATIONS with the SCENE GRAPH ANTICIPATIONS
(``GlobalPrediction.scene_graph_anticipation.frames`` — per-timestamp nodes,
subject/predicate/object edges, and edge deltas) to build a richer textual
narration for each generation chunk: on top of the interaction sentence,
every chunk's prompt lists the visible objects, the relations that appear or
disappear during the chunk (from ``edge_deltas``), and the relational state
the scene should reach by the chunk's end.

Thin wrapper around ``run_generation_anticipation_guided.py`` with
``conditioning=sg_chunked`` pinned; all other flags are shared.

Usage::

    python scripts/run_generation_sg_chunked.py \
        configs/generation/generation_anticipation_guided.yaml \
        --chunk-policy interaction \
        --variants baseline,tedio+bachvid,all
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.run_generation_anticipation_guided import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(forced_conditioning="sg_chunked"))
