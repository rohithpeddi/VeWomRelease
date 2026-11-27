#!/usr/bin/env python3
"""
Setting 1 — Event-Text Conditioned Generation.

Takes the FINAL EVENT PREDICTION text from the anticipation pipeline
(``GlobalPrediction.event_prediction.event``, optionally prefixed with the
mishap description) and uses it directly as the textual conditioning for
Wan-VACE future-frame generation.  A single prompt covers the whole
continuation; chunking happens only to satisfy the model's 81-frame limit.

Thin wrapper around ``run_generation_anticipation_guided.py`` with
``conditioning=event_text`` pinned; all other flags are shared — see that
script (or ``--help``) for the full list.

Usage::

    python scripts/run_generation_event_text.py \
        configs/generation/generation_anticipation_guided.yaml \
        --datasets captaincook --num-segments 2 \
        --variants baseline,all
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.run_generation_anticipation_guided import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(forced_conditioning="event_text"))
