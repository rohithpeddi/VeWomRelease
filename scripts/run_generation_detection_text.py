#!/usr/bin/env python3
"""
Detection setting — Mishap-Text Conditioned Generation.

Takes the Early-Detection pipeline's ``GlobalPrediction.mishap`` sub-object
and uses it as the ONLY textual conditioning for Wan-VACE future-frame
generation: "the action goes wrong: <mishap_description>" when the model
committed to a failure, otherwise an uneventful-completion clause. No
anticipation levels (event / interaction / scene-graph) are included, so
this arm isolates what detection text alone buys the generator.

A single prompt covers the whole continuation; chunking happens only to
satisfy the model's 81-frame limit.

If detection predictions live in their own tree (compile_closed_prompts
layout: ``<root>/detection/{agent,zero_shot}/<model>/<dataset>``), point
``--predictions-root`` at ``<root>/detection``.

Thin wrapper around ``run_generation_anticipation_guided.py`` with
``conditioning=detection_text`` pinned; all other flags are shared — see
that script (or ``--help``) for the full list.

Usage::

    python scripts/run_generation_detection_text.py \
        configs/generation/generation_anticipation_guided.yaml \
        --datasets captaincook --num-segments 2 \
        --variants baseline,all
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.run_generation_anticipation_guided import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(forced_conditioning="detection_text"))
