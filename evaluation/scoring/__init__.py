"""
Scoring — comparative scoring of generated continuations vs original videos.

Consumes the per-video tool caches produced by ``evaluation.run_tools``
(19-step perception pipeline) and produces per-axis, per-video and
aggregate scores along nine axes:

=====  ==============================================  ==========
Axis   Name                                            Headline
=====  ==============================================  ==========
A      Intrinsic quality (VBench, reference-free)      Plausibility
B      Semantic fidelity (CLIP / captions, paired)     Fidelity
C      Entity fidelity (objects, paired)               Fidelity
D      Dynamics fidelity (motion / camera, paired)     Fidelity
E      Relational & event fidelity (paired)            Fidelity
F      Text-conditioning faithfulness (prompts)        Diagnostic
G      Core-knowledge physics (skills, ref-free)       Plausibility
H      Relational logic — RCC-8 (internal + paired)    Both
I      Paired logical agreement (skills, paired)       Fidelity
=====  ==============================================  ==========

Entry points:

- ``evaluation.run_scoring``            — score one (original, generated) cache pair set.
- ``evaluation.run_setting_comparison`` — paired stats across generation settings
  (e.g. zero_shot vs textual_anticipation).

See ``setup/METRICS.md`` for the full metric definitions and
``setup/RUN_METRICS.md`` for run instructions.
"""

from evaluation.scoring.context import VideoPairContext
from evaluation.scoring.aggregate import score_video_pair, load_weights

__all__ = ["VideoPairContext", "score_video_pair", "load_weights"]
