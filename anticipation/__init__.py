# =============================================================================
# anticipation — PNR-Conditioned Early Detection + Future Anticipation Benchmark
# =============================================================================
#
# Two pipelines over a shared per-video ThinkingCache:
#
#   detection/  — Early Detection (Part 1): s1-s3 → mishap detection
#                 (see setup/EARLY_DETECTION.md)
#   forecast/   — Anticipation (Part 2): hierarchical event → interaction →
#                 scene_graph, each a Plan/Observe/Reflect loop
#                 (see setup/ANTICIPATION.md)
#   common/     — shared infra: vlm_runner, frames, confidence, cache (the
#                 ThinkingCache), tools_io, prompts, dataset_iter, driver, schema
#   config      — AnticipationConfig: detection + forecast + cache + confidence
#
# Entry points (in scripts/):
#   python scripts/run_early_detection.py --config configs/anticipation/config_pragya.yaml
#   python scripts/run_anticipation.py    --config configs/anticipation/config_pragya.yaml
# =============================================================================
