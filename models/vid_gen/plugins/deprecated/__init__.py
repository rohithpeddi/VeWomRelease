"""Deprecated inference plugins.

Plugins moved here are out of the active set but kept importable so old
configs, variant specs and tests keep working.

- ``freelong`` — deprecated 2026-07-20. Disabled since 2026-07-15
  (visible quality regression at +25% cost in generation-testing
  iteration 1); a 2026-07-16 review found its local branch runs without
  RoPE (positional-argument bug — see
  setup/GENERATION_PLUGINS.md § FreeLong). Fix the argument handling and
  re-benchmark before moving it back.

FreeLOC and LVSA were retired earlier (2026-07-20, reduced-resolution
only — see setup/OLD_GENERATION_PLUGINS.md) but remain in the parent
package for now.
"""
