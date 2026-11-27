"""
Prompt loading + rendering for the detection + anticipation pipelines.

Prompts live under ``configs/prompts/`` and are loaded through the shared
``configs.prompts.load_prompt_config`` loader:

    detection/<file>.yaml      Early Detection stage prompts (s1/s2/s3)
    anticipation/<file>.yaml   Anticipation level prompts (level1/2/3)
    anticipation/zeroshot/anticipation.yaml   three-phase zero-shot rollout
    anticipation/zeroshot/detection.yaml      zero-shot detection baseline

Placeholders use :class:`string.Template` (``$name``) so the JSON examples
embedded in the prompts need no brace-escaping.

Usage::

    from anticipation.common import prompts as P

    tmpl = P.detection_prompt("stage2_detection", "p2c_cot")
    text = P.render(tmpl, environment="kitchen", rules_text=rules)

    plan = P.level_prompt("level1_event", "plan")
    sys_p, user_t = P.zeroshot_event_prompts()
"""

from __future__ import annotations

from string import Template
from typing import Any, Dict, Tuple

from configs.prompts import load_prompt_config


def render(template: str, **values: Any) -> str:
    """Substitute ``$name`` placeholders, leaving unknown ones intact."""
    return Template(template).safe_substitute(**values)


def _get(config_path: str, key: str) -> str:
    cfg = load_prompt_config(config_path)
    if key not in cfg:
        raise KeyError(
            f"Prompt key '{key}' not found in {config_path}.yaml "
            f"(have: {list(cfg)})"
        )
    return cfg[key]


def detection_prompt(stage_file: str, key: str) -> str:
    """Return a raw prompt from ``detection/<stage_file>.yaml``.

    ``stage_file`` is e.g. ``"stage1_planning"``, ``"stage2_detection"``,
    ``"stage3_reflection"``; ``key`` is a top-level key within that YAML.
    """
    return _get(f"detection/{stage_file}", key)


def level_prompt(level_file: str, key: str) -> str:
    """Return a raw prompt from ``anticipation/<level_file>.yaml``.

    ``level_file`` is e.g. ``"level1_event"``, ``"level2_interaction"``,
    ``"level3_scenegraph"``; ``key`` is e.g. ``"plan"``, ``"estimate"``,
    ``"verify"``, ``"critique"``, ``"prior_block"``, ``"context_header"``.
    """
    return _get(f"anticipation/{level_file}", key)


def anticipation_prompt(file: str, key: str) -> str:
    """Return a raw prompt from a non-level ``anticipation/<file>.yaml``
    (e.g. ``"tool_detail"``)."""
    return _get(f"anticipation/{file}", key)


_TOOL_GUIDE = None  # lazy-loaded cache


def tool_guide() -> str:
    """The perception-tool usage guide (the tool "skill").

    One shared guidance block describing every precomputed perception tool,
    its summarized output shape, and how to weigh the evidence.  Injected
    wherever tool evidence appears: detection stage-3 reflection and the
    anticipation level context headers.
    """
    global _TOOL_GUIDE
    if _TOOL_GUIDE is None:
        _TOOL_GUIDE = load_prompt_config("anticipation/tool_guide").get(
            "tool_guide", ""
        )
    return _TOOL_GUIDE


def zeroshot_detection_prompts() -> Tuple[str, str]:
    """Return ``(system_prompt, user_prompt_template)`` for detection-only zero-shot.

    Used by ``run_early_detection.py --mode zero_shot``.  Asks for
    ``mishap`` only.
    """
    cfg = load_prompt_config("anticipation/zeroshot/detection")
    return cfg.get("system", ""), cfg.get("user", "")


# ── Zero-shot anticipation (3-phase temporal rollout) ────────────────

_ZS_ANT_CFG = None  # lazy-loaded cache


def _zs_ant_cfg() -> Dict[str, str]:
    global _ZS_ANT_CFG
    if _ZS_ANT_CFG is None:
        _ZS_ANT_CFG = load_prompt_config("anticipation/zeroshot/anticipation")
    return _ZS_ANT_CFG


def zeroshot_event_prompts() -> Tuple[str, str]:
    """Return ``(system, user_event)`` for the event-prediction phase."""
    cfg = _zs_ant_cfg()
    return cfg.get("system", ""), cfg.get("user_event", "")


def zeroshot_interaction_rollout_prompt() -> Tuple[str, str]:
    """Return ``(system, user_interaction_rollout)`` for one interaction timestep."""
    cfg = _zs_ant_cfg()
    return cfg.get("system", ""), cfg.get("user_interaction_rollout", "")


def zeroshot_scene_graph_rollout_prompt() -> Tuple[str, str]:
    """Return ``(system, user_scene_graph_rollout)`` for one scene-graph timestep."""
    cfg = _zs_ant_cfg()
    return cfg.get("system", ""), cfg.get("user_scene_graph_rollout", "")


def zeroshot_anticipation_prompts() -> Tuple[str, str]:
    """**Deprecated** — use the phase-specific loaders instead.

    Kept for backward compatibility; returns ``(system, user_event)`` which
    is the first phase only.
    """
    return zeroshot_event_prompts()


# ── Zero-shot single-pass anticipation ───────────────────────────────

def single_pass_prompts() -> Tuple[str, str, str]:
    """Return ``(system, user, user_continue)`` for the single-pass mode.

    Used by ``run_anticipation.py --mode zero_shot``
    (anticipation/common/singlepass_pipeline.py): one prompt asks for the
    complete prediction; ``user_continue`` resumes the rollout for the next
    timestamp window when it exceeds the generation budget.
    """
    cfg = load_prompt_config("anticipation/zeroshot/single_pass")
    return cfg.get("system", ""), cfg.get("user", ""), cfg.get("user_continue", "")
