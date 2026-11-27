"""training.physics — detect, localise and explain physical inconsistencies in generated video.

Implements ``setup/MLLM_FT_PHYSICS.md`` (design r0.5).  The objective is an MLLM that finds
*visually supported* physical inconsistencies, tells them apart from plausible or ambiguous
events, explains them from the frames, and generalises across scenes and generators.

Modules
-------
contracts  the event record, the task schemas and the parser; a parser violation is INVALID
rows       one row of supervision, and the only definition of its shape
matching   temporal matching, used by the reward AND the metrics so the two cannot drift
rewards    the bounded reward of section 5.2, term by term
prompts    the versioned, hashed, blind prompt
sft        stage 1 (imports torch lazily)
grpo       stage 2, conditional on a documented SFT failure (imports torch lazily)

Only ``sft`` and ``grpo`` need a GPU; everything else runs in the tests and the data build.
"""

from training.physics.contracts import (  # noqa: F401
    CATEGORIES, Alternative, EntityRef, Event, Explanation, Parsed, canonical_dump,
    contract_version, load_contract, parse,
)
from training.physics.rows import Row  # noqa: F401

__all__ = ["CATEGORIES", "Alternative", "EntityRef", "Event", "Explanation", "Parsed", "Row",
           "canonical_dump", "contract_version", "load_contract", "parse"]
