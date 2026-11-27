"""
Event Taxonomy — Closed-set vocabularies for anticipation labels.

Provides canonical verb, state-change, and object-category lists used
for classification metrics and structured evaluation.

These taxonomies are derived from:
- CaptainCook step annotation verbs and objects
- OOPS failure-mode categories
- Ego4D object state-change classes
"""

from __future__ import annotations

from typing import Dict, FrozenSet, List, Set

# ──────────────────────────────────────────────────────────────────────
# State Change Types
# ──────────────────────────────────────────────────────────────────────
#
# Hierarchical: "category/subcategory"
# Used for Level 1 (StateChangeLabel.state_change_type) classification.

STATE_CHANGE_TYPES: List[str] = [
    # Deformation
    "deform/separate",       # cut, slice, tear, break apart
    "deform/compress",       # press, squeeze, flatten
    "deform/stretch",        # pull, elongate
    "deform/fold",           # fold, bend, crumple
    # Combination
    "combine/mix",           # stir, blend, combine
    "combine/attach",        # glue, tape, join
    "combine/stack",         # pile, layer
    # Phase change
    "phase_change/melt",     # solid → liquid
    "phase_change/solidify", # liquid → solid (freeze, set)
    "phase_change/boil",     # liquid → gas
    "phase_change/dissolve", # solid → dissolved
    # Transfer
    "transfer/pour",         # liquid transfer
    "transfer/place",        # object repositioning
    "transfer/spill",        # unintended transfer
    "transfer/insert",       # put inside container
    "transfer/remove",       # take out of container
    # Surface change
    "surface/coat",          # spray, paint, spread on
    "surface/peel",          # remove outer layer
    "surface/mark",          # write, draw, scratch
    # Structural
    "structural/open",       # open lid, door, package
    "structural/close",      # close, seal, cover
    "structural/break",      # shatter, crack, snap
    "structural/assemble",   # put together components
    "structural/disassemble",  # take apart
    # Thermal
    "thermal/heat",          # cook, warm, microwave
    "thermal/cool",          # refrigerate, cool down
    "thermal/ignite",        # light, burn
    # State
    "state/activate",        # turn on, start
    "state/deactivate",      # turn off, stop
    # Other
    "other",                 # uncategorized state change
]

STATE_CHANGE_CATEGORIES: List[str] = sorted(set(
    sc.split("/")[0] for sc in STATE_CHANGE_TYPES if "/" in sc
))


# ──────────────────────────────────────────────────────────────────────
# Verb Taxonomy
# ──────────────────────────────────────────────────────────────────────
#
# Used for Level 2 (ActionLabel.verb) classification.
# Covers common egocentric action verbs from cooking, assembly,
# and everyday activities.

VERB_TAXONOMY: List[str] = [
    # Cutting / separation
    "cut", "slice", "chop", "dice", "mince", "peel", "trim",
    "tear", "rip", "split", "separate",
    # Pouring / transfer
    "pour", "drizzle", "sprinkle", "dump", "scoop", "ladle",
    "squeeze", "drip",
    # Breaking
    "break", "crack", "snap", "crush", "smash", "shatter",
    # Mixing / combining
    "mix", "stir", "whisk", "blend", "fold_in", "toss",
    "combine", "knead",
    # Placement / movement
    "place", "put", "set", "move", "slide", "push", "pull",
    "lift", "lower", "drop", "throw", "toss",
    # Grasping
    "pick_up", "grab", "hold", "release", "let_go",
    # Opening / closing
    "open", "close", "seal", "unwrap", "unscrew", "twist",
    # Cooking
    "cook", "fry", "bake", "boil", "microwave", "grill",
    "roast", "sauté", "simmer",
    # Surface actions
    "spread", "coat", "spray", "wipe", "scrub", "scrape",
    # Assembly
    "assemble", "attach", "connect", "insert", "remove",
    "screw", "unscrew", "snap_together",
    # Turning / rotating
    "turn", "rotate", "flip", "spin", "twist",
    # Pressing
    "press", "squeeze", "pinch", "tap", "hammer",
    # Other
    "measure", "weigh", "taste", "smell", "inspect",
    "wait", "other",
]


# ──────────────────────────────────────────────────────────────────────
# Object Categories
# ──────────────────────────────────────────────────────────────────────
#
# High-level object categories for robustness split analysis.
# Individual objects are free-form strings; these categories are
# used for grouping in per-class metrics.

OBJECT_CATEGORIES: Dict[str, List[str]] = {
    "food_raw": [
        "egg", "vegetable", "fruit", "meat", "fish", "bread",
        "cheese", "butter", "flour", "sugar", "salt", "spice",
        "herb", "grain", "pasta", "rice", "noodle",
    ],
    "food_prepared": [
        "dough", "batter", "sauce", "soup", "salad", "sandwich",
        "mixture", "filling",
    ],
    "liquid": [
        "water", "oil", "milk", "juice", "broth", "vinegar",
        "cream", "coffee", "tea",
    ],
    "container": [
        "bowl", "cup", "mug", "pot", "pan", "plate", "tray",
        "jar", "bottle", "can", "box", "bag", "wrapper",
        "ramekin", "baking_sheet",
    ],
    "tool": [
        "knife", "spoon", "fork", "spatula", "whisk", "tongs",
        "peeler", "grater", "ladle", "rolling_pin", "scissors",
        "screwdriver", "wrench", "hammer", "pliers",
    ],
    "appliance": [
        "oven", "microwave", "stove", "blender", "mixer",
        "toaster", "refrigerator",
    ],
    "surface": [
        "counter", "table", "cutting_board", "mat", "shelf",
    ],
    "hardware": [
        "screw", "bolt", "nut", "nail", "bracket", "hinge",
        "wire", "cable", "pipe",
    ],
    "other": [],
}


def categorize_object(object_name: str) -> str:
    """Map an object name to its category.

    Parameters
    ----------
    object_name : str
        Free-form object name (lowercase).

    Returns
    -------
    str
        Category key from ``OBJECT_CATEGORIES``, or ``"other"``.
    """
    name = object_name.lower().strip()
    for category, members in OBJECT_CATEGORIES.items():
        if name in members:
            return category
        # Partial match: check if any member is a substring
        for member in members:
            if member in name or name in member:
                return category
    return "other"


def get_state_change_category(state_change_type: str) -> str:
    """Extract the top-level category from a state change type.

    Parameters
    ----------
    state_change_type : str
        Full type string (e.g., "deform/separate").

    Returns
    -------
    str
        Category (e.g., "deform"), or the input itself if no "/" present.
    """
    if "/" in state_change_type:
        return state_change_type.split("/")[0]
    return state_change_type


def normalize_verb(verb: str) -> str:
    """Normalize a verb to its canonical form from the taxonomy.

    Handles common aliases and lemmatization.

    Parameters
    ----------
    verb : str
        Input verb string.

    Returns
    -------
    str
        Canonical verb from ``VERB_TAXONOMY``, or the input lowered.
    """
    _ALIASES = {
        "cutting": "cut", "slicing": "slice", "chopping": "chop",
        "pouring": "pour", "breaking": "break", "cracking": "crack",
        "mixing": "mix", "stirring": "stir", "placing": "place",
        "opening": "open", "closing": "close", "cooking": "cook",
        "peeling": "peel", "spreading": "spread",
        "picks_up": "pick_up", "puts": "put", "puts_down": "put",
        "grabs": "grab", "holds": "hold", "drops": "drop",
        "turns": "turn", "flips": "flip",
    }
    v = verb.lower().strip()
    if v in _ALIASES:
        return _ALIASES[v]
    if v in VERB_TAXONOMY:
        return v
    return v
