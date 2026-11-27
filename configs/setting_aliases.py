"""Central alias map for renamed conditioning arms / prompt styles.

The plugins-only control arm (and the V2V prompt style it uses) was renamed
from ``cinematic`` to ``baseline``.  Outputs written before the rename -- the
generation trees on the cluster and on Box, score reports, BT dumps -- still
carry the old name, e.g. ``.../paper_ablation/cinematic/<variant>/1/oops/``,
``"setting": "cinematic__FULL"`` or ``scores_oops_guided_cinematic.json``.

Everything that PARSES or RESOLVES a setting / arm / prompt-style name or a
result filename goes through this module, so old files and old CLI values keep
working and are normalised to the new name:

* :func:`normalize_setting` -- rewrite an identifier or label
  (``"cinematic"`` -> ``"baseline"``, ``"cinematic__FULL"`` ->
  ``"baseline__FULL"``, ``"state_cinematic"`` -> ``"state_baseline"``).
* :func:`resolve_legacy_path` -- given a path spelled with the NEW name, return
  the on-disk path, falling back to the old spelling when only that exists.

Only lower-case identifier tokens are rewritten; English prose such as
"cinematic lighting" inside prompt text sent to a video model is never routed
through here and is intentionally left unchanged.
"""

from __future__ import annotations

import itertools
import os
import re
from typing import Any, Iterable, Iterator, List

# old name -> new name.  The single source of truth for the rename.
SETTING_ALIASES = {"cinematic": "baseline"}

# new name -> old name (used to find pre-rename files on disk).
LEGACY_SETTING_NAMES = {new: old for old, new in SETTING_ALIASES.items()}

# A token is bounded by anything that is not a letter or digit, so ``_``,
# ``-``, ``/``, ``.``, ``|`` and ``~`` all separate tokens:
# "cinematic__FULL", "state_cinematic", "guided_cinematic.json" all match,
# "cinematically" does not.
_OLD_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9])(" + "|".join(map(re.escape, SETTING_ALIASES)) + r")(?![A-Za-z0-9])"
)
_NEW_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9])(" + "|".join(map(re.escape, LEGACY_SETTING_NAMES)) + r")(?![A-Za-z0-9])"
)

# Upper bound on the number of path spellings tried by resolve_legacy_path.
_MAX_PATH_TOKENS = 8


def normalize_setting(name: Any) -> Any:
    """Map an old arm / setting / prompt-style name to the new one.

    Works on bare names and on composite labels/filenames; non-strings are
    returned unchanged so it is safe to call on ``rep.get("setting")``.
    """
    if not isinstance(name, str):
        return name
    return _OLD_TOKEN_RE.sub(lambda m: SETTING_ALIASES[m.group(1)], name)


def normalize_settings(names: Iterable[Any]) -> List[Any]:
    """:func:`normalize_setting` over an iterable (e.g. a parsed CLI list)."""
    return [normalize_setting(n) for n in names]


def normalize_csv(value: Any) -> Any:
    """Normalise every item of a comma-separated CLI value."""
    if not isinstance(value, str):
        return value
    return ",".join(normalize_setting(p.strip()) for p in value.split(","))


def legacy_path_candidates(path: "os.PathLike[str] | str") -> Iterator[str]:
    """Yield spellings of ``path``: as given first, then with every combination
    of new-name tokens swapped back to the old name.

    A combination search (not a blanket replace) because ``baseline`` is ALSO a
    plugin-variant name: ``paper_ablation/baseline/baseline/1`` was written as
    ``paper_ablation/cinematic/baseline/1``.
    """
    s = os.fspath(path)
    yield s
    matches = list(_NEW_TOKEN_RE.finditer(s))[:_MAX_PATH_TOKENS]
    if not matches:
        return
    for r in range(1, len(matches) + 1):
        for combo in itertools.combinations(matches, r):
            out, last = [], 0
            for m in combo:
                out.append(s[last:m.start()])
                out.append(LEGACY_SETTING_NAMES[m.group(1)])
                last = m.end()
            out.append(s[last:])
            yield "".join(out)


def resolve_legacy_path(path: "os.PathLike[str] | str") -> str:
    """Return the first existing spelling of ``path`` (new name preferred),
    or ``path`` unchanged when none exists."""
    for cand in legacy_path_candidates(path):
        if os.path.exists(cand):
            return cand
    return os.fspath(path)


_DEFAULT_PATH_ATTRS = ("generated_cache", "generated_videos", "generated_videos_root")


def apply_cli_aliases(args: Any, setting_attrs: Iterable[str] = ("setting",),
                      path_attrs: Iterable[str] = _DEFAULT_PATH_ATTRS) -> Any:
    """Normalise an argparse namespace in place: setting labels are renamed and
    input paths spelled with the new name fall back to pre-rename directories.
    Missing attributes / ``None`` values are skipped. Returns ``args``."""
    for a in setting_attrs:
        v = getattr(args, a, None)
        if isinstance(v, str):
            setattr(args, a, normalize_setting(v))
    for a in path_attrs:
        v = getattr(args, a, None)
        if v is None:
            continue
        resolved = resolve_legacy_path(v)
        if resolved != os.fspath(v):
            setattr(args, a, type(v)(resolved) if not isinstance(v, str) else resolved)
    return args
