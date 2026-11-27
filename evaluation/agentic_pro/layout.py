"""
Cache layout and record IO (§10).

    <cache_root>/agentic_pro/<evaluator_version>/<execution_profile>/
      bank/<bank_video_id>/                  # L1-L4 records of bank originals (SHARED)
      <stem>/
        thresholds.json                      # Phase 0: per-rule thresholds, floor distribution
        participants.json                    # Phase 0: the frozen participant set (P1)
        original/                            # candidate-INDEPENDENT: computed once, reused
          anomalies.json  windows.jsonl  interactions.json  events.json  links.json
          plausibility.json  grids/
        <gen_video_id>/
          ... the same, plus:
          participants_match.json            # per-participant identity in this video
          diff.json                          # SemanticDiff for (original, this generation)
          report.json                        # scores with bounds, caps_fired, lineage, versions
      proposals.jsonl                        # taxonomy / vocabulary / mechanism proposals (§12)
      aggregate/<cell>.json                  # per-model tables with bounds, CIs, coverage, profile
      batch/<phase>/                         # M4 two-pass execution (`manifest`), RUN-level so
        manifest[_<shard>].jsonl             #   prompts pool across segments and batches fill
        responses[_<shard>].jsonl
        applied.json                         #   the call_ids already joined onto records

The execution profile is a path component and not merely a field in the report, so two runs with
different caps cannot silently share a cache entry — the caps decide which failures were
examined, and a cached record from a stricter run is not the record this run would have written.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence

from evaluation.agentic.storage import append_jsonl, iter_jsonl, read_json, sha256_payload, write_json

logger = logging.getLogger(__name__)

LAYOUT_VERSION = "agentic_pro_layout_v1"

ORIGINAL = "original"


class ProLayout:
    """Every path PRO writes.  Nothing else in the package builds a path by hand."""

    def __init__(self, root: Path, evaluator_version: str, execution_profile: str):
        self.root = Path(root) / "agentic_pro" / str(evaluator_version) / str(execution_profile)
        self.evaluator_version = str(evaluator_version)
        self.execution_profile = str(execution_profile)

    # -- segment-level ------------------------------------------------------------------------
    def segment_dir(self, stem: str) -> Path:
        return self.root / stem

    def thresholds_path(self, stem: str) -> Path:
        return self.segment_dir(stem) / "thresholds.json"

    def participants_path(self, stem: str) -> Path:
        return self.segment_dir(stem) / "participants.json"

    # -- per-video ----------------------------------------------------------------------------
    def video_dir(self, stem: str, video_id: str = ORIGINAL) -> Path:
        return self.segment_dir(stem) / video_id

    def anomalies_path(self, stem: str, video_id: str = ORIGINAL) -> Path:
        return self.video_dir(stem, video_id) / "anomalies.json"

    def windows_path(self, stem: str, video_id: str = ORIGINAL) -> Path:
        return self.video_dir(stem, video_id) / "windows.jsonl"

    def interactions_path(self, stem: str, video_id: str = ORIGINAL) -> Path:
        return self.video_dir(stem, video_id) / "interactions.json"

    def events_path(self, stem: str, video_id: str = ORIGINAL) -> Path:
        return self.video_dir(stem, video_id) / "events.json"

    def links_path(self, stem: str, video_id: str = ORIGINAL) -> Path:
        return self.video_dir(stem, video_id) / "links.json"

    def plausibility_path(self, stem: str, video_id: str = ORIGINAL) -> Path:
        return self.video_dir(stem, video_id) / "plausibility.json"

    def grids_dir(self, stem: str, video_id: str = ORIGINAL) -> Path:
        return self.video_dir(stem, video_id) / "grids"

    # -- per-pair -----------------------------------------------------------------------------
    def participants_match_path(self, stem: str, gen_video_id: str) -> Path:
        return self.video_dir(stem, gen_video_id) / "participants_match.json"

    def diff_path(self, stem: str, gen_video_id: str) -> Path:
        return self.video_dir(stem, gen_video_id) / "diff.json"

    def report_path(self, stem: str, gen_video_id: str) -> Path:
        return self.video_dir(stem, gen_video_id) / "report.json"

    # -- run-level ----------------------------------------------------------------------------
    def bank_dir(self, bank_video_id: str) -> Path:
        return self.root / "bank" / bank_video_id

    def global_bank_path(self, key: str) -> Path:
        """r0.8 `calibration.bank_scope: global` — ONE frozen calibration per bank, reused by
        every segment.  It lives under the same `<version>/<profile>` root as everything else,
        so a change to the implementation, the caps or the model can never inherit it."""
        return self.root / "bank" / f"global_{key}.json"

    def bank_annotations_path(self, bank_video_id: str) -> Path:
        return self.bank_dir(bank_video_id) / "anomalies.json"

    def bank_plausibility_path(self, bank_video_id: str) -> Path:
        return self.bank_dir(bank_video_id) / "plausibility.json"

    def proposals_path(self) -> Path:
        return self.root / "proposals.jsonl"

    # -- two-pass batched execution (M4, :mod:`manifest`) ---------------------------------------
    #
    # These live at the RUN level, not under a stem, because that is the whole point of the
    # architecture: Pass A pools prompts across every segment of a round so a GPU batch fills even
    # for a short clip that only produces ~60 of them.  The phase is a path component so the four
    # round trips (l1_scan -> l1_confirm -> l4_rubric -> l5_explanation) cannot overwrite each
    # other, and the shard is one too so N Pass B workers never contend for one file.
    def batch_dir(self, phase: str) -> Path:
        return self.root / "batch" / str(phase)

    def manifest_path(self, phase: str, shard: str = "") -> Path:
        name = f"manifest{'_' + str(shard) if shard else ''}.jsonl"
        return self.batch_dir(phase) / name

    def responses_path(self, phase: str, shard: str = "") -> Path:
        name = f"responses{'_' + str(shard) if shard else ''}.jsonl"
        return self.batch_dir(phase) / name

    def response_ledger_path(self, phase: str) -> Path:
        """Which ``call_id``\\ s of this phase have already been applied to records — the file that
        makes a resumed Pass C idempotent rather than double-counting."""
        return self.batch_dir(phase) / "applied.json"

    def find_responses(self, phase: str) -> List[Path]:
        """Every response file of this phase, in a stable order, for merging shards."""
        d = self.batch_dir(phase)
        return sorted(d.glob("responses*.jsonl")) if d.exists() else []

    def aggregate_path(self, cell: str) -> Path:
        return self.root / "aggregate" / f"{cell}.json"

    def log_path(self, stem: str, video_id: str = ORIGINAL) -> Path:
        return self.video_dir(stem, video_id) / "run.log"

    def describe(self) -> Dict[str, str]:
        return {"root": str(self.root), "evaluator_version": self.evaluator_version,
                "execution_profile": self.execution_profile, "layout": LAYOUT_VERSION}


# ------------------------------------------------------------------------------------------
# Record IO
# ------------------------------------------------------------------------------------------


def write_records(path: Path, records: Sequence[Any], **extra: Any) -> Path:
    """A list of records plus whatever provenance the caller wants beside it.

    The envelope always carries a payload digest: a record file whose digest does not match what
    the report claims was scored is a different file, and a reader can tell.
    """
    payload = {"records": [r.to_dict() if hasattr(r, "to_dict") else r for r in records]}
    payload.update(extra)
    payload["n"] = len(payload["records"])
    payload["sha256"] = sha256_payload(payload["records"])
    return write_json(path, payload)


def read_records(path: Path, cls: Optional[Any] = None) -> List[Any]:
    data = read_json(path) or {}
    rows = data.get("records") or []
    if cls is None or not hasattr(cls, "from_dict"):
        return list(rows)
    return [cls.from_dict(r) for r in rows]


def write_windows(path: Path, windows: Sequence[Any]) -> Path:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for w in windows:
            f.write(json.dumps(w.to_dict() if hasattr(w, "to_dict") else w, default=str) + "\n")
    return Path(path)


def read_windows(path: Path, cls: Optional[Any] = None) -> List[Any]:
    rows = list(iter_jsonl(Path(path)))
    if cls is None or not hasattr(cls, "from_dict"):
        return rows
    return [cls.from_dict(r) for r in rows]


def append_proposal(layout: ProLayout, kind: str, payload: Dict[str, Any]) -> None:
    """§12.  Three things the MLLM may PROPOSE and none it may apply: a C8 mechanism, an
    out-of-vocabulary verb or state-change family, and a causal mechanism outside the list.

    Adopting one is an edit to the YAML, hence a new ``evaluator_version`` and a re-run.  The
    queue exists so that never happens by accident.
    """
    append_jsonl(layout.proposals_path(), {"kind": kind, **payload})


def proposal_tally(layout: ProLayout) -> Dict[str, Dict[str, Any]]:
    """Recurrence counts, which is what makes a proposal reviewable: a C8 mechanism recurring
    across >= 3 source videos and >= 2 generators is the trigger to review it for promotion."""
    out: Dict[str, Dict[str, Any]] = {}
    for row in iter_jsonl(layout.proposals_path()):
        key = f"{row.get('kind')}:{row.get('name') or row.get('mechanism') or row.get('verb')}"
        slot = out.setdefault(key, {"kind": row.get("kind"), "name": key.split(":", 1)[1],
                                    "count": 0, "source_videos": set(), "generators": set()})
        slot["count"] += 1
        if row.get("stem"):
            slot["source_videos"].add(str(row["stem"]))
        if row.get("generator"):
            slot["generators"].add(str(row["generator"]))
    for slot in out.values():
        slot["source_videos"] = sorted(slot["source_videos"])
        slot["generators"] = sorted(slot["generators"])
        slot["promotable"] = len(slot["source_videos"]) >= 3 and len(slot["generators"]) >= 2
    return out
