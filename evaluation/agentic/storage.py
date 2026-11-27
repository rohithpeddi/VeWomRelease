"""
Cache layout (§7) and JSON / JSONL IO for the agentic evaluator.

    <root>/agentic/<evaluator_version>/<stem>/
        agenda_r<r>.json, calibration_r<r>.json, digest_r<r>.json,
        anchor_findings_r<r>/<check_hash>.json, agenda_frozen_<sha>.json, proposals.jsonl
        <gen_video_id>/
            results_<sha>.json, ca_calibration_<sha>.json, findings_<sha>/<check_hash>.json,
            semantic_<sha>.json, tempo_<sha>.json (§5.6),
            report_<sha>.json, diagnostic_<sha>.json, log.jsonl, evidence/<check_id>/
    adjudications.json
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, Iterator, Optional


def write_json(path: Path, payload: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True, default=str, ensure_ascii=False)
    tmp.replace(path)
    return path


def read_json(path: Path) -> Optional[Dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def append_jsonl(path: Path, payload: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"ts": time.time(), **payload}
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(payload, sort_keys=True, default=str, ensure_ascii=False) + "\n")


def iter_jsonl(path: Path) -> Iterator[Dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def sha256_file(path: Path) -> Optional[str]:
    path = Path(path)
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_payload(payload: Any) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()


class Layout:
    def __init__(self, root: Path, evaluator_version: str):
        self.root = Path(root)
        self.evaluator_version = evaluator_version
        self.base = self.root / "agentic" / evaluator_version

    # -- segment level -------------------------------------------------------
    def segment_dir(self, stem: str) -> Path:
        return self.base / stem

    def agenda_path(self, stem: str, revision: int) -> Path:
        return self.segment_dir(stem) / f"agenda_r{revision}.json"

    def calibration_path(self, stem: str, revision: int) -> Path:
        return self.segment_dir(stem) / f"calibration_r{revision}.json"

    def digest_path(self, stem: str, revision: int) -> Path:
        return self.segment_dir(stem) / f"digest_r{revision}.json"

    def anchor_finding_path(self, stem: str, revision: int, check_hash: str) -> Path:
        return self.segment_dir(stem) / f"anchor_findings_r{revision}" / f"{check_hash}.json"

    def frozen_path(self, stem: str, agenda_sha: str) -> Path:
        return self.segment_dir(stem) / f"agenda_frozen_{agenda_sha[:16]}.json"

    def find_frozen(self, stem: str) -> Optional[Path]:
        d = self.segment_dir(stem)
        if not d.exists():
            return None
        found = sorted(d.glob("agenda_frozen_*.json"), key=lambda p: p.stat().st_mtime)
        return found[-1] if found else None

    def proposals_path(self, stem: str) -> Path:
        return self.segment_dir(stem) / "proposals.jsonl"

    def actor_path(self, stem: str) -> Path:
        """The frozen focal-actor specification of the segment (§5a.2)."""
        return self.segment_dir(stem) / "actor.json"

    def outcome_spec_path(self, stem: str) -> Path:
        """The frozen outcome predicates of the segment (§5a.4)."""
        return self.segment_dir(stem) / "outcome_spec.json"

    def segment_log(self, stem: str) -> Path:
        return self.segment_dir(stem) / "log.jsonl"

    # -- candidate level -----------------------------------------------------
    def candidate_dir(self, stem: str, gen_video_id: str) -> Path:
        return self.segment_dir(stem) / gen_video_id

    def results_path(self, stem: str, gen_video_id: str, agenda_sha: str) -> Path:
        return self.candidate_dir(stem, gen_video_id) / f"results_{agenda_sha[:16]}.json"

    def ca_calibration_path(self, stem: str, gen_video_id: str, agenda_sha: str) -> Path:
        return self.candidate_dir(stem, gen_video_id) / f"ca_calibration_{agenda_sha[:16]}.json"

    def semantic_path(self, stem: str, gen_video_id: str, agenda_sha: str) -> Path:
        return self.candidate_dir(stem, gen_video_id) / f"semantic_{agenda_sha[:16]}.json"

    def inquiry_path(self, stem: str, gen_video_id: str, agenda_sha: str) -> Path:
        return self.candidate_dir(stem, gen_video_id) / f"inquiry_{agenda_sha[:16]}.json"

    def tempo_path(self, stem: str, gen_video_id: str, agenda_sha: str) -> Path:
        return self.candidate_dir(stem, gen_video_id) / f"tempo_{agenda_sha[:16]}.json"

    def timeline_path(self, stem: str, gen_video_id: str, agenda_sha: str) -> Path:
        """Both sides' authoritative timelines and what the clipping changed (§5a.1)."""
        return self.candidate_dir(stem, gen_video_id) / f"timeline_{agenda_sha[:16]}.json"

    def outcome_path(self, stem: str, gen_video_id: str, agenda_sha: str) -> Path:
        return self.candidate_dir(stem, gen_video_id) / f"outcome_{agenda_sha[:16]}.json"

    def finding_path(self, stem: str, gen_video_id: str, agenda_sha: str, check_hash: str) -> Path:
        return self.candidate_dir(stem, gen_video_id) / f"findings_{agenda_sha[:16]}" / f"{check_hash}.json"

    def report_path(self, stem: str, gen_video_id: str, agenda_sha: str) -> Path:
        return self.candidate_dir(stem, gen_video_id) / f"report_{agenda_sha[:16]}.json"

    def diagnostic_path(self, stem: str, gen_video_id: str, agenda_sha: str) -> Path:
        return self.candidate_dir(stem, gen_video_id) / f"diagnostic_{agenda_sha[:16]}.json"

    def fallback_path(self, stem: str, gen_video_id: str) -> Path:
        return self.candidate_dir(stem, gen_video_id) / "fallback_report.json"

    def candidate_log(self, stem: str, gen_video_id: str) -> Path:
        return self.candidate_dir(stem, gen_video_id) / "log.jsonl"

    def evidence_dir(self, stem: str, gen_video_id: str, check_id: str) -> Path:
        return self.candidate_dir(stem, gen_video_id) / "evidence" / check_id

    # -- evaluator level -----------------------------------------------------
    def adjudications_path(self) -> Path:
        return self.base / "adjudications.json"
