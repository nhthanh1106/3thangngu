"""Standard JSONL schemas and I/O helpers for corpus, queries, and predictions.

Every retrieval system in the benchmark reads the exact same `corpus.jsonl` and
`queries.jsonl`, and writes a single standardized `predictions.jsonl` so that
`eval_retrieval.py` and `error_analysis.py` can score and compare all methods
under identical criteria.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set


@dataclass
class CorpusDoc:
    """Single passage/chunk in the unified retrieval corpus."""

    doc_id: str
    title: str
    text: str
    dataset: str
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class BenchmarkQuery:
    """Single multi-hop evaluation query with gold supporting chunk IDs."""

    qid: str
    dataset: str
    question: str
    answer: str
    gold_doc_ids: List[str]
    num_hops: int
    question_type: str = "unknown"
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RetrievalPrediction:
    """Standardized output record produced by every retrieval system."""

    qid: str
    dataset: str
    method: str
    retrieved_doc_ids: List[str]
    retrieved_scores: List[float] = field(default_factory=list)
    latency_ms: float = 0.0
    index_time_sec: Optional[float] = None
    index_llm_tokens: int = 0
    online_llm_tokens: int = 0
    peak_vram_gb: Optional[float] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def read_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    """Read a JSONL file into a list of dicts, skipping blank lines."""
    p = Path(path)
    if not p.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rows.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {p}:{line_no}: {exc}") from exc
    return rows


def write_jsonl(path: str | Path, rows: Iterable[Dict[str, Any]]) -> int:
    """Overwrite a JSONL file with an iterable of dicts."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with p.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def append_jsonl(path: str | Path, rows: Iterable[Dict[str, Any]]) -> int:
    """Append dicts to a JSONL file (used for batch auto-resume)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with p.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def load_completed_qids(predictions_path: str | Path) -> Set[str]:
    """Return the set of `qid` values already persisted in `predictions.jsonl`."""
    rows = read_jsonl(predictions_path)
    return {str(r["qid"]) for r in rows if "qid" in r}


def validate_predictions(
    predictions: List[Dict[str, Any]],
    expected_qids: Optional[Set[str]] = None,
    valid_doc_ids: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    """Validate prediction records for completeness, uniqueness, and doc ID integrity."""
    seen: Set[str] = set()
    duplicates: List[str] = []
    missing_fields: List[int] = []
    unknown_doc_refs = 0

    required = {"qid", "dataset", "method", "retrieved_doc_ids"}
    for idx, row in enumerate(predictions):
        if not required.issubset(row.keys()):
            missing_fields.append(idx)
            continue
        qid = str(row["qid"])
        if qid in seen:
            duplicates.append(qid)
        seen.add(qid)
        doc_ids = row.get("retrieved_doc_ids") or []
        if valid_doc_ids is not None:
            for d in doc_ids:
                if d not in valid_doc_ids:
                    unknown_doc_refs += 1

    missing_qids = sorted(expected_qids - seen) if expected_qids is not None else []
    return {
        "total_rows": len(predictions),
        "unique_qids": len(seen),
        "duplicate_qids": duplicates,
        "missing_field_indices": missing_fields,
        "missing_expected_qids": missing_qids,
        "unknown_doc_refs": unknown_doc_refs,
        "is_valid": (
            len(duplicates) == 0
            and len(missing_fields) == 0
            and len(missing_qids) == 0
            and unknown_doc_refs == 0
        ),
    }
