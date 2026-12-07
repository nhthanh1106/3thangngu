"""Cross-system error analysis to surface SOTA failure modes & research novelty.

Given evaluation reports from multiple retrieval systems on the exact same
`queries.jsonl`, computes:
  1. Top-20 -> Top-5 -> Top-1 Ranking Collapse (gold found in top-20 but missed
     at top-5 or top-1 — signals reranking / relation-blindness issues).
  2. Shared Failure Overlap (queries where ALL or >=N methods fail `all_gold@5`).
  3. Pairwise Complementarity Matrix (how many queries method A solves that B fails).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List


def analyze_ranking_collapse(report: Dict[str, Any]) -> Dict[str, Any]:
    """Measure how often gold chunks are retrieved in Top-20 but buried below Top-5 or Top-1."""
    per_q = report.get("per_query", [])
    total = len(per_q)
    if total == 0:
        return {"method": report["method"], "total": 0}

    all20 = [q for q in per_q if q.get("all_gold@20", 0.0) == 1.0]
    buried_below_5 = [q for q in all20 if q.get("all_gold@5", 0.0) == 0.0]
    hit20 = [q for q in per_q if q.get("hit@20", 0.0) == 1.0]
    missed_top1 = [q for q in hit20 if q.get("hit@1", 0.0) == 0.0]

    return {
        "method": report["method"],
        "dataset": report["dataset"],
        "total_queries": total,
        "all_gold@20_count": len(all20),
        "all_gold@20_but_missed@5_count": len(buried_below_5),
        "all_gold@20_but_missed@5_rate": round(len(buried_below_5) / max(1, len(all20)), 4),
        "hit@20_but_missed@1_count": len(missed_top1),
        "hit@20_but_missed@1_rate": round(len(missed_top1) / max(1, len(hit20)), 4),
    }


def compute_shared_failures(
    reports: List[Dict[str, Any]],
    queries: List[Dict[str, Any]],
    metric_key: str = "all_gold@5",
) -> List[Dict[str, Any]]:
    """Return per-query pass/fail matrix sorted by hardest (most systems failed)."""
    q_by_id = {str(q["qid"]): q for q in queries}
    methods = [r["method"] for r in reports]
    scores_by_qid: Dict[str, Dict[str, float]] = {qid: {} for qid in q_by_id}

    for rep in reports:
        m = rep["method"]
        for row in rep.get("per_query", []):
            qid = str(row["qid"])
            if qid in scores_by_qid:
                scores_by_qid[qid][m] = float(row.get(metric_key, 0.0))

    summary_rows: List[Dict[str, Any]] = []
    for qid, q in q_by_id.items():
        m_scores = scores_by_qid[qid]
        num_passed = sum(1 for m in methods if m_scores.get(m, 0.0) >= 1.0)
        num_failed = len(methods) - num_passed
        row: Dict[str, Any] = {
            "qid": qid,
            "dataset": q.get("dataset", ""),
            "num_hops": q.get("num_hops", 0),
            "question_type": q.get("question_type", ""),
            "question": q.get("question", ""),
            "num_methods_passed": num_passed,
            "num_methods_failed": num_failed,
            "all_failed": num_failed == len(methods),
        }
        for m in methods:
            row[f"pass_{m}"] = int(m_scores.get(m, 0.0) >= 1.0)
        summary_rows.append(row)

    summary_rows.sort(key=lambda r: (-r["num_methods_failed"], -int(r["num_hops"]), r["qid"]))
    return summary_rows


def compute_complementarity_matrix(
    reports: List[Dict[str, Any]],
    metric_key: str = "all_gold@5",
) -> Dict[str, Dict[str, int]]:
    """Count queries where row-method passes `metric_key` while col-method fails."""
    passed_sets: Dict[str, set[str]] = {}
    for rep in reports:
        m = rep["method"]
        passed_sets[m] = {
            str(r["qid"]) for r in rep.get("per_query", []) if float(r.get(metric_key, 0.0)) >= 1.0
        }

    methods = [r["method"] for r in reports]
    matrix: Dict[str, Dict[str, int]] = {}
    for a in methods:
        matrix[a] = {}
        for b in methods:
            matrix[a][b] = len(passed_sets[a] - passed_sets[b])
    return matrix


def export_error_analysis(
    reports: List[Dict[str, Any]],
    queries: List[Dict[str, Any]],
    out_dir: str | Path,
    metric_key: str = "all_gold@5",
) -> Dict[str, Any]:
    """Export ranking-collapse JSON, shared-failure CSV, and complementarity JSON."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    collapse = [analyze_ranking_collapse(r) for r in reports]
    shared = compute_shared_failures(reports, queries, metric_key=metric_key)
    comp = compute_complementarity_matrix(reports, metric_key=metric_key)

    (out / "ranking_collapse.json").write_text(
        json.dumps(collapse, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out / "complementarity_matrix.json").write_text(
        json.dumps(comp, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if shared:
        with (out / "shared_failures.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(shared[0].keys()))
            writer.writeheader()
            writer.writerows(shared)

    all_failed_count = sum(1 for r in shared if r["all_failed"])
    return {
        "num_methods": len(reports),
        "num_queries": len(queries),
        "all_methods_failed_count": all_failed_count,
        "all_methods_failed_rate": round(all_failed_count / max(1, len(queries)), 4),
        "ranking_collapse": collapse,
    }
