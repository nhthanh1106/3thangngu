"""Unified Retrieval-Only Evaluation Engine.

Computes complete retrieval metrics at every cutoff k in `k_values`
(default: [1, 2, 3, 5, 10, 20]):
  - Recall@k
  - Precision@k
  - F1@k
  - Hit@k (at least one gold chunk in top-k)
  - All-Gold-Recall@k (100% of gold supporting chunks present in top-k)
  - MRR (Mean Reciprocal Rank of first gold chunk)
  - NDCG@k (binary relevance)
  - MAP@k (Mean Average Precision)

Also computes stratified breakdowns by `num_hops` (2-hop / 3-hop / 4-hop) and
`question_type`, plus efficiency stats (latency, indexing time, token cost, VRAM).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set

from .schema import read_jsonl

DEFAULT_K_VALUES = (1, 2, 3, 5, 10, 20)


def deduplicate_preserve_order(doc_ids: Sequence[str]) -> List[str]:
    """Keep first occurrence of each doc_id so duplicate ranks never inflate recall."""
    seen: Set[str] = set()
    out: List[str] = []
    for d in doc_ids:
        if d not in seen:
            seen.add(d)
            out.append(d)
    return out


def compute_query_metrics(
    retrieved_doc_ids: Sequence[str],
    gold_doc_ids: Sequence[str],
    k_values: Sequence[int] = DEFAULT_K_VALUES,
) -> Dict[str, float]:
    """Compute all retrieval metrics for a single query."""
    ranked = deduplicate_preserve_order(retrieved_doc_ids)
    gold: Set[str] = set(gold_doc_ids)
    num_gold = len(gold)

    metrics: Dict[str, float] = {}
    if num_gold == 0:
        metrics["mrr"] = 0.0
        for k in k_values:
            metrics[f"recall@{k}"] = 0.0
            metrics[f"precision@{k}"] = 0.0
            metrics[f"f1@{k}"] = 0.0
            metrics[f"hit@{k}"] = 0.0
            metrics[f"all_gold@{k}"] = 0.0
            metrics[f"ndcg@{k}"] = 0.0
            metrics[f"map@{k}"] = 0.0
        return metrics

    # MRR across full ranked list
    mrr = 0.0
    for rank, doc_id in enumerate(ranked, start=1):
        if doc_id in gold:
            mrr = 1.0 / rank
            break
    metrics["mrr"] = mrr

    for k in k_values:
        top_k = ranked[:k]
        hits = 0
        dcg = 0.0
        ap_sum = 0.0
        for rank, doc_id in enumerate(top_k, start=1):
            if doc_id in gold:
                hits += 1
                dcg += 1.0 / math.log2(rank + 1)
                ap_sum += hits / rank

        ideal_hits = min(num_gold, k)
        idcg = sum(1.0 / math.log2(r + 1) for r in range(1, ideal_hits + 1))

        recall = hits / num_gold
        precision = hits / k
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        ndcg = (dcg / idcg) if idcg > 0 else 0.0
        ap = ap_sum / ideal_hits if ideal_hits > 0 else 0.0

        metrics[f"recall@{k}"] = recall
        metrics[f"precision@{k}"] = precision
        metrics[f"f1@{k}"] = f1
        metrics[f"hit@{k}"] = 1.0 if hits > 0 else 0.0
        metrics[f"all_gold@{k}"] = 1.0 if hits == num_gold else 0.0
        metrics[f"ndcg@{k}"] = ndcg
        metrics[f"map@{k}"] = ap

    return metrics


def _mean_dict(rows: List[Dict[str, float]]) -> Dict[str, float]:
    if not rows:
        return {}
    keys = list(rows[0].keys())
    return {k: round(sum(r[k] for r in rows) / len(rows), 6) for k in keys}


def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(math.ceil((pct / 100.0) * len(ordered))) - 1))
    return ordered[idx]


def evaluate_predictions(
    queries: List[Dict[str, Any]],
    predictions: List[Dict[str, Any]],
    k_values: Sequence[int] = DEFAULT_K_VALUES,
    method_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Evaluate a single method's predictions against ground-truth queries."""
    pred_by_qid = {str(p["qid"]): p for p in predictions}
    per_query_rows: List[Dict[str, Any]] = []
    metric_rows: List[Dict[str, float]] = []
    by_hop: Dict[str, List[Dict[str, float]]] = defaultdict(list)
    by_type: Dict[str, List[Dict[str, float]]] = defaultdict(list)

    latencies: List[float] = []
    index_times: List[float] = []
    vrams: List[float] = []
    total_index_tokens = 0
    total_online_tokens = 0
    missing_preds = 0

    inferred_method = method_name or (predictions[0]["method"] if predictions else "unknown")
    inferred_dataset = queries[0]["dataset"] if queries else "unknown"

    for q in queries:
        qid = str(q["qid"])
        pred = pred_by_qid.get(qid)
        if pred is None:
            missing_preds += 1
            retrieved = []
        else:
            retrieved = pred.get("retrieved_doc_ids") or []
            if pred.get("latency_ms") is not None:
                latencies.append(float(pred["latency_ms"]))
            if pred.get("index_time_sec") is not None:
                index_times.append(float(pred["index_time_sec"]))
            if pred.get("peak_vram_gb") is not None:
                vrams.append(float(pred["peak_vram_gb"]))
            total_index_tokens = max(total_index_tokens, int(pred.get("index_llm_tokens", 0) or 0))
            total_online_tokens += int(pred.get("online_llm_tokens", 0) or 0)

        qm = compute_query_metrics(retrieved, q["gold_doc_ids"], k_values=k_values)
        metric_rows.append(qm)
        by_hop[f"{q.get('num_hops', 0)}hop"].append(qm)
        by_type[str(q.get("question_type", "unknown"))].append(qm)
        per_query_rows.append(
            {
                "qid": qid,
                "num_hops": q.get("num_hops", 0),
                "question_type": q.get("question_type", "unknown"),
                "num_gold": len(q["gold_doc_ids"]),
                **qm,
            }
        )

    overall = _mean_dict(metric_rows)
    hop_breakdown = {k: {"count": len(v), **_mean_dict(v)} for k, v in sorted(by_hop.items())}
    type_breakdown = {k: {"count": len(v), **_mean_dict(v)} for k, v in sorted(by_type.items())}

    efficiency = {
        "avg_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
        "p95_latency_ms": round(_percentile(latencies, 95), 2) if latencies else 0.0,
        "index_time_sec": round(max(index_times), 2) if index_times else 0.0,
        "index_llm_tokens": total_index_tokens,
        "avg_online_llm_tokens": round(total_online_tokens / max(1, len(queries)), 2),
        "peak_vram_gb": round(max(vrams), 2) if vrams else 0.0,
    }

    return {
        "dataset": inferred_dataset,
        "method": inferred_method,
        "num_queries": len(queries),
        "missing_predictions": missing_preds,
        "k_values": list(k_values),
        "overall": overall,
        "by_hop": hop_breakdown,
        "by_type": type_breakdown,
        "efficiency": efficiency,
        "per_query": per_query_rows,
    }


def build_leaderboard_rows(reports: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Flatten evaluation reports into one flat dict per (dataset, method)."""
    rows: List[Dict[str, Any]] = []
    for rep in reports:
        row: Dict[str, Any] = {
            "dataset": rep["dataset"],
            "method": rep["method"],
            "num_queries": rep["num_queries"],
            "missing": rep["missing_predictions"],
        }
        row.update(rep["overall"])
        row.update(rep["efficiency"])
        rows.append(row)
    rows.sort(key=lambda r: (r["dataset"], -r.get("all_gold@5", 0.0), -r.get("recall@5", 0.0)))
    return rows


def save_leaderboard(
    rows: List[Dict[str, Any]],
    csv_path: str | Path,
    md_path: Optional[str | Path] = None,
) -> None:
    """Save leaderboard to CSV and optional Markdown summary table."""
    csv_p = Path(csv_path)
    csv_p.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        csv_p.write_text("", encoding="utf-8")
        return

    fieldnames = list(rows[0].keys())
    with csv_p.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    if md_path is not None:
        md_p = Path(md_path)
        md_p.parent.mkdir(parents=True, exist_ok=True)
        display_cols = [
            "dataset",
            "method",
            "recall@1",
            "recall@5",
            "recall@20",
            "precision@1",
            "precision@5",
            "all_gold@5",
            "all_gold@20",
            "mrr",
            "ndcg@5",
            "avg_latency_ms",
            "index_time_sec",
        ]
        cols = [c for c in display_cols if c in fieldnames]
        header = "| " + " | ".join(cols) + " |"
        sep = "| " + " | ".join(["---"] * len(cols)) + " |"
        lines = [header, sep]
        for r in rows:
            vals = []
            for c in cols:
                v = r.get(c, "")
                if isinstance(v, float) and c not in {"avg_latency_ms", "index_time_sec"}:
                    vals.append(f"{v * 100:.2f}%")
                else:
                    vals.append(str(v))
            lines.append("| " + " | ".join(vals) + " |")
        md_p.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate one or more retrieval predictions.jsonl files.")
    parser.add_argument("--queries", required=True, help="Path to queries.jsonl")
    parser.add_argument("--predictions", nargs="+", required=True, help="One or more predictions.jsonl files")
    parser.add_argument("--k-values", nargs="+", type=int, default=list(DEFAULT_K_VALUES))
    parser.add_argument("--out-dir", default="reports", help="Output directory for CSV/MD/JSON")
    args = parser.parse_args()

    queries = read_jsonl(args.queries)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    reports: List[Dict[str, Any]] = []
    for pred_file in args.predictions:
        preds = read_jsonl(pred_file)
        rep = evaluate_predictions(queries, preds, k_values=args.k_values)
        reports.append(rep)
        rep_out = {k: v for k, v in rep.items() if k != "per_query"}
        (out_dir / f"{rep['dataset']}_{rep['method']}_metrics.json").write_text(
            json.dumps(rep_out, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    lb_rows = build_leaderboard_rows(reports)
    save_leaderboard(lb_rows, out_dir / "leaderboard.csv", out_dir / "leaderboard.md")
    print(f"[eval_retrieval] Evaluated {len(reports)} runs -> {out_dir / 'leaderboard.md'}")


if __name__ == "__main__":
    main()
