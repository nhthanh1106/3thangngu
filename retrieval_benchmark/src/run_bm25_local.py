"""Standalone CPU-only BM25 baseline runner for quick local verification."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .eval_retrieval import build_leaderboard_rows, evaluate_predictions, save_leaderboard
from .schema import RetrievalPrediction, read_jsonl, write_jsonl


def run_bm25(dataset_dir: str | Path, out_dir: str | Path, max_k: int = 20) -> dict:
    """Run BM25Okapi over `corpus.jsonl` and `queries.jsonl`, save predictions & metrics."""
    import numpy as np
    from rank_bm25 import BM25Okapi

    ds_path = Path(dataset_dir)
    corpus = read_jsonl(ds_path / "corpus.jsonl")
    queries = read_jsonl(ds_path / "queries.jsonl")
    if not corpus or not queries:
        raise FileNotFoundError(f"Missing corpus.jsonl or queries.jsonl in {ds_path}")

    dataset = queries[0]["dataset"]
    doc_ids = [d["doc_id"] for d in corpus]
    tokenized = [f"{d['title']} {d['text']}".lower().split() for d in corpus]

    t0 = time.perf_counter()
    bm25 = BM25Okapi(tokenized)
    index_sec = time.perf_counter() - t0

    preds = []
    for q in queries:
        tq = time.perf_counter()
        scores = bm25.get_scores(q["question"].lower().split())
        top_idx = np.argsort(scores)[::-1][:max_k]
        lat_ms = (time.perf_counter() - tq) * 1000.0
        preds.append(
            RetrievalPrediction(
                qid=q["qid"],
                dataset=dataset,
                method="bm25",
                retrieved_doc_ids=[doc_ids[int(i)] for i in top_idx],
                retrieved_scores=[float(scores[int(i)]) for i in top_idx],
                latency_ms=round(lat_ms, 2),
                index_time_sec=round(index_sec, 2),
            ).to_dict()
        )

    out_p = Path(out_dir)
    pred_path = out_p / "predictions.jsonl"
    write_jsonl(pred_path, preds)
    rep = evaluate_predictions(queries, preds)
    save_leaderboard(build_leaderboard_rows([rep]), out_p / "leaderboard.csv", out_p / "leaderboard.md")
    return rep


def main() -> None:
    parser = argparse.ArgumentParser(description="Run standalone CPU BM25 baseline.")
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--max-k", type=int, default=20)
    args = parser.parse_args()
    rep = run_bm25(args.dataset_dir, args.out_dir, max_k=args.max_k)
    print(json.dumps(rep["overall"], indent=2))


if __name__ == "__main__":
    main()
