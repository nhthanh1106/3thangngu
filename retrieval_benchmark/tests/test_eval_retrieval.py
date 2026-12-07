"""Unit tests for schema, dataset preparation, retrieval metrics, and error analysis."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

from retrieval_benchmark.src.error_analysis import (
    analyze_ranking_collapse,
    compute_complementarity_matrix,
    compute_shared_failures,
    export_error_analysis,
)
from retrieval_benchmark.src.eval_retrieval import (
    build_leaderboard_rows,
    compute_query_metrics,
    evaluate_predictions,
    save_leaderboard,
)
from retrieval_benchmark.src.prepare_datasets import (
    normalize_hotpot_like_rows,
    normalize_musique_rows,
    save_prepared_dataset,
)
from retrieval_benchmark.src.schema import (
    append_jsonl,
    load_completed_qids,
    read_jsonl,
    validate_predictions,
)


class TestRetrievalMetrics(unittest.TestCase):
    def test_exact_metric_formulas_and_deduplication(self) -> None:
        # 2 gold docs: g1, g2. Ranked list has duplicate g1 at rank 2 (must be ignored).
        retrieved = ["g1", "g1", "x1", "g2", "x2"]
        gold = ["g1", "g2"]
        m = compute_query_metrics(retrieved, gold, k_values=(1, 2, 3, 5))

        # After dedup: ["g1", "x1", "g2", "x2"] -> hits at rank 1 and rank 3
        self.assertAlmostEqual(m["mrr"], 1.0)
        self.assertAlmostEqual(m["recall@1"], 0.5)
        self.assertAlmostEqual(m["precision@1"], 1.0)
        self.assertAlmostEqual(m["all_gold@1"], 0.0)

        self.assertAlmostEqual(m["recall@2"], 0.5)
        self.assertAlmostEqual(m["precision@2"], 0.5)
        self.assertAlmostEqual(m["all_gold@2"], 0.0)

        self.assertAlmostEqual(m["recall@3"], 1.0)
        self.assertAlmostEqual(m["precision@3"], 2.0 / 3.0)
        self.assertAlmostEqual(m["all_gold@3"], 1.0)
        self.assertAlmostEqual(m["hit@3"], 1.0)

        # NDCG@3: DCG = 1/log2(2) + 1/log2(4) = 1 + 0.5 = 1.5; IDCG = 1 + 1/log2(3)
        expected_ndcg3 = (1.0 + 1.0 / math.log2(4)) / (1.0 + 1.0 / math.log2(3))
        self.assertAlmostEqual(m["ndcg@3"], expected_ndcg3, places=6)

        # MAP@3: hits at rank 1 (1/1) and rank 3 (2/3), ideal_hits = 2
        expected_map3 = (1.0 + 2.0 / 3.0) / 2.0
        self.assertAlmostEqual(m["map@3"], expected_map3, places=6)

    def test_evaluate_predictions_hop_breakdown_and_leaderboard(self) -> None:
        queries = [
            {
                "qid": "q1",
                "dataset": "musique",
                "question": "Q1?",
                "answer": "A1",
                "gold_doc_ids": ["d1", "d2"],
                "num_hops": 2,
                "question_type": "2hop",
            },
            {
                "qid": "q2",
                "dataset": "musique",
                "question": "Q2?",
                "answer": "A2",
                "gold_doc_ids": ["d3", "d4", "d5"],
                "num_hops": 3,
                "question_type": "3hop",
            },
        ]
        preds = [
            {
                "qid": "q1",
                "dataset": "musique",
                "method": "demo_method",
                "retrieved_doc_ids": ["d1", "d2", "d9"],
                "latency_ms": 12.5,
                "index_time_sec": 30.0,
                "peak_vram_gb": 4.2,
            },
            {
                "qid": "q2",
                "dataset": "musique",
                "method": "demo_method",
                "retrieved_doc_ids": ["d3", "d9", "d10", "d11", "d12", "d4", "d5"],
                "latency_ms": 17.5,
                "index_time_sec": 30.0,
                "peak_vram_gb": 4.2,
            },
        ]
        rep = evaluate_predictions(queries, preds, k_values=(1, 5, 10))
        self.assertEqual(rep["missing_predictions"], 0)
        self.assertAlmostEqual(rep["by_hop"]["2hop"]["all_gold@5"], 1.0)
        self.assertAlmostEqual(rep["by_hop"]["3hop"]["all_gold@5"], 0.0)
        self.assertAlmostEqual(rep["by_hop"]["3hop"]["all_gold@10"], 1.0)
        self.assertAlmostEqual(rep["efficiency"]["avg_latency_ms"], 15.0)

        with tempfile.TemporaryDirectory() as tmp:
            rows = build_leaderboard_rows([rep])
            save_leaderboard(rows, Path(tmp) / "lb.csv", Path(tmp) / "lb.md")
            self.assertTrue((Path(tmp) / "lb.csv").exists())
            md_text = (Path(tmp) / "lb.md").read_text(encoding="utf-8")
            self.assertIn("demo_method", md_text)


class TestPrepareAndErrorAnalysis(unittest.TestCase):
    def test_prepare_musique_and_hotpot_normalization(self) -> None:
        raw_musique = [
            {
                "id": "2hop__1",
                "question": "Who directed X?",
                "answer": "Bob",
                "answerable": True,
                "question_decomposition": [{"id": 1}, {"id": 2}],
                "paragraphs": [
                    {"title": "T1", "paragraph_text": "Doc 1 text", "is_supporting": True},
                    {"title": "T2", "paragraph_text": "Doc 2 text", "is_supporting": True},
                    {"title": "T3", "paragraph_text": "Distractor", "is_supporting": False},
                ],
            },
            {
                "id": "3hop__2",
                "question": "Unanswerable?",
                "answer": "",
                "answerable": False,
                "question_decomposition": [{"id": 1}, {"id": 2}, {"id": 3}],
                "paragraphs": [],
            },
        ]
        corpus, queries = normalize_musique_rows(raw_musique, num_samples=5, seed=42)
        self.assertEqual(len(queries), 1)
        self.assertEqual(len(corpus), 3)
        self.assertEqual(queries[0].num_hops, 2)
        self.assertEqual(len(queries[0].gold_doc_ids), 2)

        raw_hotpot = [
            {
                "id": "hp_1",
                "question": "Compare A and B",
                "answer": "A",
                "type": "comparison",
                "context": {"title": ["A", "B", "C"], "sentences": [["A is tall."], ["B is short."], ["Noise."]]},
                "supporting_facts": {"title": ["A", "B"]},
            }
        ]
        hp_corpus, hp_queries = normalize_hotpot_like_rows(raw_hotpot, "hotpotqa", num_samples=5)
        self.assertEqual(len(hp_queries), 1)
        self.assertEqual(len(hp_corpus), 3)
        self.assertEqual(hp_queries[0].question_type, "comparison")

        with tempfile.TemporaryDirectory() as tmp:
            stats = save_prepared_dataset(tmp, "musique", corpus, queries)
            self.assertEqual(stats["num_queries"], 1)
            self.assertTrue((Path(tmp) / "musique" / "corpus.jsonl").exists())

    def test_error_analysis_and_resume_validation(self) -> None:
        queries = [
            {"qid": "q1", "dataset": "musique", "question": "Q1", "answer": "A1", "gold_doc_ids": ["d1", "d2"], "num_hops": 2, "question_type": "2hop"},
            {"qid": "q2", "dataset": "musique", "question": "Q2", "answer": "A2", "gold_doc_ids": ["d3", "d4"], "num_hops": 3, "question_type": "3hop"},
        ]
        preds_a = [
            {"qid": "q1", "dataset": "musique", "method": "mA", "retrieved_doc_ids": ["d1", "d2"]},
            {"qid": "q2", "dataset": "musique", "method": "mA", "retrieved_doc_ids": ["x1", "x2", "x3", "x4", "x5", "d3", "d4"]},
        ]
        preds_b = [
            {"qid": "q1", "dataset": "musique", "method": "mB", "retrieved_doc_ids": ["x1", "x2"]},
            {"qid": "q2", "dataset": "musique", "method": "mB", "retrieved_doc_ids": ["x1", "x2"]},
        ]
        rep_a = evaluate_predictions(queries, preds_a, k_values=(1, 5, 20))
        rep_b = evaluate_predictions(queries, preds_b, k_values=(1, 5, 20))

        collapse_a = analyze_ranking_collapse(rep_a)
        self.assertEqual(collapse_a["all_gold@20_count"], 2)
        self.assertEqual(collapse_a["all_gold@20_but_missed@5_count"], 1)

        shared = compute_shared_failures([rep_a, rep_b], queries)
        self.assertEqual(shared[0]["qid"], "q2")
        self.assertTrue(shared[0]["all_failed"])

        comp = compute_complementarity_matrix([rep_a, rep_b])
        self.assertEqual(comp["mA"]["mB"], 1)
        self.assertEqual(comp["mB"]["mA"], 0)

        with tempfile.TemporaryDirectory() as tmp:
            pred_path = Path(tmp) / "preds.jsonl"
            append_jsonl(pred_path, [preds_a[0]])
            self.assertEqual(load_completed_qids(pred_path), {"q1"})
            append_jsonl(pred_path, [preds_a[1]])
            loaded = read_jsonl(pred_path)
            val = validate_predictions(loaded, expected_qids={"q1", "q2"})
            self.assertTrue(val["is_valid"])

            summary = export_error_analysis([rep_a, rep_b], queries, Path(tmp) / "err")
            self.assertEqual(summary["all_methods_failed_count"], 1)
            self.assertTrue((Path(tmp) / "err" / "shared_failures.csv").exists())
            parsed = json.loads((Path(tmp) / "err" / "ranking_collapse.json").read_text(encoding="utf-8"))
            self.assertEqual(len(parsed), 2)


if __name__ == "__main__":
    unittest.main()
