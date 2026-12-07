"""Prepare unified Multi-Hop QA retrieval benchmarks (MuSiQue, 2Wiki, HotpotQA).

Follows the standard IRCoT / HippoRAG / CIRAG retrieval-pool protocol:
for each dataset, sample `num_samples` validation questions (stratified by hop
depth for MuSiQue or question type for 2Wiki/HotpotQA), merge all supporting
and distractor passages into a deduplicated corpus with deterministic `doc_id`s,
and save:
  - `<out_dir>/<dataset>/corpus.jsonl`
  - `<out_dir>/<dataset>/queries.jsonl`
  - `<out_dir>/<dataset>/stats.json`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .schema import BenchmarkQuery, CorpusDoc, write_jsonl


def make_doc_id(dataset: str, title: str, text: str) -> str:
    """Deterministic chunk ID based on dataset + normalized title + text."""
    norm = f"{title.strip()}\n{text.strip()}"
    digest = hashlib.sha1(norm.encode("utf-8")).hexdigest()[:16]
    return f"{dataset}_{digest}"


def _stratified_sample(
    items: List[Dict[str, Any]],
    key_fn,
    total: int,
    seed: int,
    explicit_targets: Optional[Dict[str, int]] = None,
) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for item in items:
        buckets[str(key_fn(item))].append(item)

    for bucket in buckets.values():
        rng.shuffle(bucket)

    selected: List[Dict[str, Any]] = []
    if explicit_targets:
        for k, target in explicit_targets.items():
            pool = buckets.get(str(k), [])
            selected.extend(pool[:target])
        if len(selected) < total:
            chosen_ids = {id(x) for x in selected}
            remainder = [x for b in buckets.values() for x in b if id(x) not in chosen_ids]
            rng.shuffle(remainder)
            selected.extend(remainder[: total - len(selected)])
        rng.shuffle(selected)
        return selected[:total]

    keys = sorted(buckets.keys())
    if not keys:
        return []
    per_bucket = max(1, total // len(keys))
    leftovers: List[Dict[str, Any]] = []
    for k in keys:
        pool = buckets[k]
        selected.extend(pool[:per_bucket])
        leftovers.extend(pool[per_bucket:])
    if len(selected) < total:
        rng.shuffle(leftovers)
        selected.extend(leftovers[: total - len(selected)])
    rng.shuffle(selected)
    return selected[:total]


def normalize_musique_rows(
    raw_rows: List[Dict[str, Any]],
    num_samples: int = 300,
    seed: int = 42,
    hop_targets: Optional[Dict[str, int]] = None,
) -> Tuple[List[CorpusDoc], List[BenchmarkQuery]]:
    """Normalize MuSiQue rows (answerable only) into CorpusDoc and BenchmarkQuery."""
    answerable = [r for r in raw_rows if r.get("answerable", True)]

    def _hop_count(row: Dict[str, Any]) -> int:
        decomp = row.get("question_decomposition") or []
        if decomp:
            return len(decomp)
        qid = str(row.get("id", ""))
        if qid.startswith("2hop"):
            return 2
        if qid.startswith("3hop"):
            return 3
        if qid.startswith("4hop"):
            return 4
        return max(1, sum(1 for p in row.get("paragraphs", []) if p.get("is_supporting")))

    sampled = _stratified_sample(
        answerable,
        key_fn=_hop_count,
        total=num_samples,
        seed=seed,
        explicit_targets=hop_targets,
    )

    corpus_map: Dict[str, CorpusDoc] = {}
    queries: List[BenchmarkQuery] = []
    for row in sampled:
        gold_ids: List[str] = []
        for para in row.get("paragraphs", []):
            title = str(para.get("title", "")).strip()
            text = str(para.get("paragraph_text", para.get("text", ""))).strip()
            if not text:
                continue
            doc_id = make_doc_id("musique", title, text)
            if doc_id not in corpus_map:
                corpus_map[doc_id] = CorpusDoc(
                    doc_id=doc_id, title=title, text=text, dataset="musique"
                )
            if para.get("is_supporting"):
                if doc_id not in gold_ids:
                    gold_ids.append(doc_id)

        if not gold_ids:
            continue
        hops = _hop_count(row)
        queries.append(
            BenchmarkQuery(
                qid=str(row["id"]),
                dataset="musique",
                question=str(row["question"]).strip(),
                answer=str(row.get("answer", "")).strip(),
                gold_doc_ids=gold_ids,
                num_hops=hops,
                question_type=f"{hops}hop",
                meta={"aliases": row.get("answer_aliases", [])},
            )
        )
    return list(corpus_map.values()), queries


def _extract_hotpot_like_context(
    row: Dict[str, Any],
) -> Tuple[List[Tuple[str, str]], set[str]]:
    """Parse HotpotQA / 2WikiMultihopQA context & supporting_facts into (title, text) list."""
    ctx = row.get("context", {})
    pairs: List[Tuple[str, str]] = []
    if isinstance(ctx, dict) and "title" in ctx and "sentences" in ctx:
        for title, sents in zip(ctx["title"], ctx["sentences"]):
            text = " ".join(s.strip() for s in sents if str(s).strip())
            pairs.append((str(title).strip(), text))
    elif isinstance(ctx, list):
        for entry in ctx:
            if isinstance(entry, (list, tuple)) and len(entry) >= 2:
                title = str(entry[0]).strip()
                sents = entry[1]
                text = " ".join(s.strip() for s in sents if str(s).strip()) if isinstance(sents, list) else str(sents).strip()
                pairs.append((title, text))

    sf = row.get("supporting_facts", {})
    gold_titles: set[str] = set()
    if isinstance(sf, dict) and "title" in sf:
        gold_titles = {str(t).strip() for t in sf["title"]}
    elif isinstance(sf, list):
        for item in sf:
            if isinstance(item, (list, tuple)) and item:
                gold_titles.add(str(item[0]).strip())
    return pairs, gold_titles


def normalize_hotpot_like_rows(
    raw_rows: List[Dict[str, Any]],
    dataset_name: str,
    num_samples: int = 300,
    seed: int = 42,
) -> Tuple[List[CorpusDoc], List[BenchmarkQuery]]:
    """Normalize HotpotQA or 2WikiMultihopQA validation rows."""
    sampled = _stratified_sample(
        raw_rows,
        key_fn=lambda r: str(r.get("type", "unknown")),
        total=num_samples,
        seed=seed,
    )

    corpus_map: Dict[str, CorpusDoc] = {}
    queries: List[BenchmarkQuery] = []
    for idx, row in enumerate(sampled):
        pairs, gold_titles = _extract_hotpot_like_context(row)
        gold_ids: List[str] = []
        for title, text in pairs:
            if not text:
                continue
            doc_id = make_doc_id(dataset_name, title, text)
            if doc_id not in corpus_map:
                corpus_map[doc_id] = CorpusDoc(
                    doc_id=doc_id, title=title, text=text, dataset=dataset_name
                )
            if title in gold_titles and doc_id not in gold_ids:
                gold_ids.append(doc_id)

        if not gold_ids:
            continue
        qid = str(row.get("id", row.get("_id", f"{dataset_name}_{idx}")))
        qtype = str(row.get("type", "unknown"))
        queries.append(
            BenchmarkQuery(
                qid=qid,
                dataset=dataset_name,
                question=str(row["question"]).strip(),
                answer=str(row.get("answer", "")).strip(),
                gold_doc_ids=gold_ids,
                num_hops=max(2, len(gold_ids)),
                question_type=qtype,
                meta={"level": row.get("level", "")},
            )
        )
    return list(corpus_map.values()), queries


def save_prepared_dataset(
    out_dir: str | Path,
    dataset_name: str,
    corpus: List[CorpusDoc],
    queries: List[BenchmarkQuery],
) -> Dict[str, Any]:
    """Write `corpus.jsonl`, `queries.jsonl`, and `stats.json` for a dataset."""
    ds_dir = Path(out_dir) / dataset_name
    ds_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(ds_dir / "corpus.jsonl", (d.to_dict() for d in corpus))
    write_jsonl(ds_dir / "queries.jsonl", (q.to_dict() for q in queries))

    hop_dist = Counter(q.num_hops for q in queries)
    type_dist = Counter(q.question_type for q in queries)
    stats = {
        "dataset": dataset_name,
        "num_corpus_docs": len(corpus),
        "num_queries": len(queries),
        "avg_gold_docs_per_query": round(
            sum(len(q.gold_doc_ids) for q in queries) / max(1, len(queries)), 3
        ),
        "hop_distribution": {str(k): v for k, v in sorted(hop_dist.items())},
        "type_distribution": dict(sorted(type_dist.items())),
    }
    (ds_dir / "stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return stats


def prepare_from_huggingface(
    datasets_to_build: List[str],
    out_dir: str | Path,
    config_path: str | Path,
    num_samples: Optional[int] = None,
) -> Dict[str, Any]:
    """Download from HuggingFace `datasets` and export standardized JSONL files."""
    from datasets import load_dataset  # type: ignore

    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    seed = int(cfg.get("seed", 42))
    all_stats: Dict[str, Any] = {}

    for ds_name in datasets_to_build:
        ds_cfg = cfg["datasets"][ds_name]
        n = num_samples or int(ds_cfg.get("default_num_samples", 300))
        hf_name = ds_cfg["hf_name"]
        hf_config = ds_cfg.get("hf_config")
        split = ds_cfg.get("split", "validation")

        print(f"[prepare_datasets] Loading {ds_name} ({hf_name}, split={split})...")
        ds = load_dataset(hf_name, hf_config, split=split) if hf_config else load_dataset(hf_name, split=split)
        raw_rows = list(ds)

        if ds_name == "musique":
            hop_targets = ds_cfg.get("hop_targets")
            if num_samples and hop_targets:
                scale = num_samples / sum(hop_targets.values())
                hop_targets = {k: max(1, int(round(v * scale))) for k, v in hop_targets.items()}
            corpus, queries = normalize_musique_rows(
                raw_rows, num_samples=n, seed=seed, hop_targets=hop_targets
            )
        else:
            corpus, queries = normalize_hotpot_like_rows(
                raw_rows, dataset_name=ds_name, num_samples=n, seed=seed
            )

        stats = save_prepared_dataset(out_dir, ds_name, corpus, queries)
        all_stats[ds_name] = stats
        print(f"[prepare_datasets] Saved {ds_name}: {stats}")

    return all_stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare standardized Multi-Hop Retrieval datasets.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["musique", "2wiki", "hotpotqa"],
        choices=["musique", "2wiki", "hotpotqa"],
    )
    parser.add_argument("--out-dir", type=str, default="data/00_datasets")
    parser.add_argument(
        "--config",
        type=str,
        default=str(Path(__file__).resolve().parents[1] / "configs" / "benchmark_config.json"),
    )
    parser.add_argument("--num-samples", type=int, default=None)
    args = parser.parse_args()
    prepare_from_huggingface(args.datasets, args.out_dir, args.config, args.num_samples)


if __name__ == "__main__":
    main()
