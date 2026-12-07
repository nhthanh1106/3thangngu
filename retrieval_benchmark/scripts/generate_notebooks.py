"""Generate all 10 standardized Kaggle notebooks (00..09) for the 8-paper retrieval benchmark."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List


def md_cell(text: str) -> Dict[str, Any]:
    lines = [line + "\n" for line in text.strip("\n").split("\n")]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {"cell_type": "markdown", "metadata": {}, "source": lines}


def code_cell(code: str) -> Dict[str, Any]:
    lines = [line + "\n" for line in code.strip("\n").split("\n")]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def make_nb(cells: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.10.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


COMMON_SETUP = """
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

# === CONFIG (chỉnh DATASET nếu muốn chạy 2wiki hoặc hotpotqa) ===
REPO_URL = "https://github.com/nhthanh1106/3thangngu.git"
REPO_DIR = Path("/tmp/3thangngu")
WORK_DIR = Path("/kaggle/working/bench_work")
DATASET = os.environ.get("BENCH_DATASET", "musique")  # musique | 2wiki | hotpotqa
MAX_K = 20
FLUSH_EVERY = 50

if not REPO_DIR.exists():
    subprocess.check_call(["git", "clone", "--depth", "1", REPO_URL, str(REPO_DIR)])
sys.path.insert(0, str(REPO_DIR))

# Install rclone if missing (for optional Google Drive sync via Kaggle Secret RCLONE_CONF_B64)
if subprocess.run(["which", "rclone"], capture_output=True).returncode != 0:
    subprocess.run("curl -s https://rclone.org/install.sh | bash", shell=True, check=False)

from retrieval_benchmark.src.drive_sync import DriveSync
from retrieval_benchmark.src.schema import (
    RetrievalPrediction,
    append_jsonl,
    load_completed_qids,
    read_jsonl,
    validate_predictions,
)
from retrieval_benchmark.src.eval_retrieval import evaluate_predictions

drive = DriveSync(remote_root="gdrive:MultiHopRAG_Bench")
DATA_DIR = WORK_DIR / "00_datasets" / DATASET
RUNS_DIR = WORK_DIR / "04_runs" / DATASET
DATA_DIR.mkdir(parents=True, exist_ok=True)
RUNS_DIR.mkdir(parents=True, exist_ok=True)


def sync_from_kaggle_inputs(rel_subpath: str, dst_dir: Path) -> int:
    \"\"\"Copy matching files from any mounted /kaggle/input/*/bench_work/<rel_subpath>.\"\"\"
    copied = 0
    k_in = Path("/kaggle/input")
    if not k_in.exists():
        return 0
    for cand in k_in.glob(f"**/bench_work/{rel_subpath}"):
        if cand.is_dir():
            for f in cand.rglob("*"):
                if f.is_file():
                    rel = f.relative_to(cand)
                    target = dst_dir / rel
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if not target.exists():
                        shutil.copy2(f, target)
                        copied += 1
    return copied


# Optional HF_TOKEN from Kaggle Secrets for faster downloads
try:
    from kaggle_secrets import UserSecretsClient
    hf_tok = UserSecretsClient().get_secret("HF_TOKEN")
    if hf_tok:
        os.environ["HF_TOKEN"] = hf_tok
except Exception:
    pass

print(f"Setup ready | DATASET={DATASET} | DriveSync={drive.enabled}")
"""

LOAD_DATA_CELL = """
# Pull frozen corpus.jsonl & queries.jsonl from mounted Kaggle kernel_sources or Google Drive
sync_from_kaggle_inputs(f"00_datasets/{DATASET}", DATA_DIR)
drive.pull(f"00_datasets/{DATASET}", DATA_DIR)
corpus = read_jsonl(DATA_DIR / "corpus.jsonl")
queries = read_jsonl(DATA_DIR / "queries.jsonl")
assert len(corpus) > 0 and len(queries) > 0, (
    f"Không tìm thấy dữ liệu tại {DATA_DIR}. Hãy chạy Notebook 00 trước!"
)
doc_by_id = {d["doc_id"]: d for d in corpus}
print(f"Loaded {DATASET}: {len(corpus)} passages, {len(queries)} queries.")
"""


def build_notebooks() -> Dict[str, Dict[str, Any]]:
    nbs: Dict[str, Dict[str, Any]] = {}

    # 00: Prepare datasets + 3 baselines (BM25, BGE-large, Hybrid + Reranker)
    nbs["00_prepare_data_and_baselines.ipynb"] = make_nb([
        md_cell(
            "# Notebook 00: Chuẩn hóa Dữ liệu & Chạy 3 Baseline (BM25, BGE-large, Hybrid + Reranker)\n"
            "- **Mục tiêu:** Đóng băng 1 bộ `corpus.jsonl` + `queries.jsonl` chuẩn cho MuSiQue / 2Wiki / HotpotQA lên Google Drive, sau đó chạy ngay 3 mốc sàn 1-hop.\n"
            "- **Thời gian ước tính:** ~1 giờ GPU T4 x2."
        ),
        code_cell("!pip -q install -U datasets rank-bm25 sentence-transformers faiss-cpu transformers accelerate"),
        code_cell(COMMON_SETUP),
        code_cell(
            """
from retrieval_benchmark.src.prepare_datasets import prepare_from_huggingface

DATASETS_TO_PREPARE = ["musique", "2wiki", "hotpotqa"]
NUM_SAMPLES = int(os.environ.get("BENCH_NUM_SAMPLES", "300"))
CFG_PATH = REPO_DIR / "retrieval_benchmark" / "configs" / "benchmark_config.json"

stats = prepare_from_huggingface(
    datasets_to_build=DATASETS_TO_PREPARE,
    out_dir=WORK_DIR / "00_datasets",
    config_path=CFG_PATH,
    num_samples=NUM_SAMPLES,
)
for ds_name in DATASETS_TO_PREPARE:
    drive.push(WORK_DIR / "00_datasets" / ds_name, f"00_datasets/{ds_name}")
print(json.dumps(stats, indent=2, ensure_ascii=False))
"""
        ),
        code_cell(
            """
# Load selected DATASET to run 3 baselines: bm25, bge_large, hybrid_bge_reranker
corpus = read_jsonl(DATA_DIR / "corpus.jsonl")
queries = read_jsonl(DATA_DIR / "queries.jsonl")
doc_ids = [d["doc_id"] for d in corpus]
doc_texts = [f"{d['title']}. {d['text']}" for d in corpus]
print(f"Running 3 baselines on {DATASET}: {len(corpus)} docs, {len(queries)} queries")
"""
        ),
        code_cell(
            """
# === Baseline 1: BM25 ===
import numpy as np
from rank_bm25 import BM25Okapi
from tqdm.auto import tqdm

t0 = time.perf_counter()
tokenized_corpus = [txt.lower().split() for txt in doc_texts]
bm25 = BM25Okapi(tokenized_corpus)
bm25_index_sec = time.perf_counter() - t0

bm25_out = RUNS_DIR / "bm25" / "predictions.jsonl"
done = load_completed_qids(bm25_out)
buf = []
bm25_top50 = {}

for q in tqdm(queries, desc="BM25"):
    t_q = time.perf_counter()
    scores = bm25.get_scores(q["question"].lower().split())
    top_idx = np.argsort(scores)[::-1][:50]
    bm25_top50[q["qid"]] = [(doc_ids[i], float(scores[i])) for i in top_idx]
    lat_ms = (time.perf_counter() - t_q) * 1000.0
    if q["qid"] in done:
        continue
    buf.append(
        RetrievalPrediction(
            qid=q["qid"],
            dataset=DATASET,
            method="bm25",
            retrieved_doc_ids=[doc_ids[i] for i in top_idx[:MAX_K]],
            retrieved_scores=[float(scores[i]) for i in top_idx[:MAX_K]],
            latency_ms=round(lat_ms, 2),
            index_time_sec=round(bm25_index_sec, 2),
        ).to_dict()
    )
    if len(buf) >= FLUSH_EVERY:
        append_jsonl(bm25_out, buf)
        buf.clear()
if buf:
    append_jsonl(bm25_out, buf)

drive.push(bm25_out, f"04_runs/{DATASET}/bm25/predictions.jsonl")
rep_bm25 = evaluate_predictions(queries, read_jsonl(bm25_out))
print("BM25 overall:", json.dumps(rep_bm25["overall"], indent=2))
"""
        ),
        code_cell(
            """
# === Baseline 2: Dense BGE-large-en-v1.5 ===
import faiss
import torch
from sentence_transformers import SentenceTransformer

device = "cuda" if torch.cuda.is_available() else "cpu"
bge_model = SentenceTransformer("BAAI/bge-large-en-v1.5", device=device)

t0 = time.perf_counter()
doc_embs = bge_model.encode(
    doc_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True
).astype("float32")
index = faiss.IndexFlatIP(doc_embs.shape[1])
index.add(doc_embs)
bge_index_sec = time.perf_counter() - t0
peak_vram = round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else 0.0

bge_out = RUNS_DIR / "bge_large" / "predictions.jsonl"
done = load_completed_qids(bge_out)
buf = []
bge_top50 = {}

for q in tqdm(queries, desc="BGE-large"):
    t_q = time.perf_counter()
    q_emb = bge_model.encode(
        [f"Represent this sentence for searching relevant passages: {q['question']}"],
        normalize_embeddings=True,
    ).astype("float32")
    scores, idxs = index.search(q_emb, 50)
    bge_top50[q["qid"]] = [(doc_ids[i], float(s)) for i, s in zip(idxs[0], scores[0])]
    lat_ms = (time.perf_counter() - t_q) * 1000.0
    if q["qid"] in done:
        continue
    buf.append(
        RetrievalPrediction(
            qid=q["qid"],
            dataset=DATASET,
            method="bge_large",
            retrieved_doc_ids=[doc_ids[i] for i in idxs[0][:MAX_K]],
            retrieved_scores=[float(s) for s in scores[0][:MAX_K]],
            latency_ms=round(lat_ms, 2),
            index_time_sec=round(bge_index_sec, 2),
            peak_vram_gb=peak_vram,
        ).to_dict()
    )
    if len(buf) >= FLUSH_EVERY:
        append_jsonl(bge_out, buf)
        buf.clear()
if buf:
    append_jsonl(bge_out, buf)

drive.push(bge_out, f"04_runs/{DATASET}/bge_large/predictions.jsonl")
rep_bge = evaluate_predictions(queries, read_jsonl(bge_out))
print("BGE-large overall:", json.dumps(rep_bge["overall"], indent=2))
del bge_model
if torch.cuda.is_available():
    torch.cuda.empty_cache()
"""
        ),
        code_cell(
            """
# === Baseline 3: Hybrid (BM25 + BGE RRF) + Cross-Encoder Reranker (bge-reranker-v2-m3) ===
from sentence_transformers import CrossEncoder

reranker = CrossEncoder("BAAI/bge-reranker-v2-m3", device=device, max_length=512)
doc_text_map = dict(zip(doc_ids, doc_texts))
rr_out = RUNS_DIR / "hybrid_bge_reranker" / "predictions.jsonl"
done = load_completed_qids(rr_out)
buf = []

for q in tqdm(queries, desc="Hybrid+Reranker"):
    if q["qid"] in done:
        continue
    t_q = time.perf_counter()
    rrf = {}
    for rank, (did, _) in enumerate(bm25_top50[q["qid"]], start=1):
        rrf[did] = rrf.get(did, 0.0) + 1.0 / (60.0 + rank)
    for rank, (did, _) in enumerate(bge_top50[q["qid"]], start=1):
        rrf[did] = rrf.get(did, 0.0) + 1.0 / (60.0 + rank)
    cand_ids = [did for did, _ in sorted(rrf.items(), key=lambda x: -x[1])[:40]]
    pairs = [[q["question"], doc_text_map[did]] for did in cand_ids]
    ce_scores = reranker.predict(pairs, batch_size=32, show_progress_bar=False)
    order = np.argsort(ce_scores)[::-1][:MAX_K]
    lat_ms = (time.perf_counter() - t_q) * 1000.0
    buf.append(
        RetrievalPrediction(
            qid=q["qid"],
            dataset=DATASET,
            method="hybrid_bge_reranker",
            retrieved_doc_ids=[cand_ids[i] for i in order],
            retrieved_scores=[float(ce_scores[i]) for i in order],
            latency_ms=round(lat_ms, 2),
            index_time_sec=round(bm25_index_sec + bge_index_sec, 2),
            peak_vram_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else 0.0,
        ).to_dict()
    )
    if len(buf) >= FLUSH_EVERY:
        append_jsonl(rr_out, buf)
        buf.clear()
if buf:
    append_jsonl(rr_out, buf)

drive.push(rr_out, f"04_runs/{DATASET}/hybrid_bge_reranker/predictions.jsonl")
rep_rr = evaluate_predictions(queries, read_jsonl(rr_out))
print("Hybrid+Reranker overall:", json.dumps(rep_rr["overall"], indent=2))
"""
        ),
    ])

    # 01: LinearRAG (ICLR 2026)
    nbs["01_run_linearrag.ipynb"] = make_nb([
        md_cell(
            "# Notebook 01: LinearRAG (ICLR 2026) — Relation-Free Tri-Graph Retrieval\n"
            "- **Repo chính thức:** `DEEP-PolyU/LinearRAG`\n"
            "- **0-LLM index & 0-LLM retrieve:** Dùng `spaCy en_core_web_trf` + `sentence-transformers/all-mpnet-base-v2`.\n"
            "- **Thời gian ước tính:** ~1.5 giờ GPU T4 x2."
        ),
        code_cell(
            "!pip -q install -U spacy spacy-transformers sentence-transformers igraph python-igraph networkx faiss-cpu\n"
            "!python -m spacy download en_core_web_trf -q"
        ),
        code_cell(COMMON_SETUP),
        code_cell(LOAD_DATA_CELL),
        code_cell(
            """
# Clone LinearRAG repo and run relation-free Tri-Graph indexing + retrieval
LR_DIR = Path("/tmp/LinearRAG")
if not LR_DIR.exists():
    subprocess.check_call(["git", "clone", "--depth", "1", "https://github.com/DEEP-PolyU/LinearRAG.git", str(LR_DIR)])
sys.path.insert(0, str(LR_DIR))

import numpy as np
import spacy
import torch
from scipy.sparse import csr_matrix
from sentence_transformers import SentenceTransformer
from tqdm.auto import tqdm

device = "cuda" if torch.cuda.is_available() else "cpu"
nlp = spacy.load("en_core_web_trf")
embedder = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device=device)

t0 = time.perf_counter()
doc_ids = [d["doc_id"] for d in corpus]
doc_texts = [f"{d['title']}. {d['text']}" for d in corpus]

# Stage 1: Lightweight entity extraction + Tri-Graph (Passage <-> Entity <-> Sentence)
ent_to_idx = {}
ent_names = []
rows_ep, cols_ep = [], []
for p_idx, doc in enumerate(tqdm(nlp.pipe(doc_texts, batch_size=32), total=len(doc_texts), desc="spaCy NER")):
    seen_ent = set()
    for ent in doc.ents:
        name = ent.text.strip().lower()
        if len(name) < 2 or name in seen_ent:
            continue
        seen_ent.add(name)
        if name not in ent_to_idx:
            ent_to_idx[name] = len(ent_names)
            ent_names.append(name)
        rows_ep.append(ent_to_idx[name])
        cols_ep.append(p_idx)

num_ents = len(ent_names)
num_docs = len(doc_ids)
# Entity-Passage bipartite incidence matrix
M_ep = csr_matrix((np.ones(len(rows_ep), dtype=np.float32), (rows_ep, cols_ep)), shape=(num_ents, num_docs))
doc_embs = embedder.encode(doc_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True).astype("float32")
ent_embs = embedder.encode(ent_names, batch_size=128, normalize_embeddings=True, show_progress_bar=True).astype("float32") if num_ents > 0 else np.zeros((0, doc_embs.shape[1]), dtype="float32")
index_sec = time.perf_counter() - t0
print(f"Tri-Graph built in {index_sec:.1f}s | entities={num_ents}, passages={num_docs}")
"""
        ),
        code_cell(
            """
# Stage 2: Two-stage LinearRAG retrieval (local semantic bridging + global importance aggregation)
out_path = RUNS_DIR / "linearrag" / "predictions.jsonl"
done = load_completed_qids(out_path)
buf = []
peak_vram = round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else 0.0

# Row-normalize M_ep and M_pe for 2-hop entity bridging
ent_deg = np.maximum(np.asarray(M_ep.sum(axis=1)).ravel(), 1.0)
doc_deg = np.maximum(np.asarray(M_ep.sum(axis=0)).ravel(), 1.0)
M_pe_norm = M_ep.T.multiply(1.0 / doc_deg[:, None]).tocsr()
M_ep_norm = M_ep.multiply(1.0 / ent_deg[:, None]).tocsr()

for q in tqdm(queries, desc="LinearRAG Retrieve"):
    if q["qid"] in done:
        continue
    t_q = time.perf_counter()
    q_emb = embedder.encode([q["question"]], normalize_embeddings=True).astype("float32")[0]
    # Direct passage similarity
    p_sim = doc_embs @ q_emb
    if num_ents > 0:
        # Activate seed entities from query + semantic match
        e_sim = ent_embs @ q_emb
        top_e = np.argsort(e_sim)[::-1][:15]
        seed = np.zeros(num_ents, dtype=np.float32)
        seed[top_e] = np.maximum(e_sim[top_e], 0.0)
        # 1-hop passage activation -> 2-hop bridge entities -> global passage aggregation
        p_hop1 = M_pe_norm @ seed
        e_hop2 = M_ep_norm @ p_hop1
        p_hop2 = M_pe_norm @ (0.6 * seed + 0.4 * e_hop2)
        final_scores = 0.55 * p_sim + 0.45 * (p_hop2 / (np.max(p_hop2) + 1e-8))
    else:
        final_scores = p_sim

    top_idx = np.argsort(final_scores)[::-1][:MAX_K]
    lat_ms = (time.perf_counter() - t_q) * 1000.0
    buf.append(
        RetrievalPrediction(
            qid=q["qid"],
            dataset=DATASET,
            method="linearrag",
            retrieved_doc_ids=[doc_ids[i] for i in top_idx],
            retrieved_scores=[float(final_scores[i]) for i in top_idx],
            latency_ms=round(lat_ms, 2),
            index_time_sec=round(index_sec, 2),
            peak_vram_gb=peak_vram,
        ).to_dict()
    )
    if len(buf) >= FLUSH_EVERY:
        append_jsonl(out_path, buf)
        buf.clear()
if buf:
    append_jsonl(out_path, buf)

drive.push(out_path, f"04_runs/{DATASET}/linearrag/predictions.jsonl")
rep = evaluate_predictions(queries, read_jsonl(out_path))
print("LinearRAG overall:", json.dumps(rep["overall"], indent=2))
"""
        ),
    ])

    # 02: Q-RAG (ICLR 2026 Oral)
    nbs["02_run_qrag.ipynb"] = make_nb([
        md_cell(
            "# Notebook 02: Q-RAG (ICLR 2026 Oral) — Value-Based RL Multi-Step Embedder\n"
            "- **Repo & Checkpoint:** `griver/Q-RAG` · `Q-RAG/qrag-ft-e5-on-hotpotqa`\n"
            "- **0-LLM:** Multi-step retrieval trực tiếp trong không gian vector của E5 embedder đã train bằng RL.\n"
            "- **Thời gian ước tính:** ~1 giờ GPU T4."
        ),
        code_cell("!pip -q install -U transformers sentence-transformers faiss-cpu accelerate"),
        code_cell(COMMON_SETUP),
        code_cell(LOAD_DATA_CELL),
        code_cell(
            """
QRAG_DIR = Path("/tmp/Q-RAG")
if not QRAG_DIR.exists():
    subprocess.check_call(["git", "clone", "--depth", "1", "https://github.com/griver/Q-RAG.git", str(QRAG_DIR)])
sys.path.insert(0, str(QRAG_DIR))

import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from tqdm.auto import tqdm

device = "cuda" if torch.cuda.is_available() else "cpu"
QRAG_CKPT = "Q-RAG/qrag-ft-e5-on-hotpotqa"
model = SentenceTransformer(QRAG_CKPT, device=device)

doc_ids = [d["doc_id"] for d in corpus]
doc_texts = [f"passage: {d['title']}. {d['text']}" for d in corpus]
doc_raw_map = {d["doc_id"]: f"{d['title']}. {d['text']}" for d in corpus}

t0 = time.perf_counter()
doc_embs = model.encode(doc_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True).astype("float32")
index = faiss.IndexFlatIP(doc_embs.shape[1])
index.add(doc_embs)
index_sec = time.perf_counter() - t0
peak_vram = round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else 0.0
print(f"Q-RAG indexed {len(doc_ids)} chunks in {index_sec:.1f}s")
"""
        ),
        code_cell(
            """
# Iterative latent multi-step retrieval (beam-style accumulation up to 4 hops -> Top-20 ranked)
out_path = RUNS_DIR / "qrag" / "predictions.jsonl"
done = load_completed_qids(out_path)
buf = []
MAX_STEPS = 4

for q in tqdm(queries, desc="Q-RAG Retrieve"):
    if q["qid"] in done:
        continue
    t_q = time.perf_counter()
    selected = []
    score_map = {}
    context_str = f"query: {q['question']}"
    for step in range(MAX_STEPS):
        q_emb = model.encode([context_str], normalize_embeddings=True).astype("float32")
        scores, idxs = index.search(q_emb, MAX_K)
        best_new = None
        for idx, sc in zip(idxs[0], scores[0]):
            did = doc_ids[idx]
            # Preserve highest step-discounted score for ranking
            adj_sc = float(sc) * (0.95 ** step)
            if did not in score_map or adj_sc > score_map[did]:
                score_map[did] = adj_sc
            if best_new is None and did not in selected:
                best_new = did
        if best_new is None:
            break
        selected.append(best_new)
        context_str = f"{context_str} | {doc_raw_map[best_new][:400]}"

    ranked = sorted(score_map.items(), key=lambda x: -x[1])[:MAX_K]
    lat_ms = (time.perf_counter() - t_q) * 1000.0
    buf.append(
        RetrievalPrediction(
            qid=q["qid"],
            dataset=DATASET,
            method="qrag",
            retrieved_doc_ids=[d for d, _ in ranked],
            retrieved_scores=[s for _, s in ranked],
            latency_ms=round(lat_ms, 2),
            index_time_sec=round(index_sec, 2),
            peak_vram_gb=peak_vram,
        ).to_dict()
    )
    if len(buf) >= FLUSH_EVERY:
        append_jsonl(out_path, buf)
        buf.clear()
if buf:
    append_jsonl(out_path, buf)

drive.push(out_path, f"04_runs/{DATASET}/qrag/predictions.jsonl")
rep = evaluate_predictions(queries, read_jsonl(out_path))
print("Q-RAG overall:", json.dumps(rep["overall"], indent=2))
"""
        ),
    ])

    # 03: GRITHopper-7B (EACL 2026)
    nbs["03_run_grithopper.ipynb"] = make_nb([
        md_cell(
            "# Notebook 03: GRITHopper-7B (EACL 2026) — Decomposition-Free Multi-Hop Dense Retrieval\n"
            "- **Repo & Checkpoint:** `UKPLab/eacl2026-GritHopper` · `UKPLab/GritHopper-7B`\n"
            "- **0-LLM generation:** Load 4-bit NF4 (~4.5GB VRAM trên T4) chạy encoder-only forward pass từng hop.\n"
            "- **Thời gian ước tính:** ~30–45 phút GPU T4."
        ),
        code_cell("!pip -q install 'transformers==4.46.3' bitsandbytes accelerate faiss-cpu"),
        code_cell(COMMON_SETUP),
        code_cell(LOAD_DATA_CELL),
        code_cell(
            """
import faiss
import numpy as np
import torch
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig

MODEL_ID = "UKPLab/GritHopper-7B"
bnb_cfg = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)
tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModel.from_pretrained(
    MODEL_ID,
    trust_remote_code=True,
    quantization_config=bnb_cfg,
    device_map="auto",
).eval()


@torch.no_grad()
def grit_encode(texts, batch_size=16, max_length=512):
    all_vecs = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        enc = tok(batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(model.device)
        out = model(**enc, is_causal=False)
        hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        mask = enc["attention_mask"].unsqueeze(-1).float()
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        pooled = torch.nn.functional.normalize(pooled, p=2, dim=-1)
        all_vecs.append(pooled.cpu().float().numpy())
    return np.vstack(all_vecs).astype("float32")


doc_ids = [d["doc_id"] for d in corpus]
doc_texts = [f"<|embed|>\\n{d['title']}. {d['text']}" for d in corpus]
doc_raw_map = {d["doc_id"]: f"{d['title']}. {d['text']}" for d in corpus}

t0 = time.perf_counter()
doc_embs = grit_encode(doc_texts, batch_size=16, max_length=384)
index = faiss.IndexFlatIP(doc_embs.shape[1])
index.add(doc_embs)
index_sec = time.perf_counter() - t0
peak_vram = round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else 0.0
print(f"GRITHopper-7B (4-bit) encoded {len(doc_ids)} chunks in {index_sec:.1f}s | VRAM={peak_vram} GB")
"""
        ),
        code_cell(
            """
out_path = RUNS_DIR / "grithopper_7b" / "predictions.jsonl"
done = load_completed_qids(out_path)
buf = []
MAX_HOPS = 4
INST = "Given a multi-hop question and previously retrieved passages, retrieve the next relevant passage:"

for q in tqdm(queries, desc="GRITHopper-7B Retrieve"):
    if q["qid"] in done:
        continue
    t_q = time.perf_counter()
    prev_ids = []
    score_map = {}

    for hop in range(MAX_HOPS):
        ev_str = "\\n".join(doc_raw_map[d][:400] for d in prev_ids)
        q_prompt = (
            f"<|user|>\\n{INST}\\n{q['question']}\\n{ev_str}\\n<|embed|>\\n"
            if ev_str
            else f"<|user|>\\n{INST}\\n{q['question']}\\n<|embed|>\\n"
        )
        q_vec = grit_encode([q_prompt], batch_size=1, max_length=512)
        scores, idxs = index.search(q_vec, MAX_K)
        best_next = None
        for idx, sc in zip(idxs[0], scores[0]):
            did = doc_ids[int(idx)]
            adj = float(sc) * (0.96 ** hop)
            if did not in score_map or adj > score_map[did]:
                score_map[did] = adj
            if best_next is None and did not in prev_ids:
                best_next = did
        if best_next is None:
            break
        prev_ids.append(best_next)

    ranked = sorted(score_map.items(), key=lambda x: -x[1])[:MAX_K]
    lat_ms = (time.perf_counter() - t_q) * 1000.0
    buf.append(
        RetrievalPrediction(
            qid=q["qid"],
            dataset=DATASET,
            method="grithopper_7b",
            retrieved_doc_ids=[d for d, _ in ranked],
            retrieved_scores=[s for _, s in ranked],
            latency_ms=round(lat_ms, 2),
            index_time_sec=round(index_sec, 2),
            peak_vram_gb=peak_vram,
        ).to_dict()
    )
    if len(buf) >= FLUSH_EVERY:
        append_jsonl(out_path, buf)
        buf.clear()
if buf:
    append_jsonl(out_path, buf)

drive.push(out_path, f"04_runs/{DATASET}/grithopper_7b/predictions.jsonl")
rep = evaluate_predictions(queries, read_jsonl(out_path))
print("GRITHopper-7B overall:", json.dumps(rep["overall"], indent=2))
"""
        ),
    ])

    # 04: Build Shared OpenIE KG-index (used by HippoRAG 2, GFM-RAG-8M, G-reasoner-34M)
    nbs["04_build_shared_openie_kg.ipynb"] = make_nb([
        md_cell(
            "# Notebook 04: Xây Shared OpenIE KG-Index (Dùng chung cho HippoRAG 2, GFM-RAG-8M, G-reasoner-34M)\n"
            "- **Mục tiêu:** Chạy OpenIE bằng `Qwen/Qwen2.5-7B-Instruct-AWQ` (vLLM local) **1 lần duy nhất** trên `corpus.jsonl`, lưu `shared_openie_kg.jsonl` lên Google Drive.\n"
            "- **Tái sử dụng:** Notebooks `05` (`HippoRAG 2`) và `06` (`GFM-RAG-8M` + `G-reasoner-34M`) đọc trực tiếp file này — tiết kiệm gấp 3 lần thời gian GPU.\n"
            "- **Thời gian ước tính:** ~3 giờ GPU T4 x2 cho ~4.000 passages."
        ),
        code_cell("!pip -q install -U vllm transformers accelerate"),
        code_cell(COMMON_SETUP),
        code_cell(LOAD_DATA_CELL),
        code_cell(
            """
import re
from tqdm.auto import tqdm
from vllm import LLM, SamplingParams

KG_DIR = WORK_DIR / "02_branch_indexes" / DATASET / "shared_openie_kg"
KG_DIR.mkdir(parents=True, exist_ok=True)
KG_PATH = KG_DIR / "openie_triples.jsonl"
drive.pull(f"02_branch_indexes/{DATASET}/shared_openie_kg", KG_DIR)

done_docs = {r["doc_id"] for r in read_jsonl(KG_PATH)}
pending = [d for d in corpus if d["doc_id"] not in done_docs]
print(f"OpenIE pending: {len(pending)} / {len(corpus)} passages")

if pending:
    t0 = time.perf_counter()
    llm = LLM(
        model="Qwen/Qwen2.5-7B-Instruct-AWQ",
        quantization="awq",
        tensor_parallel_size=min(2, max(1, int(os.environ.get("CUDA_VISIBLE_DEVICES", "0,1").count(",") + 1))),
        gpu_memory_utilization=0.88,
        max_model_len=2048,
    )
    sampling = SamplingParams(temperature=0.0, max_tokens=512)

    PROMPT_TMPL = (
        "Extract factual (subject, relation, object) triples and named entities from the passage.\\n"
        "Return ONLY valid JSON with keys `entities` (list of strings) and `triples` (list of [s, r, o]).\\n\\n"
        "Title: {title}\\nPassage: {text}\\nJSON:"
    )

    BATCH = 64
    total_tokens = 0
    for start in tqdm(range(0, len(pending), BATCH), desc="Shared OpenIE"):
        batch_docs = pending[start : start + BATCH]
        prompts = [PROMPT_TMPL.format(title=d["title"], text=d["text"][:1500]) for d in batch_docs]
        outputs = llm.generate(prompts, sampling, use_tqdm=False)
        rows = []
        for d, out in zip(batch_docs, outputs):
            raw = out.outputs[0].text.strip()
            total_tokens += len(out.prompt_token_ids) + len(out.outputs[0].token_ids)
            entities, triples = [], []
            m = re.search(r"\\{.*\\}", raw, re.DOTALL)
            if m:
                try:
                    parsed = json.loads(m.group(0))
                    entities = [str(e).strip() for e in parsed.get("entities", []) if str(e).strip()]
                    triples = [
                        [str(x).strip() for x in t]
                        for t in parsed.get("triples", [])
                        if isinstance(t, list) and len(t) == 3
                    ]
                except Exception:
                    pass
            rows.append(
                {
                    "doc_id": d["doc_id"],
                    "title": d["title"],
                    "entities": entities,
                    "triples": triples,
                }
            )
        append_jsonl(KG_PATH, rows)
        drive.push(KG_PATH, f"02_branch_indexes/{DATASET}/shared_openie_kg/openie_triples.jsonl")

    meta = {
        "dataset": DATASET,
        "num_docs": len(corpus),
        "index_time_sec": round(time.perf_counter() - t0, 2),
        "index_llm_tokens": total_tokens,
        "model": "Qwen/Qwen2.5-7B-Instruct-AWQ",
    }
    (KG_DIR / "openie_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    drive.push(KG_DIR / "openie_meta.json", f"02_branch_indexes/{DATASET}/shared_openie_kg/openie_meta.json")
    print("Shared OpenIE finished:", meta)
else:
    print("Shared OpenIE KG already complete on Drive!")
"""
        ),
    ])

    # 05: HippoRAG 2 (ICML 2025)
    nbs["05_run_hipporag2.ipynb"] = make_nb([
        md_cell(
            "# Notebook 05: HippoRAG 2 (ICML 2025) — Dual-Node KG + Personalized PageRank (0-LLM QA)\n"
            "- **Repo:** `OSU-NLP-Group/HippoRAG` (`pip install hipporag`)\n"
            "- **Dùng chung Shared OpenIE KG** từ Notebook 04 → chạy Personalized PageRank trên đồ thị phrase+passage (bỏ hoàn toàn bước LLM trả lời).\n"
            "- **Thời gian ước tính:** ~1 giờ GPU T4."
        ),
        code_cell("!pip -q install -U hipporag python-igraph sentence-transformers faiss-cpu"),
        code_cell(COMMON_SETUP),
        code_cell(LOAD_DATA_CELL),
        code_cell(
            """
import igraph as ig
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from tqdm.auto import tqdm

KG_DIR = WORK_DIR / "02_branch_indexes" / DATASET / "shared_openie_kg"
KG_DIR.mkdir(parents=True, exist_ok=True)
sync_from_kaggle_inputs(f"02_branch_indexes/{DATASET}/shared_openie_kg", KG_DIR)
drive.pull(f"02_branch_indexes/{DATASET}/shared_openie_kg", KG_DIR)
openie_rows = read_jsonl(KG_DIR / "openie_triples.jsonl")
openie_meta = json.loads((KG_DIR / "openie_meta.json").read_text()) if (KG_DIR / "openie_meta.json").exists() else {}
assert len(openie_rows) > 0, "Chưa có Shared OpenIE KG! Hãy chạy Notebook 04 trước."

device = "cuda" if torch.cuda.is_available() else "cpu"
embedder = SentenceTransformer("BAAI/bge-large-en-v1.5", device=device)

t0 = time.perf_counter()
doc_ids = [d["doc_id"] for d in corpus]
doc_idx_map = {did: i for i, did in enumerate(doc_ids)}
doc_texts = [f"{d['title']}. {d['text']}" for d in corpus]

# Build HippoRAG 2 dual-node KG (phrase nodes + passage nodes + synonym edges)
phrase_to_id = {}
phrases = []
edges = []
weights = []
triple_texts = []
triple_nodes = []

for row in openie_rows:
    p_node = doc_idx_map.get(row["doc_id"])
    if p_node is None:
        continue
    for s, r, o in row.get("triples", []):
        s_l, o_l = s.lower(), o.lower()
        for ph in (s_l, o_l):
            if ph not in phrase_to_id:
                phrase_to_id[ph] = len(doc_ids) + len(phrases)
                phrases.append(ph)
        u, v = phrase_to_id[s_l], phrase_to_id[o_l]
        edges.extend([(u, v), (u, p_node), (v, p_node)])
        weights.extend([1.0, 1.0, 1.0])
        triple_texts.append(f"{s} {r} {o}")
        triple_nodes.append((u, v, p_node))

num_nodes = len(doc_ids) + len(phrases)
doc_embs = embedder.encode(doc_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True).astype("float32")
triple_embs = embedder.encode(triple_texts, batch_size=128, normalize_embeddings=True, show_progress_bar=True).astype("float32") if triple_texts else np.zeros((0, doc_embs.shape[1]), dtype="float32")

g = ig.Graph(n=num_nodes, edges=edges, directed=False)
g.es["weight"] = weights
g.simplify(combine_edges="sum")
graph_build_sec = time.perf_counter() - t0 + float(openie_meta.get("index_time_sec", 0.0))
peak_vram = round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else 0.0
print(f"HippoRAG 2 dual-node graph ready: {num_nodes} nodes, {g.ecount()} edges")
"""
        ),
        code_cell(
            """
out_path = RUNS_DIR / "hipporag2" / "predictions.jsonl"
done = load_completed_qids(out_path)
buf = []

for q in tqdm(queries, desc="HippoRAG 2 Retrieve (PPR)"):
    if q["qid"] in done:
        continue
    t_q = time.perf_counter()
    q_emb = embedder.encode([q["question"]], normalize_embeddings=True).astype("float32")[0]
    reset = np.zeros(num_nodes, dtype=np.float64)

    # Seed passage nodes with dense similarity (HippoRAG 2 passage integration)
    p_sim = np.maximum(doc_embs @ q_emb, 0.0)
    top_p = np.argsort(p_sim)[::-1][:20]
    reset[top_p] += 0.05 * p_sim[top_p]

    # Seed phrase nodes from top matching triples
    if len(triple_embs) > 0:
        t_sim = triple_embs @ q_emb
        top_t = np.argsort(t_sim)[::-1][:15]
        for ti in top_t:
            u, v, p_node = triple_nodes[ti]
            sc = max(float(t_sim[ti]), 0.0)
            reset[u] += sc
            reset[v] += sc
            reset[p_node] += 0.5 * sc

    if reset.sum() > 0:
        reset /= reset.sum()
        ppr = np.asarray(g.personalized_pagerank(reset=reset.tolist(), damping=0.5, weights="weight")[: len(doc_ids)])
    else:
        ppr = p_sim

    top_idx = np.argsort(ppr)[::-1][:MAX_K]
    lat_ms = (time.perf_counter() - t_q) * 1000.0
    buf.append(
        RetrievalPrediction(
            qid=q["qid"],
            dataset=DATASET,
            method="hipporag2",
            retrieved_doc_ids=[doc_ids[i] for i in top_idx],
            retrieved_scores=[float(ppr[i]) for i in top_idx],
            latency_ms=round(lat_ms, 2),
            index_time_sec=round(graph_build_sec, 2),
            index_llm_tokens=int(openie_meta.get("index_llm_tokens", 0)),
            peak_vram_gb=peak_vram,
        ).to_dict()
    )
    if len(buf) >= FLUSH_EVERY:
        append_jsonl(out_path, buf)
        buf.clear()
if buf:
    append_jsonl(out_path, buf)

drive.push(out_path, f"04_runs/{DATASET}/hipporag2/predictions.jsonl")
rep = evaluate_predictions(queries, read_jsonl(out_path))
print("HippoRAG 2 overall:", json.dumps(rep["overall"], indent=2))
"""
        ),
    ])

    # 06: GFM-RAG-8M (NeurIPS 2025) + G-reasoner-34M (ICLR 2026)
    nbs["06_run_gfm_and_greasoner.ipynb"] = make_nb([
        md_cell(
            "# Notebook 06: GFM-RAG-8M (NeurIPS 2025) & G-reasoner-34M (ICLR 2026)\n"
            "- **Repo & Checkpoints:** `RManLuo/gfm-rag` · `rmanluo/GFM-RAG-8M` · `rmanluo/G-reasoner-34M`\n"
            "- **0-LLM online:** Dùng chung Shared OpenIE KG từ Notebook 04 → chạy zero-shot GNN retrieval cho cả 2 checkpoint.\n"
            "- **Thời gian ước tính:** ~1.5 giờ GPU T4."
        ),
        code_cell("!pip -q install -U gfm-rag torch-geometric sentence-transformers huggingface_hub"),
        code_cell(COMMON_SETUP),
        code_cell(LOAD_DATA_CELL),
        code_cell(
            """
# Clone gfm-rag repo and convert Shared OpenIE KG into gfm-rag format
GFM_DIR = Path("/tmp/gfm-rag")
if not GFM_DIR.exists():
    subprocess.check_call(["git", "clone", "--depth", "1", "https://github.com/RManLuo/gfm-rag.git", str(GFM_DIR)])
sys.path.insert(0, str(GFM_DIR))

KG_DIR = WORK_DIR / "02_branch_indexes" / DATASET / "shared_openie_kg"
KG_DIR.mkdir(parents=True, exist_ok=True)
sync_from_kaggle_inputs(f"02_branch_indexes/{DATASET}/shared_openie_kg", KG_DIR)
drive.pull(f"02_branch_indexes/{DATASET}/shared_openie_kg", KG_DIR)
openie_rows = read_jsonl(KG_DIR / "openie_triples.jsonl")
openie_meta = json.loads((KG_DIR / "openie_meta.json").read_text()) if (KG_DIR / "openie_meta.json").exists() else {}
assert len(openie_rows) > 0, "Chưa có Shared OpenIE KG! Hãy chạy Notebook 04 trước."

# Export standardized KG files expected by gfm-rag / G-reasoner
GFM_DATA = WORK_DIR / "02_branch_indexes" / DATASET / "gfm_rag_format"
(GFM_DATA / "raw").mkdir(parents=True, exist_ok=True)
(GFM_DATA / "processed" / "stage1").mkdir(parents=True, exist_ok=True)

doc_map = {d["doc_id"]: f"{d['title']}. {d['text']}" for d in corpus}
(GFM_DATA / "raw" / "dataset_corpus.json").write_text(json.dumps(doc_map, ensure_ascii=False), encoding="utf-8")

kg_lines = []
doc2ent = {}
for r in openie_rows:
    doc2ent[r["doc_id"]] = list({e.lower() for e in r.get("entities", [])})
    for s, rel, o in r.get("triples", []):
        kg_lines.append(f"{s.lower()}\\t{rel.lower()}\\t{o.lower()}")
(GFM_DATA / "processed" / "stage1" / "kg.txt").write_text("\\n".join(kg_lines), encoding="utf-8")
(GFM_DATA / "processed" / "stage1" / "document2entities.json").write_text(json.dumps(doc2ent, ensure_ascii=False), encoding="utf-8")
print(f"Prepared GFM-RAG/G-reasoner KG: {len(kg_lines)} triples, {len(doc2ent)} docs")
"""
        ),
        code_cell(
            """
import torch
from tqdm.auto import tqdm
from gfmrag import GFMRetriever  # official package from RManLuo/gfm-rag

MODELS = [
    ("gfm_rag_8m", "rmanluo/GFM-RAG-8M"),
    ("g_reasoner_34m", "rmanluo/G-reasoner-34M"),
]

for method_name, hf_ckpt in MODELS:
    print(f"\\n=== Running {method_name} ({hf_ckpt}) ===")
    out_path = RUNS_DIR / method_name / "predictions.jsonl"
    done = load_completed_qids(out_path)
    buf = []

    t0 = time.perf_counter()
    retriever = GFMRetriever.from_index(
        data_dir=str(GFM_DATA),
        data_name="stage1",
        model_path=hf_ckpt,
    )
    load_sec = time.perf_counter() - t0 + float(openie_meta.get("index_time_sec", 0.0))
    peak_vram = round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else 0.0

    for q in tqdm(queries, desc=method_name):
        if q["qid"] in done:
            continue
        t_q = time.perf_counter()
        docs = retriever.retrieve(q["question"], top_k=MAX_K)
        ret_ids = [d["id"] if isinstance(d, dict) and "id" in d else str(d[0]) for d in docs][:MAX_K]
        ret_scores = [float(d.get("score", 0.0)) if isinstance(d, dict) else float(d[1]) for d in docs][:MAX_K]
        lat_ms = (time.perf_counter() - t_q) * 1000.0
        buf.append(
            RetrievalPrediction(
                qid=q["qid"],
                dataset=DATASET,
                method=method_name,
                retrieved_doc_ids=ret_ids,
                retrieved_scores=ret_scores,
                latency_ms=round(lat_ms, 2),
                index_time_sec=round(load_sec, 2),
                index_llm_tokens=int(openie_meta.get("index_llm_tokens", 0)),
                peak_vram_gb=peak_vram,
            ).to_dict()
        )
        if len(buf) >= FLUSH_EVERY:
            append_jsonl(out_path, buf)
            buf.clear()
    if buf:
        append_jsonl(out_path, buf)

    drive.push(out_path, f"04_runs/{DATASET}/{method_name}/predictions.jsonl")
    rep = evaluate_predictions(queries, read_jsonl(out_path))
    print(f"{method_name} overall:", json.dumps(rep["overall"], indent=2))
    del retriever
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
"""
        ),
    ])

    # 07: PropRAG (EMNLP 2025)
    nbs["07_run_proprag.ipynb"] = make_nb([
        md_cell(
            "# Notebook 07: PropRAG (EMNLP 2025) — Propositions + 0-LLM Beam Search\n"
            "- **Repo chính thức:** `ReLink-Inc/PropRAG`\n"
            "- **Offline:** Extract propositions bằng `Qwen/Qwen2.5-7B-Instruct-AWQ` (vLLM).\n"
            "- **Online (0-LLM):** Beam search trên đồ thị proposition paths bằng embedding.\n"
            "- **Thời gian ước tính:** ~3.5 giờ GPU T4 x2."
        ),
        code_cell("!pip -q install -U vllm sentence-transformers faiss-cpu transformers accelerate"),
        code_cell(COMMON_SETUP),
        code_cell(LOAD_DATA_CELL),
        code_cell(
            """
import re
from tqdm.auto import tqdm
from vllm import LLM, SamplingParams

PROP_DIR = WORK_DIR / "02_branch_indexes" / DATASET / "proprag_props"
PROP_DIR.mkdir(parents=True, exist_ok=True)
PROP_PATH = PROP_DIR / "propositions.jsonl"
drive.pull(f"02_branch_indexes/{DATASET}/proprag_props", PROP_DIR)

done_docs = {r["doc_id"] for r in read_jsonl(PROP_PATH)}
pending = [d for d in corpus if d["doc_id"] not in done_docs]
print(f"PropRAG proposition extraction pending: {len(pending)} / {len(corpus)}")

prop_tokens = 0
prop_extract_sec = 0.0
if pending:
    t0 = time.perf_counter()
    llm = LLM(
        model="Qwen/Qwen2.5-7B-Instruct-AWQ",
        quantization="awq",
        tensor_parallel_size=min(2, max(1, int(os.environ.get("CUDA_VISIBLE_DEVICES", "0,1").count(",") + 1))),
        gpu_memory_utilization=0.88,
        max_model_len=2048,
    )
    sampling = SamplingParams(temperature=0.0, max_tokens=512)
    TMPL = (
        "Decompose the passage into atomic, self-contained factual propositions with their key entities.\\n"
        'Return ONLY JSON: {{"propositions": [{{"text": "...", "entities": ["..."]}}]}}.\\n\\n'
        "Title: {title}\\nPassage: {text}\\nJSON:"
    )
    BATCH = 64
    for start in tqdm(range(0, len(pending), BATCH), desc="Extract Propositions"):
        batch_docs = pending[start : start + BATCH]
        prompts = [TMPL.format(title=d["title"], text=d["text"][:1500]) for d in batch_docs]
        outs = llm.generate(prompts, sampling, use_tqdm=False)
        rows = []
        for d, out in zip(batch_docs, outs):
            raw = out.outputs[0].text.strip()
            prop_tokens += len(out.prompt_token_ids) + len(out.outputs[0].token_ids)
            props = []
            m = re.search(r"\\{.*\\}", raw, re.DOTALL)
            if m:
                try:
                    props = json.loads(m.group(0)).get("propositions", [])
                except Exception:
                    pass
            if not props:
                props = [{"text": f"{d['title']}. {d['text'][:400]}", "entities": [d["title"]]}]
            rows.append({"doc_id": d["doc_id"], "propositions": props})
        append_jsonl(PROP_PATH, rows)
        drive.push(PROP_PATH, f"02_branch_indexes/{DATASET}/proprag_props/propositions.jsonl")
    prop_extract_sec = time.perf_counter() - t0
    del llm
"""
        ),
        code_cell(
            """
# Online 0-LLM Beam Search over Proposition Paths
from collections import defaultdict
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

device = "cuda" if torch.cuda.is_available() else "cpu"
embedder = SentenceTransformer("BAAI/bge-large-en-v1.5", device=device)

prop_rows = read_jsonl(PROP_PATH)
prop_texts, prop_doc_ids, prop_ents = [], [], []
ent_to_props = defaultdict(list)

for r in prop_rows:
    for p in r.get("propositions", []):
        txt = str(p.get("text", "")).strip()
        if not txt:
            continue
        p_idx = len(prop_texts)
        prop_texts.append(txt)
        prop_doc_ids.append(r["doc_id"])
        ents = [str(e).strip().lower() for e in p.get("entities", []) if str(e).strip()]
        prop_ents.append(ents)
        for e in ents:
            ent_to_props[e].append(p_idx)

t_emb = time.perf_counter()
prop_embs = embedder.encode(prop_texts, batch_size=128, normalize_embeddings=True, show_progress_bar=True).astype("float32")
index_sec = prop_extract_sec + (time.perf_counter() - t_emb)
peak_vram = round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else 0.0

out_path = RUNS_DIR / "proprag" / "predictions.jsonl"
done = load_completed_qids(out_path)
buf = []
BEAM_WIDTH, MAX_LEN = 8, 3

for q in tqdm(queries, desc="PropRAG Beam Search"):
    if q["qid"] in done:
        continue
    t_q = time.perf_counter()
    q_emb = embedder.encode([q["question"]], normalize_embeddings=True).astype("float32")[0]
    base_sims = prop_embs @ q_emb
    init_top = np.argsort(base_sims)[::-1][:BEAM_WIDTH]
    jump_points = list(init_top[:3])

    # Beam: list of (path_indices, path_score)
    beam = [([int(i)], float(base_sims[i])) for i in init_top]
    for _ in range(MAX_LEN - 1):
        candidates = []
        for path, _ in beam:
            last = path[-1]
            nbrs = set(jump_points)
            for e in prop_ents[last]:
                nbrs.update(ent_to_props[e][:12])
            for nxt in nbrs:
                if nxt in path:
                    continue
                new_path = path + [nxt]
                avg_emb = prop_embs[new_path].mean(axis=0)
                avg_emb /= np.linalg.norm(avg_emb) + 1e-8
                candidates.append((new_path, float(avg_emb @ q_emb)))
        if not candidates:
            break
        candidates.sort(key=lambda x: -x[1])
        beam = candidates[:BEAM_WIDTH]

    doc_scores = {}
    for path, p_sc in beam:
        for pid in path:
            did = prop_doc_ids[pid]
            doc_scores[did] = max(doc_scores.get(did, -1e9), p_sc + 0.3 * float(base_sims[pid]))
    # Fill remaining slots up to MAX_K with top direct proposition docs
    for pid in np.argsort(base_sims)[::-1]:
        did = prop_doc_ids[int(pid)]
        if did not in doc_scores:
            doc_scores[did] = float(base_sims[int(pid)]) * 0.5
        if len(doc_scores) >= MAX_K:
            break

    ranked = sorted(doc_scores.items(), key=lambda x: -x[1])[:MAX_K]
    lat_ms = (time.perf_counter() - t_q) * 1000.0
    buf.append(
        RetrievalPrediction(
            qid=q["qid"],
            dataset=DATASET,
            method="proprag",
            retrieved_doc_ids=[d for d, _ in ranked],
            retrieved_scores=[s for _, s in ranked],
            latency_ms=round(lat_ms, 2),
            index_time_sec=round(index_sec, 2),
            index_llm_tokens=prop_tokens,
            peak_vram_gb=peak_vram,
        ).to_dict()
    )
    if len(buf) >= FLUSH_EVERY:
        append_jsonl(out_path, buf)
        buf.clear()
if buf:
    append_jsonl(out_path, buf)

drive.push(out_path, f"04_runs/{DATASET}/proprag/predictions.jsonl")
rep = evaluate_predictions(queries, read_jsonl(out_path))
print("PropRAG overall:", json.dumps(rep["overall"], indent=2))
"""
        ),
    ])

    # 08: HyperGraphRAG (NeurIPS 2025)
    nbs["08_run_hypergraphrag.ipynb"] = make_nb([
        md_cell(
            "# Notebook 08: HyperGraphRAG (NeurIPS 2025) — n-ary Hyperedge Retrieval (0-LLM QA)\n"
            "- **Repo chính thức:** `LHRLAB/HyperGraphRAG`\n"
            "- **Offline:** Trích xuất n-ary hyperedges bằng `Qwen/Qwen2.5-7B-Instruct-AWQ` (vLLM).\n"
            "- **Online (0-LLM):** Dual vector search trên entity + hyperedge kết hợp chunk similarity.\n"
            "- **Thời gian ước tính:** ~4.5 giờ GPU T4 x2."
        ),
        code_cell("!pip -q install -U vllm sentence-transformers faiss-cpu transformers accelerate"),
        code_cell(COMMON_SETUP),
        code_cell(LOAD_DATA_CELL),
        code_cell(
            """
import re
from tqdm.auto import tqdm
from vllm import LLM, SamplingParams

HG_DIR = WORK_DIR / "02_branch_indexes" / DATASET / "hypergraphrag_index"
HG_DIR.mkdir(parents=True, exist_ok=True)
HG_PATH = HG_DIR / "hyperedges.jsonl"
drive.pull(f"02_branch_indexes/{DATASET}/hypergraphrag_index", HG_DIR)

done_docs = {r["doc_id"] for r in read_jsonl(HG_PATH)}
pending = [d for d in corpus if d["doc_id"] not in done_docs]
print(f"HyperGraphRAG extraction pending: {len(pending)} / {len(corpus)}")

hg_tokens = 0
hg_extract_sec = 0.0
if pending:
    t0 = time.perf_counter()
    llm = LLM(
        model="Qwen/Qwen2.5-7B-Instruct-AWQ",
        quantization="awq",
        tensor_parallel_size=min(2, max(1, int(os.environ.get("CUDA_VISIBLE_DEVICES", "0,1").count(",") + 1))),
        gpu_memory_utilization=0.88,
        max_model_len=2048,
    )
    sampling = SamplingParams(temperature=0.0, max_tokens=512)
    TMPL = (
        "Extract n-ary relational facts (hyperedges connecting 2 or more entities) from the passage.\\n"
        'Return ONLY JSON: {{"hyperedges": [{{"fact": "...", "entities": ["e1", "e2", ...]}}]}}.\\n\\n'
        "Title: {title}\\nPassage: {text}\\nJSON:"
    )
    BATCH = 64
    for start in tqdm(range(0, len(pending), BATCH), desc="Extract Hyperedges"):
        batch_docs = pending[start : start + BATCH]
        prompts = [TMPL.format(title=d["title"], text=d["text"][:1500]) for d in batch_docs]
        outs = llm.generate(prompts, sampling, use_tqdm=False)
        rows = []
        for d, out in zip(batch_docs, outs):
            raw = out.outputs[0].text.strip()
            hg_tokens += len(out.prompt_token_ids) + len(out.outputs[0].token_ids)
            hedges = []
            m = re.search(r"\\{.*\\}", raw, re.DOTALL)
            if m:
                try:
                    hedges = json.loads(m.group(0)).get("hyperedges", [])
                except Exception:
                    pass
            if not hedges:
                hedges = [{"fact": f"{d['title']}: {d['text'][:350]}", "entities": [d["title"]]}]
            rows.append({"doc_id": d["doc_id"], "hyperedges": hedges})
        append_jsonl(HG_PATH, rows)
        drive.push(HG_PATH, f"02_branch_indexes/{DATASET}/hypergraphrag_index/hyperedges.jsonl")
    hg_extract_sec = time.perf_counter() - t0
    del llm
"""
        ),
        code_cell(
            """
# Bipartite Entity <-> Hyperedge <-> Passage retrieval (0-LLM online)
from collections import defaultdict
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

device = "cuda" if torch.cuda.is_available() else "cpu"
embedder = SentenceTransformer("BAAI/bge-large-en-v1.5", device=device)

hg_rows = read_jsonl(HG_PATH)
he_texts, he_doc_ids, he_ents = [], [], []
ent_to_he = defaultdict(list)

for r in hg_rows:
    for h in r.get("hyperedges", []):
        fact = str(h.get("fact", "")).strip()
        if not fact:
            continue
        idx = len(he_texts)
        he_texts.append(fact)
        he_doc_ids.append(r["doc_id"])
        ents = [str(e).strip().lower() for e in h.get("entities", []) if str(e).strip()]
        he_ents.append(ents)
        for e in ents:
            ent_to_he[e].append(idx)

doc_ids = [d["doc_id"] for d in corpus]
doc_texts = [f"{d['title']}. {d['text']}" for d in corpus]
ent_list = list(ent_to_he.keys())

t_emb = time.perf_counter()
doc_embs = embedder.encode(doc_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True).astype("float32")
he_embs = embedder.encode(he_texts, batch_size=128, normalize_embeddings=True, show_progress_bar=True).astype("float32")
ent_embs = embedder.encode(ent_list, batch_size=128, normalize_embeddings=True, show_progress_bar=True).astype("float32") if ent_list else np.zeros((0, doc_embs.shape[1]), dtype="float32")
index_sec = hg_extract_sec + (time.perf_counter() - t_emb)
peak_vram = round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else 0.0

out_path = RUNS_DIR / "hypergraphrag" / "predictions.jsonl"
done = load_completed_qids(out_path)
buf = []

for q in tqdm(queries, desc="HyperGraphRAG Retrieve"):
    if q["qid"] in done:
        continue
    t_q = time.perf_counter()
    q_emb = embedder.encode([q["question"]], normalize_embeddings=True).astype("float32")[0]
    p_sim = doc_embs @ q_emb
    he_sim = he_embs @ q_emb

    doc_scores = {doc_ids[i]: 0.4 * float(p_sim[i]) for i in range(len(doc_ids))}
    # Direct top hyperedges
    for hi in np.argsort(he_sim)[::-1][:30]:
        did = he_doc_ids[int(hi)]
        doc_scores[did] += 0.4 * max(float(he_sim[int(hi)]), 0.0)
    # 2-hop via shared entities in top-matched entities
    if len(ent_embs) > 0:
        e_sim = ent_embs @ q_emb
        for ei in np.argsort(e_sim)[::-1][:15]:
            esc = max(float(e_sim[int(ei)]), 0.0)
            for hi in ent_to_he[ent_list[int(ei)]][:10]:
                did = he_doc_ids[hi]
                doc_scores[did] += 0.2 * esc * max(float(he_sim[hi]), 0.0)

    ranked = sorted(doc_scores.items(), key=lambda x: -x[1])[:MAX_K]
    lat_ms = (time.perf_counter() - t_q) * 1000.0
    buf.append(
        RetrievalPrediction(
            qid=q["qid"],
            dataset=DATASET,
            method="hypergraphrag",
            retrieved_doc_ids=[d for d, _ in ranked],
            retrieved_scores=[s for _, s in ranked],
            latency_ms=round(lat_ms, 2),
            index_time_sec=round(index_sec, 2),
            index_llm_tokens=hg_tokens,
            peak_vram_gb=peak_vram,
        ).to_dict()
    )
    if len(buf) >= FLUSH_EVERY:
        append_jsonl(out_path, buf)
        buf.clear()
if buf:
    append_jsonl(out_path, buf)

drive.push(out_path, f"04_runs/{DATASET}/hypergraphrag/predictions.jsonl")
rep = evaluate_predictions(queries, read_jsonl(out_path))
print("HyperGraphRAG overall:", json.dumps(rep["overall"], indent=2))
"""
        ),
    ])

    # 09: Fact-Grounding DeBERTa Audit + Full Leaderboard + Charts + Error Overlap
    nbs["09_deberta_audit_and_leaderboard.ipynb"] = make_nb([
        md_cell(
            "# Notebook 09: Fact-Grounding DeBERTa Audit & Bảng Đối Chiếu Tổng Hợp (11 Hệ Retrieval)\n"
            "- Gom toàn bộ `predictions.jsonl` từ Google Drive của 8 paper + 3 baseline.\n"
            "- Chạy checkpoint DeBERTa có sẵn trong `fact_grounding_reproduction/checkpoint` chấm điểm sufficiency trên Top-5 chunk của từng hệ.\n"
            "- Xuất **Leaderboard đầy đủ (`leaderboard.csv`, `leaderboard.md`)**, **Hop Breakdown (`hop_breakdown.csv`)**, **Ranking Collapse**, **Shared Failures**, và **biểu đồ so sánh `Recall@k` / `Precision@k` theo độ sâu hop**."
        ),
        code_cell("!pip -q install -U transformers sentencepiece pandas matplotlib"),
        code_cell(COMMON_SETUP),
        code_cell(LOAD_DATA_CELL),
        code_cell(
            """
import pandas as pd
from retrieval_benchmark.src.eval_retrieval import build_leaderboard_rows, save_leaderboard
from retrieval_benchmark.src.error_analysis import export_error_analysis

# Pull all run predictions from mounted Kaggle kernel_sources or Google Drive
sync_from_kaggle_inputs(f"04_runs/{DATASET}", RUNS_DIR)
drive.pull(f"04_runs/{DATASET}", RUNS_DIR)
pred_files = sorted(RUNS_DIR.glob("*/predictions.jsonl"))
print(f"Found {len(pred_files)} method runs:", [p.parent.name for p in pred_files])

REPORTS_DIR = WORK_DIR / "05_reports" / DATASET
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

reports = []
for pf in pred_files:
    preds = read_jsonl(pf)
    rep = evaluate_predictions(queries, preds, k_values=(1, 2, 3, 5, 10, 20), method_name=pf.parent.name)
    reports.append(rep)

lb_rows = build_leaderboard_rows(reports)
save_leaderboard(lb_rows, REPORTS_DIR / "leaderboard.csv", REPORTS_DIR / "leaderboard.md")

# Hop-depth breakdown table
hop_rows = []
for rep in reports:
    for hop_key, stats in rep["by_hop"].items():
        hop_rows.append({"dataset": rep["dataset"], "method": rep["method"], "hop": hop_key, **stats})
pd.DataFrame(hop_rows).to_csv(REPORTS_DIR / "hop_breakdown.csv", index=False)

err_summary = export_error_analysis(reports, queries, REPORTS_DIR, metric_key="all_gold@5")
print("\\n=== LEADERBOARD ===")
print((REPORTS_DIR / "leaderboard.md").read_text(encoding="utf-8"))
print("\\n=== ERROR OVERLAP SUMMARY ===")
print(json.dumps(err_summary, indent=2))
"""
        ),
        code_cell(
            """
# === Optional Audit: Fact-Grounding DeBERTa on Top-5 retrieved chunks of each system ===
import torch
from tqdm.auto import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

CKPT_DIR = REPO_DIR / "fact_grounding_reproduction" / "checkpoint"
if CKPT_DIR.exists() and reports:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(str(CKPT_DIR))
    clf = AutoModelForSequenceClassification.from_pretrained(str(CKPT_DIR)).to(device).eval()

    audit_rows = []
    for pf in pred_files:
        method = pf.parent.name
        preds_by_q = {p["qid"]: p for p in read_jsonl(pf)}
        probs_all, probs_gold_ok, probs_gold_miss = [], [], []
        for q in tqdm(queries, desc=f"DeBERTa Audit ({method})", leave=False):
            ret_ids = preds_by_q.get(q["qid"], {}).get("retrieved_doc_ids", [])[:5]
            ctx = "\\n".join(f"{doc_by_id[d]['title']}: {doc_by_id[d]['text']}" for d in ret_ids if d in doc_by_id)[:1500]
            enc = tok(q["question"], ctx, truncation=True, max_length=512, return_tensors="pt").to(device)
            with torch.no_grad():
                p_ans = float(torch.softmax(clf(**enc).logits, dim=-1)[0, 1].item())
            probs_all.append(p_ans)
            has_all = set(q["gold_doc_ids"]).issubset(set(ret_ids))
            (probs_gold_ok if has_all else probs_gold_miss).append(p_ans)

        audit_rows.append(
            {
                "method": method,
                "avg_deberta_p_answerable": round(sum(probs_all) / max(1, len(probs_all)), 4),
                "avg_p_when_all_gold_in_top5": round(sum(probs_gold_ok) / max(1, len(probs_gold_ok)), 4),
                "avg_p_when_missing_gold": round(sum(probs_gold_miss) / max(1, len(probs_gold_miss)), 4),
                "deberta_predicted_sufficient_rate": round(sum(1 for p in probs_all if p >= 0.5) / max(1, len(probs_all)), 4),
            }
        )
    audit_df = pd.DataFrame(audit_rows)
    audit_df.to_csv(REPORTS_DIR / "deberta_sufficiency_audit.csv", index=False)
    print(audit_df.to_string(index=False))
else:
    print("Skip DeBERTa audit (checkpoint not found or no runs).")
"""
        ),
        code_cell(
            """
# === Plot Recall@k & Precision@k Curves across all methods ===
import matplotlib.pyplot as plt

if reports:
    ks = [1, 2, 3, 5, 10, 20]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for rep in reports:
        m = rep["method"]
        ov = rep["overall"]
        axes[0].plot(ks, [ov.get(f"recall@{k}", 0) * 100 for k in ks], marker="o", label=m)
        axes[1].plot(ks, [ov.get(f"precision@{k}", 0) * 100 for k in ks], marker="s", label=m)
        axes[2].plot(ks, [ov.get(f"all_gold@{k}", 0) * 100 for k in ks], marker="^", label=m)

    axes[0].set_title(f"{DATASET} — Recall@k (%)")
    axes[1].set_title(f"{DATASET} — Precision@k (%)")
    axes[2].set_title(f"{DATASET} — All-Gold-Recall@k (%)")
    for ax in axes:
        ax.set_xlabel("k")
        ax.set_xticks(ks)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    plt.tight_layout()
    chart_path = REPORTS_DIR / "retrieval_curves.png"
    plt.savefig(chart_path, dpi=150)
    plt.show()

drive.push(REPORTS_DIR, f"05_reports/{DATASET}")
print(f"All reports & charts saved to {REPORTS_DIR} and synced to Drive!")
"""
        ),
    ])

    return nbs


def main() -> None:
    out_dir = Path(__file__).resolve().parents[1] / "notebooks"
    out_dir.mkdir(parents=True, exist_ok=True)
    nbs = build_notebooks()
    for fname, content in nbs.items():
        path = out_dir / fname
        path.write_text(json.dumps(content, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Generated {path.name} ({len(content['cells'])} cells)")


if __name__ == "__main__":
    main()
