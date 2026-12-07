# Plan & Hiện trạng Triển khai: Retrieval-Only Multi-Hop RAG Benchmark (8 SOTA Papers + 3 Baselines)

> **Cập nhật:** 2026-12-07 · **Mục tiêu:** So sánh công bằng 8 paper Multi-Hop Retrieval (0-LLM Generation) + 3 mốc sàn 1-hop trên cùng 1 tập dữ liệu & bộ metric đầy đủ (`Recall@k`, `Precision@k`, `F1@k`, `Hit@k`, `All-Gold-Recall@k`, `MRR`, `NDCG@k`, `MAP@k` tại `k ∈ {1, 2, 3, 5, 10, 20}` + breakdown `2-hop / 3-hop / 4-hop`).

---

## 1. Kết quả Thật Đã Chạy Xong trên Kaggle GPU (MuSiQue 300 câu)

- **Tập chuẩn hóa đã đóng băng sẵn trong gói zip (`outputs/00_datasets/`):**
  - **MuSiQue:** `300` câu (`100×2-hop`, `100×3-hop`, `100×4-hop`), `3.953` passages, trung bình `3.0` gold chunks/câu.
  - **2WikiMultiHopQA:** `300` câu + corpus gộp đã đóng băng sẵn.
  - **HotpotQA:** `300` câu + corpus gộp đã đóng băng sẵn.

### Bảng đối chiếu hiện tại (4/11 hệ đã hoàn tất trên MuSiQue 300 câu)

| Method | Recall@1 | Recall@5 | Recall@20 | Precision@1 | Precision@5 | All-Gold@5 | All-Gold@20 | MRR | NDCG@5 | Latency (ms/q) | Index Time (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **hybrid_bge_reranker** | 29.61% | 60.61% | 75.42% | 83.00% | 34.80% | **21.33%** | **45.33%** | 89.75% | 63.97% | 2537.3 | 110.6 |
| **bge_large** | 27.03% | 56.14% | 74.19% | 74.00% | 31.40% | **21.33%** | **45.33%** | 82.85% | 57.74% | 21.1 | 110.4 |
| **linearrag** *(ICLR 2026)* | 11.75% | 32.25% | **64.33%** | **29.67%** | 17.27% | 9.33% | **32.67%** | 46.87% | 29.88% | 19.6 | 1012.0 |
| **bm25** | 18.17% | 31.42% | 45.08% | 49.67% | 17.27% | 5.67% | 14.00% | 59.28% | 34.08% | 19.6 | 0.2 |

**2 phát hiện sớm rút ra ngay từ số liệu thật:**
1. **Trần cứng của 1-hop Reranker:** `hybrid_bge_reranker` đẩy `Precision@1` lên **83.00%** (+9% so với `bge_large`) nhưng `All-Gold@5` vẫn đứng im **21.33%** → 78.67% câu vẫn thiếu ít nhất 1 đoạn cầu nối ở Top-5.
2. **Điểm gãy Ranking Collapse của `LinearRAG`:** Kéo rộng ở Top-20 khá tốt (`Recall@20 = 64.33%`, `All-Gold@20 = 32.67%`) nhưng tụt rất sâu ở Top-1/Top-5 (`Precision@1 = 29.67%`, `All-Gold@5 = 9.33%`) — khớp đúng hiện tượng *relation-blind ranking drop*.

---

## 2. Trạng thái Toàn bộ 10 Notebook & Lộ trình Chạy Tiếp

> **Lưu ý quan trọng:** Toàn bộ 10 notebook đã được fix sạch các lỗi gặp phải khi chạy thử trên Kaggle:
> - Đã fix recursive glob `**/bench_work/` để đọc đúng output từ Kaggle `kernel_sources`.
> - Đã pin `transformers==4.46.3` và chuyển `GRITHopper-7B` sang **4-bit NF4 (`bitsandbytes`, ~4.5GB VRAM)** để chạy mượt trên T4 15GB không OOM.
> - Đã fix `kaggle_runner.py` (`cell["source"]` string phẳng + `machineShape: "NvidiaTeslaT4"` + `SAVE_AND_RUN_ALL`).
> - **Quy tắc chạy trên 1 tài khoản Kaggle:** Chỉ đẩy **1 notebook/lần** (xong hoàn toàn mới đẩy cái kế tiếp) để không bị treo hàng đợi `queued`.

| STT | Notebook | Hệ / Paper | Trạng thái | Nguồn `kernel_sources` cần gắn | Thời gian GPU T4 ước tính |
| :---: | :--- | :--- | :---: | :--- | :---: |
| **00** | `00_prepare_data_and_baselines.ipynb` | Data 3 bộ + `BM25`, `BGE-large`, `Hybrid+Reranker` | **ĐÃ XONG** *(có sẵn output trong zip)* | — | ~19 phút *(xong)* |
| **01** | `01_run_linearrag.ipynb` | **LinearRAG** *(ICLR 2026)* | **ĐÃ XONG** *(có sẵn output trong zip)* | `00` | ~20 phút *(xong)* |
| **02** | `02_run_qrag.ipynb` | **Q-RAG** *(ICLR 2026 Oral, HF checkpoint)* | Chờ chạy tiếp | `00` | ~10–15 phút |
| **03** | `03_run_grithopper.ipynb` | **GRITHopper-7B** *(EACL 2026, 4-bit NF4)* | Chờ chạy tiếp | `00` | ~30–45 phút |
| **04** | `04_build_shared_openie_kg.ipynb` | **Shared OpenIE KG** (`Qwen2.5-7B-AWQ`, build 1 lần) | Chờ chạy tiếp | `00` | ~2.5–3 giờ |
| **05** | `05_run_hipporag2.ipynb` | **HippoRAG 2** *(ICML 2025, PPR)* | Chờ `04` | `00`, `04` | ~30–45 phút |
| **06** | `06_run_gfm_and_greasoner.ipynb` | **GFM-RAG-8M** + **G-reasoner-34M** *(HF GNN)* | Chờ `04` | `00`, `04` | ~45–60 phút |
| **07** | `07_run_proprag.ipynb` | **PropRAG** *(EMNLP 2025, Propositions + Beam)* | Chờ chạy tiếp | `00` | ~3–3.5 giờ |
| **08** | `08_run_hypergraphrag.ipynb` | **HyperGraphRAG** *(NeurIPS 2025, n-ary Hyperedge)* | Chờ chạy tiếp | `00` | ~4–4.5 giờ |
| **09** | `09_deberta_audit_and_leaderboard.ipynb` | **Fact-Grounding DeBERTa Audit** + **Leaderboard tổng** | Chờ cuối | `00`, `01`, `02`, `03`, `05`, `06`, `07`, `08` | ~15–20 phút |

---

## 3. Hướng dẫn Chạy Tiếp từ Máy Cá nhân (hoặc Kaggle Web UI)

### Cách 1: Đẩy từng notebook bằng `kaggle_runner.py` (từ máy tính)
```bash
export KAGGLE_API_TOKEN="<your_token>"   # PowerShell: $env:KAGGLE_API_TOKEN="<your_token>"
USER="huthnhnguyn"

# Ví dụ chạy bước tiếp theo (02 - Q-RAG):
python3 retrieval_benchmark/scripts/kaggle_runner.py push \
  --user $USER --slug mh-rag-02-qrag \
  --notebook retrieval_benchmark/notebooks/02_run_qrag.ipynb \
  --kernel-sources $USER/mh-rag-00-data-baselines

# Kiểm tra trạng thái cho đến khi "complete":
python3 retrieval_benchmark/scripts/kaggle_runner.py status --user $USER --slug mh-rag-02-qrag

# Tải kết quả về máy:
python3 retrieval_benchmark/scripts/kaggle_runner.py output \
  --user $USER --slug mh-rag-02-qrag --out-dir outputs/mh-rag-02-qrag
```

### Cách 2: Chấm lại bảng đối chiếu bất cứ lúc nào trên máy cá nhân (CPU, 2 giây)
```bash
python3 -m retrieval_benchmark.src.eval_retrieval \
  --queries outputs/00_datasets/musique/queries.jsonl \
  --predictions outputs/04_runs/musique/*/predictions.jsonl \
  --out-dir outputs/reports_musique
```

---

## 4. Danh mục File trong Gói ZIP này
- `PLAN_AND_STATUS.md` — File kế hoạch & kết quả tổng hợp này.
- `retrieval_benchmark/configs/benchmark_config.json` — Cấu hình chuẩn.
- `retrieval_benchmark/src/` — 6 module lõi (`schema.py`, `drive_sync.py`, `prepare_datasets.py`, `eval_retrieval.py`, `error_analysis.py`, `run_bm25_local.py`).
- `retrieval_benchmark/scripts/` — `generate_notebooks.py` & `kaggle_runner.py`.
- `retrieval_benchmark/notebooks/` — Đầy đủ 10 Kaggle notebooks (`00` → `09`).
- `retrieval_benchmark/tests/test_eval_retrieval.py` — Unit tests (4/4 pass).
- `outputs/00_datasets/` — 3 bộ dữ liệu chuẩn đã đóng băng (`musique`, `2wiki`, `hotpotqa`).
- `outputs/04_runs/musique/` — Kết quả thật `predictions.jsonl` của 4 hệ đã xong (`bm25`, `bge_large`, `hybrid_bge_reranker`, `linearrag`).
- `outputs/reports_musique/` — `leaderboard.md`, `leaderboard.csv`, và JSON metrics chi tiết.
