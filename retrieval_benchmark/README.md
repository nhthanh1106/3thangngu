# Retrieval-Only Multi-Hop RAG Benchmark Suite (8 SOTA Papers + 3 Baselines + DeBERTa Audit)

Khung đánh giá **thuần tầng chọn chunk/passage (Retrieval-Only, 0-LLM Generation)** trên cùng một tập dữ liệu chuẩn hóa (**MuSiQue**, **2WikiMultiHopQA**, **HotpotQA**), tính đầy đủ mọi chỉ số tại `k ∈ {1, 2, 3, 5, 10, 20}`:

- `Recall@k`, `Precision@k`, `F1@k`, `Hit@k`
- `All-Gold-Recall@k` *(đủ 100% supporting chunks mới tính 1)*
- `MRR`, `NDCG@k`, `MAP@k`
- Breakdown theo **độ sâu hop (`2-hop / 3-hop / 4-hop`)** & **loại câu hỏi (`bridge / comparison`)**
- Phân tích lỗi chéo: **Top-20 → Top-5 → Top-1 Ranking Collapse**, **Shared Failures**, **Complementarity Matrix**, và **Fact-Grounding DeBERTa Sufficiency Audit**.

---

## 1. Cấu trúc Thư mục

```text
retrieval_benchmark/
├── configs/benchmark_config.json        # Cấu hình datasets, k_values, models, Drive layout
├── src/
│   ├── schema.py                        # JSONL schema chuẩn + auto-resume + validator
│   ├── drive_sync.py                    # Sync Google Drive an toàn qua Kaggle Secrets (0 hardcode)
│   ├── prepare_datasets.py              # Tạo subset chuẩn hóa + corpus gộp deduplicated
│   ├── eval_retrieval.py                # Engine chấm toàn bộ metric @1..20 + Leaderboard CSV/MD
│   └── error_analysis.py                # Ranking Collapse + Shared Failures + Complementarity
├── scripts/
│   └── generate_notebooks.py            # Sinh lại 10 Kaggle notebooks chuẩn
├── tests/
│   └── test_eval_retrieval.py           # Unit tests kiểm chứng công thức metric & schema
└── notebooks/
    ├── 00_prepare_data_and_baselines.ipynb
    ├── 01_run_linearrag.ipynb
    ├── 02_run_qrag.ipynb
    ├── 03_run_grithopper.ipynb
    ├── 04_build_shared_openie_kg.ipynb
    ├── 05_run_hipporag2.ipynb
    ├── 06_run_gfm_and_greasoner.ipynb
    ├── 07_run_proprag.ipynb
    ├── 08_run_hypergraphrag.ipynb
    └── 09_deberta_audit_and_leaderboard.ipynb
```

---

## 2. Cấu hình 1 Lần trên Kaggle (Sạch Privacy, 0 Credential trong Repo)

1. **Bật phần cứng trên Kaggle Notebook:** `Accelerator = GPU T4 x2` và `Internet = On` *(tài khoản cần đã Phone Verification)*.
2. **Nạp Secrets trong giao diện Kaggle (`Add-ons -> Secrets`):**
   - `RCLONE_CONF_B64` *(tùy chọn nhưng khuyên dùng để đồng bộ nhóm)*: Chuỗi base64 của file `rclone.conf` trỏ tới remote tên `gdrive` (thư mục `gdrive:MultiHopRAG_Bench`).
     ```bash
     # Tạo trên máy cá nhân 1 lần (KHÔNG commit file này lên git):
     base64 -w 0 ~/.config/rclone/rclone.conf
     ```
   - `HF_TOKEN` *(tùy chọn)*: HuggingFace token để tải `GRITHopper-7B` và `Qwen2.5-7B-Instruct-AWQ` nhanh hơn.
3. **Chế độ mặc định:** Mỗi notebook mặc định chạy `BENCH_DATASET="musique"` (300 câu: 100×2-hop, 100×3-hop, 100×4-hop). Để chạy thêm `2wiki` hoặc `hotpotqa`, chỉ cần đổi biến `DATASET` ở Cell 2 của notebook.

---

## 3. Thứ tự Chạy & Bảng Phân công 5 Luồng Song song (Cho Nhóm 5 Thành viên)

### Cổng 1 (Bắt buộc chạy trước tiên — ~1h GPU)
- **Thành viên 1** chạy `00_prepare_data_and_baselines.ipynb`:
  - Đóng băng `corpus.jsonl` & `queries.jsonl` cho cả 3 bộ (`musique`, `2wiki`, `hotpotqa`) lên Google Drive.
  - Xuất ngay 3 mốc sàn: `bm25`, `bge_large`, `hybrid_bge_reranker`.

### 5 Luồng Song song sau khi Cổng 1 hoàn tất (~1.5 – 2 ngày cho MuSiQue 300 câu)
Mỗi thành viên tự đăng nhập tài khoản Kaggle cá nhân của mình, mở đúng notebook được phân công, gắn secret Drive chung của nhóm và bấm **Run All**:

| Luồng | Thành viên | Notebook chạy | Phương pháp xuất ra `04_runs/<dataset>/` | Giờ GPU ước tính |
| :---: | :---: | :--- | :--- | :---: |
| **1** | TV 1 | `01_run_linearrag.ipynb` + `02_run_qrag.ipynb` | `linearrag`, `qrag` | ~2.5h |
| **2** | TV 2 | `03_run_grithopper.ipynb` | `grithopper_7b` | ~2.5h |
| **3** | TV 3 | `04_build_shared_openie_kg.ipynb` → `05_run_hipporag2.ipynb` → `06_run_gfm_and_greasoner.ipynb` | `hipporag2`, `gfm_rag_8m`, `g_reasoner_34m` | ~5.5h |
| **4** | TV 4 | `07_run_proprag.ipynb` | `proprag` | ~3.5h |
| **5** | TV 5 | `08_run_hypergraphrag.ipynb` | `hypergraphrag` | ~4.5h |

### Cổng cuối (~30 phút GPU)
- Chạy `09_deberta_audit_and_leaderboard.ipynb` để gom tất cả 11 hệ và xuất trọn bộ báo cáo về `05_reports/<dataset>/`:
  - `leaderboard.md` & `leaderboard.csv` *(bảng đối chiếu đầy đủ mọi metric @1..20)*
  - `hop_breakdown.csv` *(chẻ theo 2-hop / 3-hop / 4-hop)*
  - `deberta_sufficiency_audit.csv` *(chấm bằng checkpoint DeBERTa trong `fact_grounding_reproduction/checkpoint`)*
  - `ranking_collapse.json`, `shared_failures.csv`, `complementarity_matrix.json`
  - `retrieval_curves.png` *(biểu đồ đường Recall@k, Precision@k, All-Gold-Recall@k)*

---

## 4. Chạy Kiểm chứng Cục bộ (CPU)

```bash
python3 -m unittest discover -s retrieval_benchmark/tests -v
```
