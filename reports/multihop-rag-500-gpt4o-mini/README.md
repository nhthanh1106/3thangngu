# Kết quả 5 baseline Multi-hop RAG

**Backbone GPT-4o-mini · RAG Type Decompose · 500 câu mỗi benchmark**

Mỗi phương pháp chạy trên cùng 1.500 câu từ tập validation. Tổng cộng có 7.500 đáp án và 7.500 danh sách truy xuất. Báo cáo trình bày 5 hệ thống đã chạy. Bảng CSV giữ đủ 18 dòng của mẫu nhóm, trong đó 13 dòng còn lại để trống.

[Bảng tổng hợp CSV](group_baselines.csv) · [Online QA để sao chép](online_qa.tsv) · [Online Retrieval để sao chép](online_retrieval.tsv) · [Chi tiết Offline Indexing](offline_indexing.csv)

## Kết quả chính

- Hi-Q đạt F1 cao nhất trên cả ba benchmark. Trên MuSiQue, Hi-Q đạt 40,62% F1 và 44,60% Acc.
- Self-Ask tìm đủ toàn bộ bằng chứng trong top 5 cho 94% câu 2Wiki. Trên HotpotQA, Hi-Q đạt 92,20% All@5.
- MuSiQue có tỷ lệ tìm đủ bằng chứng thấp nhất. Mức All@5 cao nhất trên tập này là 19,80% của Self-Ask.

## Dữ liệu và cấu hình

| Benchmark | Câu hỏi | Passage duy nhất | Phân bổ |
| --- | ---: | ---: | --- |
| MuSiQue-Ans | 500 | 5.020 | 2hop 88, 3hop1 87, 3hop2 87, 4hop1 87, 4hop2 64, 4hop3 87 |
| 2WikiMultiHopQA | 500 | 3.325 | 125 câu mỗi loại bridge_comparison, comparison, compositional, inference |
| HotpotQA Distractor | 500 | 4.867 | 250 bridge và 250 comparison |

Mỗi benchmark dùng một corpus chung, loại trùng theo tiêu đề và nội dung. Seed 42. Các phương pháp sử dụng BGE-base-en-v1.5 và GPT-4o-mini với temperature 0. HippoRAG và HippoRAG 2 dùng GPT-4o-mini cho OpenIE. Self-Ask và Hi-Q dùng chung index BGE. Thiết lập 500 câu này dùng bộ dữ liệu và model riêng so với cấu hình 300 câu trong [repo nhóm](../../retrieval_benchmark/configs/benchmark_config.json).


## Online QA

| System | MuSiQue EM | MuSiQue F1 | MuSiQue Acc | MuSiQue Latency (s) | 2Wiki EM | 2Wiki F1 | 2Wiki Acc | 2Wiki Latency (s) | HotpotQA EM | HotpotQA F1 | HotpotQA Acc | HotpotQA Latency (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HippoRAG | 18.40% | 29.27% | 29.80% | 3.6159 | 58.00% | 69.57% | 77.00% | 2.6278 | 44.60% | 59.77% | 77.00% | 2.5432 |
| HippoRAG 2 | 23.40% | 35.40% | 37.60% | 2.6630 | 63.40% | 73.31% | 79.00% | 2.4432 | 57.20% | 70.53% | 81.20% | 2.3107 |
| LinearRAG | 18.00% | 28.92% | 30.60% | 3.8828 | 56.20% | 68.83% | 76.00% | 2.9276 | 45.00% | 58.90% | 74.40% | 3.0807 |
| Self-Ask | 18.00% | 27.70% | 31.80% | 7.8828 | 58.40% | 71.21% | 78.80% | 7.2943 | 49.60% | 64.83% | 74.20% | 6.3014 |
| Hi-Q | 28.40% | 40.62% | 44.60% | 30.0370 | 65.00% | 74.01% | 78.60% | 16.7788 | 66.20% | 78.60% | 84.00% | 5.9402 |

EM là tỷ lệ khớp chính xác sau chuẩn hóa. F1 đo độ trùng token với đáp án chuẩn, lấy điểm cao nhất trong các đáp án hợp lệ. Acc đo tương đương về nghĩa theo [quy tắc FlatDAG](https://github.com/VicePlr/FlatDAG-RAG/blob/24d43896dc663462c54d519827e79ba5cdaa817e/BioRAG/stage6_llm_judge.py). Qwen2.5-14B-Instruct 4-bit NF4 chấm trên Kaggle T4 ×2. Trong 7.500 đáp án, 3.350 được tính đúng theo quy tắc khớp chính xác của FlatDAG và 4.150 được đưa vào model chấm. Cách chuẩn hóa dấu câu của FlatDAG làm số khớp chính xác lệch một câu ở HippoRAG 2 trên HotpotQA.

**Latency (s/câu)** là thời gian sinh đáp án cuối với LinearRAG và hai HippoRAG. Với Self-Ask và Hi-Q, đây là thời gian từ lúc nhận câu hỏi đến khi trả lời xong. Hai cách đo có phạm vi khác nhau.

## Online Retrieval

| System | MuSiQue Recall@2 | MuSiQue Recall@5 | MuSiQue All@5 | MuSiQue Latency (ms) | 2Wiki Recall@2 | 2Wiki Recall@5 | 2Wiki All@5 | 2Wiki Latency (ms) | HotpotQA Recall@2 | HotpotQA Recall@5 | HotpotQA All@5 | HotpotQA Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HippoRAG | 36.77% | 50.42% | 15.60% | 130.81 | 72.15% | 91.30% | 80.20% | 84.34 | 72.40% | 87.50% | 77.60% | 135.67 |
| HippoRAG 2 | 35.70% | 52.22% | 18.20% | 1981.55 | 73.45% | 91.20% | 77.80% | 2098.63 | 76.60% | 93.30% | 86.80% | 2071.93 |
| LinearRAG | 31.57% | 47.32% | 11.60% | 263.08 | 64.45% | 87.15% | 70.00% | 121.22 | 58.70% | 83.30% | 68.60% | 205.16 |
| Self-Ask | 36.00% | 50.07% | 19.80% | 113.72 | 80.30% | 97.15% | 94.00% | 107.16 | 81.60% | 90.00% | 84.40% | 85.68 |
| Hi-Q | 36.58% | 51.82% | 19.00% | 309.50 | 74.45% | 90.20% | 78.20% | 147.09 | 85.50% | 96.10% | 92.20% | 72.14 |

Recall@k là tỷ lệ passage chuẩn được tìm thấy trong top k, lấy trung bình theo câu. All@5 là tỷ lệ câu có đủ mọi passage chuẩn trong top 5. Với các phương pháp truy xuất nhiều lượt, mỗi passage giữ điểm cao nhất qua các lượt. Kết quả được đối chiếu bằng [evaluator của nhóm](../../retrieval_benchmark/src/eval_retrieval.py).

**Latency (ms/câu)** được tính trung bình trên 500 câu. Khi đọc các số đo, cần lưu ý phần công việc được tính cho từng phương pháp.

- LinearRAG chạy trên GPU RTX 3050 Ti. HippoRAG và HippoRAG 2 chạy trên Kaggle T4. LinearRAG và HippoRAG 2 lấy thời gian theo batch chia cho số câu. HippoRAG đo từng câu với NER truy vấn đã lưu.
- Self-Ask và Hi-Q được đo lại trên CPU bằng cách phát lại 9.427 lượt tìm kiếm BGE từ 3.000 câu. Thời gian chỉ gồm mã hóa truy vấn và tìm kiếm, loại trừ các lượt gọi LLM. Sáu câu Self-Ask trên HotpotQA trả lời trực tiếp có thời gian tìm kiếm bằng 0.
- Các phép đo khác nhau về phần cứng và phạm vi, nên chưa đủ cơ sở để xếp hạng tốc độ toàn hệ thống.

## Offline Indexing theo mẫu nhóm

| System | MuSiQue LLM Call | MuSiQue Token | MuSiQue Time (s) | 2Wiki Recall@2 | 2Wiki Recall@5 | 2Wiki All@5 | HotpotQA Recall@2 | HotpotQA Recall@5 | HotpotQA All@5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HippoRAG | 10041 | 5757034 | 2034.4948 | 72.15% | 91.30% | 80.20% | 72.40% | 87.50% | 77.60% |
| HippoRAG 2 | 10041 | 5714291 | 1969.9710 | 73.45% | 91.20% | 77.80% | 76.60% | 93.30% | 86.80% |
| LinearRAG | 0 | 0 | 680.6108 | 64.45% | 87.15% | 70.00% | 58.70% | 83.30% | 68.60% |
| Self-Ask | 0 | 0 | 37.0005 | 80.30% | 97.15% | 94.00% | 81.60% | 90.00% | 84.40% |
| Hi-Q | 0 | 0 | 37.0005 | 74.45% | 90.20% | 78.20% | 85.50% | 96.10% | 92.20% |

Mẫu nhóm đặt các cột Recall ở phần Offline cho 2Wiki và HotpotQA. Những ô này lặp lại điểm Online Retrieval. [Bảng indexing chi tiết](offline_indexing.csv) ghi số lượt gọi LLM, tổng token và thời gian theo từng benchmark.

Thời gian HotpotQA của hai HippoRAG chỉ tính từ lần khôi phục checkpoint. HippoRAG tính thời gian NER truy vấn trong thời gian trích xuất, nhưng loại các lượt gọi và token này khỏi thống kê indexing. Self-Ask và Hi-Q dùng chung một index nên chỉ tính chi phí xây dựng một lần.

## Kiểm chứng

Đã kiểm tra mã băm dữ liệu và dự đoán, đối chiếu mã câu hỏi và tính lại các chỉ số trên đủ 15 lượt đánh giá. Hai bảng Online có đủ 120 ô cho 5 baseline. Bảng Offline có 45 ô theo mẫu. Các kết quả được tổng hợp từ các phiên Kaggle [LinearRAG](https://www.kaggle.com/code/hungluongduc/linearrag-bge-baseline-1500), [HippoRAG](https://www.kaggle.com/code/hungluongduc/hipporag-1-gpt4o-mini-openie-1500), [HippoRAG 2](https://www.kaggle.com/code/hungluongduc/hipporag-2-bge-gpt4o-mini-1500), [Self-Ask và Hi-Q](https://www.kaggle.com/code/hungluongduc/self-ask-hi-q-bge-gpt4o-mini-1500) và [Qwen Judge](https://www.kaggle.com/code/hungluongduc/qwen-accuracy-7500).
