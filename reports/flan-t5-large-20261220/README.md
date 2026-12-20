# FLAN-T5-Large: MuSiQue và HotpotQA — kết quả thực nghiệm

Hai thí nghiệm đã hoàn tất trên Kaggle: **MuSiQue toàn bộ 19.938 mẫu × 3 epoch** và **HotpotQA toàn bộ 90.447 mẫu × 1 epoch**. Cả hai khởi tạo độc lập từ `google/flan-t5-large`, không train nối tiếp giữa dataset. Báo cáo cập nhật ngày 20/12/2026.

Số liệu trong thư mục này được chép từ log và output đã xem trên Kaggle; **chưa tải toàn bộ raw artifact để kiểm tra lại độc lập ở local**. JSON/CSV đi kèm là bản tổng hợp quan sát, không được trình bày như output gốc. Không có kết quả 2Wiki hoặc ablation Base/Large–decompose trong báo cáo này.

## Kết quả trên cùng dev-report trước và sau fine-tuning

| Dataset | Số mẫu đánh giá | Answer EM gốc → fine-tuned | Answer F1 gốc → fine-tuned | CE gốc → fine-tuned (nat/token) |
|---|---:|---:|---:|---:|
| MuSiQue | 1.204 | 15,53% → **19,10%** | 21,85% → **27,72%** | 2,530419 → **2,364124** |
| HotpotQA | 3.703 | 43,05% → **53,25%** | 53,91% → **65,58%** | 1,167008 → **0,790183** |

Dev chính thức được chia thành `dev-select` và `dev-report`, có kiểm tra trùng câu hỏi chuẩn hóa và nhóm câu hỏi để tránh chồng lấn giữa hai phần; số lượng có thể lệch 50:50. MuSiQue có 1.213 mẫu dev-select; HotpotQA có 3.702. Đây là điểm trên **dev-report**, không phải toàn bộ official dev hoặc official test/leaderboard. Hai model được chấm cùng ID, context, tokenizer và cấu hình sinh trên từng dataset. Không dùng test để chọn checkpoint hay hyperparameter.

| Chênh lệch fine-tuned − gốc | MuSiQue: delta [CI95%] | HotpotQA: delta [CI95%] |
|---|---:|---:|
| EM, điểm phần trăm | +3,57 [+1,66; +5,56] | +10,21 [+8,86; +11,56] |
| F1, điểm phần trăm | +5,87 [+3,98; +7,87] | +11,67 [+10,46; +12,90] |
| CE, nat/token | −0,166295 [−0,220457; −0,111952] | −0,376824 [−0,400828; −0,353127] |

Khoảng tin cậy tính bằng **paired bootstrap 2.000 lần, seed42**, trên cùng các câu hỏi đánh giá. Các khoảng đều loại 0 theo hướng cải thiện. Đây là bất định do lấy mẫu tập đánh giá, không phải độ biến thiên giữa các seed train.

## Model, dữ liệu và cấu hình

| Thông số | Giá trị |
|---|---|
| Checkpoint khởi tạo | `google/flan-t5-large` |
| Revision cố định | `0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a` |
| Số tham số | 783.150.080, full fine-tuning |
| GPU / parallelism | 2 × NVIDIA T4, DDP |
| Precision | FP32; không dùng kết quả pilot FP16 có NaN |
| Seed | 42 |
| Micro-batch / accumulation | 2 mẫu/GPU × 2 GPU × 4 bước = global batch16 |
| Gradient checkpointing | Bật, `use_reentrant=False`; `use_cache=False` |
| Optimizer | Adafactor; LR `1e-4`, weight decay `0.01`, clip threshold `1.0` |
| Adafactor flags | `relative_step=False`, `scale_parameter=False`, `warmup_init=False` |
| Scheduler | Linear decay; warmup `ceil(0.03 × total_steps)`; giữ optimizer/scheduler khi resume |
| Input / target | Tối đa 1.024 input token; gold target giữ đầy đủ và gồm EOS |
| Sinh đáp án | Greedy, `do_sample=False`, `num_beams=1`, tối đa 192 token |
| Loss / CE | Teacher forcing; label padding `-100`; NLL cộng theo token rồi chia tổng target token hợp lệ |
| Dependency | Hiểu là thư viện, runtime và phần cứng; không phải metric dependency giữa các bước suy luận |

Nguồn: [MuSiQue-Ans chính thức](https://github.com/StonyBrookNLP/musique), [HotpotQA distractor](https://hotpotqa.github.io/). HotpotQA tải từ mirror của benchmark trên Hugging Face, revision `1908d6afbbead072334abe2965f91bd2709910ab`; nguồn/hash thực tế nằm trong manifest của notebook preparation/protocol.

Input gồm hướng dẫn, context theo thứ tự gốc và câu hỏi; target là đáp án ngắn. Không đưa gold supporting facts, đáp án hoặc đáp án các bước trung gian vào input. Tokenization giữ hướng dẫn/câu hỏi, cắt phần cuối context nếu quá ngân sách 1.024; tỷ lệ cắt và nhóm truncated nằm trong manifest/comparison gốc, chưa chép đủ về bản tổng hợp này.

```text
Answer the question using the context.

Context:
[1] Title: ...
...
Question: ...
Answer:
```

### Độ phủ train và chọn checkpoint

| Dataset | Đã train / toàn bộ train | Epoch đã chạy | Lượt mẫu | Optimizer updates | Checkpoint báo cáo |
|---|---:|---:|---:|---:|---|
| MuSiQue | 19.938 / 19.938 (100%) | 3 | 59.814 | 3.741 | Epoch1, step1.247 |
| HotpotQA | 90.447 / 90.447 (100%) | 1 | 90.447 | 5.653 | Epoch1 cuối, step5.653 |

MuSiQue chọn F1 cao nhất trên dev-select, phá hòa bằng CE thấp hơn rồi epoch sớm hơn. F1 dev-select epoch1/2/3 lần lượt **25,55% / 21,64% / 21,78%**. Đã train đủ cả ba epoch; kết quả chính dùng checkpoint epoch1 được chọn, không thay bằng checkpoint cuối.

HotpotQA được chốt **một epoch và checkpoint cuối** trước khi chấm; không chọn model bằng điểm dev-report hoặc giữa các snapshot. Dev-select sau train có EM53,54%, F166,58%, CE0,768511, chỉ dùng kiểm tra bằng chứng. Không trộn các điểm dev-select này vào bảng dev-report.

Training bị chia thành nhiều SaveRun để lưu/resume an toàn; khôi phục optimizer, scheduler, RNG từng rank và cursor. Trình tổng hợp trên Kaggle kiểm tra đủ bước và ID mẫu trước khi báo hoàn tất. HotpotQA gồm 5 segment, batch cuối15 mẫu chia8/7 giữa hai GPU, không bỏ mẫu cuối.

## Thời gian, token và tài nguyên đã đo

| Chỉ số | MuSiQue: cả 3 epoch | HotpotQA: 1 epoch |
|---|---:|---:|
| Train compute | 48.893,3499 s (**13,58 h**) | 76.567,1800 s (**21,27 h**) |
| Tổng train segment wall, bỏ model load | 49.183,8361 s (13,66 h) | 77.019,6605 s (21,39 h) |
| Input token đã xử lý | 61.249.536 | 91.452.683 |
| Target token đã xử lý | 288.096 | 428.135 |
| Padding token | Chưa chép vào tổng hợp | 1.244.343 |
| Peak VRAM allocated mỗi GPU | 10.831.531.008 bytes | 10.879.132.672 bytes |
| Peak VRAM reserved mỗi GPU | 11.127.488.512 bytes | 11.685.330.944 bytes |
| Đánh giá model gốc trên dev-report, wall | 1.215,8957 s | 3.669,6633 s |
| Đánh giá model fine-tuned trên dev-report, wall | 1.236,6407 s | 3.690,2480 s |
| SaveRun báo cáo cuối, gồm audit/report | 3.315,5 s | 8.488,3 s |

Token train không tính padding trong cột input/target; đây là token đã xử lý qua toàn bộ epoch, không phải số token duy nhất của corpus. MuSiQue và HotpotQA có lần lượt 6.548 và 19.025 target token hợp lệ trong dev-report; cả baseline và fine-tuned dùng cùng mẫu số CE. CE = tổng NLL / tổng gold target token hợp lệ, đơn vị nat/token, không lấy trung bình đơn giản loss các batch.

Các thời gian trên là **số đo**, nhưng không phải tổng thời gian end-to-end: queue, preparation, pilot, model load, dev-select và khoảng nghỉ giữa SaveRun chưa được cộng đầy đủ. VRAM là peak trên mỗi GPU, không phải tổng hai GPU. HotpotQA throughput đã đo khoảng 1.194,41 input token/s theo train compute; không suy rộng thành tốc độ mọi dataset.

## Dependency và tái lập

Hai config và `requirements.txt` trong thư mục này được sao từ pipeline đã chạy. Transformers `4.45.2`, tokenizers `0.20.3`, huggingface-hub `0.34.5`, sentencepiece `0.2.1`, gdown `5.2.0`, ujson `5.11.0`; PyTorch lấy từ Kaggle image khi tương thích. Các khoảng phiên bản còn lại trong requirements **không phải lockfile runtime**.

Log HotpotQA final quan sát Python3.13, torch2.11.0+cu130; không gán phiên bản này cho mọi training segment/MuSiQue. Các bản `environment`/`pip freeze`, CUDA/driver và config thực tế của từng job ở artifact gốc. Container có cảnh báo conflict với một số package có sẵn không dùng trong pipeline; cài dependency đã thành công và job cuối Successful. Chưa xuất đầy đủ environment từng segment vào repo này.

## Nhận xét và giới hạn

- Fine-tuning cải thiện cả Answer EM, Answer F1 và CE ở hai tập đã đo; HotpotQA tăng F1 khoảng11,67 điểm, MuSiQue tăng5,87 điểm. Không so trực tiếp độ khó hai bộ từ các số này vì dữ liệu/context khác nhau.
- MuSiQue epoch1 tốt hơn epoch2/3 theo dev-select: train thêm không đảm bảo điểm tăng. Chưa đủ chứng cứ để quy nguyên nhân chắc chắn là overfitting.
- Một epoch HotpotQA đủ để quan sát cải thiện so với checkpoint gốc trên protocol này; chưa chứng minh một epoch là tối ưu hoặc tương đương ba epoch.
- Một seed train; context cắt ở1.024 token; chưa có official test, retrieval toàn wiki, supporting-fact hoặc joint score. Không có Base-vs-Large hay decompose ablation nên không kết luận về tầm quan trọng của decompose.
- Instruction-tuning/pretraining có thể đã tiếp xúc dữ liệu liên quan; không khẳng định benchmark sạch contamination.
- Yêu cầu gốc gồm3 benchmark: **2Wiki chưa train/đánh giá hoàn chỉnh**. Hai kết quả ở đây không có nghĩa toàn bộ task3 benchmark đã xong.

## Notebook và bằng chứng gốc

- **MuSiQue final:** [version384330257 — Successful,103 files](https://www.kaggle.com/code/hungluongduc/flan-t5-large-musique-final-report-20261218?scriptVersionId=384330257).
- **HotpotQA final:** [version385168658 — Successful,104 files](https://www.kaggle.com/code/roberthug/flan-t5-large-hotpotqa-final-report-20261220?scriptVersionId=385168658).
- **HotpotQA checkpoint cuối:** [segment5 version385050717](https://www.kaggle.com/code/roberthug/flan-t5-large-hotpotqa-1epoch-segment5-20261219?scriptVersionId=385050717), tên `checkpoint-step-00005653-20261219T172355Z-41c09ba6`.
- **MuSiQue checkpoint chọn:** epoch1 version384025381, tên `checkpoint-step-00001247-20261217T114310Z-fc3f20cc`; notebook nguồn được gắn trong Input của MuSiQue final. Epoch2/3 versions384135847/384243502 vẫn giữ nguyên.

Mở Output → `flan_t5_kaggle/results/`: `selection.json`, `campaign_summary.json`; `comparison/` có `comparison.json` (bootstrap, transitions, truncation groups), `metrics.csv`, `comparison.png`, `examples.jsonl`, `REPORT.md`; `delivery/` có `delivery.json`, `results.csv`, `training_curves.png`, `REPORT.md`. Các thư mục evaluation có prediction, token-loss và environment; checkpoint/môi trường train ở notebook segment nguồn. Notebook private cần quyền Kaggle; đã chia sẻ giữa `hungluongduc` và `roberthug` theo các kiểm tra trước đó.

Các file trong GitHub:

- [results.csv](results.csv): so sánh có đủ độ chính xác, delta/CI và chi phí.
- [results_observed.json](results_observed.json): số liệu quan sát, version, checkpoint và provenance; không phải raw Kaggle output.
- [config_musique_3epochs.json](config_musique_3epochs.json), [config_hotpotqa_1epoch.json](config_hotpotqa_1epoch.json), [requirements.txt](requirements.txt).
- [musique_observed_notes.md](musique_observed_notes.md), [hotpotqa_observed_notes.md](hotpotqa_observed_notes.md): ghi chú quan sát chi tiết.
- `checksums.json`: SHA256 các file trong gói báo cáo này; **không phải** xác minh toàn bộ artifact Kaggle.

Kiểm tra trước khi đăng: đối chiếu CE=NLL/target tokens và delta metric/CI với hai biên bản nguồn; parse JSON/CSV/config, kiểm tra hash và diff. Không chạy lại train hoặc tạo metric mới. Full pipeline trước đó đã qua23 unit tests và py_compile; đó là kiểm tra phần mềm, không phải thực nghiệm benchmark bổ sung. Còn thiếu tải toàn bộ output/checkpoint gốc về local và verify độc lập.
