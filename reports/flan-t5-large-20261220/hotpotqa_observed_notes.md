# HotpotQA: kết quả quan sát trên Kaggle

SaveRun 385168658 Successful, 8488.3 giây, 104 tệp. Đã kiểm tra báo cáo và comparison.json qua giao diện; bản ghi này không phải bản tải toàn bộ output gốc.

Train đủ 90.447 mẫu × 1 epoch, 5.653 bước. FLAN-T5-Large full fine-tuning FP32, DDP T4×2, seed42; cố định checkpoint cuối epoch1 trước khi chấm dev-report. Kiểm tra đầy đủ ID/bước/checkpoint đã vượt qua.

| Chỉ số trên cùng 3.703 mẫu dev-report | Gốc | Fine-tuned | Chênh lệch |
|---|---:|---:|---:|
| Answer EM (%) |43.0462|53.2541|+10.2079 điểm|
| Answer F1 (%) |53.9076|65.5781|+11.6706 điểm|
| CE (nat/token)|1.1670077|0.7901833|-0.3768244|

Paired bootstrap 2.000 lần, seed42: CI95 chênh lệch EM [8.8577,11.5582] điểm; F1 [10.4584,12.9038] điểm; CE [-0.4008281,-0.3531272]. Các khoảng đều loại 0 theo hướng cải thiện. Một epoch đã tạo cải thiện rõ trên tập báo cáo này; chưa chứng minh tối ưu số epoch hay độ ổn định nhiều seed.

Train compute 21.269 giờ; tổng segment wall không gồm model load 21.394 giờ. Hai lượt đánh giá lần lượt 3669.6633 và 3690.2480 giây. Không gộp thành thời gian end-to-end vì còn queue/prep/load/dev-select. Token train input 91.452.683, target 428.135, padding 1.244.343. Peak VRAM allocated 10.879.132.672 bytes/GPU, reserved 11.685.330.944 bytes/GPU.

Output có comparison JSON/bootstrap/CSV/biểu đồ/ví dụ; delivery JSON/CSV/report/training curves; các artifact prediction, token loss, môi trường được pipeline kiểm tra trước khi hoàn tất. Model checkpoint nằm ở output segment5. Notebook cuối đã chia sẻ Canview cho hungluongduc theo bằng chứng trước đó.

Giới hạn: đây là held-out dev-report, không phải official test/leaderboard; Answer EM/F1 không phải joint/supporting-fact score; chưa làm ablation Base/Large hoặc decompose. MuSiQue đã hoàn tất riêng; 2Wiki chưa thuộc hai job hiện tại. Tải và đóng gói toàn bộ raw output về local còn chưa thực hiện, không cần train lại.

Notebook: https://www.kaggle.com/code/roberthug/flan-t5-large-hotpotqa-final-report-20261220?scriptVersionId=385168658
