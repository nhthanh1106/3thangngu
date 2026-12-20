# MuSiQue: kết quả đã quan sát từ Kaggle

Nguồn: [Save Run version384330257](https://www.kaggle.com/code/hungluongduc/flan-t5-large-musique-final-report-20261218?scriptVersionId=384330257), Successful3315.5s/103files; worker returncode0. Số liệu được đọc từ stdout và comparison.json trên giao diện, chưa tải toàn bộ artifact để xác minh lại tại local.

Đã fine-tune đủ19.938mẫu x3epoch =59.814lượt/3.741updates. Chọn checkpoint epoch1/step1247 theo dev-select1213mẫu (F1 cao nhất; CE thấp hơn và epoch sớm hơn để phá hòa). Epoch2/3 vẫn đã chạy đủ, không thay kết quả model được chọn bằng model cuối.

Đánh giá cả hai model trên cùng1204mẫu dev-report/6548targettokens, greedy decoding, tối đa192token sinh, input tối đa1024token. Chưa sử dụng official test để chọn hoặc báo cáo.

| Chỉ số | Model gốc | Checkpoint epoch1 | Chênh lệch fine-tuned - gốc |
|---|---:|---:|---:|
| Answer EM |15.53%|19.10%|+3.57 điểm phần trăm|
| Answer F1 |21.85%|27.72%|+5.87 điểm phần trăm|
| CE nat/token |2.530419|2.364124|-0.166295|

Bootstrap ghép cặp2000lần,seed42: CI95% của delta EM[+1.66,+5.56]điểm; F1[+3.98,+7.87]điểm; CE[-0.220457,-0.111952]. Các khoảng này ủng hộ cải thiện trên split đã đo; không đo bất định giữa các seed huấn luyện.

Tổng3epoch: train compute48893.35s(13.58h); train wall49183.84s(13.66h, loại thời gian load model). Input61.249.536token, target288.096token. Peak allocated10.09GiB/GPU, reserved10.36GiB/GPU. Hai lần đánh giá dev-report có wall1215.90s và1236.64s. Chi phí pilot/preparation/model-load/dev-select không nằm trong train wall nói trên; không coi đây là tổng chi phí mọi hoạt động của dự án.

Nhận xét: full fine-tuning cải thiện cả độ chính xác sinh đáp án và CE trên dev-report. Dev-select F1 epoch1(25.55%) cao hơn epoch2(21.64%)/epoch3(21.78%); train lâu hơn không tạo model tốt hơn theo tiêu chí đã chọn. Đây là bằng chứng hiệu quả có điều kiện cho cấu hình này, chưa đủ khẳng định nguyên nhân giảm chất lượng do overfitting. Không có thí nghiệm decompose hoặc Base-vs-Large nên chưa kết luận về chúng.

Giới hạn: một seed, context bị giới hạn1024token, dev-report là nửa dev chính thức, không phải test; Answer EM/F1 không phải supporting-fact/joint score. Checkpoint selected vẫn lưu ở notebook epoch1v2; checkpoint epoch3 vẫn giữ nguyên. Bằng chứng gốc gồm predictions, token losses, selection, bootstrap, chi phí và biểu đồ trong Output của Save Run. Raw model/checkpoint/training environment vẫn ở các notebook nguồn đã chia sẻ. Cần tải/verify lại các artifact khi đóng gói bản bàn giao local đầy đủ; không cần train lại MuSiQue.
