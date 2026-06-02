# Bằng chứng tái lập số liệu

Số liệu chính trong báo cáo được lấy từ lần chạy Simple CNN với augmentation toàn bộ tập train:

```text
models/rerun_all_aug/simple_cnn_metrics.json
models/rerun_all_aug/per_class_metrics.json
```

Snapshot của hai tệp JSON và đầu ra kiểm tra được lưu cùng báo cáo:

```text
report/evidence/simple_cnn_metrics.json
report/evidence/per_class_metrics.json
report/evidence/verification_output.txt
```

Kiểm tra lại bằng:

```powershell
uv run scripts/verify_report_metrics.py
```

Kết quả cần khớp:

```text
Dataset: 511 mẫu
Train: 410 mẫu
Test: 101 mẫu
Best epoch: 33
Correct predictions: 94/101
Best test accuracy: 0.930693
Macro F1-score: 0.930969
verification: PASS
```

Lưu ý phương pháp: checkpoint hiện được chọn theo test accuracy để phục vụ baseline giữa kỳ. Một quy trình nghiên cứu chặt chẽ hơn cần tách riêng tập validation để chọn checkpoint và chỉ dùng test set một lần ở cuối.
