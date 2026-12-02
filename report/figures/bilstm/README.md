# Danh mục biểu đồ thực nghiệm BiLSTM

Generated from `notebooks/bilstm_analysis.ipynb`.

Các hình được dựng từ artifacts thực nghiệm đã lưu. Notebook chỉ đọc dữ liệu và metrics, không huấn luyện lại, chạy inference hoặc thay đổi artifacts gốc.

## Quy ước thí nghiệm

- E1: đầu vào `clean_sentence`, token ở mức âm tiết.
- E2: đầu vào `segmented_sentence`, token ở mức từ.
- Các seed: 42, 123 và 2026; mỗi hình learning curve/confusion matrix có đầy đủ E1/E2 và ba seed.
- Best Epoch được chọn bằng Dev Macro-F1.
- Màu cấu hình nhất quán: E1 xanh lam, E2 xanh lục.
- Nhãn lớp theo thứ tự Negative, Neutral, Positive.
- Cấu hình lưu trong artifacts: FastText 300 chiều, BiLSTM hai chiều hidden size 128 mỗi hướng, masked mean pooling, dropout 0.3, Linear 256 → 3, CrossEntropyLoss.

## Danh mục hình

| Tệp | Nội dung, cấu hình và tập dữ liệu | Nguồn |
|---|---|---|
| `01_label_distribution` | Phân bố nhãn Negative/Neutral/Positive theo Train, Dev, Test. | `data/train_segmented.csv`, `data/dev_segmented.csv`, `data/test_segmented.csv` |
| `02_training_loss` | Train Loss và Dev Loss theo epoch, E1/E2 x seed 42/123/2026; đánh dấu Best Epoch theo Dev Macro-F1. | `results/bilstm/seed_{42,123,2026}/e{1,2}_training_curves.csv` |
| `03_dev_macro_f1` | Dev Macro-F1 theo epoch cho cả sáu lần chạy; đánh dấu Best Epoch. | Các training-curves CSV nêu trên |
| `04_multi_seed_comparison` | Test Accuracy và Test Macro-F1 theo seed, so sánh E1/E2. Test không được dùng chọn checkpoint. | `results/bilstm/multi_seed_metrics.csv`; đối chiếu `multi_seed_summary.json` |
| `05_mean_std_comparison` | Mean ± sample standard deviation (ddof=1) của Test Accuracy và Test Macro-F1 qua ba seed, E1/E2. | `multi_seed_metrics.csv`, `multi_seed_summary.json` |
| `06_confusion_matrix_counts` | Ma trận số lượng; hàng là nhãn thực tế, cột là nhãn dự đoán; E1/E2 cho từng seed. | `results/bilstm/seed_{42,123,2026}/e{1,2}_confusion_matrix.csv` |
| `07_confusion_matrix_normalized` | Confusion matrix chuẩn hóa theo nhãn thực tế; ô thể hiện phần trăm theo hàng, E1/E2 cho từng seed. | Các confusion-matrix CSV nêu trên |
| `08_per_class_metrics` | Precision, Recall, F1-score và Support của ba lớp, cho E1/E2 x ba seed; đối chiếu metrics đã lưu. | Confusion-matrix CSV và `results/bilstm/seed_{42,123,2026}/metrics.json` |
| `09_confidence_distribution` | Phân bố confidence của dự đoán đúng/sai trên Test, E2 seed 42. Seed đại diện được xác định theo Dev Macro-F1. | `results/bilstm/bilstm_segmented_test_predictions.csv` |
| `10_confidence_by_class` | Confidence trên Test theo nhãn thực tế, E2 seed 42. | `bilstm_segmented_test_predictions.csv` |

Các hình 01 dùng ba split; hình 02–03 dùng Train/Dev; hình 04–10 dùng kết quả Test đã lưu (riêng confidence dùng E2 seed 42). Confidence là xác suất lớn nhất trong ba lớp, không đồng nghĩa với xác suất dự đoán đúng đã hiệu chỉnh.

## Giới hạn đã biết

Artifacts gốc không lưu Dev Accuracy theo epoch, vì vậy không có biểu đồ Dev Accuracy theo epoch. Audit ghi nhận 26 processed-text overlap giữa Train và Test sau tiền xử lý; nhóm quyết định giữ nguyên các mẫu và công khai overlap này. Notebook không xóa hoặc chuyển mẫu.

## Định dạng và tái tạo

Mỗi hình được xuất thành PNG 301 DPI và SVG vector, nền trắng, font DejaVu Sans. Các metric dạng điểm (Accuracy, F1, Precision, Recall, Confidence) dùng tỷ lệ 0–1; confusion matrix chuẩn hóa dùng phần trăm.

Để tái tạo: mở `notebooks/bilstm_analysis.ipynb` từ repository và chọn **Restart Kernel and Run All**. Notebook tìm project root từ các artifacts, kiểm tra schema/số liệu rồi lưu ảnh vào `report/figures/bilstm/` trước khi hiển thị figure. Không cần GPU, checkpoint hay FastText binary.