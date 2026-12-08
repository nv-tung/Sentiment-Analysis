# Đề tài 6: Phân tích cảm xúc văn bản tiếng Việt

So sánh TF-IDF + Logistic Regression, BiLSTM và PhoBERT; đánh giá ảnh hưởng của tách từ, teencode và văn bản không dấu.

## Dữ liệu

Dữ liệu chính: **UIT-VSFC** (phản hồi sinh viên), dùng đúng split gốc của Hugging Face
(`uitnlp/vietnamese_students_feedback`).

| File (thư mục `data/`) | Số câu |
|---|---|
| `train_segmented.csv` | 11.426 |
| `dev_segmented.csv` (validation) | 1.583 |
| `test_segmented.csv` | 3.166 |

### Các cột

| Cột | Ý nghĩa |
|---|---|
| `id` | Mã câu duy nhất theo tập (`train_0`, `dev_0`, `test_0`, ...), dùng để truy vết lỗi và ghép dự đoán của các mô hình. Không dùng làm đặc trưng, không xáo trộn thứ tự dòng |
| `sentence` | Câu gốc |
| `sentiment` | Nhãn cảm xúc: **0 = negative, 1 = neutral, 2 = positive** |
| `topic` | Chủ đề: 0 = lecturer, 1 = training_program, 2 = facility, 3 = others |
| `clean_sentence` | Câu đã làm sạch, **chưa tách từ** (dùng cho chế độ "không tách từ") |
| `segmented_sentence` | Câu đã làm sạch **và tách từ** VnCoreNLP, từ ghép nối bằng `_` (dùng cho chế độ "có tách từ", và cho PhoBERT) |

### Các bản test cho phần mở rộng

Khi chạy notebook, mục 9 và mục 11 tự tạo thêm 2 file trong `data/`
(không đưa lên git vì nhóm chưa dùng đến):

- `test_unaccented.csv`: tập test đã bỏ dấu (có và không qua từ điển), dùng để đo mức giảm điểm khi văn bản không dấu.
- `test_no_teencode.csv`: tập test không qua bước chuẩn hóa teencode.

Thứ tự dòng và cột `id` giống hệt `test_segmented.csv`, nên có thể dùng để chấm thêm BiLSTM và PhoBERT nếu cần.

### Ghi chú từ bước khám phá dữ liệu

- Không có câu nào của dev hoặc test trùng nguyên văn với train (không rò rỉ dữ liệu).
- Train có 1 câu bị lặp với 2 nhãn mâu thuẫn, và 21 câu chỉ có 1 đến 2 từ; nhóm giữ nguyên, không xóa.
- Độ dài câu (số từ, tách theo khoảng trắng): trung bình 14,3, dài nhất 159; 95% số câu ≤ 33 từ, 99% ≤ 52 từ.
  Gợi ý `max_len` cho BiLSTM: khoảng 40 đến 60 (sau tách từ, câu ngắn hơn vì từ ghép được nối lại).
- Hình EDA: `results/figures/eda_label_distribution.png`, `results/figures/eda_sentence_length.png`.

### Phân bố nhãn (rất lệch)

| Tập | negative (0) | neutral (1) | positive (2) |
|---|---|---|---|
| Train | 46,6% | **4,0%** | 49,4% |
| Dev | 44,5% | 4,6% | 50,9% |
| Test | 44,5% | 5,3% | 50,2% |

Vì lớp neutral rất ít, **chỉ số chính là macro-F1**, không phải accuracy.

### Quy trình làm sạch

1. Chuẩn hóa Unicode NFC, chuyển chữ thường.
2. Rút gọn chữ cái lặp từ 3 lần trở lên (`hayyyy` thành `hay`), không đụng chữ số.
3. Thay teencode/viết tắt/không dấu phổ biến bằng từ điển (`gv` thành `giảng viên`, `ko` thành `không`, ...).
4. Xóa ký tự đặc biệt và emoji, giữ lại `!` và `?`.
5. Tách từ bằng VnCoreNLP (`py_vncorenlp`).

## Đánh giá thống nhất: `src/evaluate.py`

Mọi mô hình dùng chung một hàm để so sánh công bằng:

```python
import sys
sys.path.append("src")          # chạy từ thư mục gốc của repo
from evaluate import evaluate, summarize

evaluate(test_df["sentiment"], y_pred,
         model_name="bilstm_fasttext_segmented", save_dir="results", show_plot=False)

summarize("results")   # bảng so sánh mọi mô hình, sắp theo macro-F1
```

Quy ước đặt tên: `<mô_hình>_<segmented|raw>_<biến_thể>`, ví dụ `tfidf_lr_segmented_uni`, `phobert_segmented`.
Kết quả lưu ở `results/<tên>_metrics.json` và `results/<tên>_cm.png`.

## Kết quả baseline (TF-IDF unigram + Logistic Regression, có tách từ, tập test)

| Cấu hình | Accuracy | Macro-F1 | F1 neutral |
|---|---|---|---|
| C=1 mặc định | 88,57% | 0,6455 | 0,1196 |
| Tuning theo macro-F1 (C=10) | 89,10% | 0,7258 | 0,3525 |

Ở đây C=10 được chọn bằng cross-validation trên tập train (`GridSearchCV`, chấm theo macro-F1).
Lớp neutral là điểm yếu chính: với C=1 mô hình gần như không nhận ra câu trung tính (recall 6,6%),
sau tuning recall lên 25,8% nhưng F1 vẫn chỉ 0,35.

## Thí nghiệm (TF-IDF + Logistic Regression, tập test)

Ở các thí nghiệm dưới đây, C được chọn theo macro-F1 trên **tập dev** (lưới C: 0,1 / 1 / 10 / 100 / 1000), nên số của
`segmented_uni` (0,7111) khác con số baseline C=10 (0,7258) ở trên. Hai cách chọn C cho kết quả hơi khác nhau,
đó là mức nhiễu bình thường vì lớp neutral chỉ có 167 câu test. `max_features=5000`.

Tóm tắt:
- Có hay không tách từ, unigram hay bigram: chênh nhau khoảng 0,01, chưa thấy khác biệt rõ ràng.
- Bỏ dấu làm macro-F1 giảm mạnh (từ khoảng 0,71 xuống 0,28 đến 0,38); từ điển khôi phục được một phần.
- Huấn luyện thêm bản không dấu gần như xóa được mức giảm này, mà gần như không ảnh hưởng đến văn bản có dấu.
- Trên văn bản có dấu của VSFC, teencode không tạo khác biệt đo được.

### Tách từ × n-gram (macro-F1)

| | Unigram | Bigram |
|---|---|---|
| Có tách từ | 0,7111 | 0,7145 |
| Không tách từ | 0,7242 | 0,7174 |

Bốn cấu hình chênh nhau khoảng 0,01 (lớp neutral chỉ có 167 câu test), nên chưa thấy khác biệt rõ ràng giữa có và không tách từ.

### Văn bản không dấu (macro-F1, mô hình chỉ học trên văn bản có dấu)

Tập test được bỏ dấu tự động. "Không từ điển": chỉ làm sạch tối thiểu. "Có từ điển": cho qua bước làm sạch đầy đủ (từ điển teencode và không dấu).

| Cấu hình | Có dấu | Không dấu, không từ điển | Không dấu, có từ điển |
|---|---|---|---|
| segmented_uni | 0,7111 | 0,3773 | 0,4882 |
| segmented_bi | 0,7145 | 0,3727 | 0,5279 |
| raw_uni | 0,7242 | 0,2759 | 0,3664 |
| raw_bi | 0,7174 | 0,3549 | 0,4966 |

### Huấn luyện thêm bản không dấu (macro-F1)

Dữ liệu huấn luyện gồm bản có dấu và bản không dấu (qua từ điển) của mỗi câu, nhãn giữ nguyên. Chấm trên cùng 3 phiên bản tập test như bảng trên.

| Cấu hình | Có dấu | Không dấu, không từ điển | Không dấu, có từ điển |
|---|---|---|---|
| segmented_uni | 0,7050 | 0,6620 | 0,6891 |
| segmented_bi | 0,7054 | 0,6679 | 0,7054 |
| raw_uni | 0,7248 | 0,6800 | 0,7078 |
| raw_bi | 0,7147 | 0,6868 | 0,7160 |

Bản không dấu của tập test được tạo bằng cách bỏ dấu tự động, nên sạch hơn văn bản thật; kết quả là cận trên.

### Ảnh hưởng của teencode trên dữ liệu gốc (macro-F1, tập test)

Bước teencode (từ điển + rút gọn chữ lặp) chỉ thay đổi 15/11.426 câu train (0,13%).
Khoảng tin cậy 95% lấy từ 1000 lần lấy mẫu lại tập test.

| Cấu hình | Không teencode | Có teencode | Chênh lệch (khoảng tin cậy 95%) |
|---|---|---|---|
| segmented_uni | 0,7121 | 0,7111 | −0,0010 [−0,0055; +0,0040] |
| segmented_bi | 0,7098 | 0,7145 | +0,0048 [−0,0089; +0,0195] |
| raw_uni | 0,7243 | 0,7242 | −0,0001 [−0,0080; +0,0070] |
| raw_bi | 0,7179 | 0,7174 | −0,0004 [−0,0086; +0,0077] |

Mọi khoảng đều chứa 0: trên văn bản có dấu của VSFC, teencode không tạo khác biệt đo được.

### Các file kết quả trong `results/`

| File | Nội dung |
|---|---|
| `tfidf_lr_*_metrics.json`, `tfidf_lr_*_cm.png` | Chỉ số và ma trận nhầm lẫn của từng cấu hình |
| `ablation_2x2.csv` | Bảng tách từ × n-gram |
| `unaccented_drop.csv` | Bảng văn bản không dấu |
| `augmented_unaccented.csv` | Bảng huấn luyện thêm bản không dấu |
| `teencode_effect.csv` | Bảng ảnh hưởng của teencode |
| `tfidf_lr_test_predictions.csv` | Dự đoán từng câu test của 4 cấu hình (cho phân tích lỗi) |
| `figures/` | Hình EDA cho báo cáo |

## Chạy lại toàn bộ: `notebooks/uit_vsfc_notebook.ipynb`

Notebook chia theo mục (mục lục ở ô đầu tiên): cài đặt, tải dữ liệu, EDA, làm sạch, tách từ và xuất CSV,
baseline, thí nghiệm 2×2, không dấu, tăng cường, teencode, xuất dự đoán, tổng hợp.

- Chạy được trên Colab hoặc ngay trong repo. Nếu chưa có repo, ô cấu hình ở mục 0 tự clone về một lần.
- Muốn bỏ qua phần chuẩn bị dữ liệu: chạy mục 0, các ô định nghĩa hàm ở mục 2.4 và 3.1, ô 4.1 (VnCoreNLP), rồi chạy từ mục 5.
- Notebook in phiên bản scikit-learn ở mục 0; các số trong README được tạo bằng scikit-learn 1.6.1 (Google Colab); phiên bản khác có thể làm kết quả lệch nhẹ (vài phần nghìn macro-F1).

## Cài đặt

```
pip install -r requirements.txt
```

`py_vncorenlp` cần Java. Mô hình VnCoreNLP tải về thư mục `vncorenlp_fresh/` (đã bỏ qua trong git).
Mỗi phiên Python chỉ khởi động VnCoreNLP được một lần; nếu gặp lỗi `VM is already running`, hãy khởi động lại phiên rồi chạy lại.


## BiLSTM + FastText

Phần này phân loại cảm xúc câu tiếng Việt bằng BiLSTM hai chiều với vector FastText tiếng Việt. Thực nghiệm đánh giá ảnh hưởng của biểu diễn đầu vào có hoặc không tách từ trên cùng các split UIT-VSFC.

### Cấu hình dữ liệu

| Cấu hình | Cột văn bản | Mức biểu diễn |
|---|---|---|
| E1 | `clean_sentence` | Mức tiếng, chưa tách từ |
| E2 | `segmented_sentence` | Mức từ, đã tách bằng VnCoreNLP; các thành phần từ ghép nối bằng `_` |

Cả hai cấu hình dùng `data/train_segmented.csv`, `data/dev_segmented.csv` và `data/test_segmented.csv` theo đúng split gốc. Nhãn `sentiment` giữ nguyên các ID `0 = negative`, `1 = neutral`, `2 = positive`. Vocabulary được fit độc lập trên văn bản Train của từng cấu hình; Dev và Test chỉ được dùng cho validation và đánh giá. `id` chỉ dùng để truy vết/đối chiếu dòng, còn `topic` không được đưa vào mô hình.

Nhóm đã chấp thuận giữ nguyên 26 dòng Train/Test có processed text trùng nhau. Cả E1 và E2 đều công khai overlap này trong báo cáo; không dòng nào bị xóa hoặc chuyển split. Khi chạy runner trên các CSV hiện tại, phải truyền `--acknowledge-existing-overlap`.

### Kiến trúc và tham số đã dùng

| Thành phần | Giá trị |
|---|---|
| Vector khởi tạo | FastText tiếng Việt pretrained `cc.vi.300.bin`, 300 chiều; embedding được khởi tạo từ vector và cập nhật trong quá trình train |
| OOV | Token không có trong vocabulary Train dùng ID UNK cùng vector subword FastText riêng; không thêm token Dev/Test vào vocabulary |
| BiLSTM | 1 tầng, hidden size 128 mỗi chiều, bidirectional; input 300 chiều |
| Pooling / classifier | Packed sequence bỏ qua padding, masked mean pooling trên token hợp lệ, dropout 0.3, Linear `256 → 3` |
| Loss / optimizer | CrossEntropyLoss / AdamW |
| Learning rate / weight decay | `0.001` / `0.01` |
| Batch size / max sequence length | `64` / `128` token |
| Gradient clipping | Norm `1.0` |
| Epoch tối đa / patience | `30` / `5` |
| Chọn checkpoint | Cao nhất theo Dev Macro-F1; Test không tham gia chọn checkpoint |
| Seed | `42`, `123`, `2026` |

Các tham số kiến trúc và train trên giống nhau giữa E1/E2. Vocabulary được fit riêng nên kích thước khác nhau: E1 `2,486`, E2 `3,649` (tính cả PAD/UNK). Tách từ cũng làm thay đổi ranh giới token, độ dài câu, truncation tại 128 token và tỉ lệ exact-hit/OOV FastText; đây là các yếu tố đi cùng phép ablation.

### Môi trường và FastText

Các dependency của phần này được liệt kê ở cuối `requirements.txt`. Cài trong môi trường Python cô lập để tránh thay đổi môi trường của nhóm:

```powershell
python -m venv .venv-bilstm
.\.venv-bilstm\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Mã nguồn đọc binary bằng package `fasttext` do `fasttext-community==0.11.9` cung cấp; không dùng `gensim`. Binary đã kiểm tra là `cc.vi.300.bin`, lấy từ nguồn FastText chính thức: [cc.vi.300.bin.gz](https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.vi.300.bin.gz), được liệt kê tại [fastText crawl vectors](https://fasttext.cc/docs/en/crawl-vectors.html). Archive khoảng 4.50 GB, binary giải nén khoảng 7.24 GB. Giữ cả hai bên ngoài repository; đường dẫn được truyền bằng `--fasttext`, ví dụ thông qua biến môi trường `$env:FASTTEXT_BIN`. Không cần tải lại nếu binary local còn nguyên và SHA-256 khớp báo cáo `docs/toan/FASTTEXT_INTEGRATION_REPORT.md`.

Runner mặc định dùng CUDA nếu PyTorch báo CUDA khả dụng; có thể chọn `--device cpu` hoặc `--device cuda`. Cấu hình CUDA đã được xác minh trên máy thực nghiệm, nhưng người chạy cần cài build PyTorch phù hợp với driver GPU của máy mình. Checkpoint và output phải đặt ngoài repository qua `--output-dir`; runner từ chối lưu checkpoint trong Git worktree.

### Lệnh đã xác minh

Chạy từ thư mục gốc repository. Các biến `FASTTEXT_BIN` và `BILSTM_OUTPUT_DIR` phải trỏ tới binary FastText và thư mục output nằm ngoài repository. Runner dùng mặc định ba file CSV dưới `data/`.

Kiểm tra CLI và chạy kiểm thử đơn vị:

```powershell
python -m src.bilstm.run_ablation --help
python -m pytest tests/bilstm -q
```

Kiểm tra dữ liệu, FastText và cấu hình E1/E2 mà không train:

```powershell
python -m src.bilstm.run_ablation --fasttext "$env:FASTTEXT_BIN" --output-dir "$env:BILSTM_OUTPUT_DIR" --device cuda --acknowledge-existing-overlap --preflight-only
```

Runner hiện hỗ trợ huấn luyện E1 và E2 trong cùng lượt. Có thể chạy một seed hoặc cả ba seed; không có cờ CLI để chỉ chạy riêng E1/E2, không có chế độ train subset/một epoch smoke riêng, và chưa có CLI inference/evaluate độc lập từ checkpoint. `--preflight-only` chỉ kiểm tra tiền điều kiện, không phải smoke training. Lệnh chạy đầy đủ ba seed theo protocol đã lưu là:

```powershell
python -m src.bilstm.run_ablation --fasttext "$env:FASTTEXT_BIN" --output-dir "$env:BILSTM_OUTPUT_DIR" --batch-size 64 --seeds 42 123 2026 --device cuda --acknowledge-existing-overlap
```

Đây là lệnh huấn luyện đầy đủ, không chạy trong quá trình chỉ kiểm tra/tái lập báo cáo. Không dùng Test để chọn checkpoint. Mở `notebooks/bilstm_analysis.ipynb` trong Jupyter để chạy notebook phân tích; notebook chỉ đọc artifacts, không cần GPU, checkpoint hoặc FastText.

### Kết quả đã lưu

Các chỉ số dưới đây được đọc từ `results/bilstm/seed_{42,123,2026}/metrics.json` và đối chiếu với `multi_seed_metrics.csv` cùng `multi_seed_summary.json`. Test Macro-Precision/Recall là macro-average; F1 Neutral là F1 của lớp neutral. Điểm Dev Macro-F1 là tiêu chí chọn epoch.

| Cấu hình | Seed | Best epoch | Dev Macro-F1 | Test Accuracy | Test Macro-Precision | Test Macro-Recall | Test Macro-F1 | Test F1 Neutral |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E1 | 42 | 8 | 0.7978 | 0.8926 | 0.7651 | 0.7449 | 0.7539 | 0.4300 |
| E1 | 123 | 8 | 0.8047 | 0.9018 | 0.8153 | 0.7307 | 0.7565 | 0.4269 |
| E1 | 2026 | 7 | 0.8170 | 0.8980 | 0.7823 | 0.7396 | 0.7563 | 0.4296 |
| E2 | 42 | 21 | 0.7946 | 0.8913 | 0.7635 | 0.7234 | 0.7384 | 0.3857 |
| E2 | 123 | 13 | 0.7926 | 0.8929 | 0.7681 | 0.7122 | 0.7301 | 0.3588 |
| E2 | 2026 | 6 | 0.7906 | 0.8970 | 0.7938 | 0.7181 | 0.7411 | 0.3874 |

| Cấu hình | Test Accuracy, mean ± sample SD | Test Macro-F1, mean ± sample SD |
|---|---:|---:|
| E1 | 0.8975 ± 0.0046 | 0.7556 ± 0.0015 |
| E2 | 0.8938 ± 0.0029 | 0.7365 ± 0.0057 |

Độ lệch chuẩn là sample standard deviation (`ddof=1`), như trong `multi_seed_summary.json`. E1 đạt Macro-F1 cao hơn E2 trong cả ba seed; chênh lệch trung bình Test Macro-F1 là khoảng `0.0190`. Đây là mô tả trên một split và ba seed, không phải kiểm định ý nghĩa thống kê. Neutral có support Test `167`, thấp hơn nhiều so với negative `1,409` và positive `1,590`; F1 Neutral thấp hơn hai lớp còn lại ở cả sáu lượt chạy. Không thể quy toàn bộ khác biệt E1/E2 riêng cho thao tác tách từ vì các đặc tính vocabulary/OOV/độ dài cũng thay đổi.

Seed đại diện nếu cần chọn một cấu hình theo quy tắc Dev Macro-F1 là E1 seed `2026` (0.8170) và E2 seed `42` (0.7946). Các file dự đoán segmented hiện có theo từng seed được xuất từ E2; file đại diện `results/bilstm/bilstm_segmented_test_predictions.csv` thuộc E2 seed `42`, chọn theo Dev Macro-F1, không chọn theo Test. Các xác suất trong file là dự đoán thực tế; confidence là xác suất lớp được chọn, không đồng nghĩa với xác suất dự đoán đúng đã hiệu chỉnh.

Trong cả sáu training curve, Train loss giảm trong khi Dev loss tại cuối lượt dừng cao hơn Dev loss ở Best Epoch; đây là dấu hiệu phù hợp với overfitting và lý do cần early stopping. Với file dự đoán đại diện E2 seed 42, có 344/3,166 dòng sai; 226 dòng sai có confidence từ 0.90 trở lên. Con số này mô tả confidence thô, không phải xác suất lỗi đã hiệu chỉnh. Các câu ví dụ không được sao chép vào README; xem file prediction để truy vết từng dòng.

### Checkpoint và tài nguyên tái lập

Checkpoint `e1_best.pt` và `e2_best.pt` của seed 42 tương ứng E1 và E2; mỗi checkpoint được chọn theo Dev Macro-F1. Sáu checkpoint của ba seed hiện được lưu ở local ngoài repository, không được phân phối qua Git. Checkpoint chứa model state và metadata chọn checkpoint, không chứa vocabulary/token-ID mapping, FastText binary hoặc dữ liệu. Để tái lập inference cần checkpoint tương ứng, cùng kiến trúc, split Train để deterministic fit lại vocabulary riêng của view, đúng tiền xử lý, FastText binary cùng phiên bản và OOV subword lookup. Mã hiện tại chưa cung cấp lệnh standalone để load checkpoint và xuất dự đoán mới.

### Artifacts BiLSTM

| Artifact | Nội dung |
|---|---|
| `results/bilstm/multi_seed_metrics.csv` | Test Accuracy/Macro-F1 và Best Epoch/Dev Macro-F1 của sáu lượt E1/E2 |
| `results/bilstm/multi_seed_summary.json` | Mean và sample SD (`ddof=1`) theo cấu hình trên ba seed |
| `results/bilstm/seed_{42,123,2026}/metrics.json` | Metrics Test, per-class, confusion matrix, overlap và training history cho từng seed |
| `results/bilstm/seed_{42,123,2026}/e{1,2}_training_curves.csv` | Train/Dev loss và Dev Macro-F1 theo epoch; log hiện không có Dev Accuracy theo epoch |
| `results/bilstm/seed_{42,123,2026}/e{1,2}_confusion_matrix.csv` | Ma trận nhầm lẫn theo thứ tự negative, neutral, positive |
| `results/bilstm/bilstm_segmented_test_predictions.csv` | Dự đoán segmented đại diện E2 seed 42 |
| `results/bilstm/seed_{42,123,2026}/bilstm_segmented_test_predictions.csv` | Dự đoán segmented E2 theo từng seed |
| `notebooks/bilstm_analysis.ipynb` | Phân tích dữ liệu, train curves, multi-seed metrics, confusion matrices, per-class metrics và confidence |
| `report/figures/bilstm/` | 10 biểu đồ báo cáo, mỗi biểu đồ PNG 300 DPI và SVG; danh mục nằm trong `report/figures/bilstm/README.md` |

Notebook đọc các CSV/JSON trong `results/bilstm/` cùng các split trong `data/`; nó không train lại và không tạo xác suất thay thế. Training curve không lưu Dev Accuracy theo epoch nên không có biểu đồ/chỉ số này. Chi tiết protocol, môi trường, giới hạn, phân tích lỗi và ablation xem trong `docs/toan/`.


## PhoBERT

Phần này fine-tune mô hình ngôn ngữ tiền huấn luyện tiếng Việt `vinai/phobert-base` cho bài toán phân loại cảm xúc 3 lớp trên UIT-VSFC, đánh giá ảnh hưởng của tách từ đầu vào (`clean_sentence` so với `segmented_sentence`) và phương án cân bằng lớp (`class_weight_mode`).

### Cấu hình dữ liệu

| Cấu hình | Cột văn bản | Mức biểu diễn |
|---|---|---|
| `raw` | `clean_sentence` | Văn bản đã làm sạch, chưa tách từ |
| `segmented` | `segmented_sentence` | Văn bản đã làm sạch và tách từ bằng VnCoreNLP; từ ghép nối bằng `_` |

Cả hai cấu hình sử dụng đúng split gốc `data/train_segmented.csv` (11.426 câu), `data/dev_segmented.csv` (1.583 câu) và `data/test_segmented.csv` (3.166 câu) với nhãn `0 = negative`, `1 = neutral`, `2 = positive`. Tập Test không tham gia vào quá trình chọn checkpoint hoặc điều chỉnh siêu tham số.

### Kiến trúc và tham số huấn luyện

| Thành phần | Giá trị mặc định trong code (`src/phobert/train.py`) |
|---|---|
| Mô hình nền | `vinai/phobert-base` (`AutoModelForSequenceClassification`, `num_labels = 3`) |
| Tokenizer | `AutoTokenizer` của `vinai/phobert-base` (ưu tiên fast tokenizer, fallback slow tokenizer) |
| Độ dài chuỗi tối đa (`max_length`) | `256` token (padding động theo batch) |
| Batch size (train / eval) | `32` / `64` |
| Optimizer / Weight decay | AdamW (HuggingFace `Trainer`) / `0.01` |
| Learning rate / Warmup ratio | `2e-5` / `0.1` |
| Gradient clipping (`max_grad_norm`) | `1.0` |
| Epoch tối đa / Early stopping patience | `5` / `2` |
| Mixed precision (`use_amp`) | `True` (bật `fp16` khi chạy trên CUDA) |
| Chọn checkpoint tốt nhất | Cao nhất theo Dev `macro_f1` (`load_best_model_at_end = True`) |
| Cân bằng lớp (`class_weight_mode`) | `none` (mặc định) hoặc `sqrt_inv` (`WeightedTrainer` với `1 / sqrt(count)` chuẩn hóa) |
| Seed | `42` |

### Lệnh chạy huấn luyện và suy luận

Chạy từ thư mục gốc repository (khuyến nghị chạy trên GPU CUDA hoặc qua notebook `notebooks/run_phobert.ipynb` trên Kaggle/Colab):

```powershell
# Kiểm thử unit test cho pipeline PhoBERT
python -m pytest tests/phobert -q

# Chạy cả 2 thí nghiệm segmented vs raw (mặc định class_weight_mode=none)
python -m src.phobert.run_experiments --modes segmented raw --epochs 5 --batch-size 32 --lr 2e-5 --max-length 256 --patience 2 --seed 42

# Huấn luyện một cấu hình đơn lẻ (ví dụ bật class_weight_mode=sqrt_inv)
python -m src.phobert.train --mode segmented --class-weight-mode sqrt_inv --epochs 5 --batch-size 32 --lr 2e-5 --max-length 256 --patience 2 --seed 42

# Suy luận từ checkpoint đã lưu (1 câu hoặc file CSV)
python -m src.phobert.predict --checkpoint models/phobert_segmented --text "giảng_viên dạy rất dễ_hiểu"
python -m src.phobert.predict --checkpoint models/phobert_segmented --input-csv data/test_segmented.csv --text-column segmented_sentence --output-csv results/phobert/batch_predictions.csv
```


### Kết quả thực nghiệm (tập Test, N = 3.166)

Các chỉ số dưới đây được trích xuất từ `results/kaggle/` (`class_weight_mode = none`, chạy trên GPU CUDA) và `results/kaggle_class_weight_sqrt_inv/` (`class_weight_mode = sqrt_inv`, chạy trên GPU CUDA); Macro-Precision và Macro-Recall được tính trực tiếp từ các file `*_test_predictions.csv` tương ứng:

| Cấu hình | `class_weight_mode` | Best epoch | Dev Macro-F1 | Test Accuracy | Macro-Precision | Macro-Recall | Test Macro-F1 | Test F1 Neutral |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `phobert_raw` (`clean_sentence`) | `none` | 2 | 0.8437 | 0.9239 | 0.8259 | 0.7910 | 0.8056 | 0.5302 |
| `phobert_segmented` (`segmented_sentence`) | `none` | 2 | 0.8598 | 0.9390 | 0.8720 | 0.7960 | 0.8237 | 0.5588 |
| `phobert_segmented` (`segmented_sentence`) | `sqrt_inv` | 2 | 0.8708 | 0.9397 | 0.8604 | 0.8229 | 0.8392 | 0.6047 |


Nhận xét:
- **Ảnh hưởng của tách từ:** Ở cấu hình mặc định (`none`), `phobert_segmented` vượt `phobert_raw` rõ rệt trên cả Test Accuracy (`0.9390` so với `0.9239`, +0.0152) và Test Macro-F1 (`0.8237` so với `0.8056`, +0.0181). Điều này phù hợp với thiết kế của `vinai/phobert-base` vốn được tiền huấn luyện trên kho ngữ liệu tiếng Việt đã tách từ bằng VnCoreNLP.
- **Ảnh hưởng của `sqrt_inv`:** Áp dụng trọng số lớp `sqrt_inv` giúp cải thiện mạnh lớp thiểu số `neutral` (F1 Neutral tăng từ `0.5588` lên `0.6047`, Macro-Recall tăng từ `0.7960` lên `0.8229`), đưa Test Macro-F1 lên `0.8392`.
- **So sánh với baseline:** PhoBERT (`0.8392` Macro-F1) vượt xa cả baseline TF-IDF + Logistic Regression (`0.7258` ở phần baseline CV / `0.7242` ở biến thể `raw_uni`) và BiLSTM + FastText (`0.7556` trung bình 3 seed ở E1 / `0.7384` ở E2 seed 42).

### Artifacts PhoBERT

| Artifact | Nội dung |
|---|---|
| `results/kaggle/phobert_segmented_metrics.json`, `phobert_raw_metrics.json` | Chỉ số đánh giá chuẩn từ `src/evaluate.py` (`class_weight_mode=none`) |
| `results/kaggle/phobert_segmented_cm.png`, `phobert_raw_cm.png` | Ma trận nhầm lẫn trên tập Test (`class_weight_mode=none`) |
| `results/kaggle/phobert/phobert_segmentation_comparison.csv` | Bảng so sánh `segmented` vs `raw` |
| `results/kaggle/phobert/phobert_*_{dev,test}_predictions.csv` | Dự đoán và xác suất 3 lớp từng câu cho Dev/Test (`none`) |
| `results/kaggle/phobert/phobert_*_run_summary.json` | Cấu hình, best epoch, Dev/Test metrics và đường dẫn artifact (`none`) |
| `results/kaggle_class_weight_sqrt_inv/...` | Bộ artifact tương ứng cho lần chạy `class_weight_mode=sqrt_inv` (bản `phobert_segmented` dùng làm đại diện phân tích lỗi) |
| `results/local/phobert/` | Artifact chạy thử nghiệm 1 epoch trên CPU |
| `notebooks/run_phobert.ipynb` | Notebook chạy thực nghiệm PhoBERT trên Kaggle/Colab |
| `models/phobert_*/` (local, bị ignore bởi Git) | Checkpoint mô hình và tokenizer; **không đưa lên Git** |


## Phân tích lỗi & Trực quan hóa (3 mô hình)

Phần này tổng hợp và đối chiếu dự đoán trên toàn bộ **3.166 câu tập Test** của UIT-VSFC theo đúng mã câu `id` từ 3 mô hình đại diện:
1. **TF-IDF + LR:** cột `pred_raw_uni` trong `results/tfidf_lr_test_predictions.csv`.
2. **BiLSTM:** `results/bilstm/bilstm_segmented_test_predictions.csv` (E2 seed 42).
3. **PhoBERT:** `results/kaggle_class_weight_sqrt_inv/phobert/phobert_segmented_test_predictions.csv` (`sqrt_inv`).

### So sánh tổng quan 3 mô hình (`model_comparison_metrics.csv`)

| Mô hình | Accuracy | Macro-F1 | Weighted-F1 | F1 Negative | F1 Neutral | F1 Positive |
|---|---:|---:|---:|---:|---:|---:|
| TF-IDF + LR | 0.8661 | 0.7242 | 0.8643 | 0.8823 | 0.3923 | 0.8979 |
| BiLSTM | 0.8913 | 0.7384 | 0.8868 | 0.9138 | 0.3857 | 0.9155 |
| PhoBERT | 0.9397 | 0.8392 | 0.9378 | 0.9568 | 0.6047 | 0.9561 |

### Thống kê 5 nhóm giao/hợp dự đoán (`error_intersection_summary.csv`)

| Nhóm | Mô tả | Số câu | Tỷ lệ (%) |
|---|---|---:|---:|
| `all_correct` | Cả 3 mô hình đều đúng | 2.603 | 82.22% |
| `phobert_only_correct` | PhoBERT đúng, TF-IDF & BiLSTM đều sai | 112 | 3.54% |
| `phobert_plus_one_correct` | PhoBERT đúng + 1 trong 2 mô hình kia đúng | 260 | 8.21% |
| `phobert_wrong_ab_correct` | PhoBERT sai, TF-IDF hoặc BiLSTM đúng | 65 | 2.05% |
| `all_wrong` | Cả 3 mô hình đều sai | 126 | 3.98% |

Trong 3.166 câu Test, PhoBERT trả lời đúng 2.975 câu (93,97%), trong đó có **112 câu** mà cả TF-IDF + LR và BiLSTM đều dự đoán sai; ngược lại chỉ có **65 câu** PhoBERT sai nhưng ít nhất một trong hai mô hình còn lại đúng, và **126 câu** cả ba mô hình cùng sai.

### Phân tích chi tiết lớp `neutral` (167 mẫu, `neutral_error_breakdown.csv`)

| Mô hình | Tổng `neutral` | Nhầm sang `negative` | Đúng `neutral` (Recall) | Nhầm sang `positive` |
|---|---:|---:|---:|---:|
| TF-IDF + LR | 167 | 51 (30.54%) | 61 (36.53%) | 55 (32.93%) |
| BiLSTM | 167 | 50 (29.94%) | 54 (32.34%) | 63 (37.72%) |
| PhoBERT | 167 | 29 (17.37%) | 91 (54.49%) | 47 (28.14%) |

Lớp `neutral` là nguồn lỗi lớn nhất ở cả 3 mô hình: TF-IDF + LR và BiLSTM có xu hướng phân tán dự đoán `neutral` sang `negative` (~30%) và `positive` (~33–38%). PhoBERT nâng recall lớp `neutral` lên **54,49%** (91/167 câu), tuy nhiên vẫn còn 76 câu bị nhầm (47 câu sang `positive`, 29 câu sang `negative`, được lưu chi tiết tại `results/error_analysis/neutral_phobert_missed.csv`).

### Phân tích nhóm câu phủ định / từ khóa trái chiều (`sarcasm_model_performance.csv`)

Các câu chứa tín hiệu từ khóa trái chiều với nhãn thật (tổng 55 câu trong tập Test) được tách thành 2 nhóm:

| Nhóm | Số mẫu | TF-IDF + LR (đúng / acc) | BiLSTM (đúng / acc) | PhoBERT (đúng / acc) |
|---|---:|---:|---:|---:|
| `all_candidates` (tổng hợp) | 55 | 42 (76.36%) | 51 (92.73%) | 52 (94.55%) |
| `neg_with_pos_cue` (nhãn `negative` chứa từ khóa tích cực) | 40 | 33 (82.50%) | 39 (97.50%) | 40 (100.00%) |
| `pos_with_neg_cue` (nhãn `positive` chứa từ khóa tiêu cực) | 15 | 9 (60.00%) | 12 (80.00%) | 12 (80.00%) |

TF-IDF + LR dễ bị đánh lừa khi câu mang từ khóa trái chiều (chỉ đạt 76,36% trên toàn nhóm và 60,00% ở `pos_with_neg_cue`). Các mô hình ngữ cảnh xử lý tốt hơn rõ rệt: PhoBERT đạt **100,00%** (40/40) trên nhóm `neg_with_pos_cue` và **94,55%** (52/55) trên toàn bộ 55 câu.

### Chạy lại phân tích lỗi & trực quan hóa

Mở và chạy toàn bộ `notebooks/error_analysis.ipynb`, hoặc gọi trực tiếp package `src.error_analysis` từ thư mục gốc repository:

```python
import sys
sys.path.append("src")
from error_analysis import load_merged_predictions, run_full_analysis, generate_all_figures

df = load_merged_predictions()
analysis_res = run_full_analysis(df, out_dir="results/error_analysis")
generate_all_figures(
    df,
    analysis_res,
    figures_dir="results/error_analysis/figures",
    model_dir="models/phobert_segmented/checkpoint-1429",
)
```

*(Lưu ý: 3 biểu đồ đầu được tạo hoàn toàn từ các file CSV dự đoán; riêng `phobert_attention_cases.png` yêu cầu có sẵn checkpoint local tại `model_dir` để trích xuất trọng số attention lớp cuối `[CLS]`, nếu không có sẽ được bỏ qua tự động.)*

### Artifacts phân tích lỗi & trực quan hóa

| Artifact | Nội dung |
|---|---|
| `results/error_analysis/model_comparison_metrics.csv` | Bảng tổng hợp Accuracy, Macro-F1, Weighted-F1 và F1 từng lớp của 3 mô hình |
| `results/error_analysis/error_intersection_summary.csv` | Thống kê số lượng và tỷ lệ 5 nhóm giao/hợp dự đoán trên 3.166 câu Test |
| `results/error_analysis/err_phobert_only_correct.csv` | 112 câu chỉ PhoBERT đúng, TF-IDF và BiLSTM đều sai |
| `results/error_analysis/err_phobert_wrong_ab_correct.csv` | 65 câu PhoBERT sai nhưng TF-IDF hoặc BiLSTM đúng |
| `results/error_analysis/err_all_models_wrong.csv` | 126 câu cả 3 mô hình đều dự đoán sai |
| `results/error_analysis/neutral_error_breakdown.csv` | Phân bố dự đoán của 3 mô hình trên 167 câu lớp `neutral` |
| `results/error_analysis/neutral_phobert_missed.csv` | 76 câu `neutral` mà PhoBERT dự đoán nhầm |
| `results/error_analysis/sarcasm_candidates.csv` | Danh sách 55 câu có từ khóa trái chiều kèm dự đoán 3 mô hình |
| `results/error_analysis/sarcasm_model_performance.csv` | Độ chính xác của 3 mô hình theo từng nhóm từ khóa trái chiều |
| `results/error_analysis/figures/confusion_matrices_3models.png` | Ma trận nhầm lẫn chuẩn hóa cạnh nhau của 3 mô hình |
| `results/error_analysis/figures/f1_per_class_comparison.png` | Biểu đồ cột nhóm so sánh F1 từng lớp và Macro-F1 giữa 3 mô hình |
| `results/error_analysis/figures/neutral_confusion_breakdown.png` | Biểu đồ phân tích hướng nhầm lẫn của 3 mô hình trên lớp `neutral` |
| `results/error_analysis/figures/phobert_attention_cases.png` | Trọng số attention lớp cuối `[CLS]` của PhoBERT trên 6 câu tiêu biểu |
| `notebooks/error_analysis.ipynb` | Notebook chạy lại toàn bộ phân tích lỗi và xuất biểu đồ |
