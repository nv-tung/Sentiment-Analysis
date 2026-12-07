# Web demo: phân tích cảm xúc phản hồi sinh viên (UIT-VSFC)

Nhập một câu nhận xét, chọn mô hình và cấu hình, trang web trả về nhãn
(tiêu cực / trung tính / tích cực) kèm xác suất 3 lớp. Trang hiện cả các bước
xử lý câu: câu nhập, sau làm sạch, sau tách từ bằng VnCoreNLP.

## Cách chạy để demo (Google Colab, miễn phí)

1. Đặt file mô hình vào Google Drive theo cấu trúc ở mục "File mô hình" bên dưới.
2. Mở `notebooks/run_web_demo.ipynb` trên Google Colab, chọn **Runtime > Run all**.
3. Sau khoảng 3 đến 5 phút, ô cuối in ra một link `https://....trycloudflare.com`.
   Gửi link đó cho người xem. Link chỉ sống khi notebook còn chạy; mỗi lần chạy lại ra link mới.

## Mô hình trên trang

| Mô hình | Người làm | Cấu hình | Nguồn |
|---|---|---|---|
| TF-IDF + Logistic Regression | Người A | 4 cấu hình của thí nghiệm 2×2 | Huấn luyện lại từ `data/train_segmented.csv` khi khởi động (vài giây) |
| BiLSTM + fastText | Người B | E1 (không tách từ), E2 (có tách từ), seed 42 | `bilstm/e1_best.pt`, `bilstm/e2_best.pt` |
| PhoBERT | Người C | Có tách từ + sqrt_inv; không tách từ | `phobert/segmented_sqrt_inv/`, `phobert/raw/` |

## File mô hình

Thư mục mô hình mặc định là `demo/models/`; trên Colab là `MyDrive/uit_demo_models/`
(đổi bằng biến môi trường `DEMO_MODELS_DIR`). Cấu trúc:

```
uit_demo_models/
  bilstm/
    e1_best.pt
    e2_best.pt
  phobert/
    segmented_sqrt_inv/   config.json, model.safetensors (+ vocab.txt, bpe.codes nếu có)
    raw/                  như trên
    segmented/            không bắt buộc
```

Thiếu file nào thì cấu hình đó hiện "chưa có file", các mô hình còn lại vẫn chạy.
Với PhoBERT có thể đặt nguyên thư mục `checkpoint-XXX` vào, trang tự tìm;
không cần `optimizer.pt`, `scheduler.pt`, `rng_state.pth`, `training_args.bin`.

## Vì sao không đưa đủ mọi cấu hình

- **PhoBERT:** mỗi cấu hình khoảng 540MB, phải lưu trên Drive và nạp lại mỗi lần khởi động.
  Giữ bản tốt nhất (có tách từ + sqrt_inv, Macro-F1 0,8392) và bản không tách từ (0,8056)
  để thấy tác dụng của tách từ. Bản có tách từ không trọng số (0,8237) chỉ khác bản tốt nhất
  ở trọng số lớp nên được bỏ.
- **BiLSTM:** chỉ dùng seed 42; 3 seed chỉ dùng để đo độ ổn định khi đánh giá.
- **TF-IDF:** đủ 4 cấu hình vì rất nhẹ.

## Khác biệt so với lúc huấn luyện

- BiLSTM: từ không có trong từ điển được coi là `<unk>` (vector 0) thay vì tra
  vector fastText (file khoảng 7GB). Trang liệt kê các từ này dưới kết quả BiLSTM.
- TF-IDF: số liệu khớp README của nhóm khi dùng scikit-learn 1.6.1.

## Cấu trúc code

```
app.py                     máy chủ Flask: trang web + 3 API (/api/status, /api/predict, /api/random)
demo_core/preprocess.py    làm sạch câu, chép nguyên từ notebook của người A
demo_core/segmenter.py     tách từ VnCoreNLP (chạy trên Java)
demo_core/tfidf_model.py   TF-IDF + Logistic Regression
demo_core/bilstm_model.py  nạp BiLSTM của người B
demo_core/phobert_model.py nạp PhoBERT của người C
demo_core/registry.py      danh sách cấu hình, nạp mô hình, chạy dự đoán
static/                    giao diện (HTML, CSS, JavaScript)
```

## Chạy trên máy cá nhân

```
pip install -r demo/requirements.txt torch
cd demo
python app.py        # mở http://localhost:7860
```
Cần Java để tách từ; không có Java thì trang vẫn chạy nhưng giao diện báo không tách từ được.
