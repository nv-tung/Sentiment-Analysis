Mỗi cấu hình PhoBERT của người C là một thư mục con, chứa ít nhất
config.json và model.safetensors (hoặc pytorch_model.bin):
  segmented_sqrt_inv/   có tách từ + trọng số lớp sqrt_inv (bản tốt nhất)
  raw/                  không tách từ
  segmented/            có tách từ, không trọng số (không bắt buộc)
Có thể đặt nguyên thư mục checkpoint-XXX bên trong, trang web tự tìm.
Không cần các file optimizer.pt, scheduler.pt, rng_state.pth, training_args.bin.
