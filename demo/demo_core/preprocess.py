"""Làm sạch văn bản: chép nguyên từ notebook của người A (mục 2.4 và 3.1).

Giữ đúng từng dòng so với notebook để câu nhập trên web được xử lý
giống hệt dữ liệu đã dùng khi huấn luyện cả 3 mô hình.
"""

import re
import unicodedata


def strip_accents(text):
    """Bỏ toàn bộ dấu tiếng Việt: 'giảng viên đẹp' -> 'giang vien dep'."""
    text = unicodedata.normalize("NFD", str(text))
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    return text.replace("đ", "d").replace("Đ", "D")


normalize_dict = {
    "ko": "không", "k0": "không", "hok": "không", "hem": "không", "kg": "không", "khong": "không",
    "dc": "được", "đc": "được", "duoc": "được",
    "vs": "với", "voi": "với",
    "nhg": "nhưng", "nhung": "nhưng",
    "ms": "mới", "r": "rồi", "roi": "rồi",
    "bt": "bình thường", "bthg": "bình thường",
    "gv": "giảng viên", "sv": "sinh viên", "gvien": "giảng viên",
    "sp": "sản phẩm", "nv": "nhân viên",
    "mn": "mọi người", "mk": "mình", "mik": "mình",
    "wa": "quá", "qa": "quá", "wá": "quá",
    "ok": "tốt", "oke": "tốt",
    "j": "gì", "z": "vậy", "vl": "rất",
}

phrase_dict = {
    "nhiet tinh": "nhiệt tình",
    "de hieu": "dễ hiểu",
    "kho hieu": "khó hiểu",
    "giang vien": "giảng viên",
    "sinh vien": "sinh viên",
    "rat tot": "rất tốt",
    "rat hay": "rất hay",
}


def normalize_teencode(text):
    """Chữ thường, rút gọn chữ cái lặp, thay cụm từ rồi thay từng từ theo từ điển."""
    text = str(text).lower()
    text = re.sub(r"([^\W\d_])\1{2,}", r"\1", text)   # chỉ rút gọn CHỮ CÁI lặp, không đụng số
    for k, v in phrase_dict.items():
        text = re.sub(r"\b" + re.escape(k) + r"\b", v, text)
    words = [normalize_dict.get(w, w) for w in text.split()]
    return " ".join(words)


def preprocess_text(text):
    """Làm sạch đầy đủ: NFC + teencode + xóa ký tự đặc biệt (giữ ! và ?)."""
    text = unicodedata.normalize("NFC", str(text))
    text = normalize_teencode(text)
    text = re.sub(r"[^\w\s\!?]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text
