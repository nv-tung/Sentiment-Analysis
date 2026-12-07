"""Web demo: phân tích cảm xúc phản hồi sinh viên với TF-IDF, BiLSTM và PhoBERT.

Chạy thử trên máy:   python app.py        (mở http://localhost:7860)
Trên Hugging Face:   Dockerfile chạy gunicorn với 1 tiến trình, 1 luồng
                     (VnCoreNLP chạy qua Java nên giữ mọi yêu cầu trên một luồng).
"""

import os

import numpy as np
from flask import Flask, jsonify, request, send_from_directory

from demo_core.registry import Registry

ROOT = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__, static_folder=None)
registry = Registry()
rng = np.random.default_rng()

MAX_CHARS = 1000


@app.get("/")
def index():
    return send_from_directory(os.path.join(ROOT, "static"), "index.html")


@app.get("/static/<path:name>")
def static_files(name):
    return send_from_directory(os.path.join(ROOT, "static"), name)


@app.get("/api/status")
def status():
    return jsonify(registry.describe())


@app.get("/api/random")
def random_example():
    return jsonify(registry.random_test_example(rng))


@app.post("/api/predict")
def predict():
    body = request.get_json(silent=True) or {}
    text = str(body.get("text", "")).strip()
    if not text:
        return jsonify({"error": "Hãy nhập một câu nhận xét."}), 400
    if len(text) > MAX_CHARS:
        return jsonify({"error": f"Câu dài quá {MAX_CHARS} ký tự, hãy rút gọn lại."}), 400
    selections = body.get("selections") or []
    if not selections:
        return jsonify({"error": "Hãy chọn ít nhất một mô hình."}), 400
    return jsonify(registry.predict(text, selections, bool(body.get("remove_accents"))))


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 7860)), debug=False, threaded=False)
