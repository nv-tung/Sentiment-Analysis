"""Tách từ bằng VnCoreNLP, giống mục 4 của notebook người A.

VnCoreNLP chạy trên Java. Nếu máy không có Java hoặc tải mô hình lỗi,
trang web vẫn chạy: câu được giữ nguyên (không tách từ) và giao diện
hiện cảnh báo để người dùng biết các cấu hình "có tách từ" đang chạy thiếu bước này.
"""

import glob
import os
import threading


class Segmenter:
    def __init__(self, save_dir):
        self.save_dir = os.path.abspath(save_dir)
        self.available = False
        self.error = None
        self._model = None
        self._lock = threading.Lock()
        self._load()

    def _load(self):
        if not os.environ.get("JAVA_HOME"):
            found = sorted(glob.glob("/usr/lib/jvm/*/lib/server/libjvm.so"))
            if found:
                os.environ["JAVA_HOME"] = found[0].split("/lib/server/")[0]
        cwd = os.getcwd()
        try:
            import py_vncorenlp

            jar = os.path.join(self.save_dir, "VnCoreNLP-1.2.jar")
            if not os.path.exists(jar):
                os.makedirs(self.save_dir, exist_ok=True)
                py_vncorenlp.download_model(save_dir=self.save_dir)
            self._model = py_vncorenlp.VnCoreNLP(annotators=["wseg"], save_dir=self.save_dir)
            self.available = True
        except Exception as exc:  # thiếu Java, thiếu thư viện, mất mạng...
            self.error = f"{type(exc).__name__}: {exc}"
        finally:
            # py_vncorenlp tự đổi thư mục làm việc, đổi lại như cũ
            os.chdir(cwd)

    def segment(self, text):
        if not text or not text.strip():
            return ""
        if not self.available:
            return text
        with self._lock:
            return " ".join(self._model.word_segment(text))
