"""TF-IDF + Logistic Regression của người A.

Mô hình rất nhẹ nên được huấn luyện lại ngay khi trang web khởi động,
từ data/train_segmented.csv, với đúng cài đặt của thí nghiệm 2×2
(mục 8 notebook; hệ số C lấy từ results/ablation_2x2.csv).
Nhờ vậy không cần lưu file mô hình, và kết quả trùng với README
khi dùng cùng phiên bản scikit-learn (1.6.1).
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


class TfidfLR:
    def __init__(self, train_texts, train_labels, ngram_range, C):
        self.vectorizer = TfidfVectorizer(max_features=5000, ngram_range=ngram_range)
        X = self.vectorizer.fit_transform(train_texts)
        self.model = LogisticRegression(C=C, max_iter=1000).fit(X, train_labels)
        # thứ tự lớp của mô hình: [0, 1, 2] = tiêu cực, trung tính, tích cực
        self.classes = [int(c) for c in self.model.classes_]

    def predict_proba(self, text):
        probs = self.model.predict_proba(self.vectorizer.transform([text]))[0]
        out = [0.0, 0.0, 0.0]
        for cls, p in zip(self.classes, probs):
            out[cls] = float(p)
        return out
