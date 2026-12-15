"""
Module dùng chung (src/features.py) cho dự án Classifying Spam Emails.
Cung cấp hàm trích xuất đặc trưng độc lập từng dòng (`extract_features`) và
bộ tiền xử lý (`build_preprocessor`) để đồng bộ hoàn toàn giữa Person A và Person B,
đồng thời đảm bảo nguyên tắc chống Data Leakage (chỉ fit trên tập Train).
"""

import html
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, RobustScaler

# Danh sách tên cột chuẩn sau bước Feature Engineering (dùng cho unit test kiểm tra schema)
NUM_COLS = ['length', 'exclamation_count', 'currency_count']
TEXT_COL = 'clean_text'
EXPECTED_FEATURE_COLS = NUM_COLS + [TEXT_COL]


def extract_features(data: pd.DataFrame) -> pd.DataFrame:
    """
    Trích xuất đặc trưng văn bản và đặc trưng thống kê ký tự độc lập trên từng dòng.
    Lý do thiết kế độc lập từng dòng (stateless): không tính mean/std/vocab toàn cục,
    do đó có thể gọi an toàn trên từng email mới hoặc tách biệt Train/Test mà không gây Data Leakage.

    Parameters
    ----------
    data : pd.DataFrame
        DataFrame đầu vào bắt buộc chứa cột `'text'`.

    Returns
    -------
    pd.DataFrame
        DataFrame chứa đúng 4 cột: ['length', 'exclamation_count', 'currency_count', 'clean_text'].
    """
    if 'text' not in data.columns:
        raise ValueError("DataFrame đầu vào bắt buộc phải có cột 'text'.")

    out = pd.DataFrame(index=data.index)

    # 1. Giải mã các thực thể HTML (ví dụ: &amp; -> &, &lt; -> <, &gt; -> >) trước khi đếm ký tự
    # Lý do: dữ liệu SMS/Email thô thường chứa HTML entities khiến độ dài và ký tự đặc biệt bị sai lệch.
    raw = data['text'].astype(str).apply(html.unescape)

    # 2. Trích xuất 3 đặc trưng số (đặc trưng hành vi/cấu trúc của tin nhắn rác)
    # - length: tin nhắn spam thường có xu hướng dài hơn tin nhắn trao đổi thông thường (ham).
    # - exclamation_count: spam hay dùng nhiều dấu '!' để gây chú ý/thúc giục hành động.
    # - currency_count: spam quảng cáo, trúng thưởng, lừa đảo thường chứa ký tự tiền tệ ($, £, €).
    out['length'] = raw.str.len()
    out['exclamation_count'] = raw.str.count('!')
    out['currency_count'] = raw.str.count(r'[\$£€]')

    # 3. Làm sạch văn bản phục vụ nhánh TF-IDF
    # - Chuyển chữ thường để gộp các biến thể viết hoa/thường (FREE == free).
    # - Xóa thẻ HTML (<...>) để tránh đưa tag HTML vào từ điển TF-IDF.
    # - Giữ lại chữ cái, chữ số, khoảng trắng và các dấu đặc trưng (!, $, £) vì chúng mang tín hiệu spam.
    cleaned = raw.str.lower().str.replace(r'<.*?>', ' ', regex=True)
    cleaned = cleaned.str.replace(r'[^a-z0-9\s!$£]', ' ', regex=True)
    out['clean_text'] = cleaned.str.replace(r'\s+', ' ', regex=True).str.strip()

    return out


def build_preprocessor(max_features: int = 3000) -> ColumnTransformer:
    """
    Xây dựng Pipeline tiền xử lý kết hợp nhánh số và nhánh văn bản bằng ColumnTransformer.
    Lý do dùng ColumnTransformer:
    - Toàn bộ tham số thống kê (median, IQR của RobustScaler, từ điển IDF của TfidfVectorizer)
      chỉ được học (fit) trên tập Train khi gọi `pipeline.fit(X_train, y_train)`.
    - Khi dự đoán trên tập Test hoặc email mới, Pipeline chỉ gọi `transform()`, triệt tiêu Data Leakage.

    Parameters
    ----------
    max_features : int, default=3000
        Số lượng từ vựng tối đa giữ lại cho TF-IDF.

    Returns
    -------
    ColumnTransformer
        Bộ tiền xử lý chưa fit, sẵn sàng ghép vào Pipeline cùng mô hình phân loại.
    """
    # Nhánh xử lý 3 đặc trưng số:
    # 1. SimpleImputer(strategy='median'): xử lý giá trị thiếu nếu dữ liệu mới phát sinh NaN.
    # 2. FunctionTransformer(np.log1p): nén phân phối lệch phải (right-skewed) của length/counts.
    # 3. RobustScaler(): chuẩn hóa dựa trên Median và IQR, kháng ngoại lệ (outliers) tốt hơn StandardScaler.
    num_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('log', FunctionTransformer(np.log1p, validate=False)),
        ('scaler', RobustScaler()),
    ])

    # Nhánh xử lý văn bản:
    # - TfidfVectorizer(stop_words='english', max_features=3000): loại bỏ từ dừng tiếng Anh ít ngữ nghĩa
    #   và giới hạn chiều không gian vector giúp giảm nhiễu, tăng tốc độ cho Linear SVM và KNN.
    text_pipe = TfidfVectorizer(stop_words='english', max_features=max_features)

    preprocessor = ColumnTransformer([
        ('num', num_pipe, NUM_COLS),
        ('text', text_pipe, TEXT_COL),
    ])

    return preprocessor
