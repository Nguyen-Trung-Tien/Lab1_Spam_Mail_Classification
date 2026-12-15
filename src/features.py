"""
Module dùng chung (src/features.py) cho dự án Classifying Spam Emails.
Cung cấp hàm trích xuất đặc trưng độc lập từng dòng (`extract_features`) và hai bộ tiền xử lý:
- `build_preprocessor_std`: dùng `RobustScaler()` cho Logistic Regression, Linear SVM, KNN.
- `build_preprocessor_nb`: dùng `MinMaxScaler()` riêng cho Multinomial Naive Bayes (đảm bảo đầu vào không âm).

Thiết kế này giúp đồng bộ hoàn toàn đặc trưng giữa Person A và Person B,
đồng thời triệt tiêu Data Leakage (chỉ fit trên tập Train).
"""

import html
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, RobustScaler

# Danh sách tên cột chuẩn sau bước Feature Engineering (dùng cho unit test kiểm tra schema)
NUM_COLS = ['length', 'exclamation_count', 'currency_count']
TEXT_COL = 'clean_text'
EXPECTED_FEATURE_COLS = NUM_COLS + [TEXT_COL]


def extract_features(data: pd.DataFrame) -> pd.DataFrame:
    """
    Trích xuất đặc trưng văn bản và đặc trưng thống kê ký tự độc lập trên từng dòng.
    Lý do thiết kế độc lập từng dòng (stateless): không tính thống kê toàn cục,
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

    # 1. Giải mã các thực thể HTML (&amp;, &lt;, &gt;) trước khi đếm ký tự và làm sạch văn bản
    # Lý do: dữ liệu thô chứa HTML entities làm sai lệch độ dài và sinh token nhiễu như 'amp'.
    raw = data['text'].astype(str).apply(html.unescape)

    # 2. Trích xuất 3 đặc trưng số (hành vi & cấu trúc của tin nhắn rác)
    # - length: tin nhắn spam thường dài hơn tin nhắn trao đổi thông thường (ham).
    # - exclamation_count: spam thường lạm dụng dấu '!' để thúc giục hành động.
    # - currency_count: spam quảng cáo/trúng thưởng thường chứa ký tự tiền tệ ($, £, €).
    out['length'] = raw.str.len()
    out['exclamation_count'] = raw.str.count('!')
    out['currency_count'] = raw.str.count(r'[\$£€]')

    # 3. Làm sạch văn bản phục vụ nhánh TF-IDF
    # - Chuyển chữ thường để gộp các biến thể viết hoa/thường.
    # - Xóa thẻ HTML (<...>) để tránh đưa tag HTML vào từ điển TF-IDF.
    # - Giữ lại chữ cái, chữ số, khoảng trắng và các dấu đặc trưng (!, $, £).
    cleaned = raw.str.lower().str.replace(r'<.*?>', ' ', regex=True)
    cleaned = cleaned.str.replace(r'[^a-z0-9\s!$£]', ' ', regex=True)
    out['clean_text'] = cleaned.str.replace(r'\s+', ' ', regex=True).str.strip()

    return out


def build_preprocessor_std(max_features: int = 3000) -> ColumnTransformer:
    """
    Xây dựng ColumnTransformer chuẩn cho Logistic Regression, Linear SVM và KNN.
    Nhánh số dùng `RobustScaler()` để chuẩn hóa theo Median/IQR, kháng ngoại lệ tốt.
    """
    num_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('log', FunctionTransformer(np.log1p, validate=False)),
        ('scaler', RobustScaler()),
    ])

    text_pipe = TfidfVectorizer(stop_words='english', max_features=max_features)

    return ColumnTransformer([
        ('num', num_pipe, NUM_COLS),
        ('text', text_pipe, TEXT_COL),
    ])


def build_preprocessor_nb(max_features: int = 3000) -> ColumnTransformer:
    """
    Xây dựng ColumnTransformer riêng cho Multinomial Naive Bayes (`MultinomialNB`).
    Lý do kỹ thuật: `RobustScaler()` trừ đi median nên tạo ra giá trị âm, khiến `MultinomialNB`
    báo lỗi `ValueError: Negative values in data`. Thay bằng `MinMaxScaler()` để đưa đặc trưng số
    về đoạn [0, 1] không âm, tương thích hoàn toàn với `MultinomialNB`.
    """
    num_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('log', FunctionTransformer(np.log1p, validate=False)),
        ('scaler', MinMaxScaler()),
    ])

    text_pipe = TfidfVectorizer(stop_words='english', max_features=max_features)

    return ColumnTransformer([
        ('num', num_pipe, NUM_COLS),
        ('text', text_pipe, TEXT_COL),
    ])
