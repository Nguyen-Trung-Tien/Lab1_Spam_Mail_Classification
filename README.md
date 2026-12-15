# Classifying Spam Emails — Person A

Dự án phân loại tin nhắn/email rác (Spam vs Ham) tuân thủ quy trình 7 bước chuẩn chống rò rỉ dữ liệu (Data Leakage), sử dụng bộ dữ liệu **SMS Spam Collection** và được thiết kế theo cấu trúc GitHub chuẩn để phối hợp nhóm (Person A & Person B).

---

## 1. Giới thiệu bài toán
Phân loại tự động tin nhắn/email đầu vào thành 2 lớp:
- `0` (**Ham / Not Spam**): Tin nhắn hợp lệ.
- `1` (**Spam**): Tin nhắn quảng cáo, lừa đảo, khuyến mãi hoặc trúng thưởng.

Do dữ liệu mất cân bằng lớp (`87.38%` Ham so với `12.62%` Spam), hệ thống ưu tiên tối ưu chỉ số **F1-score** thay vì chỉ nhìn vào Accuracy.

## 2. Cấu trúc thư mục dự án
```text
Lab1/
├── data/
│   └── spam_emails.csv             # Dữ liệu gốc (5,572 dòng -> 5,169 mẫu duy nhất)
├── docs/
│   └── DESIGN.md                   # Tài liệu Define (7 mục) & Design (7 mục)
├── models/                         # Chứa model .pkl sau khi train (được .gitignore)
│   ├── Logistic_Regression_PersonA.pkl
│   ├── Linear_SVM_PersonA.pkl
│   └── KNN_PersonA.pkl
├── notebooks/
│   └── PersonA_Spam.ipynb          # Notebook 7 bước hoàn chỉnh của Person A
├── outputs/
│   ├── eda_train.png               # Biểu đồ EDA trên tập Train
│   └── results_A.csv               # Bảng kết quả đánh giá 3 mô hình Person A
├── src/
│   ├── __init__.py
│   └── features.py                 # Module trích xuất đặc trưng & Pipeline dùng chung
├── .gitignore                      # Chặn đẩy models/*.pkl, .env, __pycache__/
├── AI_USAGE.md                     # Báo cáo minh bạch quá trình sử dụng AI
├── README.md                       # Báo cáo tổng kết dự án
└── requirements.txt                # Danh sách thư viện Python cần thiết
```

## 3. Dữ liệu & Tiền xử lý
- **Dữ liệu gốc:** `5,572` dòng (`label`, `message`).
- **Làm sạch (Bước 1):** Loại bỏ `403` dòng trùng lặp/NaN $\rightarrow$ còn `5,169` mẫu duy nhất (`4,516` Ham, `653` Spam).
- **Chia tập chống Data Leakage (Bước 2):** `train_test_split(test_size=0.2, random_state=42, stratify=label)` $\rightarrow$ `4,135` Train / `1,034` Test.

## 4. Khám phá dữ liệu (EDA trên tập Train)
Phân tích trên `4,135` mẫu Train (biểu đồ lưu tại `outputs/eda_train.png`):

| Nhãn | Số lượng | Tỷ lệ | `length` (mean / median / max) | `exclamation_count` (mean / max) | `currency_count` (mean / max) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Ham (0)** | 3,613 | 87.38% | 70.621 / 52.0 / 910 | 0.183 / 11 | 0.006 / 3 |
| **Spam (1)** | 522 | 12.62% | 137.734 / 148.0 / 223 | 0.693 / 5 | 0.427 / 3 |

- **Top từ khóa Spam nổi bật (Train):** `free` (154), `ur` (105), `txt` (104), `text` (91), `mobile` (89), `stop` (86), `reply` (82), `claim` (72), `www` (70), `prize` (65).

## 5. Kỹ thuật Đặc trưng (Feature Engineering — `src/features.py`)
- **Trích xuất độc lập từng dòng (`extract_features`):**
  - Giải mã HTML entities (`&amp;`, `&lt;`, `&gt;`) bằng `html.unescape()`.
  - 3 đặc trưng số: `length`, `exclamation_count`, `currency_count` (`r'[\$£€]'`).
  - Văn bản sạch `clean_text`: chữ thường, bỏ thẻ HTML, giữ chữ cái/số và `!`, `$`, `£`.
- **Pipeline (`build_preprocessor`):**
  - Nhánh số: `SimpleImputer(median)` $\rightarrow$ `np.log1p` $\rightarrow$ `RobustScaler()`.
  - Nhánh văn bản: `TfidfVectorizer(stop_words='english', max_features=3000)`.

## 6. Mô hình & Tinh chỉnh siêu tham số (Person A)
Tối ưu hóa bằng `GridSearchCV(cv=5, scoring='f1', n_jobs=-1)` chỉ trên tập Train:
- **Logistic Regression:** `C ∈ [0.1, 1.0, 10.0]`, `class_weight ∈ [None, 'balanced']`.
- **Linear SVM (`LinearSVC`):** `C ∈ [0.1, 1.0, 10.0]`, `class_weight ∈ [None, 'balanced']`.
- **KNN:** `n_neighbors ∈ [3, 5, 7, 11]`, `metric ∈ ['cosine', 'manhattan']`, `weights ∈ ['uniform', 'distance']`.

## 7. Hướng dẫn cài đặt & chạy thực nghiệm
```bash
# 1. Cài đặt thư viện
pip install -r requirements.txt

# 2. Chạy toàn bộ notebook từ đầu đến cuối
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/PersonA_Spam.ipynb
```

## 8. Kết quả thực nghiệm & Kiểm chứng Ablation
Bảng kết quả đánh giá trên `1,034` mẫu Test (trích từ `outputs/results_A.csv`):

| Model | Owner | Best_Params | CV_F1 | Test_Accuracy | Test_Precision | Test_Recall | Test_F1 |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | Person A | `{"C": 10.0, "class_weight": "balanced"}` | 0.9311 | **0.9826** | 0.9520 | **0.9084** | **0.9297** |
| **Linear SVM** | Person A | `{"C": 1.0, "class_weight": null}` | **0.9434** | **0.9826** | **0.9748** | 0.8855 | 0.9280 |
| **KNN** | Person A | `{"metric": "cosine", "n_neighbors": 3, "weights": "distance"}` | 0.8257 | 0.9613 | 0.9596 | 0.7252 | 0.8261 |
| *(Chờ cập nhật từ `results_B.csv`)* | Person B | — | — | — | — | — | — |

**Kiểm chứng Ablation trên Linear SVM:**
- `Linear SVM (TF-IDF only)`: `CV_F1 = 0.9252`, `Test_Precision = 0.9826`, `Test_Recall = 0.8626`, `Test_F1 = 0.9187`.
- `Linear SVM (Full: TF-IDF + 3 Numeric Features)`: `CV_F1 = 0.9434`, `Test_Precision = 0.9748`, `Test_Recall = 0.8855`, `Test_F1 = 0.9280` (**+0.0093 Test F1**, cải thiện rõ rệt khả năng phát hiện Spam — Recall tăng từ `86.26%` lên `88.55%`).

## 9. Phân tích lỗi (Error Analysis) & Hạn chế
Dựa trên Confusion Matrix của mô hình tốt nhất (**Logistic Regression** trên 1,034 mẫu Test):
```text
[[897   6]   -> Ham: 897 đúng (TN), 6 báo nhầm thành Spam (FP)
 [ 12 119]]  -> Spam: 12 bị bỏ lọt thành Ham (FN), 119 bắt đúng (TP)
```
- **False Positive (6 mẫu Ham bị nhận nhầm là Spam):** Xảy ra với các tin nhắn hợp lệ nhưng chứa từ khóa nhạy cảm trùng với quảng cáo (như `"free"`, `"call"`, `"win"`) hoặc dùng nhiều dấu `!` để biểu cảm. Dùng `class_weight='balanced'` giúp tăng Recall (`0.9084`) nhưng đánh đổi nhẹ Precision (`0.9520` so với `0.9748` của Linear SVM).
- **False Negative (12 mẫu Spam bị bỏ lọt):** Thường là các tin nhắn spam viết tắt, sai chính tả cố ý, chứa URL lạ không nằm trong top `3,000` từ của TF-IDF, hoặc không có ký tự tiền tệ/`!`.
- **Hạn chế dữ liệu SMS ngắn:** Tập dữ liệu nguồn là tin nhắn SMS tiếng Anh ngắn, thiếu thông tin ngữ cảnh của email thực tế (như tiêu đề `Subject`, địa chỉ gửi `Sender Domain`, tệp đính kèm hoặc cấu trúc HTML phức tạp). Do đó, nếu triển khai cho email doanh nghiệp dài cần bổ sung dữ liệu email thực tế và n-grams (`ngram_range=(1, 2)`).

## 10. Kiểm thử suy luận (Deployment Demo)
Hàm `classify_new_email(text)` sử dụng `Logistic_Regression_PersonA.pkl` cho kết quả chính xác trên cả 3 mẫu thử:
1. `"CONGRATULATIONS! You won $1000 &amp; a FREE iPhone! Click here to claim NOW!!!"` $\rightarrow$ **SPAM** (`len=74, !=5, currency=1`)
2. `"URGENT! Your mobile number has won £2,000 cash prize! Text WIN to 87121 &amp; claim today!"` $\rightarrow$ **SPAM** (`len=86, !=3, currency=1`)
3. `"Hi team, please find attached the meeting notes &amp; agenda for tomorrow at 10 AM."` $\rightarrow$ **HAM (Not Spam)** (`len=79, !=0, currency=0`)
