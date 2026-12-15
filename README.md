# Classifying Spam Emails — Person A (3 Models)

Dự án phân loại tin nhắn/email rác (Spam vs Ham) tuân thủ quy trình 7 bước chuẩn chống rò rỉ dữ liệu (Data Leakage), sử dụng bộ dữ liệu **SMS Spam Collection** và được tổ chức theo cấu trúc GitHub chuẩn để phối hợp nhóm (Person A: 3 mô hình & Person B: 4 mô hình).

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
│   └── spam_emails.csv                     # Dữ liệu gốc (5,572 dòng -> 5,169 mẫu duy nhất)
├── docs/
│   └── DESIGN.md                           # Tài liệu Define (7 mục) & Design (7 mục)
├── models/                                 # Chứa 3 model .pkl của Person A sau khi train (được .gitignore)
│   ├── Logistic_Regression_PersonA.pkl
│   ├── Linear_SVM_PersonA.pkl
│   └── KNN_PersonA.pkl
├── notebooks/
│   └── PersonA_Spam.ipynb                  # Notebook 7 bước hoàn chỉnh của Person A
├── outputs/
│   ├── eda_train.png                       # Biểu đồ EDA trên tập Train (4 biểu đồ)
│   ├── top_spam_words.png                  # Biểu đồ cột ngang Top 15 từ khóa Spam (Train)
│   ├── confusion_matrices_personA.png      # 3 Confusion Matrix Heatmap (Person A)
│   ├── model_evaluation_personA.png        # Grouped Bar Chart & Precision-Recall Curve
│   ├── ablation_comparison.png             # Biểu đồ so sánh Ablation (TF-IDF only vs Full)
│   ├── results_A.csv                       # Bảng kết quả đánh giá 3 mô hình Person A
│   ├── ablation_personA.csv                # Kết quả kiểm chứng Ablation (LinearSVC)
│   ├── confusion_summary_personA.csv       # Tổng hợp TN, FP, FN, TP & tỷ lệ phát hiện
│   └── error_analysis_personA.csv          # Danh sách 18 mẫu dự đoán sai (6 FP, 12 FN)
├── src/
│   ├── __init__.py
│   └── features.py                         # Module trích xuất đặc trưng & 2 Preprocessors dùng chung
├── .gitignore                              # Chặn đẩy models/*.pkl, .env, __pycache__/
├── AI_USAGE.md                             # Báo cáo minh bạch quá trình sử dụng AI
├── README.md                               # Báo cáo tổng kết dự án
└── requirements.txt                        # Danh sách thư viện Python cần thiết
```

## 3. Giới thiệu bộ dữ liệu & Tiền xử lý
- **Tên & Nguồn gốc:** Bộ dữ liệu **SMS Spam Collection** (UCI Machine Learning Repository / Kaggle), lưu tại `data/spam_emails.csv`, gồm các tin nhắn SMS tiếng Anh thực tế.
- **Cấu trúc cột:**
  - `label`: Nhãn gốc dạng chuỗi (`ham` = tin nhắn hợp lệ, `spam` = tin nhắn quảng cáo/lừa đảo/trúng thưởng), được chuẩn hóa về `0` (Ham) và `1` (Spam).
  - `message`: Nội dung văn bản ngắn tiếng Anh (thường chứa từ viết tắt, ký hiệu tiền tệ `$`, `£`, `€` và thực thể HTML như `&amp;`).
- **Quy mô & Phạm vi:** `5,572` dòng thô; tập dữ liệu chỉ có nội dung tin nhắn ngắn nên không bao gồm metadata của email như `Sender`, `Recipient`, `Subject` hay `Attachments`.
- **Làm sạch (Bước 1):** Loại bỏ `403` dòng trùng lặp/NaN $\rightarrow$ còn `5,169` mẫu duy nhất (`4,516` Ham, `653` Spam).
- **Chia tập chống Data Leakage (Bước 2):** `train_test_split(test_size=0.2, random_state=42, stratify=label)` $\rightarrow$ `4,135` Train / `1,034` Test.

## 4. Khám phá dữ liệu (EDA trên tập Train)
Phân tích trên `4,135` mẫu Train (biểu đồ lưu tại `outputs/eda_train.png`):

| Nhãn | Số lượng | Tỷ lệ | `length` (mean / median / max) | `exclamation_count` (mean / max) | `currency_count` (mean / max) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Ham (0)** | 3,613 | 87.38% | 70.621 / 52.0 / 910 | 0.183 / 11 | 0.006 / 3 |
| **Spam (1)** | 522 | 12.62% | 137.734 / 148.0 / 223 | 0.693 / 5 | 0.427 / 3 |

- **Top từ khóa Spam nổi bật (Train):** `free` (154), `ur` (105), `txt` (104), `text` (91), `mobile` (89), `stop` (86), `reply` (82), `claim` (72), `www` (70), `prize` (65).

![EDA trên tập Train](outputs/eda_train.png)

![Top 15 từ khóa Spam trên tập Train](outputs/top_spam_words.png)

## 5. Kỹ thuật Đặc trưng (Feature Engineering — `src/features.py`)
- **Trích xuất độc lập từng dòng (`extract_features`):**
  - Giải mã HTML entities (`&amp;`, `&lt;`, `&gt;`) bằng `html.unescape()`.
  - 3 đặc trưng số: `length`, `exclamation_count`, `currency_count` (`r'[\$£€]'`).
  - Văn bản sạch `clean_text`: chữ thường, bỏ thẻ HTML, giữ chữ cái/số và `!`, `$`, `£`.
- **Bộ tiền xử lý (`ColumnTransformer` — `build_preprocessor_std`):**
  - Nhánh số (`length`, `exclamation_count`, `currency_count`): `SimpleImputer(strategy='median')` $\rightarrow$ `FunctionTransformer(np.log1p)` $\rightarrow$ `RobustScaler()`.
  - Nhánh văn bản (`clean_text`): `TfidfVectorizer(stop_words='english', max_features=3000)`.

## 6. Mô hình & Tinh chỉnh siêu tham số (Person A - 3 Models)
Tối ưu hóa bằng `GridSearchCV(cv=5, scoring='f1', n_jobs=-1)` chỉ trên tập Train:
- **Logistic Regression (`preprocessor_std`):** `C ∈ [0.1, 1.0, 10.0]`, `class_weight ∈ [None, 'balanced']`.
- **Linear SVM (`LinearSVC(dual='auto', max_iter=3000, random_state=42)`):** `C ∈ [0.1, 1.0, 10.0]`, `class_weight ∈ [None, 'balanced']`.
- **KNN (`preprocessor_std`):** `n_neighbors ∈ [3, 5, 7, 11]`, `metric ∈ ['cosine', 'manhattan']`, `weights ∈ ['uniform', 'distance']`.

## 7. Hướng dẫn cài đặt & chạy thực nghiệm
```bash
# 1. Cài đặt thư viện
pip install -r requirements.txt

# 2. Chạy toàn bộ notebook từ đầu đến cuối
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/PersonA_Spam.ipynb
```

## 8. Kết quả thực nghiệm & Kiểm chứng Ablation

### 8.1. Bảng kết quả trên 1,034 mẫu Test (`outputs/results_A.csv`)

| Model | Owner | Best_Params | CV_F1 | Test_Accuracy | Test_Precision | Test_Recall | Test_F1 |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | Person A | `{"C": 10.0, "class_weight": "balanced"}` | 0.9311 | **0.9826** | 0.9520 | **0.9084** | **0.9297** |
| **Linear SVM** | Person A | `{"C": 1.0, "class_weight": null}` | **0.9434** | **0.9826** | **0.9748** | 0.8855 | 0.9280 |
| **KNN** | Person A | `{"metric": "cosine", "n_neighbors": 3, "weights": "distance"}` | 0.8257 | 0.9613 | 0.9596 | 0.7252 | 0.8261 |
| *(Chờ cập nhật từ `results_B.csv`)* | Person B | — | — | — | — | — | — |

### 8.2. Tổng hợp Confusion Matrix (`outputs/confusion_summary_personA.csv`)

| Model | TN | FP | FN | TP | False_Alarm_Rate_Ham_Pct | Spam_Detection_Rate_Pct |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 897 | 6 | **12** | **119** | 0.66% | **90.84%** |
| **Linear SVM** | **900** | **3** | 15 | 116 | **0.33%** | 88.55% |
| **KNN** | 899 | 4 | 36 | 95 | 0.44% | 72.52% |

![Confusion Matrices Person A](outputs/confusion_matrices_personA.png)

![So sánh chỉ số & Precision-Recall Curve Person A](outputs/model_evaluation_personA.png)

### 8.3. Kiểm chứng Ablation trên Linear SVM (`outputs/ablation_personA.csv`)

| Variant | CV_F1 | Test_Precision | Test_Recall | Test_F1 |
| :--- | :---: | :---: | :---: | :---: |
| `Baseline LinearSVC (TF-IDF only)` | 0.9252 | **0.9826** | 0.8626 | 0.9187 |
| `Full Pipeline LinearSVC (TF-IDF + 3 Numeric)` | **0.9434** | 0.9748 | **0.8855** | **0.9280** |

> Việc bổ sung 3 đặc trưng số (`length`, `exclamation_count`, `currency_count`) giúp tăng **+0.0093 Test F1** và **+0.0182 CV F1**, cải thiện rõ rệt khả năng phát hiện Spam (Recall tăng từ `86.26%` lên `88.55%`).

![So sánh Ablation trên Linear SVM](outputs/ablation_comparison.png)

## 9. Phân tích lỗi (Error Analysis) & Hạn chế
Dựa trên file `outputs/error_analysis_personA.csv` trích xuất toàn bộ **18 mẫu dự đoán sai** của mô hình tốt nhất (**Logistic Regression** trên 1,034 mẫu Test: `TN=897, FP=6, FN=12, TP=119`):
- **False Positive (6 mẫu Ham bị nhận nhầm là Spam — tỷ lệ `0.66%`):**
  - Tin nhắn giao tiếp bình thường nhưng trùng từ khóa quảng cáo: `"Are you free now?can i call now?"` (`free`, `call`).
  - Tin nhắn cảnh báo bảo mật ngân hàng/hệ thống có chứa nhiều từ khóa nhạy cảm: `"Please protect yourself from e-threats. SIB never asks for sensitive information like Passwords,ATM/SMS PIN thru email..."` (`SMS`, `PIN`, `email`, `Passwords`).
  - Tin nhắn thông báo dịch vụ có tên miền và từ `"FREE"`: `"I (Career Tel) have added u as a contact on INDYAROCKS.COM to send FREE SMS..."`.
- **False Negative (12 mẫu Spam bị bỏ lọt thành Ham — tỷ lệ `9.16%`):**
  - Tin nhắn quá ngắn, viết liền không dùng ký hiệu tiền tệ chuẩn (`£`/`$`): `"88066 FROM 88066 LOST 3POUND HELP"` (`length=33`, `currency_count=0`), `"ringtoneking 84484"` (`length=18`).
  - Tin nhắn quảng cáo/khảo sát ngữ cảnh tự nhiên, không có `!` hay tiền tệ: `"Burger King - Wanna play footy at a top stadium? Get 2 Burger King before 1st Sept..."` (`exclamation_count=0`, `currency_count=0`).
- **Hạn chế dữ liệu SMS ngắn:** Tập dữ liệu nguồn là tin nhắn SMS tiếng Anh ngắn, thiếu thông tin ngữ cảnh của email thực tế (như `Sender`, `Recipient`, `Subject`, tệp đính kèm hoặc cấu trúc HTML đầy đủ).

## 10. Kiểm thử suy luận (Deployment Demo)
Hàm `classify_new_email(text)` sử dụng `Logistic_Regression_PersonA.pkl` phân loại chính xác cả 3 mẫu thử:
1. `"CONGRATULATIONS! You won $1000 &amp; a FREE iPhone! Click here to claim NOW!!!"` $\rightarrow$ **SPAM** (`len=74, !=5, currency=1`)
2. `"URGENT! Your mobile number has won £2,000 cash prize! Text WIN to 87121 &amp; claim today!"` $\rightarrow$ **SPAM** (`len=86, !=3, currency=1`)
3. `"Hi team, please find attached the meeting notes &amp; agenda for tomorrow at 10 AM."` $\rightarrow$ **HAM (Not Spam)** (`len=79, !=0, currency=0`)
