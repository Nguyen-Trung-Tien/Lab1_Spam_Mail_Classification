# Classifying Spam Emails — Apache SpamAssassin Corpus (7 Models)

Dự án phân loại email rác (**Spam vs Ham**) tuân thủ quy trình 7 bước chuẩn chống rò rỉ dữ liệu (**Data Leakage**), sử dụng bộ dữ liệu **Apache SpamAssassin Public Corpus** và đánh giá toàn diện **7 mô hình học máy** theo cấu trúc phối hợp nhóm (**Person A**: 3 mô hình tuyến tính/khoảng cách & **Person B**: 4 mô hình xác suất/cây/ensemble).

---

## 1. Giới thiệu bài toán
Phân loại tự động email đầu vào (gồm `Subject`, `Body` và cấu trúc HTML chuẩn RFC/MIME) thành 2 lớp:
- `0` (**Ham / Not Spam**): Email hợp lệ (email trao đổi thông thường, mailing list kỹ thuật, bản tin nhiều HTML trong `hard_ham`).
- `1` (**Spam**): Email quảng cáo, lừa đảo, trúng thưởng, tiếp thị tài chính/thuốc/phần mềm.

Do dữ liệu mất cân bằng lớp vừa (`69.46%` Ham so với `30.54%` Spam, tỷ lệ `2.27 : 1`), hệ thống ưu tiên tối ưu chỉ số **F1-score** (`GridSearchCV(scoring='f1')`) thay vì chỉ nhìn vào Accuracy, đồng thời theo dõi sự đánh đổi giữa **Precision** (tránh chặn nhầm email hợp lệ) và **Recall** (tránh bỏ lọt spam).

## 2. Cấu trúc thư mục dự án
```text
Lab1/
├── data/
│   └── spamassassin/                       # 5 gói nén .tar.bz2 gốc (6,046 email -> 5,914 duy nhất)
│       ├── 20030228_easy_ham.tar.bz2       # 2,500 email Ham
│       ├── 20030228_easy_ham_2.tar.bz2     # 1,400 email Ham
│       ├── 20030228_hard_ham.tar.bz2       # 250 email Ham khó (nhiều HTML/newsletter)
│       ├── 20030228_spam.tar.bz2           # 500 email Spam
│       └── 20050311_spam_2.tar.bz2         # 1,396 email Spam
├── docs/
│   └── DESIGN.md                           # Tài liệu Define (7 mục) & Design (7 mục)
├── models/                                 # Chứa 7 model .pkl đã huấn luyện (được .gitignore)
│   ├── Logistic_Regression_PersonA.pkl
│   ├── Linear_SVM_PersonA.pkl
│   ├── KNN_PersonA.pkl
│   ├── Naive_Bayes_MultinomialNB_PersonB.pkl
│   ├── Decision_Tree_PersonB.pkl
│   ├── Random_Forest_PersonB.pkl
│   └── Gradient_Boosting_PersonB.pkl
├── notebooks/
│   └── Email Spam.ipynb                    # Notebook 7 bước hoàn chỉnh (7 mô hình)
├── outputs/
│   ├── eda_imbalance_and_distributions.png # Tỷ lệ lớp & phân phối length, word_count (Train)
│   ├── eda_behavioral_rates.png            # Tỷ lệ chứa !, tiền tệ ($,£,€), thẻ HTML (Train)
│   ├── eda_vocab_and_top_words.png         # Giảm nhiễu từ vựng & Top 15 từ khóa Ham/Spam
│   ├── eda_wordcloud_ham_spam.png          # WordCloud Ham vs Spam (Train)
│   ├── confusion_matrices_personA.png      # 3 Confusion Matrix Heatmap (Person A)
│   ├── model_evaluation_personA.png        # Grouped Bar Chart & Precision-Recall Curve (Person A)
│   ├── ablation_comparison.png             # So sánh Ablation (TF-IDF only vs Full Pipeline)
│   ├── confusion_matrices_personB.png      # 4 Confusion Matrix Heatmap (Person B)
│   ├── model_evaluation_personB.png        # Grouped Bar Chart & Precision-Recall Curve (Person B)
│   ├── feature_importance_personB.png      # Top 15 Feature Importance (Random Forest & Gradient Boosting)
│   ├── full_comparison_7_models.png        # Xếp hạng Test F1 & Precision-Recall của 7 mô hình
│   ├── results_A.csv                       # Bảng kết quả đánh giá 3 mô hình Person A
│   ├── results_B.csv                       # Bảng kết quả đánh giá 4 mô hình Person B
│   ├── full_comparison.csv                 # Bảng tổng hợp xếp hạng 7 mô hình
│   ├── ablation_personA.csv                # Kết quả kiểm chứng Ablation (LinearSVC)
│   ├── confusion_summary_personA.csv       # Tổng hợp TN, FP, FN, TP (Person A)
│   ├── confusion_summary_personB.csv       # Tổng hợp TN, FP, FN, TP (Person B)
│   ├── error_analysis_personA.csv          # Danh sách 15 mẫu dự đoán sai của Logistic Regression
│   └── error_analysis_personB.csv          # Danh sách 19 mẫu dự đoán sai của Random Forest
├── src/
│   ├── __init__.py
│   └── features.py                         # Module trích xuất đặc trưng cơ bản (bản gốc 3 đặc trưng)
├── .gitignore                              # Chặn đẩy models/*.pkl, .env, __pycache__/
├── AI_USAGE.md                             # Báo cáo minh bạch quá trình sử dụng AI
├── README.md                               # Báo cáo tổng kết dự án
└── requirements.txt                        # Danh sách thư viện Python cần thiết
```

## 3. Giới thiệu bộ dữ liệu & Tiền xử lý
- **Tên & Nguồn gốc:** Bộ dữ liệu **Apache SpamAssassin Public Corpus**, lưu tại `data/spamassassin/` dưới dạng 5 file nén `.tar.bz2`.
- **Phân tích cấu trúc email RFC/MIME (Bước 1):**
  - Bỏ qua các file chỉ mục `cmds` và các phần đính kèm (`Content-Disposition: attachment`).
  - Giải mã tiêu đề `Subject` chuẩn MIME sang Unicode và trích xuất `Body` (ưu tiên `text/plain`, fallback sang `text/html` nếu `plain` ngắn hơn `100` ký tự hoặc rỗng).
  - Giữ lại nội dung `text = Subject + "\n" + Body` (vẫn giữ thẻ HTML để Bước 4 đếm `html_tag_count`), đồng thời tạo khóa `visible_key` (đã loại HTML/script/style) để lọc rỗng và lọc trùng.
- **Làm sạch (Bước 1):** Từ `6,046` email gốc (`2,500` `easy_ham`, `1,400` `easy_ham_2`, `250` `hard_ham`, `500` `spam`, `1,396` `spam_2`), loại bỏ `132` email rỗng/trùng nội dung $\rightarrow$ còn lại **`5,914` email duy nhất** (`4,108` Ham `69.46%` | `1,806` Spam `30.54%`).
- **Chia tập chống Data Leakage (Bước 2):** `train_test_split(test_size=0.2, random_state=42, stratify=df['label'])` $\rightarrow$ **`4,731` Train** (`30.54%` Spam) / **`1,183` Test** (`30.52%` Spam).

## 4. Khám phá dữ liệu (EDA trên tập Train — 4,731 mẫu)
- **Phân bố lớp:** `3,286` Ham (`69.46%`) vs `1,445` Spam (`30.54%`), `Imbalance Ratio = 2.27 : 1`, Baseline Accuracy (đoán toàn Ham) = `69.46%`.
- **Thống kê độ dài & độ lệch phải cực mạnh:**

| Nhãn | `length` (mean / median / iqr / skew / max) | `word_count` (mean / median / iqr / skew / max) |
| :--- | :---: | :---: |
| **Ham (0)** | 1,796.80 / 961.5 / 1,068.5 / 18.70 / 163,495 | 300.65 / 161.0 / 181.75 / 17.33 / 24,737 |
| **Spam (1)** | 2,049.05 / 1,025.0 / 1,139.0 / 8.90 / 72,640 | 334.14 / 166.0 / 189.00 / 8.99 / 11,829 |

- **Tín hiệu hành vi tách biệt rõ giữa Ham và Spam:**

| Nhãn | Có dấu `!` (%) | Có tiền tệ `$, £, €` (%) | Có thẻ HTML (%) |
| :--- | :---: | :---: | :---: |
| **Ham (0)** | 33.41% | 11.90% | 31.38% |
| **Spam (1)** | **78.89%** | **41.18%** | **54.46%** |

- **Giảm nhiễu từ vựng:** Từ vựng thô (`166,660` token) $\rightarrow$ sau `strip_html_text` + làm sạch còn `56,554` token sạch (**giảm `66.07%` nhiễu**).
- **Ma trận đầu vào `ColumnTransformer`:** `(4731, 3004)` kiểu `csr_matrix`, độ thưa `Sparsity = 97.50%`, trung bình `73.2` token/email.

![Phân phối lớp & Độ dài trên tập Train](outputs/eda_imbalance_and_distributions.png)

![Tỷ lệ tín hiệu hành vi trên tập Train](outputs/eda_behavioral_rates.png)

![Giảm nhiễu từ vựng & Top 15 từ khóa Ham vs Spam](outputs/eda_vocab_and_top_words.png)

## 5. Kỹ thuật Đặc trưng (Feature Engineering — trong `Email Spam.ipynb`)
- **Trích xuất độc lập từng email (`extract_features`):**
  - Đếm số thẻ HTML (`<[a-zA-Z][^>]*>`) trước khi bóc HTML $\rightarrow$ `html_tag_count`.
  - Bóc bỏ `<script>`, `<style>`, thẻ HTML bằng `BeautifulSoup` và giải mã HTML entities (`html.unescape`) $\rightarrow$ `visible_text`.
  - Trích xuất 3 đặc trưng số còn lại trên `visible_text`: `length`, `exclamation_count`, `currency_count` (`r'[\$£€]'`).
  - Tạo `clean_text`: viết thường, giữ `a-z0-9\s`, chuẩn hóa khoảng trắng.
- **Hai bộ tiền xử lý (`ColumnTransformer`):**
  - `build_preprocessor_std` (dùng cho Logistic Regression, Linear SVM, KNN, Decision Tree, Random Forest, Gradient Boosting): nhánh số dùng `SimpleImputer(median)` $\rightarrow$ `log1p` $\rightarrow$ `RobustScaler()`; nhánh chữ dùng `TfidfVectorizer(stop_words='english', max_features=3000)`.
  - `build_preprocessor_nb` (dùng riêng cho `MultinomialNB`): thay `RobustScaler()` bằng `MinMaxScaler()` để đảm bảo đặc trưng số $\ge 0$.

## 6. Mô hình & Tinh chỉnh siêu tham số (7 Models)
Tất cả 7 mô hình đều được tinh chỉnh bằng `GridSearchCV(cv=5, scoring='f1', n_jobs=-1)` chỉ trên tập Train (`4,731` mẫu):
- **Person A (Linear & Distance-based):**
  - `Logistic Regression`: `C ∈ [0.1, 1.0, 10.0]`, `class_weight ∈ [None, 'balanced']`.
  - `Linear SVM (LinearSVC(dual='auto', max_iter=5000, random_state=42))`: `C ∈ [0.1, 1.0, 10.0]`, `class_weight ∈ [None, 'balanced']`.
  - `KNN (KNeighborsClassifier)`: `n_neighbors ∈ [3, 5, 7, 11]`, `metric ∈ ['cosine', 'manhattan']`, `weights ∈ ['uniform', 'distance']`.
- **Person B (Probabilistic & Tree/Ensemble):**
  - `Naive Bayes (MultinomialNB)`: `alpha ∈ [0.05, 0.1, 0.5, 1.0]`, `fit_prior ∈ [True, False]`.
  - `Decision Tree`: `max_depth ∈ [10, 20, 30, None]`, `min_samples_leaf ∈ [1, 2, 5]`, `class_weight ∈ [None, 'balanced']`.
  - `Random Forest`: `n_estimators ∈ [100, 200]`, `max_depth ∈ [None, 30]`, `class_weight ∈ ['balanced', 'balanced_subsample']`.
  - `Gradient Boosting`: `n_estimators ∈ [100, 150]`, `learning_rate ∈ [0.05, 0.1]`, `max_depth ∈ [3, 5]`, `subsample ∈ [0.8, 1.0]`.

## 7. Hướng dẫn cài đặt & chạy thực nghiệm
```bash
# 1. Cài đặt thư viện
pip install -r requirements.txt

# 2. Chạy toàn bộ notebook từ đầu đến cuối
python -m jupyter nbconvert --to notebook --execute --inplace "notebooks/Email Spam.ipynb"
```

## 8. Kết quả thực nghiệm & Kiểm chứng Ablation

### 8.1. Bảng xếp hạng 7 mô hình trên 1,183 mẫu Test (`outputs/full_comparison.csv`)

| Model | Owner | Best_Params | CV_F1 | Test_Accuracy | Test_Precision | Test_Recall | Test_F1 | Fit_Time_s | Predict_Time_ms |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | Person A | `{"C": 10.0, "class_weight": null}` | 0.9671 | **0.9873** | 0.9806 | 0.9778 | **0.9792** | **0.952** | **182.03** |
| **Linear SVM** | Person A | `{"C": 1.0, "class_weight": "balanced"}` | 0.9701 | 0.9848 | 0.9673 | **0.9834** | 0.9753 | 1.072 | 205.55 |
| **Random Forest** | Person B | `{"class_weight": "balanced_subsample", "max_depth": null, "n_estimators": 100}` | **0.9702** | 0.9839 | 0.9777 | 0.9695 | 0.9736 | 3.163 | 236.56 |
| **Naive Bayes (MultinomialNB)** | Person B | `{"alpha": 0.1, "fit_prior": false}` | 0.9602 | 0.9806 | 0.9643 | 0.9723 | 0.9683 | 1.090 | 203.79 |
| **Gradient Boosting** | Person B | `{"learning_rate": 0.1, "max_depth": 5, "n_estimators": 150, "subsample": 1.0}` | 0.9517 | 0.9806 | **0.9829** | 0.9529 | 0.9677 | 17.978 | 222.57 |
| **Decision Tree** | Person B | `{"class_weight": null, "max_depth": 20, "min_samples_leaf": 1}` | 0.8949 | 0.9484 | 0.9190 | 0.9114 | 0.9152 | 1.491 | 188.15 |
| **KNN** | Person A | `{"metric": "cosine", "n_neighbors": 3, "weights": "distance"}` | 0.8109 | 0.8808 | 0.7500 | 0.9141 | 0.8240 | 0.964 | 377.57 |

### 8.2. Tổng hợp Confusion Matrix (`outputs/confusion_summary_personA.csv` & `confusion_summary_personB.csv`)

| Model | Owner | TN | FP | FN | TP | False_Alarm_Ham_Pct | Spam_Detect_Pct |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | Person A | 815 | 7 | 8 | 353 | 0.85% | 97.78% |
| **Linear SVM** | Person A | 810 | 12 | **6** | **355** | 1.46% | **98.34%** |
| **KNN** | Person A | 712 | 110 | 31 | 330 | 13.38% | 91.41% |
| **Random Forest** | Person B | 814 | 8 | 11 | 350 | 0.97% | 96.95% |
| **Naive Bayes (MultinomialNB)** | Person B | 809 | 13 | 10 | 351 | 1.58% | 97.23% |
| **Gradient Boosting** | Person B | **816** | **6** | 17 | 344 | **0.73%** | 95.29% |
| **Decision Tree** | Person B | 793 | 29 | 32 | 329 | 3.53% | 91.14% |

![So sánh 7 mô hình](outputs/full_comparison_7_models.png)

![Top 15 Feature Importance Person B](outputs/feature_importance_personB.png)

### 8.3. Kiểm chứng Ablation trên Linear SVM (`outputs/ablation_personA.csv`)

| Variant | CV_F1 | Test_Precision | Test_Recall | Test_F1 |
| :--- | :---: | :---: | :---: | :---: |
| `Baseline LinearSVC (TF-IDF only)` | **0.9720** | 0.9643 | 0.9723 | 0.9683 |
| `Full Pipeline LinearSVC (TF-IDF + 4 Numeric)` | 0.9701 | **0.9673** | **0.9834** | **0.9753** |

> Việc bổ sung 4 đặc trưng số hành vi (`length`, `exclamation_count`, `currency_count`, `html_tag_count`) giúp tăng **+0.0070 Test F1** (`0.9683` $\rightarrow$ `0.9753`) và tăng khả năng phát hiện Spam (`Test_Recall` từ `97.23%` lên `98.34%`).

![So sánh Ablation trên Linear SVM](outputs/ablation_comparison.png)

## 9. Phân tích lỗi (Error Analysis) & Hạn chế
- **Person A — `Logistic Regression` (`outputs/error_analysis_personA.csv`, tổng `15` lỗi trên `1,183` Test):**
  - `7` **False Positive** (`0.85%` Ham bị nhận nhầm thành Spam) và `8` **False Negative** (`2.22%` Spam bị bỏ lọt).
  - Phân bố theo tập con gốc: `{'spam': 5, 'hard_ham': 5, 'spam_2': 3, 'easy_ham_2': 1, 'easy_ham': 1}` — `hard_ham` chiếm `5/7` ca báo nhầm vì bản tin hợp lệ chứa nhiều thẻ HTML và từ ngữ quảng bá giống Spam.
- **Person B — `Random Forest` (`outputs/error_analysis_personB.csv`, tổng `19` lỗi trên `1,183` Test):**
  - `8` **False Positive** (`0.97%`) và `11` **False Negative** (`3.05%`).
  - Phân bố theo tập con gốc: `{'hard_ham': 7, 'spam_2': 6, 'spam': 5, 'easy_ham': 1}`.
- **Hạn chế dữ liệu:** Corpus tiếng Anh giai đoạn 2002–2005 nên từ vựng mang tính lịch sử (ví dụ nhiều từ khóa mailing list như `linux`, `listinfo` ở Ham), và phần phân tích hiện tại chỉ dùng `Subject + Body` (chưa khai thác header gửi/nhận như `From`, `Received`, `SPF/DKIM`).

## 10. Kiểm thử suy luận (Deployment Demo)
Hàm `classify_new_email(raw_email)` sử dụng mô hình vô địch **`Logistic Regression` (`Logistic_Regression_PersonA.pkl`)** trên 3 email mẫu:
1. `"Subject: CONGRATULATIONS! Claim your $5,000 cash reward NOW!!!\n<html><body><p>Click <a href='http://promo.example'>here</a> to claim your FREE bonus today!!!</p></body></html>"` $\rightarrow$ **SPAM** (`len=107, !=7, currency=1, html_tags=4`)
2. `"Subject: Cheap software & meds - 80% OFF!\nLimited offer! Order today for only $29.99!!"` $\rightarrow$ **SPAM** (`len=86, !=4, currency=1, html_tags=0`)
3. `"Subject: Re: Weekly ML Lab Review Meeting\n<html><body><p>Hi team, please check the attached agenda for Friday 2 PM in Room 302. Thanks!</p></body></html>"` $\rightarrow$ **SPAM** (`len=120, !=1, currency=0, html_tags=3`) — *ghi nhận thực tế mô hình bị nhạy với email ngắn có HTML + dấu `!` (tương tự hiện tượng báo nhầm ở nhóm `hard_ham`)*.
