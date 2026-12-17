# Tài liệu Thiết kế Hệ thống — Classifying Spam Emails (Apache SpamAssassin — 7 Models)

Tài liệu này trình bày phần **Define (7 mục)** và **Design (7 mục)** cho bài toán phân loại email rác (**Spam Classification**) trên bộ dữ liệu **Apache SpamAssassin Public Corpus**, đảm bảo kiến trúc chống rò rỉ dữ liệu (**Data Leakage**) và đồng bộ hoàn toàn giữa **3 mô hình của Person A** và **4 mô hình của Person B** (tổng **7 mô hình** trong `notebooks/Email Spam.ipynb`).

---

## PHẦN 1: DEFINE (XÁC ĐỊNH BÀI TOÁN)

### 1.1. Mục tiêu bài toán (Problem Statement)
Xây dựng hệ thống Học máy có giám sát (Supervised Learning) phân loại nhị phân email RFC/MIME đầu vào (`Subject` + `Body`) thành 2 lớp:
- `0` (**Ham / Not Spam**): Email hợp lệ (email trao đổi thông thường, mailing list kỹ thuật, bản tin nhiều HTML trong `hard_ham`).
- `1` (**Spam**): Email quảng cáo, lừa đảo, trúng thưởng, tiếp thị tài chính/thuốc/phần mềm.

### 1.2. Nguồn dữ liệu, Phạm vi & Đánh giá 4 tiêu chí (Size, Quality, Diversity, Relevance)
- **Nguồn gốc:** **Apache SpamAssassin Public Corpus**, lưu tại `data/spamassassin/` gồm 5 gói nén `.tar.bz2`:
  - **Ham (`0`):** `20030228_easy_ham.tar.bz2` (`2,500`), `20030228_easy_ham_2.tar.bz2` (`1,400`), `20030228_hard_ham.tar.bz2` (`250`).
  - **Spam (`1`):** `20030228_spam.tar.bz2` (`500`), `20050311_spam_2.tar.bz2` (`1,396`).
- **Phạm vi dữ liệu:** Trích xuất `Subject` (giải mã MIME) + `Body` (ưu tiên `text/plain`, fallback `text/html` nếu phần plain `< 100` ký tự hoặc rỗng), bỏ qua file chỉ mục `cmds` và tệp đính kèm (`attachment`).
- **Đánh giá theo 4 tiêu chí:**
  1. **Size (Quy mô):** `6,046` email thô; sau khi loại `132` email rỗng/trùng `visible_key` còn **`5,914` email duy nhất** (`4,731` Train / `1,183` Test) — đủ lớn để huấn luyện các mô hình tuyến tính, KNN, Naive Bayes và Ensemble trên không gian `3,004` chiều (`4` số + `3,000` TF-IDF).
  2. **Quality (Chất lượng):** Email RFC/MIME thực tế, nhãn rõ ràng (`69.46%` Ham / `30.54%` Spam), không còn `NaN` hay trùng lặp sau Bước 1.
  3. **Diversity (Đa dạng):** Bao gồm email trao đổi đời thường, mailing list kỹ thuật, bản tin chứa nhiều HTML (`hard_ham`) và nhiều dạng spam quảng cáo, HTML, tiền tệ (`$`, `£`, `€`).
  4. **Relevance (Tính liên quan):** Đúng 100% bài toán lọc **Spam Email** (`Subject`, `Body`, HTML, `!`, tiền tệ). *Giới hạn:* corpus tiếng Anh giai đoạn 2002–2005 nên từ vựng mang tính lịch sử và chưa khai thác header định tuyến (`From`, `Received`, `SPF/DKIM`).

### 1.3. Ràng buộc & Thách thức kỹ thuật (Constraints & Challenges)
- **Mất cân bằng lớp vừa (Class Imbalance):** Trên tập Train (`4,731` mẫu), Ham chiếm `69.46%` (`3,286` mẫu) và Spam chiếm `30.54%` (`1,445` mẫu), `Imbalance Ratio = 2.27 : 1`.
- **Nhiễu HTML & thực thể HTML:** Email thô chứa thẻ HTML, `<script>`, `<style>` và HTML entities (`&amp;`, `&lt;`, `&gt;`), cần đếm `html_tag_count` trước khi bóc tách văn bản hiển thị.
- **Phân phối lệch phải cực mạnh & Ngoại lệ:** Trên Train, `length` của Ham có `median = 961.5` nhưng `max = 163,495` (`skew = 18.70`); Spam có `median = 1,025.0`, `max = 72,640` (`skew = 8.90`).
- **Nhầm lẫn ở `hard_ham`:** Các email hợp lệ nhưng có nhiều HTML/quảng bá (`hard_ham`) dễ gây False Positive.

### 1.4. Chỉ số đánh giá (Evaluation Metrics)
- **Chỉ số chính (Primary Metric):** **F1-score** (tối ưu trong `GridSearchCV(scoring='f1')`), cân bằng Precision và Recall cho lớp Spam.
- **Chỉ số bổ trợ:** `Accuracy`, `Precision` (giảm False Positive — không chặn nhầm email hợp lệ), `Recall` (giảm False Negative — không bỏ lọt spam), `Fit_Time_s` và `Predict_Time_ms`.

### 1.5. Phạm vi & Phân công nhóm (Scope & Ownership — 7 Mô hình)
- **Person A (3 mô hình — Linear & Distance-based):** `Logistic Regression`, `Linear SVM (LinearSVC)`, `KNN (KNeighborsClassifier)` $\rightarrow$ xuất `outputs/results_A.csv`.
- **Person B (4 mô hình — Probabilistic & Tree/Ensemble):** `Naive Bayes (MultinomialNB)`, `Decision Tree`, `Random Forest`, `Gradient Boosting` $\rightarrow$ xuất `outputs/results_B.csv`.
- **Hợp nhất:** Gộp `results_A.csv` và `results_B.csv` thành `outputs/full_comparison.csv` để xếp hạng 7 mô hình. *(Ghi chú: `src/features.py` lưu bản 3 đặc trưng số cơ bản; `notebooks/Email Spam.ipynb` mở rộng lên 4 đặc trưng số có thêm `html_tag_count` và `BeautifulSoup` cho dữ liệu email HTML).*

### 1.6. Yêu cầu bảo mật & Chuẩn GitHub (Security & Hygiene)
- Chặn đẩy file nhị phân nặng (`models/*.pkl`), bí mật (`.env`, `kaggle.json`) và cache (`__pycache__/`) bằng `.gitignore`.
- Dùng `pathlib.Path` với đường dẫn tương đối (`PROJECT_ROOT = CWD.parent if CWD.name == 'notebooks' else CWD`) để chạy tái lập trên mọi máy.

### 1.7. Tiêu chí hoàn thành (Definition of Done)
- Notebook `notebooks/Email Spam.ipynb` chạy sạch từ đầu đến cuối không lỗi.
- Sinh đầy đủ `11` biểu đồ PNG và `8` file CSV trong `outputs/`, cùng `7` file `.pkl` trong `models/`, vượt qua toàn bộ `assert` kiểm thử.

---

## PHẦN 2: DESIGN (THIẾT KẾ HỆ THỐNG)

### 2.1. Kiến trúc tổng thể 7 bước chống Data Leakage
Tuân thủ nguyên tắc **Split First, Process Later**:
1. **Bước 0 (Setup & Path):** Định nghĩa `PROJECT_ROOT`, `DATA_DIR`, `OUTPUT_DIR`, `MODEL_DIR`, kiểm tra 5 file `.tar.bz2`, khai báo hàm `extract_features`, `build_preprocessor_std`, `build_preprocessor_nb`.
2. **Bước 1 (Prepare):** Đọc 5 archive `.tar.bz2`, parse MIME (`Subject + Body`), lọc rỗng & lọc trùng theo `visible_key` (loại `132` mẫu $\rightarrow$ còn `5,914` email).
3. **Bước 2 (Split):** `train_test_split(..., test_size=0.2, random_state=42, stratify=df['label'])` (`4,731` Train / `1,183` Test) trước khi EDA hoặc Feature Engineering.
4. **Bước 3a & 3b (EDA on Train only):** Thống kê phân bố lớp, độ dài (`length`, `word_count`), tỷ lệ hành vi (`!`, `$,£,€`, HTML), giảm nhiễu từ vựng (`166,660` $\rightarrow$ `56,554`, giảm `66.07%`), WordCloud và kiểm tra ma trận `(4731, 3004)` `csr_matrix` (`97.50%` sparsity).
5. **Bước 4 (Feature Engineering):** Trích xuất `X_train (4731, 5)` và `X_test (1183, 5)` độc lập từng dòng; `ColumnTransformer` chỉ được `.fit()` trên Train trong `GridSearchCV`.
6. **Bước 5 & 6 (Train, Tune & Final Test):** `GridSearchCV(cv=5, scoring='f1', n_jobs=-1)` cho 3 mô hình Person A + kiểm chứng Ablation trên `LinearSVC` + 4 mô hình Person B + `Feature Importance`.
7. **Bước 7 (Compare & Deploy):** Gộp `full_comparison.csv`, vẽ `full_comparison_7_models.png`, và kiểm thử `classify_new_email(raw_email)` bằng mô hình vô địch.

### 2.2. Thiết kế Feature Engineering (`notebooks/Email Spam.ipynb` — Cell 4)
Hàm `extract_features(df)` xử lý độc lập từng email (stateless), trả về `5` cột:
- `html_tag_count`: đếm thẻ HTML khớp `<[a-zA-Z][^>]*>` trên văn bản thô.
- `strip_html_text`: dùng `BeautifulSoup` xóa `<script>`, `<style>`, thẻ HTML và giải mã `html.unescape()` $\rightarrow$ `visible_text`.
- `length`: số ký tự của `visible_text`.
- `exclamation_count`: số dấu `!` trong `visible_text`.
- `currency_count`: số ký tự tiền tệ `r'[\$£€]'` trong `visible_text`.
- `clean_text`: chữ thường, chỉ giữ `a-z0-9\s`, chuẩn hóa khoảng trắng.

### 2.3. Thiết kế Preprocessing Pipeline (`ColumnTransformer`)
- **`build_preprocessor_std(max_features=3000)`** (cho Logistic Regression, Linear SVM, KNN, Decision Tree, Random Forest, Gradient Boosting):
  - Nhánh số (`4` cột): `SimpleImputer(strategy='median')` $\rightarrow$ `FunctionTransformer(np.log1p)` $\rightarrow$ `RobustScaler()`.
  - Nhánh văn bản (`clean_text`): `TfidfVectorizer(stop_words='english', max_features=3000)`.
- **`build_preprocessor_nb(max_features=3000)`** (riêng cho `MultinomialNB`):
  - Thay `RobustScaler()` bằng `MinMaxScaler()` để đảm bảo đặc trưng số không âm ($\ge 0$).

### 2.4. Thiết kế Huấn luyện & Tinh chỉnh 7 Mô hình
Sử dụng `GridSearchCV(cv=5, scoring='f1', n_jobs=-1)`:
- **Person A:**
  1. `LogisticRegression(max_iter=1000, random_state=42)`: `C ∈ [0.1, 1.0, 10.0]`, `class_weight ∈ [None, 'balanced']`.
  2. `LinearSVC(dual='auto', max_iter=5000, random_state=42)`: `C ∈ [0.1, 1.0, 10.0]`, `class_weight ∈ [None, 'balanced']`.
  3. `KNeighborsClassifier()`: `n_neighbors ∈ [3, 5, 7, 11]`, `metric ∈ ['cosine', 'manhattan']`, `weights ∈ ['uniform', 'distance']`.
- **Person B:**
  4. `MultinomialNB()`: `alpha ∈ [0.05, 0.1, 0.5, 1.0]`, `fit_prior ∈ [True, False]`.
  5. `DecisionTreeClassifier(random_state=42)`: `max_depth ∈ [10, 20, 30, None]`, `min_samples_leaf ∈ [1, 2, 5]`, `class_weight ∈ [None, 'balanced']`.
  6. `RandomForestClassifier(random_state=42)`: `n_estimators ∈ [100, 200]`, `max_depth ∈ [None, 30]`, `class_weight ∈ ['balanced', 'balanced_subsample']`.
  7. `GradientBoostingClassifier(random_state=42)`: `n_estimators ∈ [100, 150]`, `learning_rate ∈ [0.05, 0.1]`, `max_depth ∈ [3, 5]`, `subsample ∈ [0.8, 1.0]`.

### 2.5. Thiết kế Kiểm chứng Ablation
Đo đóng góp của 4 đặc trưng số trên `LinearSVC`:
- `Baseline LinearSVC (TF-IDF only)`: `CV_F1 = 0.9720`, `Test_Precision = 0.9643`, `Test_Recall = 0.9723`, `Test_F1 = 0.9683`.
- `Full Pipeline LinearSVC (TF-IDF + 4 Numeric)`: `CV_F1 = 0.9701`, `Test_Precision = 0.9673`, `Test_Recall = 0.9834`, `Test_F1 = 0.9753` (tăng **+0.0070** Test F1 và tăng Recall từ `97.23%` lên `98.34%`).

### 2.6. Kế hoạch Kiểm thử (Testing & Assertions Plan)
Chèn `assert` tự động tại các điểm chuyển tiếp:
- Tồn tại đủ 5 file `.tar.bz2` trong `data/spamassassin/`.
- `0` giá trị `NaN`, `0` dòng trùng `visible_key`, nhãn thuộc `{0, 1}`.
- Không trùng index giữa `train_df` và `test_df`.
- Đúng 5 cột `EXPECTED_FEATURE_COLS` sau `extract_features()`, không có `NaN` ở `X_train` và `X_test`.

### 2.7. Thiết kế Đóng gói & Triển khai (Deployment & Artifacts)
- Lưu `7` pipeline tốt nhất vào `models/*_PersonA.pkl` và `models/*_PersonB.pkl`.
- Xuất `8` bảng CSV và `11` biểu đồ PNG vào `outputs/`.
- Cung cấp hàm `classify_new_email(raw_email)` dùng mô hình vô địch **`Logistic Regression`** (`Test_F1 = 0.9792`, `Test_Accuracy = 0.9873`, `Fit_Time = 0.952s`, `Predict_Time = 182.03 ms`).
