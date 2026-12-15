# Tài liệu Thiết kế Hệ thống — Classifying Spam Emails (Person A)

Tài liệu này trình bày phần **Define (7 mục)** và **Design (7 mục)** cho bài toán phân loại tin nhắn/email rác (Spam Classification), đảm bảo kiến trúc chống rò rỉ dữ liệu (Data Leakage) và đồng bộ hoàn toàn giữa các thành viên nhóm (Person A & Person B).

---

## PHẦN 1: DEFINE (XÁC ĐỊNH BÀI TOÁN)

### 1.1. Mục tiêu bài toán (Problem Statement)
Xây dựng hệ thống Học máy có giám sát (Supervised Learning) phân loại nhị phân tin nhắn/email đầu vào thành 2 lớp:
- `0` (**Ham / Not Spam**): Tin nhắn hợp lệ của người dùng.
- `1` (**Spam**): Tin nhắn quảng cáo, lừa đảo, trúng thưởng hoặc câu kéo tương tác không mong muốn.

### 1.2. Nguồn dữ liệu & Quy mô (Data Source & Volume)
- **Nguồn gốc:** Bộ dữ liệu **SMS Spam Collection** (UCI Machine Learning Repository / Kaggle), lưu tại `data/spam_emails.csv`.
- **Dữ liệu thô:** `5,572` dòng, 2 cột (`label`, `message`).
- **Sau làm sạch:** Loại bỏ `403` dòng trùng lặp/NaN $\rightarrow$ còn `5,169` mẫu duy nhất (`4,516` Ham, `653` Spam).
- **Chia tập đồng bộ (`random_state=42`, `stratify=label`):**
  - Tập Train: `4,135` mẫu (`3,613` Ham = `87.38%`, `522` Spam = `12.62%`).
  - Tập Test: `1,034` mẫu (`903` Ham, `131` Spam).

### 1.3. Ràng buộc & Thách thức kỹ thuật (Constraints & Challenges)
- **Mất cân bằng lớp (Class Imbalance):** Lớp Spam chỉ chiếm `12.62%`, khiến chỉ số Accuracy dễ gây ngộ nhận nếu mô hình chỉ dự đoán toàn lớp Ham (~87.38%).
- **Nhiễu định dạng thô:** Tin nhắn chứa thực thể HTML (`&amp;`, `&lt;`, `&gt;`), nhiều dấu câu đặc biệt (`!`) và đa dạng ký hiệu tiền tệ (`$`, `£`, `€`).
- **Phân phối lệch phải (Right-skewed) & Ngoại lệ:** Độ dài tin nhắn Ham dao động rộng (tối đa `910` ký tự trong khi trung vị là `52.0`).

### 1.4. Chỉ số đánh giá (Evaluation Metrics)
- **Chỉ số chính (Primary Metric):** **F1-score** (cân bằng giữa Precision và Recall cho lớp thiểu số Spam), dùng làm tiêu chí tối ưu trong `GridSearchCV(scoring='f1')`.
- **Chỉ số bổ trợ:** `Accuracy`, `Precision` (hạn chế chặn nhầm email quan trọng — False Positive), và `Recall` (hạn chế bỏ lọt tin nhắn lừa đảo — False Negative).

### 1.5. Phạm vi & Phân công nhóm (Scope & Ownership)
- **Module dùng chung (`src/features.py`):** Chuẩn hóa `extract_features` và `build_preprocessor` để Person A và Person B dùng chung không gian đặc trưng.
- **Person A (phạm vi tài liệu này):** Phụ trách 3 thuật toán tuyến tính/khoảng cách: **Logistic Regression**, **Linear SVM (`LinearSVC`)**, và **K-Nearest Neighbors (`KNN`)**.
- **Person B:** Phụ trách nhóm mô hình xác suất/cây quyết định (xuất `outputs/results_B.csv` để hợp nhất vào `outputs/full_comparison.csv`).

### 1.6. Yêu cầu bảo mật & Chuẩn GitHub (Security & Hygiene)
- Tuyệt đối không đưa file nhị phân nặng (`models/*.pkl`), API key (`.env`, `kaggle.json`) hoặc cache (`__pycache__/`) lên GitHub thông qua `.gitignore`.
- Sử dụng `pathlib.Path` với đường dẫn tương đối từ gốc project để chạy tái lập trên mọi máy.

### 1.7. Tiêu chí hoàn thành (Definition of Done)
- Notebook `notebooks/PersonA_Spam.ipynb` chạy sạch từ đầu đến cuối qua `jupyter nbconvert --execute` không lỗi.
- Sinh đầy đủ `outputs/eda_train.png`, `outputs/results_A.csv`, 3 file `models/*_PersonA.pkl`, vượt qua toàn bộ `assert` kiểm thử và kiểm chứng Ablation.

---

## PHẦN 2: DESIGN (THIẾT KẾ HỆ THỐNG)

### 2.1. Kiến trúc tổng thể 7 bước chống Data Leakage
Quy trình thực thi được thiết kế theo nguyên tắc **Split First, Process Later**:
1. **Bước 0 (Setup & Path):** Định nghĩa đường dẫn tương đối qua `pathlib.Path`, kiểm tra `data/spam_emails.csv`.
2. **Bước 1 (Prepare):** Đọc CSV, `dropna()`, `drop_duplicates()` (xóa `403` dòng), chuẩn hóa nhãn `{0, 1}`.
3. **Bước 2 (Split):** Chia `train_test_split(..., test_size=0.2, random_state=42, stratify=df['label'])` trước khi chạm vào đặc trưng.
4. **Bước 3 (EDA on Train only):** Thống kê và vẽ biểu đồ chỉ trên `4,135` mẫu Train; không nhìn vào tập Test.
5. **Bước 4 (Feature Engineering & Pipeline):** Trích xuất đặc trưng độc lập từng dòng và đóng gói `ColumnTransformer` (chỉ `fit` trên Train).
6. **Bước 5 & 6 (Train, Tune & Final Test):** `GridSearchCV(cv=5, scoring='f1')` trên Train, đánh giá đúng 1 lần trên `1,034` mẫu Test, kèm kiểm chứng Ablation.
7. **Bước 7 (Compare & Deploy):** Gộp `results_B.csv` (nếu có) và đóng gói hàm suy luận `classify_new_email(text)`.

### 2.2. Thiết kế Feature Engineering (`src/features.py`)
Hàm `extract_features(data)` xử lý độc lập từng dòng (stateless) nhằm tránh rò rỉ thống kê toàn cục:
- Giải mã thực thể HTML bằng `html.unescape()` trước khi đếm ký tự.
- Trích xuất 3 đặc trưng số:
  - `length`: tổng số ký tự sau giải mã HTML.
  - `exclamation_count`: số dấu chấm than (`!`).
  - `currency_count`: số ký tự tiền tệ theo regex `r'[\$£€]'`.
- Tạo `clean_text`: chuyển chữ thường, xóa thẻ HTML (`<.*?>`), giữ lại chữ cái, chữ số, khoảng trắng và ký tự `!`, `$`, `£`.

### 2.3. Thiết kế Preprocessing Pipeline (`ColumnTransformer`)
- **Nhánh số (`['length', 'exclamation_count', 'currency_count']`):**
  `SimpleImputer(strategy='median')` $\rightarrow$ `FunctionTransformer(np.log1p, validate=False)` (nén phân phối lệch phải) $\rightarrow$ `RobustScaler()` (chuẩn hóa theo Median/IQR để kháng ngoại lệ).
- **Nhánh văn bản (`'clean_text'`):**
  `TfidfVectorizer(stop_words='english', max_features=3000)` để loại bỏ từ dừng tiếng Anh và kiểm soát chiều không gian thưa.

### 2.4. Thiết kế Huấn luyện & Tinh chỉnh Mô hình (Person A)
Sử dụng `GridSearchCV(cv=5, scoring='f1', n_jobs=-1)` cho 3 mô hình:
1. **Logistic Regression** (`max_iter=1000, random_state=42`): `C ∈ [0.1, 1.0, 10.0]`, `class_weight ∈ [None, 'balanced']`.
2. **Linear SVM** (`LinearSVC(dual='auto', max_iter=3000, random_state=42)`): `C ∈ [0.1, 1.0, 10.0]`, `class_weight ∈ [None, 'balanced']`.
3. **KNN** (`KNeighborsClassifier()`): `n_neighbors ∈ [3, 5, 7, 11]`, `metric ∈ ['cosine', 'manhattan']`, `weights ∈ ['uniform', 'distance']`.

### 2.5. Thiết kế Kiểm chứng Ablation
Để chứng minh 3 đặc trưng số thực sự đóng góp giá trị so với chỉ dùng văn bản thuần túy, thiết kế thực nghiệm đối chứng trên `LinearSVC`:
- **Baseline:** `TfidfVectorizer` only $\rightarrow$ `CV_F1 = 0.9252`, `Test_F1 = 0.9187`.
- **Full Pipeline:** `TF-IDF + 3 Numeric Features` $\rightarrow$ `CV_F1 = 0.9434`, `Test_F1 = 0.9280` (tăng **+0.0093** Test F1 và **+0.0182** CV F1).

### 2.6. Kế hoạch Kiểm thử (Testing & Assertions Plan)
Chèn `assert` tự động tại các điểm nút quan trọng:
- **Kiểm thử đầu vào:** `DATA_PATH.exists()`.
- **Kiểm thử làm sạch:** Không còn `NaN`, `duplicated().sum() == 0`, nhãn chỉ thuộc `{0, 1}`.
- **Kiểm thử chia tập:** `len(set(train_df.index).intersection(set(test_df.index))) == 0`, đúng `4,135` Train / `1,034` Test.
- **Kiểm thử đặc trưng:** Đúng 4 cột `['length', 'exclamation_count', 'currency_count', 'clean_text']`, không chứa `NaN`.
- **Kiểm thử suy luận:** Kích thước `y_pred` khớp `y_test`, giá trị dự đoán chỉ thuộc `{0, 1}`.

### 2.7. Thiết kế Đóng gói & Triển khai (Deployment & Artifacts)
- Lưu 3 mô hình đã fit (gồm cả `preprocessor` bên trong Pipeline) dưới dạng `models/<Model>_PersonA.pkl`.
- Xuất `outputs/results_A.csv` đúng schema `['Model', 'Owner', 'Best_Params', 'CV_F1', 'Test_Accuracy', 'Test_Precision', 'Test_Recall', 'Test_F1']`.
- Cung cấp hàm `classify_new_email(text)` dùng chung `extract_features` và `Logistic_Regression_PersonA.pkl` (mô hình đạt `Test_F1 = 0.9297` cao nhất).
