# Tài liệu Thiết kế Hệ thống — Classifying Spam Emails (Person A - 3 Models)

Tài liệu này trình bày phần **Define (7 mục)** và **Design (7 mục)** cho bài toán phân loại tin nhắn/email rác (Spam Classification), đảm bảo kiến trúc chống rò rỉ dữ liệu (Data Leakage), khóa phạm vi đúng **3 mô hình của Person A** và đồng bộ hoàn toàn với **4 mô hình của Person B** (tổng 7 mô hình toàn nhóm).

---

## PHẦN 1: DEFINE (XÁC ĐỊNH BÀI TOÁN)

### 1.1. Mục tiêu bài toán (Problem Statement)
Xây dựng hệ thống Học máy có giám sát (Supervised Learning) phân loại nhị phân tin nhắn/email đầu vào thành 2 lớp:
- `0` (**Ham / Not Spam**): Tin nhắn hợp lệ của người dùng.
- `1` (**Spam**): Tin nhắn quảng cáo, lừa đảo, trúng thưởng hoặc câu kéo tương tác không mong muốn.

### 1.2. Nguồn dữ liệu, Phạm vi & Đánh giá 4 tiêu chí (Size, Quality, Diversity, Relevance)
- **Nguồn gốc:** Bộ dữ liệu **SMS Spam Collection** (UCI Machine Learning Repository / Kaggle), lưu tại `data/spam_emails.csv`.
- **Phạm vi dữ liệu:** Tập dữ liệu chỉ bao gồm nội dung văn bản ngắn (`message`) và nhãn (`label`), **không có metadata của email đầy đủ như `Sender` (địa chỉ gửi), `Subject` (tiêu đề), hay `Attachments` (tệp đính kèm)**.
- **Đánh giá theo 4 tiêu chí:**
  1. **Size (Quy mô):** `5,572` dòng thô; sau khi loại `403` dòng trùng lặp/NaN còn `5,169` mẫu duy nhất (`4,135` Train / `1,034` Test) — đủ lớn để huấn luyện các mô hình tuyến tính và KNN trên không gian TF-IDF 3,000 chiều.
  2. **Quality (Chất lượng):** Không có giá trị thiếu ở cột nhãn/văn bản sau làm sạch, nhưng dữ liệu thô có `403` dòng trùng lặp (~7.23%) và chứa thực thể HTML (`&amp;`, `&lt;`, `&gt;`), đòi hỏi `drop_duplicates()` trước khi chia tập và `html.unescape()`.
  3. **Diversity (Đa dạng):** Bao gồm nhiều ngữ cảnh đời thường (Ham) và nhiều biến thể Spam (trúng thưởng, quảng cáo dịch vụ di động, nhạc chuông, vay vốn) với nhiều ký hiệu tiền tệ (`$`, `£`, `€`) và từ viết tắt (`ur`, `txt`, `uk`). Tuy nhiên bị giới hạn về ngôn ngữ (chỉ tiếng Anh) và độ dài ngắn kiểu SMS.
  4. **Relevance (Tính liên quan):** Phản ánh trực tiếp bài toán lọc nội dung rác dựa trên ngôn từ và cấu trúc ký tự, phù hợp làm nền tảng phân loại nội dung văn bản (content-based filtering), dù cần bổ sung dữ liệu email dài/header nếu triển khai cho hệ thống mail doanh nghiệp.

### 1.3. Ràng buộc & Thách thức kỹ thuật (Constraints & Challenges)
- **Mất cân bằng lớp (Class Imbalance):** Trên tập Train (`4,135` mẫu), lớp Ham chiếm `87.38%` (`3,613` mẫu) và lớp Spam chỉ chiếm `12.62%` (`522` mẫu).
- **Nhiễu thực thể HTML & Đa dạng ký tự tiền tệ:** Văn bản gốc chứa `&amp;`, `&lt;`, `&gt;` và nhiều ký tự tiền tệ Anh (`£`), Euro (`€`) bên cạnh `$`, cần giải mã và trích xuất đúng.
- **Phân phối lệch phải & Ngoại lệ:** Độ dài Ham đạt tối đa `910` ký tự trong khi trung vị là `52.0`.

### 1.4. Chỉ số đánh giá (Evaluation Metrics)
- **Chỉ số chính (Primary Metric):** **F1-score** (tối ưu trong `GridSearchCV(scoring='f1')`), cân bằng giữa Precision và Recall cho lớp Spam.
- **Chỉ số bổ trợ:** `Accuracy`, `Precision` (giảm False Positive — chặn nhầm tin nhắn quan trọng), và `Recall` (giảm False Negative — bỏ lọt tin nhắn lừa đảo).

### 1.5. Phạm vi & Phân công nhóm (Scope & Ownership — 7 Mô hình)
- **Module dùng chung (`src/features.py`):** Chuẩn hóa `extract_features` và `build_preprocessor_std` (kèm `build_preprocessor_nb` dự phòng nếu Person B dùng Naive Bayes).
- **Person A (3 mô hình):** **Logistic Regression**, **Linear SVM (`LinearSVC`)**, và **KNN (`KNeighborsClassifier`)**.
- **Person B (4 mô hình):** Phụ trách **Naive Bayes**, **Decision Tree**, **Random Forest**, và **Gradient Boosting** (bao phủ trọn vẹn 3 thuật toán gốc của đề bài cùng phần mở rộng Ensemble), xuất `outputs/results_B.csv` để hợp nhất vào `outputs/full_comparison.csv`.

### 1.6. Yêu cầu bảo mật & Chuẩn GitHub (Security & Hygiene)
- Chặn đẩy file nhị phân nặng (`models/*.pkl`), bí mật (`.env`, `kaggle.json`) và cache (`__pycache__/`) bằng `.gitignore`.
- Dùng `pathlib.Path` với đường dẫn tương đối để chạy tái lập trên mọi môi trường.

### 1.7. Tiêu chí hoàn thành (Definition of Done)
- Notebook `notebooks/PersonA_Spam.ipynb` chạy sạch từ đầu đến cuối qua `python -m jupyter nbconvert --to notebook --execute --inplace notebooks/PersonA_Spam.ipynb` không lỗi và không còn cảnh báo `FutureWarning`.
- Sinh đầy đủ 5 biểu đồ (`outputs/eda_train.png`, `outputs/top_spam_words.png`, `outputs/confusion_matrices_personA.png`, `outputs/model_evaluation_personA.png`, `outputs/ablation_comparison.png`), 4 bảng CSV (`results_A.csv`, `ablation_personA.csv`, `confusion_summary_personA.csv`, `error_analysis_personA.csv`), 3 file `models/*_PersonA.pkl`, vượt qua toàn bộ `assert` kiểm thử.

---

## PHẦN 2: DESIGN (THIẾT KẾ HỆ THỐNG)

### 2.1. Kiến trúc tổng thể 7 bước chống Data Leakage
Tuân thủ nguyên tắc **Split First, Process Later**:
1. **Bước 0 (Setup & Path):** Định nghĩa đường dẫn tương đối qua `pathlib.Path`, kiểm tra `data/spam_emails.csv`.
2. **Bước 1 (Prepare):** Đọc CSV, `dropna()`, `drop_duplicates()` (xóa `403` dòng), chuẩn hóa nhãn `{0, 1}`.
3. **Bước 2 (Split):** Chia `train_test_split(..., test_size=0.2, random_state=42, stratify=df['label'])` (`4,135` Train / `1,034` Test) trước khi EDA hoặc Feature Engineering.
4. **Bước 3 (EDA on Train only):** Thống kê và vẽ biểu đồ chỉ trên `train_df`, lưu `outputs/eda_train.png` và `outputs/top_spam_words.png`.
5. **Bước 4 (Feature Engineering & Pipeline):** Trích xuất đặc trưng độc lập từng dòng (`extract_features`) và tạo `preprocessor_std` (chỉ `fit` trên Train).
6. **Bước 5 & 6 (Train, Tune & Final Test):** `GridSearchCV(cv=5, scoring='f1')` trên Train cho đúng 3 mô hình Person A, đánh giá 1 lần trên `1,034` mẫu Test, in Confusion Matrix (`TN, FP, FN, TP`) & Classification Report, kèm kiểm chứng Ablation.
7. **Bước 7 (Compare & Deploy):** Gộp `results_B.csv` (nếu có) thành `outputs/full_comparison.csv` và kiểm thử `classify_new_email(text)`.

### 2.2. Thiết kế Feature Engineering (`src/features.py`)
Hàm `extract_features(data)` xử lý độc lập từng dòng (stateless):
- Giải mã thực thể HTML bằng `html.unescape()`.
- Trích xuất 3 đặc trưng số: `length`, `exclamation_count`, `currency_count` (`r'[\$£€]'`).
- Tạo `clean_text`: chuyển chữ thường, xóa thẻ HTML (`<.*?>`), giữ chữ cái, chữ số, khoảng trắng và `!`, `$`, `£`.

### 2.3. Thiết kế Preprocessing Pipeline (`ColumnTransformer`)
- **`build_preprocessor_std` (cho Logistic Regression, Linear SVM, KNN):**
  - Nhánh số (`length`, `exclamation_count`, `currency_count`): `SimpleImputer(strategy='median')` $\rightarrow$ `FunctionTransformer(np.log1p, validate=False)` $\rightarrow$ `RobustScaler()` (kháng ngoại lệ).
  - Nhánh văn bản (`clean_text`): `TfidfVectorizer(stop_words='english', max_features=3000)`.

### 2.4. Thiết kế Huấn luyện & Tinh chỉnh 3 Mô hình (Person A)
Sử dụng `GridSearchCV(cv=5, scoring='f1', n_jobs=-1)`:
1. **Logistic Regression** (`LogisticRegression(max_iter=1000, random_state=42)`): `C ∈ [0.1, 1.0, 10.0]`, `class_weight ∈ [None, 'balanced']`.
2. **Linear SVM** (`LinearSVC(dual='auto', max_iter=3000, random_state=42)`): `C ∈ [0.1, 1.0, 10.0]`, `class_weight ∈ [None, 'balanced']`.
3. **KNN** (`KNeighborsClassifier()`): `n_neighbors ∈ [3, 5, 7, 11]`, `metric ∈ ['cosine', 'manhattan']`, `weights ∈ ['uniform', 'distance']`.

### 2.5. Thiết kế Kiểm chứng Ablation
Đo đóng góp của 3 đặc trưng số trên `LinearSVC`:
- `Linear SVM (TF-IDF only)`: `CV_F1 = 0.9252`, `Test_F1 = 0.9187`.
- `Linear SVM (Full: TF-IDF + 3 Numeric Features)`: `CV_F1 = 0.9434`, `Test_F1 = 0.9280` (tăng **+0.0093** Test F1 và **+0.0182** CV F1).

### 2.6. Kế hoạch Kiểm thử (Testing & Assertions Plan)
Chèn `assert` tự động tại mọi bước chuyển tiếp: tồn tại file CSV, không `NaN`, hết trùng lặp, nhãn thuộc `{0, 1}`, không trùng index Train/Test, đúng kích thước `4,135 / 1,034`, đúng 4 cột sau `extract_features`, và đầu ra `y_pred` hợp lệ.

### 2.7. Thiết kế Đóng gói & Triển khai (Deployment & Artifacts)
- Lưu 3 pipeline đã huấn luyện vào `models/*_PersonA.pkl`.
- Xuất 4 bảng CSV (`results_A.csv`, `ablation_personA.csv`, `confusion_summary_personA.csv`, `error_analysis_personA.csv`) và tự động gộp `full_comparison.csv` (loại trùng theo `['Model', 'Owner']`) khi có `results_B.csv`.
- Xuất 5 biểu đồ trực quan (`eda_train.png`, `top_spam_words.png`, `confusion_matrices_personA.png`, `model_evaluation_personA.png`, `ablation_comparison.png`).
- Cung cấp hàm `classify_new_email(text)` dùng mô hình tốt nhất của Person A (**Logistic Regression**, `Test_F1 = 0.9297`).
