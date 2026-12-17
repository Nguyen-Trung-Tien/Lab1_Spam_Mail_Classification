# Minh bạch sử dụng AI (AI Usage Declaration)

Tài liệu này ghi nhận trung thực và minh bạch quá trình sử dụng công cụ AI (**Antigravity Agent**) trong việc xây dựng, kiểm thử và hoàn thiện dự án *Classifying Spam Emails — Apache SpamAssassin Corpus (7 Models)*.

---

## 1. Công cụ AI sử dụng
- **Môi trường & Trợ lý:** Antigravity IDE Agent (thao tác workspace, hỗ trợ viết mã nguồn, chạy kiểm chứng thực nghiệm và đồng bộ tài liệu).
- **Ngôn ngữ & Framework:** Python, scikit-learn, pandas, BeautifulSoup4, WordCloud, Jupyter Notebook.

## 2. Mục đích sử dụng AI
- Thiết kế kiến trúc thư mục chuẩn GitHub (`src/`, `notebooks/`, `data/spamassassin/`, `outputs/`, `models/`, `docs/`).
- Xây dựng pipeline đọc trực tiếp 5 file `.tar.bz2` của Apache SpamAssassin, giải mã MIME `Subject` + `Body`, loại bỏ attachment và lọc trùng theo `visible_key` trước khi `train_test_split`.
- Thiết kế 4 đặc trưng số hành vi (`length`, `exclamation_count`, `currency_count`, `html_tag_count`) kết hợp `TfidfVectorizer(max_features=3000)` trong `ColumnTransformer`, kèm `build_preprocessor_nb()` dùng `MinMaxScaler()` riêng cho `MultinomialNB`.
- Bổ sung comment tiếng Việt giải thích lý do kỹ thuật ở từng khối lệnh phục vụ đọc hiểu và vấn đáp.
- Đồng bộ toàn bộ số liệu thực nghiệm thật từ `outputs/*.csv` và log thực thi của `notebooks/Email Spam.ipynb` vào `README.md`, `docs/DESIGN.md` và các cell giải thích markdown.

## 3. Các nhóm Prompt chính đã sử dụng
1. **Prompt thiết lập cấu trúc & kỷ luật chống Data Leakage:** Yêu cầu tổ chức quy trình 7 bước, khóa `random_state=42` tại `train_test_split(stratify=df['label'])` trước bước EDA và Pipeline, bảo vệ file `.pkl` nặng bằng `.gitignore`.
2. **Prompt xử lý email RFC/MIME & Feature Engineering:** Yêu cầu đọc trực tiếp `.tar.bz2` của SpamAssassin, xử lý HTML bằng `BeautifulSoup` và `html.unescape()`, đếm `html_tag_count` trước khi strip HTML, dùng `np.log1p + RobustScaler` cho dữ liệu lệch phải cực mạnh và `MinMaxScaler` cho `MultinomialNB`.
3. **Prompt huấn luyện 7 mô hình, kiểm chứng & tài liệu hóa:** Yêu cầu `GridSearchCV(cv=5, scoring='f1')` cho 3 mô hình Person A (`Logistic Regression`, `Linear SVM`, `KNN`) và 4 mô hình Person B (`MultinomialNB`, `Decision Tree`, `Random Forest`, `Gradient Boosting`), chạy Ablation trên `LinearSVC`, xuất `11` biểu đồ PNG + `8` bảng CSV và đồng bộ tài liệu đúng với code/kết quả thực tế.

## 4. Lỗi kỹ thuật phát hiện & Quá trình tự sửa (Debugging & Fixes)
- **Tương thích `MultinomialNB` với đặc trưng số âm:** `RobustScaler()` trừ đi median tạo ra `2,363` phần tử âm trên tập Train khiến `MultinomialNB` báo lỗi `Negative values in data`. Đã tách `build_preprocessor_nb()` dùng `MinMaxScaler()` đưa đặc trưng số về `[0, 1]`.
- **Hội tụ và cảnh báo `LinearSVC`:** Sử dụng `LinearSVC(dual='auto', max_iter=5000, random_state=42)` để tương thích scikit-learn mới và đảm bảo hội tụ trên ma trận thưa `3,004` chiều.
- **Xử lý HTML và thực thể HTML trong email SpamAssassin:** Tách riêng `html_tag_count` trên `raw_text` trước khi dùng `BeautifulSoup` loại `<script>/<style>/HTML tags` và `html.unescape()`, giúp giảm từ `166,660` raw tokens xuống `56,554` cleaned tokens (`-66.07%` nhiễu).
- **Đồng bộ đường dẫn tương đối (`pathlib.Path`):** Dùng `PROJECT_ROOT = CWD.parent if CWD.name == 'notebooks' else CWD` để notebook chạy ổn định ở cả thư mục gốc lẫn bên trong `notebooks/`.

## 5. Kiểm chứng bằng Unit Test (`assert`) & Ablation Study
- **Unit tests (`assert`):** Kiểm tra đủ 5 file `.tar.bz2`, `0` NaN, `0` dòng trùng `visible_key` sau Bước 1, không trùng index Train/Test, đúng `5` cột `EXPECTED_FEATURE_COLS` ở `X_train` (`4,731`) và `X_test` (`1,183`).
- **Ablation Study:** Chạy đối chứng `LinearSVC` chứng minh việc bổ sung 4 đặc trưng số giúp tăng `Test_F1` từ `0.9683` lên `0.9753` (`+0.0070`) và tăng `Test_Recall` từ `97.23%` lên `98.34%`.

## 6. Xác minh thực thi & Đồng bộ số liệu
- Toàn bộ `notebooks/Email Spam.ipynb` đã được thực thi và xuất đầy đủ kết quả vào `outputs/results_A.csv`, `outputs/results_B.csv`, `outputs/full_comparison.csv`, `outputs/ablation_personA.csv`, `outputs/confusion_summary_personA.csv`, `outputs/confusion_summary_personB.csv`, `outputs/error_analysis_personA.csv`, `outputs/error_analysis_personB.csv`.
- Mọi số liệu báo cáo trong `README.md`, `docs/DESIGN.md` và các cell markdown trong `notebooks/Email Spam.ipynb` đều được đối chiếu trực tiếp từ output thực tế.

## 7. Cam kết trách nhiệm của sinh viên
Sinh viên đã đọc hiểu toàn bộ kiến trúc và từng cell của `notebooks/Email Spam.ipynb`, nắm vững cơ chế chống Data Leakage, tối ưu `F1-score`, và sẵn sàng giải trình trực tiếp khi vấn đáp.
