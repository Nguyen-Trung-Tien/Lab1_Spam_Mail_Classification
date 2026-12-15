# Minh bạch sử dụng AI (AI Usage Declaration)

Tài liệu này ghi nhận trung thực và minh bạch toàn bộ quá trình sử dụng công cụ AI (**Antigravity Agent**) trong việc xây dựng, kiểm thử và hoàn thiện phần việc của **Person A (3 Models)** cho dự án *Classifying Spam Emails*.

---

## 1. Công cụ AI sử dụng
- **Môi trường & Trợ lý:** Antigravity IDE Agent (thao tác trực tiếp workspace, viết mã nguồn, chạy Terminal kiểm chứng thực tế).
- **Ngôn ngữ & Framework:** Python 3.14, scikit-learn 1.9.1, pandas 3.1.1, Jupyter `nbconvert`.

## 2. Mục đích sử dụng AI
- Thiết kế kiến trúc thư mục chuẩn GitHub (`src/`, `notebooks/`, `data/`, `outputs/`, `models/`, `docs/`).
- Tách module dùng chung `src/features.py` (`extract_features`, `build_preprocessor_std`) và xây dựng notebook `notebooks/PersonA_Spam.ipynb` dùng `pathlib.Path` thay thế hoàn toàn đường dẫn Google Colab.
- Bổ sung comment tiếng Việt giải thích chi tiết lý do kỹ thuật ở từng khối lệnh phục vụ việc đọc hiểu và trả lời vấn đáp.
- Tự động chạy thực thi qua Terminal, xuất 5 biểu đồ + 4 bảng CSV thật của 3 mô hình Person A và cập nhật đồng bộ vào tài liệu (`DESIGN.md`, `README.md`, `AI_USAGE.md`).

## 3. Các nhóm Prompt chính đã sử dụng
1. **Prompt thiết lập cấu trúc & kỷ luật chống Data Leakage:** Yêu cầu tách `src/features.py`, loại bỏ code Google Colab, khóa `random_state=42` tại `train_test_split` trước bước EDA và Pipeline, bảo vệ bí mật bằng `.gitignore`.
2. **Prompt khóa phạm vi 3 mô hình Person A & sửa lỗi kỹ thuật:** Khóa đúng 3 mô hình (**Logistic Regression**, **Linear SVM**, **KNN**) để tránh trùng phần Person B; chuẩn hóa nhãn `{0, 1}`, xóa 403 dòng trùng lặp, `np.log1p` + `RobustScaler`, `TfidfVectorizer(max_features=3000)`, và `GridSearchCV(cv=5, scoring='f1')`.
3. **Prompt kiểm chứng thực nghiệm & tài liệu hóa:** Yêu cầu thực thi notebook qua `nbconvert`, xuất 5 biểu đồ (`eda_train.png`, `top_spam_words.png`, `confusion_matrices_personA.png`, `model_evaluation_personA.png`, `ablation_comparison.png`), 4 bảng CSV (`results_A.csv`, `ablation_personA.csv`, `confusion_summary_personA.csv`, `error_analysis_personA.csv`), và điền số liệu + mẫu lỗi thật vào `DESIGN.md`, `README.md`.

## 4. Lỗi kỹ thuật phát hiện & Quá trình tự sửa (Debugging & Fixes)
Trong quá trình chuyển đổi từ Google Colab sang chạy local và kiểm thử thực nghiệm, sinh viên đã phát hiện và xử lý triệt để các vấn đề kỹ thuật sau:
- **Tắt cảnh báo `FutureWarning` ở `LinearSVC`:** Thay `LinearSVC(random_state=42)` bằng `LinearSVC(dual='auto', max_iter=3000, random_state=42)` để tương thích chuẩn scikit-learn mới và đảm bảo hội tụ.
- **Giải mã thực thể HTML (`html.unescape`):** Dữ liệu gốc chứa các chuỗi như `&amp;`, `&lt;`, `&gt;`. Nếu không gọi `html.unescape()` trước khi đếm độ dài và làm sạch văn bản, độ dài tin nhắn (`length`) bị tăng giả và từ khóa bị nhiễu bởi token `amp`. Đã xử lý ngay đầu hàm `extract_features()`.
- **Bổ sung ký tự tiền tệ Anh (`£`) và Euro (`€`):** Bộ dữ liệu SMS Spam Collection gốc xuất hiện nhiều ký tự `£` (ví dụ `£2,000`). Đã mở rộng regex thành `r'[\$£€]'` cho `currency_count` và giữ `£` trong `clean_text`.
- **Chuyển đổi đường dẫn cứng sang `pathlib.Path`:** Xóa bỏ `google.colab` và `/content/drive/...`, chuyển sang `PROJECT_ROOT = CWD.parent if CWD.name == 'notebooks' else CWD` để notebook chạy ổn định ở cả thư mục gốc lẫn bên trong `notebooks/`.

## 5. Kiểm chứng bằng Unit Test (`assert`) & Ablation Study
- **Unit tests (`assert`):** Kiểm tra tồn tại `data/spam_emails.csv`, `0` NaN, `0` dòng trùng lặp sau `drop_duplicates`, không trùng index Train/Test, đúng `4,135` Train / `1,034` Test, đúng 4 cột đầu ra sau `extract_features`, và đầu ra `y_pred` hợp lệ.
- **Ablation Study:** Chạy đối chứng `LinearSVC` trên Terminal chứng minh việc bổ sung 3 đặc trưng số giúp tăng `Test_F1` từ `0.9187` lên `0.9280` (`+0.0093`) và `CV_F1` từ `0.9252` lên `0.9434` (`+0.0182`).

## 6. Xác minh thực thi độc lập (Reproducibility Verification)
- Toàn bộ notebook `notebooks/PersonA_Spam.ipynb` đã được thực thi trực tiếp qua lệnh:
  `python -m jupyter nbconvert --to notebook --execute --inplace notebooks/PersonA_Spam.ipynb`
- Mọi số liệu báo cáo của 3 mô hình Person A trong `README.md` và `docs/DESIGN.md` đều được trích xuất nguyên văn từ `outputs/results_A.csv` và log thực thi thật.

## 7. Cam kết trách nhiệm của sinh viên
Sinh viên đã đọc hiểu toàn bộ kiến trúc `src/features.py` và từng cell của `notebooks/PersonA_Spam.ipynb`, nắm vững cơ chế chống Data Leakage, tối ưu `F1-score` trên dữ liệu lệch nhãn, và sẵn sàng giải trình trực tiếp khi vấn đáp.
