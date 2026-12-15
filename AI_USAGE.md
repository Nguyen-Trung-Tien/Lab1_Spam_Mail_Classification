# Minh bạch sử dụng AI (AI Usage Declaration)

Tài liệu này ghi nhận trung thực và minh bạch toàn bộ quá trình sử dụng công cụ AI (**Antigravity Agent**) trong việc xây dựng, kiểm thử và hoàn thiện phần việc của **Person A** cho dự án *Classifying Spam Emails*.

---

## 1. Công cụ AI sử dụng
- **Môi trường & Trợ lý:** Antigravity IDE Agent (thao tác trực tiếp workspace, viết mã nguồn, chạy Terminal kiểm chứng thực tế).
- **Ngôn ngữ & Framework:** Python 3.14, scikit-learn 1.9.1, pandas 3.1.1, Jupyter `nbconvert`.

## 2. Mục đích sử dụng AI
- Thiết kế kiến trúc thư mục chuẩn GitHub (`src/`, `notebooks/`, `data/`, `outputs/`, `models/`, `docs/`).
- Tái cấu trúc mã nguồn từ bản nháp Google Colab thành module dùng chung `src/features.py` và notebook chạy độc lập `notebooks/PersonA_Spam.ipynb` bằng `pathlib.Path`.
- Bổ sung comment tiếng Việt giải thích chi tiết lý do kỹ thuật ở từng khối lệnh phục vụ việc đọc hiểu và trả lời vấn đáp.
- Tự động hóa chạy kiểm chứng qua Terminal, thu thập số liệu thực tế và tổng hợp tài liệu (`DESIGN.md`, `README.md`, `AI_USAGE.md`).

## 3. Các nhóm Prompt chính đã sử dụng
1. **Prompt thiết lập cấu trúc & kỷ luật chống Data Leakage:** Yêu cầu tách `src/features.py`, khóa `random_state=42` tại `train_test_split` trước bước EDA và Pipeline, bảo vệ bí mật bằng `.gitignore`.
2. **Prompt đặc tả 7 bước kỹ thuật:** Quy định rõ chuẩn hóa nhãn `{0, 1}`, xóa 403 dòng trùng lặp, `np.log1p` + `RobustScaler` cho nhánh số, `TfidfVectorizer(max_features=3000)` cho nhánh văn bản, và `GridSearchCV(cv=5, scoring='f1')` cho 3 mô hình Person A.
3. **Prompt kiểm chứng thực nghiệm & tài liệu hóa:** Yêu cầu thực thi notebook qua `nbconvert`, chạy kiểm chứng Ablation (`TF-IDF only` vs `Full Pipeline`), và điền số liệu thật vào `DESIGN.md`, `README.md`.

## 4. Lỗi kỹ thuật phát hiện & Quá trình tự sửa (Debugging & Fixes)
Trong quá trình phát triển và rà soát logic từ bản nháp ban đầu (`Ex/PersonA_Spam.ipynb`), các vấn đề sau đã được phát hiện và khắc phục:
- **Giải mã thực thể HTML (`html.unescape`):** Dữ liệu gốc chứa các chuỗi như `&amp;`, `&lt;`, `&gt;`. Nếu không gọi `html.unescape()` trước khi đếm độ dài và làm sạch văn bản, độ dài tin nhắn (`length`) bị tăng giả và từ khóa bị nhiễu bởi chữ `amp`. Đã xử lý triệt để ngay đầu hàm `extract_features()`.
- **Bổ sung ký tự tiền tệ Anh (`£`) và Euro (`€`):** Bộ dữ liệu SMS Spam Collection gốc có nguồn gốc từ Anh nên xuất hiện rất nhiều ký tự `£` (ví dụ `£2,000`). Regex ban đầu chỉ bắt `$` đã bỏ sót tín hiệu quan trọng này; đã mở rộng thành `r'[\$£€]'` cho `currency_count` và giữ `£` trong `clean_text`.
- **Chuyển đổi đường dẫn cứng Google Drive sang `pathlib.Path`:** Bản nháp Colab dùng `/content/drive/MyDrive/...`, không chạy được cục bộ. Đã chuyển sang `PROJECT_ROOT = CWD.parent if CWD.name == 'notebooks' else CWD` để chạy ổn định ở cả thư mục gốc lẫn bên trong `notebooks/`.
- **Khắc phục cảnh báo/tương thích `seaborn.boxplot` & `LinearSVC`:** Truyền `hue='label', legend=False` khi dùng `palette` trong `seaborn` và cấu hình `LinearSVC(dual='auto', max_iter=3000)` để tránh cảnh báo deprecation/hội tụ.

## 5. Kiểm chứng bằng Unit Test (`assert`) & Ablation Study
Thay vì tin tưởng mù quáng vào code AI sinh ra, toàn bộ pipeline được khóa chặt bằng các kiểm chứng tự động:
- **Unit tests (`assert`):** Kiểm tra tồn tại `data/spam_emails.csv`, kiểm tra `0` NaN, `0` dòng trùng lặp sau `drop_duplicates`, kiểm tra `len(set(train_df.index).intersection(set(test_df.index))) == 0`, kiểm tra đúng `4,135` Train / `1,034` Test, đúng 4 cột đầu ra sau `extract_features`, và đầu ra `y_pred` hợp lệ.
- **Ablation Study:** Chạy đối chứng `LinearSVC` trên Terminal chứng minh việc bổ sung 3 đặc trưng số (`length`, `exclamation_count`, `currency_count`) giúp tăng `Test_F1` từ `0.9187` lên `0.9280` (`+0.0093`) và `CV_F1` từ `0.9252` lên `0.9434` (`+0.0182`).

## 6. Xác minh thực thi độc lập (Reproducibility Verification)
- Toàn bộ notebook `notebooks/PersonA_Spam.ipynb` đã được thực thi trực tiếp qua lệnh:
  `python -m jupyter nbconvert --to notebook --execute --inplace notebooks/PersonA_Spam.ipynb`
- Mọi số liệu báo cáo trong `README.md` và `docs/DESIGN.md` đều được trích xuất nguyên văn từ kết quả chạy thật trên máy (`outputs/results_A.csv`, `outputs/eda_train.png` và log của notebook).

## 7. Cam kết trách nhiệm của sinh viên
Sinh viên đã đọc hiểu toàn bộ kiến trúc `src/features.py` và từng cell của `notebooks/PersonA_Spam.ipynb`, nắm vững lý do kỹ thuật của việc chống Data Leakage, biến đổi `np.log1p` + `RobustScaler`, tối ưu `F1-score` trên dữ liệu lệch nhãn, và sẵn sàng giải trình trực tiếp khi vấn đáp.
