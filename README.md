# Ứng dụng Multimodal RAG trong Hỏi đáp Tài liệu Tài chính

Tiểu luận cuối kỳ học phần **Nhập môn Học máy (2026IE46)** – Trường Đại học Quy Nhơn.

## 1. Giới thiệu đề tài
Tiểu luận xây dựng hệ thống **Multimodal RAG (Retrieval-Augmented Generation)** phục vụ truy vấn và phân tích dữ liệu tài chính – tín dụng quy mô lớn kết hợp kiểm chứng đa phương thức:
* **Tầng định tuyến ý định (ML Router):** Sử dụng TF-IDF kết hợp các mô hình Học máy (`Logistic Regression`, `SVM`, `Multinomial Naïve Bayes`) và đối chứng với mạng Deep Learning (`LSTM`) để phân loại truy vấn người dùng và kích hoạt cơ chế **Chống ảo giác (Anti-Hallucination Guardrail)** khi câu hỏi nằm ngoài phạm vi tri thức.
* **Truy xuất & Trực quan hóa dữ liệu:** Truy xuất ngữ cảnh schema tài chính và tổng hợp số liệu trực tiếp từ cơ sở dữ liệu thực tế, đồng thời sinh biểu đồ phân tích kép.
* **Kiểm chứng đa phương thức (Multimodal Grounding):** Sử dụng mô hình **CLIP (`openai/clip-vit-base-patch32`)** để tính độ tương đồng Cosine $\text{sim}(I, T)$ giữa hình ảnh biểu đồ sinh ra và mô tả ngữ nghĩa nhằm đảm bảo tính nhất quán đa phương thức.

## 2. Cấu trúc dự án

```text
Multimodal-RAG-Financial-QA/
├── deploy_app/
│   └── app.py              # Giao diện web tương tác Gradio Blocks
├── config.py               # Cấu hình tham số mô hình, siêu tham số & tri thức Schema
├── data_loader.py          # Nạp dữ liệu CSV, tự động tải từ Releases, chia Train/Test & TF-IDF
├── model_module.py         # Định nghĩa mô hình CLIP, kiến trúc LSTM và các bộ phân loại ML
├── trainer_module.py       # Huấn luyện các mô hình định tuyến ML và mô hình đối chứng LSTM
├── evaluate_module.py      # Đánh giá Accuracy, Classification Report, Confusion Matrix & biểu đồ so sánh
├── inference_module.py     # Luồng xử lý Multimodal RAG, chống ảo giác & sinh biểu đồ trực quan
├── main.py                 # File điều phối chính toàn bộ hệ thống
└── requirements.txt        # Danh sách thư viện phụ thuộc