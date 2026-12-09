import torch

# Thiết bị & Mô hình nhúng đa phương thức
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"
CLIP_MAX_LEN = 77

# Đường dẫn dữ liệu
DATA_PATH = "application_data.csv"

# Siêu tham số chia dữ liệu & huấn luyện
TEST_SIZE = 0.25
RANDOM_STATE = 42
TFIDF_NGRAM_RANGE = (1, 2)

# Siêu tham số mô hình định tuyến ML & LSTM
NB_ALPHA = 0.5
LR_MAX_ITER = 1000
SVM_MAX_ITER = 2000
SVM_CV = 3

LSTM_MAX_LEN = 15
LSTM_EMBED_DIM = 32
LSTM_HIDDEN_DIM = 32
LSTM_LR = 0.01
LSTM_EPOCHS = 25

# Ngưỡng chống ảo giác (Anti-Hallucination)
CONFIDENCE_THRESHOLD = 35.0

# Tri thức Schema tài chính (RAG Knowledge Context)
FINANCIAL_SCHEMA_DOCS = {
    "income": (
        "Trường `NAME_INCOME_TYPE` phân loại nguồn thu nhập khách hàng (Doanh nhân, Công chức, Lao động phổ thông, "
        "Nghỉ thai sản, Hưu trí...); `AMT_CREDIT` biểu thị tổng hạn mức tín dụng được phê duyệt (USD) và "
        "`AMT_INCOME_TOTAL` là tổng thu nhập khai báo hàng năm."
    ),
    "risk": (
        "Trường mục tiêu `TARGET` phản ánh trạng thái rủi ro thanh toán (1: Khách hàng gặp khó khăn/nợ xấu; "
        "0: Thanh toán đúng hạn), đối chiếu chéo với trường `NAME_EDUCATION_TYPE` (Trình độ học vấn cao nhất)."
    ),
    "occupation": (
        "Trường `OCCUPATION_TYPE` định danh nhóm nghề nghiệp chuyên môn (Quản lý, Kế toán, Nhân viên IT, "
        "Lao động kỹ thuật...), kết hợp `AMT_CREDIT` (hạn mức vay) và `AMT_ANNUITY` (niên kim trả góp định kỳ)."
    )
}

CLIP_CHART_CAPTIONS = {
    "income": "Bar chart comparing average credit loan amount and annual income across income types",
    "risk": "Bar chart showing loan default risk percentage and application count by education level",
    "occupation": "Bar chart ranking top 5 occupations with highest average credit limit and annuity"
}