import os
import urllib.request
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
import config

DATASET_RELEASE_URL = (
    "https://github.com/TranThaiDuong-05/Multimodal-RAG-Financial-QA/releases/download/v1.0/application_data.csv"
)

TRAINING_QUERIES = [
    # Nhóm 1: Nguồn thu nhập & Hạn mức vay (income)
    ("Phân tích hạn mức vay trung bình theo nhóm nguồn thu nhập", "income"),
    ("Nhóm khách hàng có nguồn thu nhập nào được cấp hạn mức tín dụng cao nhất", "income"),
    ("So sánh mức vay trung bình theo từng loại thu nhập", "income"),
    ("Thống kê thu nhập và số tiền vay của hồ sơ tín dụng", "income"),
    ("Truy xuất dữ liệu income và hạn mức vay", "income"),
    ("Nguồn thu nhập nào vay nhiều tiền nhất", "income"),
    ("Hạn mức tín dụng theo nhóm thu nhập", "income"),
    ("Mức thu nhập trung bình của khách hàng vay vốn", "income"),
    ("Thống kê khoản vay theo loại hình thu nhập", "income"),
    ("So sánh hạn mức tín dụng giữa các nhóm nguồn thu", "income"),
    ("Nhóm nguồn thu nhập nào có tỷ lệ vay trên thu nhập cao nhất", "income"),
    ("Phân tích sức vay theo phân loại thu nhập khách hàng", "income"),

    # Nhóm 2: Rủi ro nợ xấu & Trình độ học vấn (risk)
    ("Đánh giá tỷ lệ rủi ro nợ xấu theo trình độ học vấn", "risk"),
    ("Trình độ học vấn ảnh hưởng thế nào đến tỷ lệ nợ xấu", "risk"),
    ("Nhóm học vấn nào có rủi ro thanh toán cao nhất và thấp nhất", "risk"),
    ("Phân tích tỷ lệ rủi ro vỡ nợ trên toàn bộ hồ sơ", "risk"),
    ("Thống kê mức độ rủi ro tín dụng theo bằng cấp học vấn", "risk"),
    ("Tỷ lệ nợ xấu target theo từng cấp độ học vấn", "risk"),
    ("Học vấn có liên quan đến khả năng trả nợ không", "risk"),
    ("Nhóm khách hàng nào dễ gặp rủi ro nợ xấu nhất", "risk"),
    ("Kiểm tra tỷ lệ nợ xấu trong dữ liệu ngân hàng", "risk"),
    ("Đánh giá rủi ro tín dụng theo trình độ đào tạo", "risk"),
    ("So sánh rủi ro vỡ nợ giữa đại học và trung học", "risk"),
    ("Phân tích biến target rủi ro tín dụng theo học vấn", "risk"),

    # Nhóm 3: Nghề nghiệp & Hạn mức tín dụng (occupation)
    ("Top 5 nghề nghiệp có hạn mức tín dụng trung bình cao nhất", "occupation"),
    ("Những ngành nghề nào có mức vay tín dụng cao nhất", "occupation"),
    ("Liệt kê các nghề nghiệp dẫn đầu về giá trị khoản vay", "occupation"),
    ("Truy xuất dữ liệu nghề nghiệp occupation vay vốn cao", "occupation"),
    ("So sánh hạn mức cấp vốn trung bình giữa các ngành nghề", "occupation"),
    ("Nghề nghiệp nào được ngân hàng cho vay nhiều nhất", "occupation"),
    ("Thống kê khoản vay theo nhóm công việc chuyên môn", "occupation"),
    ("Xếp hạng nghề nghiệp theo hạn mức tín dụng", "occupation"),
    ("Công việc nào có giá trị hợp đồng vay lớn nhất", "occupation"),
    ("Phân tích hạn mức vay vốn theo ngành nghề", "occupation"),
    ("Top ngành nghề có niên kim trả góp và hạn mức vay cao", "occupation"),
    ("Nhóm nghề nghiệp chuyên môn nào vay vốn lớn nhất", "occupation"),

    # Nhóm 4: Ngoài phạm vi tri thức (out_of_scope)
    ("Cho biết giá cổ phiếu của tập đoàn Apple hôm nay", "out_of_scope"),
    ("Thống kê doanh thu xuất khẩu thủy sản của Việt Nam", "out_of_scope"),
    ("Dự đoán tỷ giá ngoại tệ đô la Mỹ tuần tới", "out_of_scope"),
    ("Thời tiết tại Hà Nội ngày mai như thế nào", "out_of_scope"),
    ("Giá vàng SJC hôm nay tăng hay giảm", "out_of_scope"),
    ("Lãi suất tiết kiệm tại ngân hàng Vietcombank", "out_of_scope"),
    ("Tình hình thị trường bất động sản năm nay", "out_of_scope"),
    ("Doanh thu ngành y tế và dược phẩm toàn cầu", "out_of_scope"),
    ("Kết quả bóng đá ngoại hạng Anh tối qua", "out_of_scope"),
    ("Cách nấu món phở bò truyền thống", "out_of_scope"),
    ("Giá xăng dầu thế giới hôm nay bao nhiêu", "out_of_scope"),
    ("Tóm tắt tiểu thuyết chiến tranh và hòa bình", "out_of_scope"),
]


def load_financial_dataset(filepath=config.DATA_PATH):
    """Nạp cơ sở dữ liệu tài chính quy mô lớn từ file CSV (tự động tải từ GitHub Release nếu chưa có)."""
    if not os.path.exists(filepath):
        try:
            print("⏳ Chưa có dữ liệu cục bộ, đang tự động tải application_data.csv từ GitHub Releases...")
            urllib.request.urlretrieve(DATASET_RELEASE_URL, filepath)
            print("✅ Tải dữ liệu hoàn tất!")
        except Exception as e:
            print(f"⚠️ Không thể tự động tải dữ liệu: {e}")

    try:
        df = pd.read_csv(filepath)
        print(f"✅ Đã nạp thành công cơ sở dữ liệu: {df.shape[0]:,} dòng × {df.shape[1]} cột.")
        return df, True
    except Exception:
        print(f"⚠️ Chưa tìm thấy tệp '{filepath}'.")
        return None, False


def prepare_routing_data():
    """Chia tập Train/Test và biểu diễn đặc trưng TF-IDF."""
    queries_text = [q[0].lower() for q in TRAINING_QUERIES]
    queries_label = [q[1] for q in TRAINING_QUERIES]

    X_train, X_test, y_train, y_test = train_test_split(
        queries_text,
        queries_label,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=queries_label
    )

    vectorizer = TfidfVectorizer(ngram_range=config.TFIDF_NGRAM_RANGE)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    return X_train, X_test, y_train, y_test, X_train_tfidf, X_test_tfidf, vectorizer


def prepare_lstm_sequences(X_train, X_test, y_train, y_test, max_len=config.LSTM_MAX_LEN):
    """Xây dựng từ điển và mã hóa chuỗi cho mô hình đối chứng LSTM."""
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for text in X_train:
        for word in text.split():
            if word not in vocab:
                vocab[word] = len(vocab)

    label_to_idx = {label: idx for idx, label in enumerate(sorted(set(y_train)))}

    def encode_texts(texts):
        encoded = []
        for text in texts:
            tokens = [vocab.get(w, 1) for w in text.split()[:max_len]]
            tokens += [0] * (max_len - len(tokens))
            encoded.append(tokens)
        return torch.tensor(encoded, dtype=torch.long)

    X_train_seq = encode_texts(X_train)
    y_train_seq = torch.tensor([label_to_idx[l] for l in y_train], dtype=torch.long)
    X_test_seq = encode_texts(X_test)
    y_test_seq = torch.tensor([label_to_idx[l] for l in y_test], dtype=torch.long)

    return X_train_seq, y_train_seq, X_test_seq, y_test_seq, vocab, label_to_idx