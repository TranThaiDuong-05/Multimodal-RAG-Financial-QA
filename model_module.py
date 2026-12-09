import io
import torch
import torch.nn as nn
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
import config


class MultimodalCLIPVerifier:
    """Mô hình nhúng đa phương thức CLIP để kiểm chứng tương đồng ảnh biểu đồ - văn bản."""

    def __init__(self, model_name=config.CLIP_MODEL_NAME, device=config.DEVICE):
        print(f"⏳ Đang tải mô hình nhúng đa phương thức CLIP ({model_name})...")
        self.device = device
        self.model = CLIPModel.from_pretrained(model_name).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model.eval()
        print(f"✅ Đã nạp thành công mô hình CLIP trên thiết bị: {self.device.upper()}")

    def compute_similarity(self, fig, caption_text):
        """Tính độ tương đồng Cosine sim(I, T) giữa hình ảnh biểu đồ (I) và văn bản (T)."""
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
        buf.seek(0)
        pil_img = Image.open(buf).convert("RGB")

        inputs = self.processor(
            text=[caption_text],
            images=pil_img,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=config.CLIP_MAX_LEN
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            img_emb = outputs.image_embeds / outputs.image_embeds.norm(p=2, dim=-1, keepdim=True)
            txt_emb = outputs.text_embeds / outputs.text_embeds.norm(p=2, dim=-1, keepdim=True)
            cos_sim = torch.matmul(img_emb, txt_emb.t()).item()

        return cos_sim


class TextLSTMClassifier(nn.Module):
    """Mô hình mạng nơ-ron hồi quy LSTM đối chứng."""

    def __init__(self, vocab_size, embed_dim, hidden_dim, num_classes):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        emb = self.embedding(x)
        _, (h_n, _) = self.lstm(emb)
        return self.fc(h_n[-1])


def get_ml_routing_models():
    """Khởi tạo 3 mô hình Học máy truyền thống làm bộ định tuyến truy vấn."""
    model_nb = MultinomialNB(alpha=config.NB_ALPHA)
    model_lr = LogisticRegression(max_iter=config.LR_MAX_ITER, random_state=config.RANDOM_STATE)
    base_svm = LinearSVC(dual=False, max_iter=config.SVM_MAX_ITER, random_state=config.RANDOM_STATE)
    model_svm = CalibratedClassifierCV(base_svm, cv=config.SVM_CV)

    return {
        "Multinomial Naïve Bayes": model_nb,
        "Logistic Regression": model_lr,
        "SVM (LinearSVC)": model_svm
    }