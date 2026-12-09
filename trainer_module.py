import torch
import torch.nn as nn
import config
from model_module import get_ml_routing_models, TextLSTMClassifier


def train_ml_models(X_train_tfidf, y_train):
    """Huấn luyện toàn bộ các mô hình định tuyến ML."""
    models = get_ml_routing_models()
    for name, model in models.items():
        model.fit(X_train_tfidf, y_train)
    return models


def train_lstm_model(X_train_seq, y_train_seq, vocab_size, num_classes):
    """Huấn luyện mô hình đối chứng Deep Learning LSTM."""
    torch.manual_seed(config.RANDOM_STATE)
    lstm_model = TextLSTMClassifier(
        vocab_size=vocab_size,
        embed_dim=config.LSTM_EMBED_DIM,
        hidden_dim=config.LSTM_HIDDEN_DIM,
        num_classes=num_classes
    )
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(lstm_model.parameters(), lr=config.LSTM_LR)

    lstm_model.train()
    for _ in range(config.LSTM_EPOCHS):
        optimizer.zero_grad()
        out = lstm_model(X_train_seq)
        loss = criterion(out, y_train_seq)
        loss.backward()
        optimizer.step()

    return lstm_model