from data_loader import load_financial_dataset, prepare_routing_data, prepare_lstm_sequences
from model_module import MultimodalCLIPVerifier
from trainer_module import train_ml_models, train_lstm_model
from evaluate_module import evaluate_ml_models, evaluate_lstm_and_compare
from inference_module import MultimodalRAGPipeline
from deploy_app.app import launch_gradio_app


def build_system(show_eval_plots=True):
    # 1. Nạp dữ liệu & chuẩn bị tập huấn luyện
    df, data_loaded = load_financial_dataset()
    X_train, X_test, y_train, y_test, X_train_tfidf, X_test_tfidf, vectorizer = prepare_routing_data()
    X_train_seq, y_train_seq, X_test_seq, y_test_seq, vocab, label_to_idx = prepare_lstm_sequences(
        X_train, X_test, y_train, y_test
    )

    # 2. Huấn luyện các mô hình định tuyến ML & mô hình đối chứng LSTM
    trained_models = train_ml_models(X_train_tfidf, y_train)
    lstm_model = train_lstm_model(X_train_seq, y_train_seq, len(vocab), len(label_to_idx))

    # 3. Đánh giá và so sánh hiệu năng
    model_metrics = evaluate_ml_models(trained_models, X_test_tfidf, y_test, show_plots=show_eval_plots)
    evaluate_lstm_and_compare(lstm_model, X_test_seq, y_test_seq, model_metrics, show_plots=show_eval_plots)

    # 4. Khởi tạo bộ kiểm chứng CLIP & Pipeline RAG
    clip_verifier = MultimodalCLIPVerifier()
    rag_pipeline = MultimodalRAGPipeline(
        df=df,
        data_loaded=data_loaded,
        vectorizer=vectorizer,
        trained_models=trained_models,
        model_metrics=model_metrics,
        clip_verifier=clip_verifier
    )
    return rag_pipeline


if __name__ == "__main__":
    pipeline = build_system(show_eval_plots=True)
    launch_gradio_app(pipeline)