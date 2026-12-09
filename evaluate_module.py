import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def evaluate_ml_models(models, X_test_tfidf, y_test, show_plots=True):
    """Đánh giá và in báo cáo chi tiết các mô hình ML trên tập Test."""
    print("\n" + "=" * 72)
    print("BÁO CÁO HUẤN LUYỆN & ĐÁNH GIÁ CÁC MÔ HÌNH ĐỊNH TUYẾN (TF-IDF + ML)")
    print("=" * 72)

    model_metrics = {}
    y_pred_lr = None

    for name, model in models.items():
        y_pred = model.predict(X_test_tfidf)
        acc = accuracy_score(y_test, y_pred) * 100
        model_metrics[name] = {"acc": acc}
        print(f"\n📌 Mô hình: {name} | Accuracy: {acc:.2f}%")
        print(classification_report(y_test, y_pred, digits=4, zero_division=0))

        if name == "Logistic Regression":
            y_pred_lr = y_pred

    if show_plots and y_pred_lr is not None:
        lr_model = models["Logistic Regression"]
        cm = confusion_matrix(y_test, y_pred_lr, labels=lr_model.classes_)
        plt.figure(figsize=(7, 5.5))
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=lr_model.classes_,
            yticklabels=lr_model.classes_
        )
        plt.title("Confusion Matrix - Bộ định tuyến truy vấn (TF-IDF + Logistic Regression)", fontweight="bold", pad=12)
        plt.xlabel("Nhãn dự đoán (Predicted)", fontweight="bold")
        plt.ylabel("Nhãn thực tế (Actual)", fontweight="bold")
        plt.tight_layout()
        plt.show()

    return model_metrics


def evaluate_lstm_and_compare(lstm_model, X_test_seq, y_test_seq, model_metrics, show_plots=True):
    """Đánh giá mô hình LSTM và vẽ biểu đồ cột so sánh 4 mô hình."""
    lstm_model.eval()
    with torch.no_grad():
        lstm_preds = torch.argmax(lstm_model(X_test_seq), dim=1)
        lstm_acc = (lstm_preds == y_test_seq).float().mean().item() * 100

    print(f"\n📌 Mô hình đối chứng Deep Learning: LSTM (PyTorch) | Accuracy: {lstm_acc:.2f}%")

    if show_plots:
        model_names_chart = ["Naive Bayes", "Logistic Regression", "SVM", "LSTM"]
        accuracies_chart = [
            model_metrics["Multinomial Naïve Bayes"]["acc"],
            model_metrics["Logistic Regression"]["acc"],
            model_metrics["SVM (LinearSVC)"]["acc"],
            lstm_acc
        ]

        plt.style.use("default")
        fig_comp, ax_comp = plt.subplots(figsize=(6.5, 5.5))
        bars = ax_comp.bar(model_names_chart, accuracies_chart, color="#1f77b4", width=0.72)

        ax_comp.set_title("So sánh kết quả mô hình", fontsize=13, pad=10)
        ax_comp.set_ylabel("Accuracy %", fontsize=11)
        ax_comp.set_ylim(0, 105)

        for bar in bars:
            height = bar.get_height()
            ax_comp.annotate(
                f"{height:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3), textcoords="offset points",
                ha="center", va="bottom", fontsize=9.5
            )

        plt.tight_layout()
        plt.show()

    return lstm_acc