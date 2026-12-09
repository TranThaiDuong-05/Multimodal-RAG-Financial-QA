import gradio as gr


def launch_gradio_app(rag_pipeline):
    """Khởi tạo và chạy giao diện web tương tác Gradio."""
    custom_theme = gr.themes.Soft(primary_hue="blue", secondary_hue="indigo")

    with gr.Blocks(theme=custom_theme, title="Multimodal RAG Tài chính") as demo:
        gr.Markdown("<h1 style='text-align: center;'>🏦 Hệ thống Multimodal RAG - Hỏi đáp Tài liệu Tài chính</h1>")

        with gr.Row():
            with gr.Column(scale=3):
                user_input = gr.Textbox(
                    lines=2,
                    show_label=False,
                    placeholder="🔍 Nhập câu hỏi phân tích tài chính – tín dụng tại đây..."
                )
            with gr.Column(scale=2):
                model_dropdown = gr.Dropdown(
                    choices=list(rag_pipeline.trained_models.keys()),
                    value="Logistic Regression",
                    label="⚙️ Chọn mô hình định tuyến (ML Router)"
                )
            with gr.Column(scale=1):
                submit_btn = gr.Button("🚀 Truy xuất & Phân tích", variant="primary")

        gr.Examples(
            examples=[
                ["Phân tích hạn mức vay trung bình theo nhóm nguồn thu nhập", "Logistic Regression"],
                ["Đánh giá tỷ lệ rủi ro nợ xấu theo trình độ học vấn", "SVM (LinearSVC)"],
                ["Top 5 nghề nghiệp có hạn mức tín dụng trung bình cao nhất", "Multinomial Naïve Bayes"],
                ["Cho biết giá cổ phiếu của tập đoàn Apple hôm nay", "Logistic Regression"]
            ],
            inputs=[user_input, model_dropdown],
            label="💡 Câu hỏi gợi ý (Chọn nhanh để thử nghiệm các mô hình định tuyến):"
        )

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 📋 KẾT QUẢ TRUY XUẤT & TỔNG HỢP (RAG + CLIP)")
                text_output = gr.Markdown()
            with gr.Column(scale=1):
                gr.Markdown("### 📊 BIỂU ĐỒ ĐỐI CHIẾU CHÉO (MULTIMODAL GROUNDING)")
                plot_output = gr.Plot(show_label=False)

        submit_btn.click(
            fn=rag_pipeline.query,
            inputs=[user_input, model_dropdown],
            outputs=[text_output, plot_output]
        )
        user_input.submit(
            fn=rag_pipeline.query,
            inputs=[user_input, model_dropdown],
            outputs=[text_output, plot_output]
        )

    demo.launch(share=True)