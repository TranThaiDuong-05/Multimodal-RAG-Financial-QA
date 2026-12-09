import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.ticker as ticker
import config

sns.set_theme(style="whitegrid")
plt.rcParams.update({'font.size': 10, 'font.family': 'sans-serif'})


class MultimodalRAGPipeline:
    """Hệ thống xử lý hỏi đáp tài chính đa phương thức (ML Router + Pandas + CLIP)."""

    def __init__(self, df, data_loaded, vectorizer, trained_models, model_metrics, clip_verifier):
        self.df = df
        self.data_loaded = data_loaded
        self.vectorizer = vectorizer
        self.trained_models = trained_models
        self.model_metrics = model_metrics
        self.clip_verifier = clip_verifier

    def query(self, user_query, selected_model_name):
        if not self.data_loaded:
            return "⚠️ **Lỗi hệ thống:** Không tìm thấy tệp `application_data.csv`!", None
        if user_query.strip() == "":
            return "⚠️ **Cảnh báo:** Vui lòng nhập câu hỏi truy vấn tài chính!", None

        clf = self.trained_models[selected_model_name]
        m_stat = self.model_metrics[selected_model_name]

        # Bước 1: Định tuyến ý định bằng mô hình Học máy
        query_vec = self.vectorizer.transform([user_query.lower()])
        probs = clf.predict_proba(query_vec)[0]
        max_idx = np.argmax(probs)
        predicted_intent = clf.classes_[max_idx]
        confidence = probs[max_idx] * 100

        # Bước 2: Cơ chế chống ảo giác (Anti-Hallucination Guardrail)
        if predicted_intent == "out_of_scope" or confidence < config.CONFIDENCE_THRESHOLD:
            return (
                f"### 🛡️ CƠ CHẾ CHỐNG ẢO GIÁC ĐƯỢC KÍCH HOẠT\n"
                f"- **Tầng định tuyến (ML Router):** `{selected_model_name}` (Test Acc: **{m_stat['acc']:.2f}%**)\n"
                f"- **Nhãn phân loại:** `Ngoài phạm vi (Out-of-Scope)` — Độ tin cậy: **{confidence:.1f}%**\n\n"
                f"ℹ️ **Phản hồi hệ thống:** Câu hỏi nằm ngoài phạm vi tri thức của bộ dữ liệu **307.511 hồ sơ × 122 thuộc tính tài chính – tín dụng**. "
                f"Để đảm bảo tính xác thực tuyệt đối, hệ thống từ chối suy diễn số liệu.\n\n"
                f"💡 *Gợi ý:* Hãy thử hỏi về **nguồn thu nhập & hạn mức vay**, **rủi ro nợ xấu theo học vấn**, hoặc **top nghề nghiệp vay vốn cao nhất**."
            ), None

        retrieved_context = config.FINANCIAL_SCHEMA_DOCS[predicted_intent]
        clip_caption = config.CLIP_CHART_CAPTIONS[predicted_intent]

        # KỊCH BẢN 1: PHÂN TÍCH HẠN MỨC VAY & THU NHẬP THEO NGUỒN THU NHẬP
        if predicted_intent == "income":
            stats = self.df.groupby('NAME_INCOME_TYPE').agg(
                AVG_CREDIT=('AMT_CREDIT', 'mean'),
                AVG_INCOME=('AMT_INCOME_TOTAL', 'mean'),
                COUNT=('SK_ID_CURR', 'count')
            ).reset_index().sort_values(by='AVG_CREDIT', ascending=False).head(5)

            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 7.5))
            sns.barplot(data=stats, x='NAME_INCOME_TYPE', y='AVG_CREDIT', hue='NAME_INCOME_TYPE', palette='viridis', legend=False, ax=ax1)
            ax1.set_title('Hạn mức Tín dụng Trung bình (AMT_CREDIT) theo Nguồn Thu nhập', fontweight='bold')
            ax1.set_xlabel('')
            ax1.set_ylabel('Hạn mức vay TB (USD)', fontweight='bold')
            ax1.yaxis.set_major_formatter(ticker.StrMethodFormatter('${x:,.0f}'))
            for p in ax1.patches:
                ax1.annotate(f"${p.get_height():,.0f}", (p.get_x() + p.get_width() / 2., p.get_height()),
                             ha='center', va='bottom', fontweight='bold', fontsize=9, xytext=(0, 3), textcoords='offset points')

            sns.barplot(data=stats, x='NAME_INCOME_TYPE', y='AVG_INCOME', hue='NAME_INCOME_TYPE', palette='crest', legend=False, ax=ax2)
            ax2.set_title('Thu nhập Trung bình Hàng năm (AMT_INCOME_TOTAL) Tương ứng', fontweight='bold')
            ax2.set_xlabel('Nhóm nguồn thu nhập', fontweight='bold')
            ax2.set_ylabel('Thu nhập TB (USD)', fontweight='bold')
            ax2.yaxis.set_major_formatter(ticker.StrMethodFormatter('${x:,.0f}'))
            plt.xticks(rotation=12, ha='right')
            for p in ax2.patches:
                ax2.annotate(f"${p.get_height():,.0f}", (p.get_x() + p.get_width() / 2., p.get_height()),
                             ha='center', va='bottom', fontweight='bold', fontsize=9, xytext=(0, 3), textcoords='offset points')
            plt.tight_layout()

            clip_sim = self.clip_verifier.compute_similarity(fig, clip_caption)

            text_ans = f"""### 📊 BÁO CÁO PHÂN TÍCH TÍN DỤNG THEO NGUỒN THU NHẬP
- **Bộ định tuyến ML:** `{selected_model_name}` (Test Acc: **{m_stat['acc']:.2f}%** | Tin cậy ý định: **{confidence:.1f}%**)
- **Kiểm chứng đa phương thức (CLIP `ViT-B/32`):** Độ tương đồng Cosine $\\text{{sim}}(I, T) = \\mathbf{{{clip_sim:.4f}}}$
- **Nguồn truy xuất:** `{len(self.df):,}` hồ sơ thực tế (`{self.df.shape[1]}` cột tài chính)

> **🔍 Ngữ cảnh RAG truy xuất:** {retrieved_context}

**Kết quả tổng hợp số liệu từ cơ sở dữ liệu:**
- 🥇 **Dẫn đầu:** Nhóm **{stats.iloc[0]['NAME_INCOME_TYPE']}** có hạn mức vay trung bình đạt **${stats.iloc[0]['AVG_CREDIT']:,.0f}** (Thu nhập TB: **${stats.iloc[0]['AVG_INCOME']:,.0f}**).
- 🥈 **Vị trí thứ hai:** Nhóm **{stats.iloc[1]['NAME_INCOME_TYPE']}** đạt mức vay trung bình **${stats.iloc[1]['AVG_CREDIT']:,.0f}** (Thu nhập TB: **${stats.iloc[1]['AVG_INCOME']:,.0f}**).
- 🥉 **Các nhóm kế tiếp:** **{stats.iloc[2]['NAME_INCOME_TYPE']}** (**${stats.iloc[2]['AVG_CREDIT']:,.0f}**), **{stats.iloc[3]['NAME_INCOME_TYPE']}** (**${stats.iloc[3]['AVG_CREDIT']:,.0f}**) và **{stats.iloc[4]['NAME_INCOME_TYPE']}** (**${stats.iloc[4]['AVG_CREDIT']:,.0f}**).

*✅ Đối chiếu chéo đa phương thức: Toàn bộ số liệu khớp tuyệt đối với biểu đồ so sánh kép bên cạnh.*"""
            return text_ans, fig

        # KỊCH BẢN 2: ĐÁNH GIÁ RỦI RO NỢ XẤU THEO TRÌNH ĐỘ HỌC VẤN
        elif predicted_intent == "risk":
            risk = self.df.groupby('NAME_EDUCATION_TYPE').agg(
                RISK_RATE=('TARGET', 'mean'),
                TOTAL_APPS=('SK_ID_CURR', 'count')
            ).reset_index()
            risk['RISK_PCT'] = risk['RISK_RATE'] * 100
            risk = risk.sort_values(by='RISK_PCT', ascending=False)

            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 7.5))
            sns.barplot(data=risk, x='NAME_EDUCATION_TYPE', y='RISK_PCT', hue='NAME_EDUCATION_TYPE', palette='magma', legend=False, ax=ax1)
            ax1.set_title('Tỷ lệ Rủi ro Nợ xấu (%) theo Trình độ Học vấn', fontweight='bold')
            ax1.set_xlabel('')
            ax1.set_ylabel('Tỷ lệ nợ xấu (%)', fontweight='bold')
            for p in ax1.patches:
                ax1.annotate(f"{p.get_height():.2f}%", (p.get_x() + p.get_width() / 2., p.get_height()),
                             ha='center', va='bottom', fontweight='bold', fontsize=9, xytext=(0, 3), textcoords='offset points')

            sns.barplot(data=risk, x='NAME_EDUCATION_TYPE', y='TOTAL_APPS', hue='NAME_EDUCATION_TYPE', palette='rocket', legend=False, ax=ax2)
            ax2.set_title('Tổng Số lượng Hồ sơ Vay vốn theo Từng Nhóm Học vấn', fontweight='bold')
            ax2.set_xlabel('Trình độ học vấn', fontweight='bold')
            ax2.set_ylabel('Số lượng hồ sơ', fontweight='bold')
            ax2.yaxis.set_major_formatter(ticker.StrMethodFormatter('{x:,.0f}'))
            plt.xticks(rotation=15, ha='right')
            for p in ax2.patches:
                ax2.annotate(f"{p.get_height():,.0f}", (p.get_x() + p.get_width() / 2., p.get_height()),
                             ha='center', va='bottom', fontweight='bold', fontsize=9, xytext=(0, 3), textcoords='offset points')
            plt.tight_layout()

            clip_sim = self.clip_verifier.compute_similarity(fig, clip_caption)

            text_ans = f"""### ⚠️ BÁO CÁO ĐÁNH GIÁ RỦI RO NỢ XẤU THEO TRÌNH ĐỘ HỌC VẤN
- **Bộ định tuyến ML:** `{selected_model_name}` (Test Acc: **{m_stat['acc']:.2f}%** | Tin cậy ý định: **{confidence:.1f}%**)
- **Kiểm chứng đa phương thức (CLIP `ViT-B/32`):** Độ tương đồng Cosine $\\text{{sim}}(I, T) = \\mathbf{{{clip_sim:.4f}}}$
- **Nguồn truy xuất:** `{len(self.df):,}` hồ sơ thực tế (`{self.df.shape[1]}` cột tài chính)

> **🔍 Ngữ cảnh RAG truy xuất:** {retrieved_context}

**Kết quả phân tích tỷ lệ nợ xấu (`TARGET = 1`):**
- 🔴 **Rủi ro cao nhất:** Nhóm **{risk.iloc[0]['NAME_EDUCATION_TYPE']}** chiếm tỷ lệ nợ xấu **{risk.iloc[0]['RISK_PCT']:.2f}%** (trên {risk.iloc[0]['TOTAL_APPS']:,} hồ sơ).
- 🟠 **Đứng thứ hai:** Nhóm **{risk.iloc[1]['NAME_EDUCATION_TYPE']}** với tỷ lệ **{risk.iloc[1]['RISK_PCT']:.2f}%** (trên {risk.iloc[1]['TOTAL_APPS']:,} hồ sơ).
- 🟢 **An toàn nhất:** Nhóm **{risk.iloc[-1]['NAME_EDUCATION_TYPE']}** có tỷ lệ rủi ro thấp nhất, chỉ đạt **{risk.iloc[-1]['RISK_PCT']:.2f}%**.

*✅ Đối chiếu chéo đa phương thức: Tỷ lệ rủi ro và quy mô mẫu được trực quan hóa tại biểu đồ bên cạnh.*"""
            return text_ans, fig

        # KỊCH BẢN 3: TOP NGHỀ NGHIỆP CÓ HẠN MỨC TÍN DỤNG CAO NHẤT
        elif predicted_intent == "occupation":
            occ = self.df.dropna(subset=['OCCUPATION_TYPE']).groupby('OCCUPATION_TYPE').agg(
                AVG_CREDIT=('AMT_CREDIT', 'mean'),
                AVG_ANNUITY=('AMT_ANNUITY', 'mean')
            ).reset_index().sort_values(by='AVG_CREDIT', ascending=False).head(5)

            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 7.5))
            sns.barplot(data=occ, x='OCCUPATION_TYPE', y='AVG_CREDIT', hue='OCCUPATION_TYPE', palette='coolwarm', legend=False, ax=ax1)
            ax1.set_title('Top 5 Nghề nghiệp có Hạn mức Tín dụng Trung bình (AMT_CREDIT) Cao nhất', fontweight='bold')
            ax1.set_xlabel('')
            ax1.set_ylabel('Hạn mức vay TB (USD)', fontweight='bold')
            ax1.yaxis.set_major_formatter(ticker.StrMethodFormatter('${x:,.0f}'))
            for p in ax1.patches:
                ax1.annotate(f"${p.get_height():,.0f}", (p.get_x() + p.get_width() / 2., p.get_height()),
                             ha='center', va='bottom', fontweight='bold', fontsize=9, xytext=(0, 3), textcoords='offset points')

            sns.barplot(data=occ, x='OCCUPATION_TYPE', y='AVG_ANNUITY', hue='OCCUPATION_TYPE', palette='Blues_r', legend=False, ax=ax2)
            ax2.set_title('Niên kim Thanh toán Định kỳ Trung bình (AMT_ANNUITY) Tương ứng', fontweight='bold')
            ax2.set_xlabel('Nhóm nghề nghiệp chuyên môn', fontweight='bold')
            ax2.set_ylabel('Niên kim TB (USD)', fontweight='bold')
            ax2.yaxis.set_major_formatter(ticker.StrMethodFormatter('${x:,.0f}'))
            plt.xticks(rotation=12, ha='right')
            for p in ax2.patches:
                ax2.annotate(f"${p.get_height():,.0f}", (p.get_x() + p.get_width() / 2., p.get_height()),
                             ha='center', va='bottom', fontweight='bold', fontsize=9, xytext=(0, 3), textcoords='offset points')
            plt.tight_layout()

            clip_sim = self.clip_verifier.compute_similarity(fig, clip_caption)

            text_ans = f"""### 💼 BÁO CÁO TOP 5 NGHỀ NGHIỆP CÓ HẠN MỨC TÍN DỤNG CAO NHẤT
- **Bộ định tuyến ML:** `{selected_model_name}` (Test Acc: **{m_stat['acc']:.2f}%** | Tin cậy ý định: **{confidence:.1f}%**)
- **Kiểm chứng đa phương thức (CLIP `ViT-B/32`):** Độ tương đồng Cosine $\\text{{sim}}(I, T) = \\mathbf{{{clip_sim:.4f}}}$
- **Nguồn truy xuất:** `{len(self.df):,}` hồ sơ thực tế (`{self.df.shape[1]}` cột tài chính)

> **🔍 Ngữ cảnh RAG truy xuất:** {retrieved_context}

**Xếp hạng nhóm nghề nghiệp dẫn đầu về giá trị khoản vay:**
- 🥇 **Dẫn đầu:** Nhóm **{occ.iloc[0]['OCCUPATION_TYPE']}** đạt hạn mức vay trung bình **${occ.iloc[0]['AVG_CREDIT']:,.0f}** (Niên kim trả góp TB: **${occ.iloc[0]['AVG_ANNUITY']:,.0f}/năm**).
- 🥈 **Vị trí thứ hai:** Nhóm **{occ.iloc[1]['OCCUPATION_TYPE']}** đạt **${occ.iloc[1]['AVG_CREDIT']:,.0f}** (Niên kim TB: **${occ.iloc[1]['AVG_ANNUITY']:,.0f}/năm**).
- 🥉 **Các vị trí tiếp theo:** **{occ.iloc[2]['OCCUPATION_TYPE']}** (**${occ.iloc[2]['AVG_CREDIT']:,.0f}**), **{occ.iloc[3]['OCCUPATION_TYPE']}** (**${occ.iloc[3]['AVG_CREDIT']:,.0f}**) và **{occ.iloc[4]['OCCUPATION_TYPE']}** (**${occ.iloc[4]['AVG_CREDIT']:,.0f}**).

*✅ Đối chiếu chéo đa phương thức: Tọa độ hạn mức vay và niên kim được biểu diễn song song bên cạnh.*"""
            return text_ans, fig