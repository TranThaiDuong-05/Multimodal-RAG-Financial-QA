# Multimodal RAG for Financial Document Question Answering

**Final Term Project** – Course: **Introduction to Machine Learning (2026IE46)**  
**Institution:** Quy Nhon University (QNU)  
**Instructor:** Dr. Le Quang Hung

---

## 1. Overview & Motivation
Financial and credit risk datasets typically contain hundreds of thousands of tabular records paired with complex domain schemas and analytical visualizations. Standard Large Language Models (LLMs) or text-only Retrieval-Augmented Generation (RAG) pipelines frequently suffer from **hallucination** when answering out-of-scope queries and lack cross-modal verification between generated charts and textual explanations.

This project implements an end-to-end **Multimodal RAG (Retrieval-Augmented Generation)** system for large-scale financial and credit risk question answering, featuring:
1. **Intent Routing & Anti-Hallucination Guardrail:** A supervised Machine Learning router (`TF-IDF` + `Logistic Regression`, `Linear SVM`, `Multinomial Naïve Bayes`) benchmarked against a Deep Learning baseline (`PyTorch LSTM`) to classify user intents (`income`, `risk`, `occupation`, `out_of_scope`) and reject out-of-domain queries before generation.
2. **Schema-Aware Retrieval & Statistical Synthesis:** Grounded retrieval over the financial database schema (`application_data.csv`), dynamically computing aggregated metrics and generating dual analytical visualizations (bar charts & distribution plots).
3. **Multimodal Grounding Verification via CLIP:** Uses OpenAI's **CLIP (`openai/clip-vit-base-patch32`)** to compute the cosine similarity between the generated visual chart $I$ and the synthesized textual answer $T$, ensuring cross-modal semantic consistency.
4. **Interactive Web Deployment:** Built with **Gradio Blocks** (`deploy_app/app.py`) for real-time querying, model switching, chart rendering, and CLIP alignment inspection.

---

## 2. System Architecture & Methodology

```text
User Query (Natural Language)
       │
       ▼
┌─────────────────────────────────────────┐
│  1. Intent Router (TF-IDF + ML / LSTM)  │
│  Classes: income | risk | occupation |  │
│           out_of_scope                  │
└──────┬──────────────────────────┬───────┘
       │ (out_of_scope)           │ (In-Domain)
       ▼                          ▼
┌─────────────────────┐  ┌───────────────────────────────────────┐
│ Anti-Hallucination  │  │  2. Financial Data & Schema Retriever │
│ Guardrail Response  │  │  Aggregates metrics from 307,511 rows │
└─────────────────────┘  └──────────────────┬────────────────────┘
                                            │
                         ┌──────────────────┴────────────────────┐
                         ▼                                       ▼
          ┌─────────────────────────────┐         ┌─────────────────────────────┐
          │ 3a. Textual Answer & Stats  │         │ 3b. Dual Analytical Charts  │
          └──────────────┬──────────────┘         └──────────────┬──────────────┘
                         │                                       │
                         └──────────────────┬────────────────────┘
                                            ▼
                         ┌───────────────────────────────────────┐
                         │ 4. Multimodal Grounding (CLIP ViT-B32)│
                         │    Cosine Similarity: sim(I, T)       │
                         └──────────────────┬────────────────────┘
                                            │
                                            ▼
                         ┌───────────────────────────────────────┐
                         │ 5. Gradio Web Interface               │
                         └───────────────────────────────────────┘