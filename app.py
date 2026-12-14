"""Streamlit interactive ABSA simulation & evaluation dashboard for Genshin Impact 7.3."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
import streamlit as st

from aspect_dict import ASPECT_ORDER, extract_comment_aspects
from config import (
    BEST_MODEL_PATH,
    DEFAULT_STEMMER,
    FIGURES_DIR,
    MODEL_METADATA_PATH,
    VECTORIZER_PATH,
)
from preprocess_comments import (
    build_absa_stopwords,
    build_stemmer,
    case_fold,
    clean_text,
    ensure_nltk_resources,
    normalize_text,
    remove_stopwords,
    tokenize_and_stem,
)

st.set_page_config(
    page_title="ABSA Genshin Impact 7.3 — Demo & Evaluasi",
    page_icon="✨",
    layout="wide",
)

ID_TO_LABEL: dict[int, str] = {0: "Negative", 1: "Neutral", 2: "Positive"}
SENTIMENT_COLORS: dict[str, tuple[str, str]] = {
    "Positive": ("#E8F5E9", "#2E7D32"),
    "Neutral": ("#ECEFF1", "#455A64"),
    "Negative": ("#FFEBEE", "#C62828"),
}

EXAMPLE_COMMENTS: dict[str, str] = {
    "— Pilih contoh komentar —": "",
    "1. Multi-Aspek (Characters + Story_Lore | Positif)": (
        "NGL Varka's design and animations look sooo clean!! Can't wait for the Snezhnaya archon quest lore drop!"
    ),
    "2. System_Rewards (Positif)": (
        "Thank you for the 300 primogems redeem codes and the artifact QoL update, huge W!"
    ),
    "3. Events_Gameplay (Negatif)": (
        "Honestly this new minigame event and boss combat mode feel super boring and repetitive, not hyped at all."
    ),
    "4. Story_Lore (Netral)": (
        "Waiting to see how the traveler sibling ending scene connects to the 7.3 trailer."
    ),
    "5. Characters (Negatif / Kekhawatiran Kit)": (
        "I don't like her kit and constellations, feels way too restrictive for f2p players."
    ),
}


@st.cache_resource
def load_nlp_tools() -> tuple[set[str], Any]:
    """Initialize NLTK resources, ABSA stopwords (keeping negations), and stemmer."""
    ensure_nltk_resources()
    stop_words = build_absa_stopwords()
    stemmer = build_stemmer(DEFAULT_STEMMER)
    return stop_words, stemmer


@st.cache_resource
def load_model_artifacts() -> tuple[Any, Any, dict[str, Any]]:
    """Load trained best model, TF-IDF vectorizer, and metadata JSON."""
    if not BEST_MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
        raise FileNotFoundError(
            "Artefak model belum ditemukan di folder models/. "
            "Jalankan seluruh sel pada absa_modeling.ipynb terlebih dahulu."
        )
    model = joblib.load(BEST_MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    metadata: dict[str, Any] = {}
    if MODEL_METADATA_PATH.exists():
        metadata = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
    return model, vectorizer, metadata


def preprocess_single_text(raw_text: str, stop_words: set[str], stemmer: Any) -> dict[str, Any]:
    """Run the exact 6-step preprocessing pipeline on a single comment."""
    cleaned = clean_text(raw_text)
    folded = case_fold(cleaned)
    normalized = normalize_text(folded)
    no_stop = remove_stopwords(normalized, stop_words)
    tokens, final_text = tokenize_and_stem(no_stop, stemmer)
    return {
        "raw_text": raw_text,
        "cleaned_text": cleaned,
        "normalized_text": normalized,
        "tokens": tokens,
        "final_text": final_text,
    }


def predict_aspect_sentiment(
    model: Any,
    vectorizer: Any,
    aspect: str,
    prep: dict[str, Any],
    metadata: dict[str, Any] | None = None,
) -> tuple[str, float, str, dict[str, float]]:
    """Predict sentiment label and confidence/decision score for one (comment, aspect) pair."""
    meta = metadata or {}
    if isinstance(vectorizer, ColumnTransformer) or hasattr(vectorizer, "transformers_"):
        text_col = meta.get("text_column")
        if not text_col and hasattr(vectorizer, "feature_names_in_"):
            text_candidates = [c for c in vectorizer.feature_names_in_ if c != "aspect_category"]
            text_col = text_candidates[0] if text_candidates else "normalized_text"
        text_col = text_col or "normalized_text"
        input_df = pd.DataFrame(
            [{text_col: prep.get(text_col, prep["final_text"]), "aspect_category": aspect}]
        )
        X_vec = vectorizer.transform(input_df)
    else:
        feature_text = f"{aspect} {prep['final_text']}".strip()
        X_vec = vectorizer.transform([feature_text])
    pred_id = int(model.predict(X_vec)[0])
    pred_label = ID_TO_LABEL.get(pred_id, str(pred_id))

    class_scores: dict[str, float] = {}
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_vec)[0]
        for idx, p in enumerate(probs):
            class_scores[ID_TO_LABEL[idx]] = float(p)
        confidence = float(probs[pred_id])
        score_label = f"Probabilitas: {confidence * 100:.1f}%"
    elif hasattr(model, "decision_function"):
        raw_scores = np.asarray(model.decision_function(X_vec)[0], dtype=float)
        shifted = raw_scores - np.max(raw_scores)
        softmax_probs = np.exp(shifted) / np.sum(np.exp(shifted))
        for idx, p in enumerate(softmax_probs):
            class_scores[ID_TO_LABEL[idx]] = float(p)
        confidence = float(softmax_probs[pred_id])
        margin = float(raw_scores[pred_id])
        score_label = f"Skor Keyakinan: {confidence * 100:.1f}% (margin: {margin:+.3f})"
    else:
        confidence = 1.0
        score_label = "Prediksi deterministik"

    return pred_label, confidence, score_label, class_scores


def render_sentiment_badge(aspect: str, sentiment: str, score_text: str, matched_kws: list[str] | None = None) -> None:
    """Render a clean color-coded sentiment card for one aspect prediction."""
    bg_color, fg_color = SENTIMENT_COLORS.get(sentiment, ("#ECEFF1", "#37474F"))
    kw_info = f" &bull; Keyword: <code>{', '.join(matched_kws)}</code>" if matched_kws else ""
    st.markdown(
        f"""
        <div style="
            background-color: {bg_color};
            border-left: 6px solid {fg_color};
            padding: 12px 16px;
            border-radius: 6px;
            margin-bottom: 10px;
        ">
            <div style="font-size: 0.9rem; color: #555;">
                Aspek: <strong>{aspect}</strong>{kw_info}
            </div>
            <div style="font-size: 1.25rem; font-weight: 700; color: {fg_color}; margin-top: 4px;">
                {sentiment}
                <span style="font-size: 0.9rem; font-weight: 500; color: #333; margin-left: 10px;">
                    ({score_text})
                </span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.title("Simulasi Aspect-Based Sentiment Analysis (ABSA)")
    st.caption(
        "Studi Kasus: Kolom Komentar YouTube Genshin Impact Version 7.3 Special Program "
        "| Pipeline TF-IDF + Machine Learning Lokal"
    )

    try:
        model, vectorizer, metadata = load_model_artifacts()
        stop_words, stemmer = load_nlp_tools()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    with st.sidebar:
        st.header("Informasi Model Aktif")
        st.write(f"**Model:** {metadata.get('best_model_name', type(model).__name__)}")
        if "accuracy" in metadata:
            st.write(f"**Accuracy:** {metadata['accuracy']:.4f}")
        if "macro_f1" in metadata:
            st.write(f"**Macro F1-Score:** {metadata['macro_f1']:.4f}")
        st.divider()
        st.markdown(
            "**Kategori Aspek ABSA:**\n"
            "- `Story_Lore`\n"
            "- `Characters`\n"
            "- `Events_Gameplay`\n"
            "- `System_Rewards`"
        )

    tab1, tab2, tab3 = st.tabs([
        "1. Simulasi Prediksi Komentar",
        "2. Simulasi Batch (Upload CSV)",
        "3. Dashboard Ringkasan Eksperimen",
    ])

    # =========================================================================
    # TAB 1: REAL-TIME COMMENT PREDICTION
    # =========================================================================
    with tab1:
        st.subheader("Simulasi Prediksi Sentimen Real-Time")
        col_ex, col_asp = st.columns([2, 1])

        with col_ex:
            selected_example = st.selectbox(
                "Contoh Komentar Cepat (untuk Demo)",
                options=list(EXAMPLE_COMMENTS.keys()),
            )
        with col_asp:
            aspect_mode = st.selectbox(
                "Pilihan Kategori Aspek",
                options=["Auto-Detect dari Keyword"] + ASPECT_ORDER,
            )

        if "comment_input" not in st.session_state:
            st.session_state["comment_input"] = ""
        if selected_example != "— Pilih contoh komentar —":
            st.session_state["comment_input"] = EXAMPLE_COMMENTS[selected_example]

        user_comment = st.text_area(
            "Masukkan Komentar YouTube (Bahasa Inggris):",
            key="comment_input",
            height=110,
            placeholder="Contoh: NGL Varka's animations look awesome, can't wait for the new archon quest!",
        )

        if st.button("Analisis Sentimen", type="primary"):
            if not user_comment.strip():
                st.warning("Silakan masukkan teks komentar terlebih dahulu.")
            else:
                prep = preprocess_single_text(user_comment, stop_words, stemmer)

                if aspect_mode == "Auto-Detect dari Keyword":
                    matched_aspects = extract_comment_aspects(
                        normalized_text=prep["normalized_text"],
                        raw_text=prep["raw_text"],
                    )
                    if not matched_aspects:
                        st.info(
                            "Tidak ada keyword aspek spesifik yang terdeteksi. "
                            "Menampilkan prediksi untuk label fallback `General` "
                            "(Anda juga dapat memilih aspek secara manual di sebelah kanan)."
                        )
                        target_aspects = [("General", [])]
                    else:
                        target_aspects = matched_aspects
                else:
                    target_aspects = [(aspect_mode, [])]

                st.markdown("#### Hasil Prediksi ABSA")
                for asp_name, matched_kws in target_aspects:
                    pred_label, _, score_text, class_scores = predict_aspect_sentiment(
                        model, vectorizer, asp_name, prep, metadata
                    )
                    render_sentiment_badge(asp_name, pred_label, score_text, matched_kws)

                    if class_scores:
                        score_df = pd.DataFrame(
                            [
                                {"Sentimen": k, "Skor": f"{v * 100:.1f}%"}
                                for k, v in class_scores.items()
                            ]
                        )
                        st.dataframe(score_df, hide_index=True, use_container_width=False)

                with st.expander("Lihat Detail Tahapan Preprocessing (Pipeline NLP)"):
                    st.markdown(f"**1. `raw_text`:** `{prep['raw_text']}`")
                    st.markdown(f"**2. `cleaned_text`:** `{prep['cleaned_text']}`")
                    st.markdown(f"**3. `normalized_text`:** `{prep['normalized_text']}`")
                    st.markdown(f"**4. `final_text` (Pasca-Stopword & Stemming):** `{prep['final_text']}`")
                    st.markdown(f"**5. `tokens`:** `{prep['tokens']}`")

    # =========================================================================
    # TAB 2: BATCH CSV PREDICTION
    # =========================================================================
    with tab2:
        st.subheader("Simulasi Prediksi Massal (Batch CSV)")
        st.write(
            "Unggah file `.csv` berisi kolom komentar untuk memetakan aspek secara otomatis "
            "dan memprediksi sentimen tiap pasangan *(komentar, aspek)*."
        )

        uploaded_file = st.file_uploader("Upload file CSV", type=["csv"])
        if uploaded_file is not None:
            batch_df = pd.read_csv(uploaded_file)
            st.write(f"File dimuat: **{len(batch_df):,}** baris, **{len(batch_df.columns)}** kolom.")

            candidate_cols = [
                c for c in ["raw_text", "text", "comment", "komentar"] if c in batch_df.columns
            ]
            default_idx = batch_df.columns.get_loc(candidate_cols[0]) if candidate_cols else 0

            col_sel, col_lim, col_gen = st.columns([2, 1, 1])
            with col_sel:
                text_col = st.selectbox("Pilih kolom teks komentar:", options=list(batch_df.columns), index=default_idx)
            with col_lim:
                max_rows = st.number_input(
                    "Batas maksimum baris (0 = semua):",
                    min_value=0,
                    max_value=max(len(batch_df), 1),
                    value=min(500, len(batch_df)),
                )
            with col_gen:
                include_general = st.checkbox("Sertakan aspek 'General'", value=False)

            if st.button("Jalankan Prediksi Batch", type="primary"):
                work_df = batch_df.head(int(max_rows)).copy() if max_rows > 0 else batch_df.copy()
                work_df[text_col] = work_df[text_col].fillna("").astype(str)
                work_df = work_df[work_df[text_col].str.strip().ne("")].reset_index(drop=True)

                progress = st.progress(0, text="Memproses preprocessing & prediksi ABSA...")
                output_rows: list[dict[str, Any]] = []
                total_rows = max(len(work_df), 1)

                for idx, row in work_df.iterrows():
                    raw_txt = row[text_col]
                    prep = preprocess_single_text(raw_txt, stop_words, stemmer)
                    if not prep["final_text"]:
                        progress.progress((idx + 1) / total_rows)
                        continue

                    matched = extract_comment_aspects(prep["normalized_text"], raw_txt)
                    if not matched:
                        if not include_general:
                            progress.progress((idx + 1) / total_rows)
                            continue
                        targets = [("General", [])]
                    else:
                        targets = matched

                    for asp_name, kws in targets:
                        pred_label, conf, _, _ = predict_aspect_sentiment(
                            model, vectorizer, asp_name, prep, metadata
                        )
                        output_rows.append({
                            "raw_text": raw_txt,
                            "final_text": prep["final_text"],
                            "aspect_category": asp_name,
                            "matched_keywords": ", ".join(kws),
                            "predicted_sentiment": pred_label,
                            "confidence": round(conf, 4),
                        })
                    progress.progress((idx + 1) / total_rows)

                progress.empty()
                if not output_rows:
                    st.warning("Tidak ada baris yang memenuhi kriteria aspek/teks setelah preprocessing.")
                else:
                    res_df = pd.DataFrame(output_rows)
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Total Pasangan ABSA", f"{len(res_df):,}")
                    m2.metric("Positive", f"{(res_df['predicted_sentiment'] == 'Positive').sum():,}")
                    m3.metric("Neutral", f"{(res_df['predicted_sentiment'] == 'Neutral').sum():,}")
                    m4.metric("Negative", f"{(res_df['predicted_sentiment'] == 'Negative').sum():,}")

                    st.dataframe(res_df, use_container_width=True)

                    # Grafik distribusi sentimen per aspek
                    fig, ax = plt.subplots(figsize=(9, 4.5))
                    sns.countplot(
                        data=res_df,
                        x="aspect_category",
                        hue="predicted_sentiment",
                        hue_order=["Positive", "Neutral", "Negative"],
                        palette={"Positive": "#2CA02C", "Neutral": "#7F7F7F", "Negative": "#D62728"},
                        ax=ax,
                    )
                    ax.set_title("Distribusi Prediksi Sentimen per Aspek (Batch Upload)")
                    ax.set_xlabel("Aspect Category")
                    ax.set_ylabel("Jumlah")
                    sns.despine(ax=ax)
                    plt.tight_layout()
                    st.pyplot(fig)

                    csv_bytes = res_df.to_csv(index=False).encode("utf-8-sig")
                    st.download_button(
                        label="Download Hasil Prediksi (.csv)",
                        data=csv_bytes,
                        file_name="absa_batch_predictions.csv",
                        mime="text/csv",
                    )

    # =========================================================================
    # TAB 3: EXPERIMENT SUMMARY DASHBOARD
    # =========================================================================
    with tab3:
        st.subheader("Dashboard Ringkasan Eksperimen ABSA")

        if metadata:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Model Terbaik", metadata.get("best_model_name", "-"))
            c2.metric("Accuracy", f"{metadata.get('accuracy', 0.0):.4f}")
            c3.metric("Macro F1-Score", f"{metadata.get('macro_f1', 0.0):.4f}")
            c4.metric("Training Time", f"{metadata.get('train_time_seconds', 0.0):.4f} s")

            if "all_models_metrics" in metadata:
                st.markdown("#### Tabel Perbandingan Seluruh Model")
                st.dataframe(pd.DataFrame(metadata["all_models_metrics"]), hide_index=True, use_container_width=True)
        else:
            st.info("File `models/model_metadata.json` belum tersedia.")

        st.markdown("#### Visualisasi Evaluasi Model (300 DPI)")
        eval_figures = [
            ("Perbandingan Baseline vs. Model Hasil Optimasi", FIGURES_DIR / "optimization_comparison.png"),
            ("Perbandingan Performa Model", FIGURES_DIR / "model_comparison.png"),
            ("Confusion Matrix 2 Model Terbaik", FIGURES_DIR / "confusion_matrix_comparison.png"),
            ("Performa F1-Score per Kategori Aspek", FIGURES_DIR / "per_aspect_performance.png"),
        ]
        for title, fig_path in eval_figures:
            if fig_path.exists():
                st.markdown(f"**{title}** (`{fig_path.name}`)")
                st.image(str(fig_path), use_container_width=True)

        eda_figures = [
            ("Data Filtering Funnel", FIGURES_DIR / "01_data_funnel.png"),
            ("Distribusi Panjang Komentar", FIGURES_DIR / "02_comment_length_distribution.png"),
            ("Karakteristik Data Scraping", FIGURES_DIR / "03_scraping_characteristics.png"),
            ("Top-20 Token & WordCloud", FIGURES_DIR / "04_top20_words_and_wordcloud.png"),
            ("Top-20 Bigram", FIGURES_DIR / "top_bigrams.png"),
            ("Distribusi Aspek", FIGURES_DIR / "aspect_distribution.png"),
            ("Distribusi Sentimen per Aspek (Train vs. Test)", FIGURES_DIR / "sentiment_per_aspect.png"),
        ]
        existing_eda = [(t, p) for t, p in eda_figures if p.exists()]
        if existing_eda:
            with st.expander("Lihat Grafik Eksplorasi Data & Preprocessing Sebelumnya"):
                for title, fig_path in existing_eda:
                    st.markdown(f"**{title}** (`{fig_path.name}`)")
                    st.image(str(fig_path), use_container_width=True)


if __name__ == "__main__":
    main()
