# Pipeline Scraping, Preprocessing, Pemodelan & Simulasi ABSA (Genshin Impact 7.3)

Pipeline Python modular untuk pengumpulan, prapemrosesan, pemodelan *Aspect-Based Sentiment Analysis (ABSA)*, dan simulasi interaktif berbasis Streamlit dari kolom komentar YouTube video **Genshin Impact Version 7.3 Special Program** (`https://www.youtube.com/watch?v=Zi0amxcAoqs`).

## Struktur File

- `config.py` — Konfigurasi terpusat (URL target, path file `data/`, `figures/`, dan `models/`, parameter default).
- `slang_dict.py` — Daftar kata negasi ABSA (`NEGATION_WORDS`), kamus normalisasi *slang*/singkatan YouTube & *gaming* (`SLANG_DICTIONARY`), serta pola deteksi *spam redeem code*.
- `aspect_dict.py` — Kamus kata kunci dan fungsi pemetaan 4 kategori aspek ABSA (`Story_Lore`, `Characters`, `Events_Gameplay`, `System_Rewards`).
- `scrape_comments.py` — **Tahap 1**: Scraping komentar menggunakan `youtube-comment-downloader` + filter bahasa Inggris (`langdetect`).
- `preprocess_comments.py` — **Tahap 2**: 6 tahap *text preprocessing* (Cleaning, Deduplikasi, Case Folding, Normalisasi, Stopword Removal berbasis negasi, Tokenization & Stemming).
- `run_pipeline.ipynb` — **Notebook Tahap 1–2**: scraping, preprocessing, tabel statistik & perbandingan *before–after*, serta visualisasi 300 DPI.
- `prepare_absa_data.ipynb` — **Notebook Tahap 3 (Persiapan ABSA)**: eksplorasi N-gram, pemetaan aspek, *semi-auto labeling* VADER, ekspor validasi manual, dan *stratified split* 80/20.
- `absa_modeling.ipynb` — **Notebook Tahap 4 (Pemodelan CPU Lokal)**: ekstraksi TF-IDF (1–2 gram), komparasi 4 model klasik (`LinearSVC`, `LogisticRegression`, `MultinomialNB`, `RandomForest`), evaluasi + grafik 300 DPI, serta penyimpanan model terbaik ke `models/`.
- `app.py` — **Aplikasi Simulasi Streamlit**: demo interaktif *real-time* ABSA, prediksi *batch* CSV, dan dashboard ringkasan eksperimen.
- `run_pipeline.py` — Alternatif *runner* CLI untuk Tahap 1–2.
- `requirements.txt` — Daftar dependensi Python (termasuk `streamlit` dan `joblib`).

## Instalasi

```bash
cd "d:\data mining njir\NLP"
pip install -r requirements.txt
```

## Cara Menjalankan

1. **Scraping & Preprocessing**: jalankan `run_pipeline.ipynb` (`data/raw_comments.csv` & `data/preprocessed_comments.csv`).
2. **Persiapan Dataset ABSA**: jalankan `prepare_absa_data.ipynb` (`data/train_absa.csv` & `data/test_absa.csv`).
3. **Training, Evaluasi & Simpan Model Terbaik**: jalankan seluruh sel di `absa_modeling.ipynb` untuk menghasilkan `models/best_absa_model.joblib`, `models/tfidf_vectorizer.joblib`, dan `models/model_metadata.json`.
4. **Jalankan Aplikasi Simulasi Interaktif (Streamlit)**:

```bash
cd "d:\data mining njir\NLP"
streamlit run app.py
```

*(Pastikan virtual environment `venv_tugas` aktif saat menjalankan `pip install` maupun `streamlit run app.py`.)*
