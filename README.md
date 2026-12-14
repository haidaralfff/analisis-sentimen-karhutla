# Analisis Sentimen Kebakaran Hutan (Karhutla) Menggunakan Naive Bayes

Proyek UAS untuk menganalisis sentimen masyarakat di media sosial X (Twitter) terhadap isu kebakaran hutan dan lahan (karhutla) di Indonesia menggunakan metode **TF-IDF** dan **Multinomial Naive Bayes**.

## Struktur Folder

```text
analisis-sentimen-karhutla/
├── dataset/                                  # Dataset mentah hasil scraping (di-ignore Git)
│   └── dataset_karhutla_merged_v2.csv        # Gabungan 444 tweet unik
├── data/
│   ├── 01_cleaned_tweets.csv                 # Data bersih hasil deduplikasi & filter bahasa
│   ├── 02_labeled_template_prelabeled.csv    # Template hasil pre-labeling lexicon
│   └── 02_labeled_tweets.csv                 # (Opsional) Data berlabel manual final
├── docs/
│   └── penjelasan_notebook.md                # Penjelasan tahapan notebook dengan bahasa sederhana
├── notebook/
│   ├── analisis_sentimen_karhutla_nb.ipynb   # Notebook utama (end-to-end pipeline)
│   └── scraping_x_karhutla.ipynb             # Notebook scraping data X (tweet-harvest & Apify)
├── .gitignore
└── README.md
```

## Tahapan Pipeline di Notebook Utama

1. **Load & Inspeksi Dataset**: Membaca `dataset/dataset_karhutla_merged_v2.csv` (444 tweet unik).
2. **Data Cleaning & Deduplication**: Memilih 11 kolom inti, mengisi nilai kosong (`username` → `'unknown'`, `searchTerm` → `'lainnya'`), menghapus duplikat `id`/`fullText`, memfilter tweet Bahasa Indonesia (`lang == 'in'`), dan membuang akun bot/tweet terlalu pendek.
3. **Exploratory Data Analysis (EDA)**: Visualisasi Top 10 kata kunci pencarian (`searchTerm`) dan Top 10 akun pengirim.
4. **Text Preprocessing Bahasa Indonesia**: *Case folding*, pembersihan URL/mention/simbol, normalisasi slang, *stopword removal* (dengan mempertahankan kata negasi seperti `tidak`, `bukan`, `jangan`, `belum`), serta deduplikasi `clean_text`.
5. **Pelabelan Sentimen**: Menggunakan `data/02_labeled_tweets.csv` jika tersedia, atau *lexicon pre-labeling* ke `data/02_labeled_template_prelabeled.csv`.
6. **TF-IDF, Balancing, Tuning & Evaluasi Multinomial Naive Bayes**:
   - Pembagian data *stratified* 80:20 (`train_test_split`).
   - Ekstraksi fitur dengan `TfidfVectorizer(ngram_range=(1, 2), max_features=3000, min_df=2)`.
   - Penanganan *class imbalance* menggunakan **Random Oversampling** pada data latih.
   - *Hyperparameter tuning* `alpha` (*Laplace Smoothing*) dengan `GridSearchCV`.
   - Evaluasi menggunakan Accuracy, `classification_report`, `StratifiedKFold(n_splits=5)`, dan Confusion Matrix.
7. **Uji Prediksi Komentar Baru (Inference)**: Menguji kalimat baru dengan `predict_proba` untuk menampilkan label prediksi dan persentase keyakinan.

## Cara Menjalankan

1. Install library yang dibutuhkan:
   ```bash
   pip install pandas openpyxl numpy matplotlib seaborn scikit-learn
   ```
2. Buka dan jalankan [notebook/analisis_sentimen_karhutla_nb.ipynb](notebook/analisis_sentimen_karhutla_nb.ipynb) secara berurutan.
3. Untuk penjelasan detail dengan bahasa sederhana, baca [docs/penjelasan_notebook.md](docs/penjelasan_notebook.md).
