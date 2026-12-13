# Analisis Sentimen Kebakaran Hutan (Karhutla) Menggunakan Naive Bayes

Proyek Tugas Akhir untuk menganalisis sentimen masyarakat di media sosial X (Twitter) terhadap isu kebakaran hutan dan lahan (karhutla) di Indonesia menggunakan metode **TF-IDF** dan **Multinomial Naive Bayes**.

## Struktur Folder

```text
UAS-ML/
├── dataset/                                  # Dataset mentah hasil scraping (di-ignore Git)
├── data/
│   ├── 01_cleaned_tweets.csv                 # Data bersih hasil deduplikasi & filter bahasa
│   ├── 02_labeled_template_prelabeled.csv    # Template hasil pre-labeling lexicon sementara
│   └── 02_labeled_tweets.csv                 # (Opsional) Data berlabel manual final
├── notebook/
│   └── analisis_sentimen_karhutla_nb.ipynb   # Notebook utama (end-to-end pipeline)
├── .gitignore
└── README.md
```

## Tahapan Pipeline di Notebook

1. **Load & Inspeksi Dataset**: Membaca file Excel mentah dari `dataset/`.
2. **Data Cleaning & Deduplication**: Memilih 11 kolom inti, menghapus duplikat `id`/`fullText`, memfilter tweet berbahasa Indonesia (`lang == 'in'`), dan membuang akun bot/tweet terlalu pendek.
3. **Exploratory Data Analysis (EDA)**: Visualisasi Top 10 kata kunci pencarian (`searchTerm`) dan Top 10 akun pengirim.
4. **Text Preprocessing Bahasa Indonesia**: Case folding, pembersihan URL/mention/simbol, normalisasi slang, stopword removal (dengan mempertahankan kata negasi seperti `tidak`, `bukan`, `jangan`, `belum`), dan stemming menggunakan `Sastrawi`.
5. **Pelabelan Sentimen**:
   - Menggunakan `data/02_labeled_tweets.csv` jika sudah tersedia.
   - Jika belum ada, notebook membuat *lexicon pre-labeling* sementara ke `data/02_labeled_template_prelabeled.csv` untuk uji coba pipeline sekaligus sebagai template review manual.
6. **TF-IDF & Modeling Multinomial Naive Bayes**:
   - Ekstraksi fitur dengan `TfidfVectorizer(ngram_range=(1, 2), max_features=3000, min_df=2)`.
   - Pembagian data *stratified* 80:20 (`train_test_split`) dan validasi silang `StratifiedKFold(n_splits=5)`.
   - Evaluasi menggunakan Accuracy, `classification_report`, dan Confusion Matrix.

## Cara Menjalankan

1. Install library yang dibutuhkan:
   ```bash
   pip install pandas openpyxl numpy matplotlib seaborn scikit-learn Sastrawi
   ```
2. Letakkan dataset mentah di folder `dataset/`.
3. Buka dan jalankan [notebook/analisis_sentimen_karhutla_nb.ipynb](notebook/analisis_sentimen_karhutla_nb.ipynb) secara berurutan.
4. *(Untuk hasil Tugas Akhir yang valid)* Review/koreksi label pada `data/02_labeled_template_prelabeled.csv` secara manual, simpan sebagai `data/02_labeled_tweets.csv`, lalu jalankan ulang notebook.
