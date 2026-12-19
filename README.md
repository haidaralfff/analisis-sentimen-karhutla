# Analisis Sentimen Karhutla pada Komentar YouTube Menggunakan TF-IDF dengan Multinomial Naive Bayes

*Sentiment Analysis of Karhutla in YouTube Comments Using TF-IDF with Multinomial Naive Bayes*

Proyek UAS untuk menganalisis sentimen komentar YouTube berbahasa Indonesia tentang kebakaran hutan dan lahan (karhutla) menggunakan **TF-IDF** dan **Multinomial Naive Bayes**.

## Struktur Folder

```text
analisis-sentimen-karhutla/
├── dataset/                                  # Dataset mentah lokal (di-ignore Git)
│   └── youtube_comments_30000_20261216_211704.csv
├── data/
│   └── kamus-kata/
│       └── kamus_kata_sentimen_template.csv  # Kamus kata untuk autolabeling rule-based
├── docs/
│   ├── artikel_analisis_sentimen_karhutla.md # Draf artikel
│   ├── alur_presentasi.md                    # Alur pipeline dengan bahasa sederhana
│   └── penjelasan_notebook.md                # Penjelasan tahapan notebook
├── notebook/
│   ├── analisis_sentimen_karhutla_nb.ipynb   # Notebook utama analisis sentimen
│   └── scraping_youtube_api.ipynb            # Notebook pengambilan komentar YouTube
├── .env.example                              # Template nama environment variable (tanpa nilai)
├── .gitignore
└── README.md
```

> Catatan: folder `dataset/`, file `.env`, folder `data/` untuk keperluan lokal, dan folder `models/` di-ignore oleh Git. Notebook analisis membutuhkan file dataset dan kamus kata yang sudah disiapkan secara lokal.

## Tahapan Pipeline di Notebook Utama

1. **Pendahuluan & Import Library** — menyiapkan library yang dibutuhkan.
2. **Pengumpulan Dataset** — memuat dataset komentar YouTube dari `dataset/youtube_comments_30000_20261216_211704.csv`. Pengambilan datanya dilakukan melalui notebook scraping YouTube menggunakan YouTube Data API v3.
3. **Exploratory Data Analysis (EDA)** — memeriksa jumlah komentar, duplikat, rentang tanggal, jumlah video/channel unik, karakteristik teks, serta distribusi `likeCount` dan `viewCount`.
4. **Data Labeling** — membuat label Positif, Netral, dan Negatif secara otomatis dengan library `rule-auto-label` dan kamus kata berstatus `final`. Komentar yang tidak mengenai kata positif maupun negatif diberi label Netral.
5. **Data Cleaning** — memilih kolom inti, menghapus baris kosong dan duplikat, memfilter komentar Bahasa Indonesia, serta membuang komentar terlalu pendek.
6. **Text Preprocessing Bahasa Indonesia** — case folding, pembersihan URL/mention/simbol, normalisasi slang, tokenisasi, stopword removal dengan mempertahankan kata negasi, dan stemming memakai Sastrawi.
7. **Data Splitting** — membagi data berlabel menjadi training 80% dan testing 20% secara stratified.
8. **Handling Imbalanced Dataset** — penyeimbangan kelas dilakukan pada data training melalui mekanisme oversampling di dalam pipeline pelatihan.
9. **Feature Extraction (TF-IDF)** — mengubah teks menjadi fitur numerik; vectorizer dipelajari dari data training di dalam pipeline.
10. **Model Training (Naive Bayes)** — melatih Multinomial Naive Bayes dan memilih parameter melalui GridSearchCV dengan skor F1 makro.
11. **Model Evaluation** — mengukur Accuracy, Precision, Recall, dan F1-Score pada data testing.
12. **Confusion Matrix** — memvisualisasikan pola kesalahan klasifikasi antar-kelas.
13. **Inference / Testing** — menguji model pada komentar YouTube baru dan menampilkan label prediksi beserta probabilitasnya.

## Cara Menjalankan

1. Install library yang dibutuhkan:

   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn joblib requests Sastrawi rule-auto-label
   ```

2. Siapkan file lokal yang dibutuhkan notebook:

   - dataset komentar YouTube di `dataset/youtube_comments_30000_20261216_211704.csv`;
   - kamus kata di `data/kamus-kata/kamus_kata_sentimen_template.csv`.
   - Untuk pengambilan data ulang melalui notebook scraping, salin `.env.example` menjadi `.env` lalu isi `YOUTUBE_API_KEY` di file lokal tersebut. Jangan commit file `.env`.

3. Buka dan jalankan [notebook/analisis_sentimen_karhutla_nb.ipynb](notebook/analisis_sentimen_karhutla_nb.ipynb) secara berurutan.

4. Untuk mengambil ulang komentar YouTube, buka dan jalankan [notebook/scraping_youtube_api.ipynb](notebook/scraping_youtube_api.ipynb) terlebih dahulu.

5. Untuk penjelasan alur dengan bahasa sederhana, baca [docs/alur_presentasi.md](docs/alur_presentasi.md) dan [docs/penjelasan_notebook.md](docs/penjelasan_notebook.md).
