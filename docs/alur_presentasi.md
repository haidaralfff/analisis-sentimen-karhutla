# Alur Analisis Sentimen Karhutla pada Komentar YouTube

## Tujuan

Penelitian ini ingin mengetahui persepsi publik dari komentar YouTube tentang kebakaran hutan dan lahan (karhutla), lalu melatih model untuk menebak sentimen komentar baru secara otomatis.

Metode yang dipakai:

- **TF-IDF** untuk mengubah teks menjadi angka.
- **Multinomial Naive Bayes** untuk belajar dan menebak kelas sentimen.

Kelas sentimennya ada tiga:

- **Positif** — lega, senang, mendukung, atau berharap baik.
- **Netral** — hanya informasi atau pertanyaan.
- **Negatif** — marah, sedih, kecewa, mengeluh, atau menyalahkan.

## 1. Pendahuluan & Import Library

Menyiapkan semua library yang dibutuhkan untuk membaca data, memproses teks, melatih model, mengevaluasi hasil, dan menyimpan model.

## 2. Pengumpulan Dataset

Memuat dataset komentar YouTube tentang karhutla yang sudah dikumpulkan melalui YouTube Data API v3. Pada tahap ini dataset masih mentah dan belum memiliki label.

## 3. Exploratory Data Analysis (EDA)

Melihat isi dataset secara awal:

- berapa jumlah komentar,
- apakah ada duplikat,
- komentar berasal dari berapa video dan channel,
- bagaimana panjang teks komentar,
- bagaimana distribusi `likeCount` dan `viewCount`,
- rentang tanggal komentar.

Tahap ini membantu memahami data sebelum masuk ke proses berikutnya.

## 4. Data Labeling

Karena dataset mentah belum memiliki label, label dibuat otomatis dengan **rule-based autolabeling** dari kamus kata.

Cara kerjanya:

- komentar yang mengandung kata positif diberi label Positif,
- komentar yang mengandung kata negatif diberi label Negatif,
- komentar yang tidak mengenai kata positif maupun negatif diberi label Netral.

Label ini adalah weak label otomatis untuk keperluan training pada notebook ini.

Setelah labeling, distribusi labelnya dapat dilihat melalui grafik batang.

## 5. Data Cleaning

Membersihkan data sebelum dipakai untuk training:

- menghapus komentar kosong,
- menghapus duplikat berdasarkan `id` dan teks,
- memfilter komentar berbahasa Indonesia,
- membuang komentar yang terlalu pendek.

## 6. Text Preprocessing

Teks komentar dibuat lebih rapi dan seragam melalui urutan berikut:

1. **Case folding** — semua huruf menjadi huruf kecil.
2. **Cleaning** — URL, mention, simbol, dan karakter yang tidak perlu dihapus.
3. **Normalisasi slang** — kata singkatan diubah ke kata yang lebih baku, misalnya `ga` menjadi `tidak`.
4. **Tokenisasi** — kalimat dipecah menjadi kata-kata.
5. **Stopword removal** — kata umum yang tidak membawa sentimen dibuang, tetapi kata negasi seperti `tidak` dan `belum` dipertahankan.
6. **Stemming** — kata berimbuhan dikembalikan ke bentuk dasarnya, misalnya `pembakaran` menjadi `bakar`.

Hasil akhir tahap ini adalah kolom `clean_text`.

## 7. Data Splitting

Data berlabel dibagi menjadi dua bagian:

```text
Training 80%
Testing 20%
```

Pembagiannya dilakukan secara stratified supaya proporsi kelas Positif, Netral, dan Negatif tetap seimbang pada data latih dan data uji.

## 8. Handling Imbalanced Dataset

Jumlah komentar pada tiap kelas tidak selalu sama. Karena itu, data training dibuat lebih seimbang agar model tidak hanya belajar menebak kelas yang paling banyak.

Pada notebook ini, penyeimbangan dilakukan melalui mekanisme oversampling di dalam pipeline training. Data testing tidak diubah.

## 9. Feature Extraction (TF-IDF)

Komputer tidak dapat langsung membaca teks, sehingga komentar diubah menjadi angka.

TF-IDF memberi bobot lebih besar pada kata yang penting dan khas untuk suatu kelas, serta bobot lebih kecil pada kata yang muncul hampir di semua kelas.

## 10. Model Training (Naive Bayes)

Model Multinomial Naive Bayes belajar dari data training.

Model ini menghitung kata apa saja yang sering muncul pada kelas Positif, Netral, dan Negatif. Parameter `alpha` diatur dengan GridSearchCV agar model tidak terlalu mudah terganggu oleh kata yang jarang muncul.

## 11. Model Evaluation

Model diuji menggunakan data testing yang belum dipakai untuk training. Hasilnya diukur dengan:

- **Accuracy** — ketepatan tebakan secara keseluruhan,
- **Precision** — dari tebakan suatu kelas, berapa banyak yang benar,
- **Recall** — dari komentar asli suatu kelas, berapa banyak yang berhasil ditemukan,
- **F1-Score** — keseimbangan antara precision dan recall.

Project ini juga menampilkan estimasi cross-validation dari GridSearchCV.

## 12. Confusion Matrix

Confusion matrix menunjukkan kesalahan model per kelas.

Dari tabel ini bisa dilihat:

- komentar yang benar ditebak,
- komentar Netral yang tertukar dengan Negatif,
- komentar Positif yang tertukar dengan kelas lain,
- kelas mana yang paling sulit dikenali model.

## 13. Inference / Testing

Model yang sudah dilatih dicoba pada komentar baru yang belum ada labelnya. Model akan memberi satu tebakan label beserta probabilitasnya.

Contohnya:

```text
[Positif] Alhamdulillah hujan turun, semoga asap karhutla segera padam.
[Negatif] Asap makin parah, sesak napas, dan penanganan pemerintah lambat.
[Netral]  BMKG melaporkan adanya titik panas di Sumatera Selatan.
```

## 14. Model Saving

Model Multinomial Naive Bayes dan TF-IDF Vectorizer disimpan agar tidak perlu dilatih ulang setiap kali ingin digunakan. Keduanya disimpan sebagai file `.joblib` di folder `models/`.

## Cara Model Belajar, secara Sederhana

Model belajar seperti siswa yang membaca banyak contoh berlabel:

1. Model membaca komentar latihan.
2. Model mencatat kata apa yang sering muncul pada kelas Positif, Netral, dan Negatif.
3. Untuk komentar baru, model menghitung kelas mana yang paling cocok berdasarkan kata-kata di dalamnya.
4. Kelas dengan nilai tertinggi dipilih sebagai prediksi.

Jadi, model tidak benar-benar memahami makna kalimat seperti manusia. Model mengenali pola kata dari data latihan, lalu memakai pola tersebut untuk menebak komentar baru.

## Hasil Terakhir pada Notebook

Setelah cleaning dan preprocessing, data siap modeling berjumlah **27.582 komentar**.

Hasil pengujian terakhir:

```text
Accuracy       : 0.7452
Macro F1       : 0.62
Weighted F1    : 0.77
```

Per kelas:

| Kelas   | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Negatif | 0.28 | 0.74 | 0.41 |
| Netral  | 0.94 | 0.74 | 0.83 |
| Positif | 0.54 | 0.80 | 0.64 |

Accuracy harus dibaca hati-hati karena kelas Netral mendominasi test set. Oleh karena itu, Macro F1 dan F1 per kelas lebih aman dipakai untuk menjelaskan kualitas model secara keseluruhan.
