# Penjelasan Notebook Analisis Sentimen Karhutla (Versi YouTube)

Dokumen ini menjelaskan isi notebook dengan bahasa yang sederhana, supaya mudah dipelajari dan mudah dijelaskan saat presentasi.

Notebook yang dibahas:

1. `notebook/scraping_youtube_api.ipynb` — mengambil komentar YouTube.
2. `notebook/analisis_sentimen_karhutla_nb.ipynb` — membersihkan data, melatih model, dan menguji model.

> **Catatan:** `README.md` masih berisi keterangan versi lama tentang X/Twitter. Penjelasan di dokumen ini mengikuti isi notebook saat ini, yaitu komentar YouTube.

---

## Gambaran Besar

Proyek ini ingin mengetahui sentimen masyarakat pada komentar YouTube tentang kebakaran hutan dan lahan (karhutla). Sentimennya dibagi menjadi tiga:

- **Positif**
- **Netral**
- **Negatif**

Metode yang digunakan:

- **TF-IDF** untuk mengubah teks menjadi angka.
- **Multinomial Naive Bayes** untuk belajar dan menebak sentimen.

Cara berpikirnya sederhana:

> Komputer diberi contoh komentar yang sudah mempunyai label. Komputer belajar pola katanya, kemudian diuji dengan komentar lain yang belum pernah dilihat selama pelatihan.

Alur lengkapnya:

```text
Scraping YouTube
  → Data mentah
  → Cleaning tabel
  → Preprocessing teks
  → Pelabelan
  → Bagi data latih dan data uji
  → Seimbangkan kelas
  → TF-IDF
  → Latih Naive Bayes
  → Evaluasi model
  → Uji kalimat baru
  → Simpan model
```

---

## Ringkasan Jumlah Data

Perjalanan jumlah data dari awal sampai siap dimodelkan:

| Tahap | Jumlah data |
|---|---:|
| Hasil pemuatan `data/labeling.csv` | 30.014 komentar |
| Setelah cleaning tabel | 27.906 komentar |
| Setelah preprocessing dan penggabungan label | 27.582 komentar |
| Data latih (80%) | 22.065 komentar |
| Data uji (20%) | 5.517 komentar |
| Data latih setelah oversampling | 29.481 komentar |

---

## 1. Scraping Komentar YouTube

**File:** `notebook/scraping_youtube_api.ipynb`

Tahap ini hanya bertugas mengambil data mentah. Belum ada analisis atau pembuatan model di tahap ini.

### Apa yang dilakukan?

1. API key YouTube disimpan di file `.env`, bukan ditulis langsung di notebook.
2. Notebook mencari video tentang karhutla menggunakan beberapa kata kunci, misalnya:
   - `karhutla kebakaran hutan lahan`
   - `kebakaran hutan indonesia asap`
   - `titik panas karhutla BMKG BNPB`
3. Maksimal video per kata kunci dibatasi 10 video.
4. Dari setiap video diambil komentar teratas maksimal 50 komentar.
5. Pembatasan ini penting supaya komentar dari satu video viral tidak mendominasi seluruh dataset.
6. Hasil komentar disusun menjadi tabel CSV.
7. Kolom yang disimpan antara lain:
   - `id`: identitas komentar
   - `username`: pengirim komentar
   - `fullText`: isi komentar
   - `searchTerm`: kata kunci pencarian
   - `videoId`, `videoTitle`, `channelTitle`: informasi video sumber
   - `likeCount`, `replyCount`: jumlah suka dan balasan
   - `platform`: sumber data, yaitu YouTube

### Hal yang perlu diingat

YouTube API tidak secara langsung memberikan label bahasa untuk setiap komentar. Pada dataset, kolom `lang` diisi asumsi awal `in` karena pencarian dibatasi untuk bahasa Indonesia. Artinya, asumsi ini idealnya tetap perlu diperiksa secara manual.

---

## 2. Import Library

**Bagian:** `## 1. Pendahuluan & Import Library`

Library adalah alat bantu Python. Notebook ini memakai beberapa library utama:

| Library | Fungsi sederhana |
|---|---|
| `pandas` | Membaca dan mengolah data berbentuk tabel |
| `numpy` | Membantu perhitungan data |
| `matplotlib` dan `seaborn` | Membuat grafik |
| `scikit-learn` | Membuat TF-IDF, melatih Naive Bayes, dan mengevaluasi model |
| `Sastrawi` | Stemming bahasa Indonesia, yaitu mengubah kata menjadi bentuk dasar |

---

## 3. Memuat Dataset

**Bagian:** `## 2. Pengumpulan Dataset`

Notebook membaca file berikut:

```text
../data/labeling.csv
```

Hasil pemeriksaan awal:

| Keterangan | Jumlah |
|---|---:|
| Total baris | 30.014 |
| Total kolom | 23 |
| ID komentar unik | 30.014 |
| Teks komentar unik | 30.014 |
| Video unik | 283 |
| Channel unik | 87 |

Artinya data yang dimuat berasal dari 283 video YouTube pada 87 channel.

---

## 4. EDA atau Melihat Gambaran Data

**Bagian:** `## 3. Exploratory Data Analysis (EDA)`

EDA adalah proses melihat data sebelum masuk modeling. Tujuannya bukan membuat model, tetapi memahami isi data dan memeriksa apakah ada yang tidak wajar.

Notebook memeriksa:

- jumlah komentar;
- jumlah ID unik;
- jumlah teks unik;
- komentar kosong;
- jumlah video dan channel;
- rentang tanggal komentar;
- panjang komentar berdasarkan jumlah kata dan karakter;
- jumlah `likeCount`;
- jumlah `viewCount` video sumber;
- distribusi label sentimen.

Beberapa hasil penting:

- Perbandingan label awal:
  - Netral: 13.812
  - Negatif: 10.149
  - Positif: 6.053
- Rata-rata komentar berisi sekitar 13 kata.
- Setengah komentar berisi 9 kata atau kurang.
- Komentar paling panjang mencapai 1.088 kata.

Kesimpulan dari EDA:

> Komentar YouTube umumnya pendek dan jumlah setiap kelas sentimen tidak seimbang.

Ketidakseimbangan ini nanti ditangani menggunakan oversampling pada data latih.

---

## 5. Pelabelan Sentimen

**Bagian:** `## 4. Data Labeling`

Model tidak bisa belajar tanpa contoh jawaban. Pada notebook ini, label diambil dari kolom `label_lexicon`, kemudian namanya diubah menjadi `sentiment`.

Label yang diterima hanya tiga:

```text
Positif
Netral
Negatif
```

Notebook melakukan pemeriksaan berikut:

1. Kolom `label_lexicon` harus ada di dataset.
2. Label yang kosong atau tidak termasuk tiga kelas di atas dibuang.
3. ID komentar yang kosong dibuang.
4. Jika ada ID yang sama, hanya satu baris yang dipertahankan.

Distribusi awal label:

| Sentimen | Jumlah |
|---|---:|
| Netral | 13.812 |
| Negatif | 10.149 |
| Positif | 6.053 |

### Perlu dipahami tentang label lexicon

Label berasal dari kamus kata atau *lexicon*, yaitu kata-kata tertentu sudah ditentukan cenderung positif atau negatif.

Karena itu, model lebih tepat dipahami sedang belajar meniru pola label lexicon. Hal ini berbeda dengan label manual yang dibuat manusia dengan membaca konteks komentar satu per satu.

---

## 6. Data Cleaning

**Bagian:** `## 5. Data Cleaning`

Pada tahap ini yang dibersihkan adalah **struktur tabelnya**. Isi kalimat komentar belum diubah menjadi teks bersih.

### Langkah-langkahnya

1. **Memilih kolom penting**

Notebook hanya menyimpan kolom yang dibutuhkan, seperti `id`, `username`, `fullText`, `lang`, `searchTerm`, `videoId`, `videoTitle`, dan `channelTitle`.

2. **Mengisi nilai kosong**

- `username` yang kosong diisi teks `unknown`.
- `searchTerm` yang kosong diisi teks `lainnya`.

Tujuannya supaya tidak muncul masalah ketika data diproses.

3. **Membuang baris yang tidak layak**

Baris dibuang jika:

- `id` kosong;
- isi komentar kosong;
- isi komentar hanya berisi spasi.

4. **Menghapus duplikat**

Duplikat dihapus berdasarkan:

- `id` komentar;
- isi komentar `fullText`.

Komentar kembar dihapus supaya model tidak mempelajari data yang sama berulang kali secara tidak sengaja.

5. **Memfilter bahasa**

Hanya komentar dengan `lang == 'in'` yang dipertahankan.

6. **Menghapus komentar terlalu pendek**

Komentar yang setelah dipecah berisi kurang dari 3 kata dibuang. Alasannya, komentar seperti emoji saja atau satu kata mungkin tidak memberi konteks sentimen yang cukup.

7. **Menyimpan hasil cleaning**

Hasilnya disimpan ke:

```text
../data/01_cleaned_youtube_comments.csv
```

Jumlah data berubah dari 30.014 menjadi 27.906. Sebanyak 2.108 komentar terbuang, terutama karena terlalu pendek.

---

## 7. Text Preprocessing

**Bagian:** `## 6. Text Preprocessing`

Tahap ini membersihkan **isi kalimat komentar**. Komentar asli sering berantakan, misalnya berisi huruf besar, angka, emoji, URL, singkatan tidak baku, dan tanda baca. Komputer perlu teks yang lebih rapi supaya mudah dipelajari.

Urutan preprocessing di notebook:

### 7.1 Case folding

Semua huruf diubah menjadi huruf kecil.

```text
"ASAPnya parah!" → "asapnya parah!"
```

Fungsinya supaya kata `ASAP`, `Asap`, dan `asap` dianggap sama.

### 7.2 Cleaning teks

Notebook menghapus:

- URL, misalnya `https://...`;
- mention, misalnya `@nama_pengguna`;
- simbol `#`;
- angka dan tanda baca;
- emoji dan simbol lain yang bukan huruf;
- spasi berlebih.

Hasilnya hanya tersisa huruf dan spasi.

### 7.3 Normalisasi slang

Kata tidak baku diubah menjadi kata yang lebih baku. Contoh dari notebook:

| Kata asli | Hasil normalisasi |
|---|---|
| `yg` | `yang` |
| `gak`, `gk`, `ngga`, `nggak` | `tidak` |
| `bgt` | `banget` |
| `bener` | `benar` |
| `udah`, `udh` | `sudah` |
| `blm` | `belum` |
| `klo`, `kalo` | `kalau` |
| `bkn` | `bukan` |

Ada juga normalisasi singkatan wilayah dan topik, misalnya:

| Kata asli | Hasil normalisasi |
|---|---|
| `karhutla` | `kebakaran hutan dan lahan` |
| `kalteng` | `kalimantan tengah` |
| `kalbar` | `kalimantan barat` |
| `kalsel` | `kalimantan selatan` |
| `sumsel` | `sumatera selatan` |

### 7.4 Tokenisasi

Kalimat dipecah menjadi kata-kata satuan.

```text
"asap kebakaran hutan" → ["asap", "kebakaran", "hutan"]
```

### 7.5 Stopword removal

Kata-kata umum yang dianggap tidak membawa perasaan utama dihapus, misalnya:

```text
yang, dan, di, ke, dari, ini, itu, untuk, pada, adalah, atau
```

Namun kata negasi berikut sengaja dipertahankan:

```text
tidak, bukan, jangan, belum, kurang, tanpa, anti, gagal
```

Contohnya jelas: kalimat **“tidak padam”** mempunyai arti berbeda dari **“padam”**. Jika kata `tidak` dihapus, model bisa salah memahami sentimen.

### 7.6 Stemming

Stemming mengubah kata menjadi bentuk dasar menggunakan Sastrawi.

Contoh sederhana:

```text
pejabat → jabat
```

Tujuannya supaya variasi kata yang berakar sama tidak diperlakukan sebagai kata yang benar-benar berbeda oleh model.

### 7.7 Menghapus hasil teks yang bersih-kembar

Setelah preprocessing, notebook:

1. membuang teks bersih yang kosong;
2. menghapus teks bersih yang kembar;
3. menggabungkan kembali label berdasarkan `id`;
4. menyimpan data akhir sebagai `df_model`.

Hasil akhirnya adalah 27.582 komentar:

| Sentimen | Jumlah |
|---|---:|
| Netral | 12.284 |
| Negatif | 9.671 |
| Positif | 5.627 |

Hasil ini disimpan di memori sebagai `df_model`. Pada notebook ini tidak ada penyimpanan khusus file preprocessing akhir selain file cleaning tahap sebelumnya.

---

## 8. Pembagian Data Latih dan Data Uji

**Bagian:** `## 7. Data Splitting`

Data dibagi menjadi dua:

| Pembagian | Persentase | Jumlah |
|---|---:|---:|
| Data latih / training | 80% | 22.065 |
| Data uji / testing | 20% | 5.517 |

Analogi sederhananya:

- Data latih adalah **soal latihan**.
- Data uji adalah **soal ujian**.
- Model belajar dari soal latihan, lalu diuji dengan soal yang belum pernah dilihat.

Pembagian dilakukan secara **stratified**.

### Apa itu stratified?

Proporsi kelas Positif, Netral, dan Negatif dijaga tetap mirip pada data latih dan data uji.

Misalnya, jika Negatif adalah sekitar 35% dari seluruh data, maka proporsi itu juga dijaga pada data latih dan data uji. Ini membuat pengujian lebih adil.

Pengaturan pembagian memakai `random_state=42`, sehingga urutan acaknya bisa diulang dengan hasil yang sama.

---

## 9. Menangani Kelas yang Tidak Seimbang

**Bagian:** `## 8. Handling Imbalanced Dataset`

Distribusi data latih sebelum diseimbangkan:

| Sentimen | Jumlah data latih |
|---|---:|
| Netral | 9.827 |
| Negatif | 7.737 |
| Positif | 4.501 |

Masalahnya, kelas mayoritas jauh lebih banyak daripada kelas minoritas. Jika dibiarkan, model bisa malas dan terlalu sering menebak kelas mayoritas.

### Solusinya: random oversampling

Notebook menyalin data kelas Negatif dan Positif secara acak sampai jumlahnya sama dengan kelas Netral.

Hasilnya:

| Sentimen | Jumlah setelah oversampling |
|---|---:|
| Netral | 9.827 |
| Negatif | 9.827 |
| Positif | 9.827 |

Total data latih menjadi 29.481 komentar.

### Hal yang sangat penting

Oversampling **hanya dilakukan pada data latih**. Data uji tidak diubah sama sekali.

Alasannya:

- Data latih sengaja digandakan agar model adil dalam mempelajari semua kelas.
- Data uji harus tetap menjadi ujian yang asli dan tidak dimanipulasi.

Perlu juga diketahui bahwa pada susunan notebook ini oversampling dilakukan sebelum TF-IDF, sehingga komentar hasil penggandaan ikut memengaruhi kosakata dan bobot IDF khusus pada data latih.

---

## 10. TF-IDF: Mengubah Teks Menjadi Angka

**Bagian:** `## 9. Feature Extraction (TF-IDF)`

Komputer tidak bisa langsung memahami kalimat. TF-IDF mengubah teks menjadi angka.

Ide sederhananya:

> Kata yang sering muncul dalam satu komentar tetapi jarang muncul di komentar lain dianggap lebih penting.

Contoh:

- Kata `asap` yang muncul di komentar tertentu bisa menjadi ciri penting.
- Kata `yang` muncul di hampir semua komentar, sehingga kurang membantu membedakan sentimen.

Pengaturan TF-IDF di notebook:

```python
TfidfVectorizer(
    ngram_range=(1, 2),
    max_features=3000,
    min_df=2
)
```

Artinya:

| Pengaturan | Penjelasan sederhana |
|---|---|
| `ngram_range=(1, 2)` | Model melihat kata tunggal dan pasangan dua kata berurutan |
| `max_features=3000` | Maksimal hanya 3.000 fitur kata/pasangan kata yang dipakai |
| `min_df=2` | Kata yang muncul di kurang dari 2 dokumen dibuang |

Contoh bigram atau pasangan kata:

```text
titik panas
kebakaran hutan
semoga hujan
```

Setelah TF-IDF, data latih berubah menjadi tabel angka berukuran:

```text
29.481 baris × 3.000 kolom
```

Data latih menggunakan `fit_transform`, sedangkan data uji menggunakan `transform`. Artinya data uji mengikuti daftar kata yang sudah dipelajari dari data latih.

---

## 11. Melatih Multinomial Naive Bayes

**Bagian:** `## 10. Model Training (Naive Bayes)`

Naive Bayes belajar dari data latih dengan cara sederhana:

1. Menghitung seberapa sering kata tertentu muncul pada komentar Positif.
2. Menghitung seberapa sering kata tersebut muncul pada komentar Netral.
3. Menghitung seberapa sering kata tersebut muncul pada komentar Negatif.
4. Saat ada komentar baru, model mengumpulkan bukti dari semua kata di dalamnya.
5. Kelas dengan bukti terkuat dipilih sebagai prediksi.

Model ini disebut *naive* karena menganggap setiap kata cukup berdiri sendiri. Asumsi ini memang sederhana, tetapi metode ini sudah lama digunakan untuk klasifikasi teks dan sering bekerja cukup baik.

### Hyperparameter tuning

Notebook mencoba beberapa nilai `alpha`:

```text
0.1, 0.5, 1.0, 1.5, 2.0
```

`alpha` digunakan untuk *Laplace smoothing*. Fungsinya adalah mencegah probabilitas menjadi nol hanya karena sebuah kata belum pernah muncul pada suatu kelas selama pelatihan.

Pencarian dilakukan dengan `GridSearchCV`, validasi silang 5 lipatan, dan pengukuran `f1_macro`.

Hasil terbaik:

```text
alpha = 0.1
```

---

## 12. Evaluasi Model

**Bagian:** `## 11. Model Evaluation`

Setelah model dilatih, model diuji pada 5.517 data uji.

Hasil notebook:

| Metrik | Hasil |
|---|---:|
| Accuracy data uji | 0,7452 |
| Macro F1 data uji | 0,62 |
| Skor CV terbaik (GridSearchCV, f1_macro) | 0,8353 |

Artinya, sekitar **74,52% prediksi model pada data uji benar**. Angka accuracy ini perlu dibaca bersama Macro F1 dan hasil per kelas karena kelas Netral mendominasi data uji.

### Hasil per kelas

| Kelas | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Negatif | 0,28 | 0,74 | 0,41 | 369 |
| Netral | 0,94 | 0,74 | 0,83 | 4.436 |
| Positif | 0,54 | 0,80 | 0,64 | 712 |

### Arti istilahnya

- **Accuracy:** persentase seluruh tebakan yang benar.
- **Precision:** dari tebakan model untuk suatu kelas, berapa yang benar-benar termasuk kelas tersebut.
- **Recall:** dari semua data yang asli milik suatu kelas, berapa banyak yang berhasil ditemukan model.
- **F1-Score:** keseimbangan antara precision dan recall.
- **Macro-F1:** rata-rata F1 dari semua kelas tanpa didominasi kelas terbanyak.
- **Cross-validation:** pengujian diulang dengan lima pembagian data berbeda. Hasilnya lalu dirata-ratakan.
- **Support:** jumlah data asli pada masing-masing kelas.

Interpretasi sederhananya:

- Kelas Netral memiliki precision tertinggi, yaitu 0,94, dengan recall 0,74.
- Kelas Negatif paling sulit dikenali dengan F1-Score 0,41. Recall-nya cukup tinggi (0,74), tetapi precision-nya rendah (0,28), artinya banyak prediksi Negatif yang tidak tepat.
- Kelas Positif berada di tengah dengan F1-Score 0,64, precision 0,54, dan recall 0,80.

### Catatan metodologi cross-validation di notebook

Skor CV terbaik yang tersimpan pada output notebook adalah 0,8353 dari GridSearchCV dengan metrik `f1_macro`. Nilai ini merupakan estimasi selama pemilihan parameter pada data latih, sedangkan angka final model tetap dibaca dari data uji pada tabel di atas.

---

## 13. Confusion Matrix

**Bagian:** `## 12. Confusion Matrix`

Confusion matrix adalah tabel yang membandingkan **label asli** dengan **label hasil prediksi**.

Cara membacanya:

- Baris menunjukkan label sebenarnya.
- Kolom menunjukkan tebakan model.
- Angka pada diagonal adalah tebakan yang benar.
- Angka di luar diagonal menunjukkan kesalahan atau kelas yang tertukar.

Contoh cara memahami:

> Jika komentar asli Netral tetapi diprediksi Negatif, angka tersebut masuk ke baris Netral dan kolom Negatif.

Confusion matrix membantu menjawab pertanyaan penting: **model paling sering keliru di antara kelas yang mana?**

---

## 14. Menguji Kalimat Baru

**Bagian:** `## 13. Inference / Testing`

Notebook mencoba memprediksi tiga kalimat baru. Setiap kalimat harus melewati proses yang sama seperti data pelatihan:

```text
kalimat baru
  → preprocessing
  → TF-IDF
  → Naive Bayes
  → label prediksi + probabilitas
```

Hasilnya:

| Kalimat | Prediksi | Keyakinan |
|---|---|---:|
| “Alhamdulillah hujan turun di Kalimantan, semoga asap karhutla segera padam.” | Positif | 99,9% |
| “Asap kebakaran hutan makin parah, sesak napas dan pemerintah lambat menangani!” | Negatif | 99,4% |
| “BMKG melaporkan adanya 120 titik panas di wilayah Sumatera Selatan hari ini.” | Netral | 62,2% |

Perhatikan kalimat ketiga. Walaupun prediksinya Netral, keyakinannya hanya 62,2%. Artinya model masih cukup ragu. Netral hanya merupakan kelas yang paling mungkin menurut model, bukan jawaban yang sangat pasti.

---

## 15. Menyimpan Model

**Bagian:** `## 14. Model Saving`

Model dan TF-IDF disimpan secara terpisah menggunakan `joblib`:

```text
models/multinomial_nb_youtube.joblib
models/tfidf_vectorizer_youtube.joblib
```

Ukuran file hasil run notebook:

| File | Ukuran |
|---|---:|
| Model Naive Bayes | 141,5 KB |
| TF-IDF Vectorizer | 98,5 KB |

Setelah disimpan, notebook memuat ulang kedua file untuk memastikan model benar-benar bisa digunakan kembali tanpa melatih ulang dari awal.

### Mengapa dua file harus disimpan bersama?

TF-IDF dan model saling bergantung:

- TF-IDF mengetahui daftar kata dan cara mengubah teks menjadi angka.
- Model mengetahui cara membaca angka tersebut untuk memprediksi sentimen.

Jika hanya model yang disimpan tanpa TF-IDF, kalimat baru tidak dapat diubah ke format angka yang sama seperti saat pelatihan.

---

## Alur yang Perlu Dihafal

Ringkasan proses dari awal sampai akhir:

```text
1. Ambil komentar YouTube
2. Periksa dataset dengan EDA
3. Ambil label dari label_lexicon
4. Bersihkan tabel dan buang komentar yang tidak layak
5. Bersihkan serta normalisasi teks
6. Bagi data menjadi 80% latih dan 20% uji
7. Seimbangkan data latih dengan oversampling
8. Ubah teks menjadi angka dengan TF-IDF
9. Latih Multinomial Naive Bayes
10. Cari alpha terbaik dengan GridSearchCV
11. Evaluasi dengan accuracy, classification report, CV, dan confusion matrix
12. Uji kalimat baru
13. Simpan model dan vectorizer
```

---

## Daftar Istilah Singkat

| Istilah | Arti sederhana |
|---|---|
| Scraping | Mengambil data dari platform secara terprogram |
| EDA | Melihat dan memahami data sebelum modeling |
| Lexicon | Kamus kata yang digunakan untuk memberi label awal |
| Preprocessing | Membersihkan dan menyeragamkan teks |
| Case folding | Mengubah semua huruf menjadi kecil |
| Tokenisasi | Memecah kalimat menjadi kata-kata |
| Stopword | Kata umum yang dihapus karena kurang membantu |
| Stemming | Mengubah kata menjadi bentuk dasar |
| Stratified | Pembagian data yang menjaga proporsi kelas |
| Oversampling | Menggandakan data kelas minoritas |
| TF-IDF | Cara mengubah teks menjadi angka berdasarkan pentingnya kata |
| Bigram | Pasangan dua kata yang berurutan |
| Hyperparameter | Pengaturan model yang ditentukan sebelum pelatihan |
| Cross-validation | Pengujian dengan beberapa pembagian data secara bergantian |
| Inference | Menggunakan model final untuk memprediksi data baru |
| Confusion matrix | Tabel perbandingan label asli dan hasil prediksi |

---

## Keterbatasan yang Sebaiknya Dipahami

1. **Label masih berasal dari lexicon.**  
   Accuracy 74,52% terutama menunjukkan kemampuan model meniru pola label yang tersedia, bukan membuktikan label tersebut selalu sesuai penilaian manusia.

2. **Bahasa komentar masih berupa asumsi dari proses scraping.**  
   Verifikasi manual tetap diperlukan jika ingin kualitas data lebih kuat.

3. **Data komentar bergantung pada video sumber.**  
   Komentar pada satu video tertentu dapat memiliki konteks yang berbeda dari video lain.

4. **Kelas Negatif paling sulit dikenali.**  
   F1-Score Negatif hanya 0,41 dengan precision 0,28, sehingga banyak prediksi Negatif yang tidak tepat.

5. **Perlu pengecekan duplikat pasca-preprocessing.**  
   Notebook sudah menghapus `clean_text` yang kembar di seluruh data sebelum pembagian latih/uji. Ini membantu mengurangi kemungkinan teks yang sama muncul di kedua sisi.

---

## Kesimpulan

Notebook ini membangun pipeline klasifikasi sentimen secara lengkap:

1. Mengambil komentar YouTube tentang karhutla.
2. Membersihkan data tabel dan teks komentar.
3. Menggunakan label lexicon yang sudah tersedia.
4. Membagi data menjadi data latih dan data uji.
5. Menyeimbangkan kelas menggunakan oversampling.
6. Mengubah teks menjadi angka menggunakan TF-IDF.
7. Melatih Multinomial Naive Bayes dengan alpha terbaik 0,1.
8. Mendapatkan accuracy data uji sebesar 74,52%.
9. Menguji model pada kalimat baru.
10. Menyimpan model dan vectorizer agar dapat digunakan kembali.

Intinya, notebook ini bukan hanya menjalankan satu model. Notebook ini menunjukkan seluruh perjalanan data teks dari komentar mentah di YouTube sampai akhirnya menjadi keputusan sentimen: Positif, Netral, atau Negatif.
