# Konsep Penelitian

## Analisis Sentimen Karhutla pada Komentar YouTube Menggunakan TF-IDF dengan Multinomial Naive Bayes

*Sentiment Analysis of Karhutla in YouTube Comments Using TF-IDF with Multinomial Naive Bayes*

---

## 1. Ide Pokok dalam Satu Kalimat

Penelitian ini mengambil komentar publik berbahasa Indonesia tentang kebakaran hutan dan lahan (karhutla) di YouTube, lalu mengklasifikasikannya secara otomatis ke dalam tiga kelas sentimen — **Positif, Netral, Negatif** — menggunakan pembobotan **TF-IDF** dan algoritme **Multinomial Naive Bayes**, untuk mengetahui bagaimana persepsi publik terhadap isu karhutla dan seberapa baik model sederhana ini bekerja.

> Intinya: teks komentar diubah menjadi angka (TF-IDF), angka itu dipelajari model (Naive Bayes), lalu model menebak sentimen komentar baru.

---

## 2. Latar Belakang Masalah

1. **Karhutla adalah isu publik berulang di Indonesia.** Terutama pada musim kemarau dan di lahan gambut Kalimantan dan Sumatera. Dampaknya merusak ekosistem dan menimbulkan kabut asap yang mengganggu kesehatan, transportasi, pendidikan, dan ekonomi.
2. **Persepsi publik terekam di media sosial, khususnya YouTube.** Pengguna menuliskan laporan kejadian, keluhan atas asap, kritik terhadap penanganan pemerintah, apresiasi kepada petugas pemadam, dan informasi faktual (misalnya dari BMKG).
3. **Komentar jumlahnya besar dan berbentuk teks bebas**, sehingga tidak bisa dianalisis manual satu per satu.
4. **Analisis sentimen** — cabang penambangan teks (*text mining*) yang mengklasifikasikan teks berdasarkan opini/perasaan di dalamnya — adalah pendekatan yang lazim untuk masalah ini.
5. **TF-IDF + Multinomial Naive Bayes** dipilih karena sederhana, cepat dilatih, dan hasilnya mudah ditafsirkan — cocok sebagai baseline klasifikasi teks yang kuat.

**Masalah yang dijawab:** bagaimana cara mengetahui sentimen publik dari ribuan komentar YouTube tentang karhutla secara otomatis, dan apakah metode TF-IDF + Multinomial Naive Bayes cukup baik untuk melakukannya?

---

## 3. Pertanyaan Penelitian

1. Bagaimana karakteristik komentar YouTube berbahasa Indonesia tentang karhutla setelah pembersihan data?
2. Bagaimana distribusi sentimen publik pada komentar tersebut?
3. Seberapa baik Multinomial Naive Bayes dengan fitur TF-IDF mengklasifikasikan sentimen komentar karhutla?

---

## 4. Tujuan Penelitian

1. Mengetahui karakteristik komentar YouTube berbahasa Indonesia tentang karhutla.
2. Mengetahui distribusi sentimen publik (Positif, Netral, Negatif) pada komentar karhutla di YouTube.
3. Mengevaluasi kinerja Multinomial Naive Bayes + TF-IDF dalam mengklasifikasikan sentimen komentar karhutla.

Hasilnya diharapkan membantu pemerintah, peneliti, dan jurnalis memantau respons publik dan mengevaluasi komunikasi publik selama kejadian karhutla.

---

## 5. Konsep dan Teori yang Mendasari

| Konsep | Pengertian | Peran dalam penelitian |
|---|---|---|
| **Analisis sentimen** | Mengklasifikasikan teks berdasarkan opini/perasaan yang dikandungnya (Pang & Lee, 2008; Liu, 2012) | Tugas utama penelitian: menentukan kelas sentimen tiap komentar |
| **Text mining / klasifikasi teks** | Mengubah teks menjadi pola yang bisa dipelajari mesin | Kerangka umum pipeline penelitian |
| **TF-IDF** (*Term Frequency–Inverse Document Frequency*) | Memberi bobot lebih besar pada kata yang khas untuk suatu dokumen/kelas, dan bobot kecil pada kata yang muncul di hampir semua dokumen (Salton & Buckley, 1988; Spärck Jones, 1972) | Mengubah teks menjadi vektor angka yang bisa diproses model |
| **Multinomial Naive Bayes** | Model probabilistik yang menghitung seberapa sering tiap kata muncul pada tiap kelas, lalu memilih kelas dengan bukti terkuat (McCallum & Nigam, 1998) | Algoritme klasifikasi sentimennya |
| **Pelabelan berbasis kamus (*lexicon*)** | Kata-kata tertentu sudah ditentukan cenderung positif/negatif; komentar yang memuat kata itu diberi label sesuai kategorinya (Koto & Rahmaningtyas, 2017 — InSet) | Membuat label otomatis tanpa anotasi manual |
| **Preprocessing teks Bahasa Indonesia** | Case folding, cleaning, normalisasi slang, tokenisasi, stopword removal, stemming Sastrawi (Adriani et al., 2007) | Menyeragamkan teks agar mudah dipelajari model |
| **Data tidak seimbang (*imbalanced*)** | Jumlah tiap kelas tidak sama; model cenderung hanya menebak kelas mayoritas (Chawla et al., 2002) | Ditangani dengan *random oversampling* hanya pada data latih |

### Cara model "belajar" (analogi sederhana)

Model belajar seperti siswa yang membaca banyak contoh berlabel:

1. Model membaca ribuan komentar latihan yang sudah berlabel.
2. Model mencatat kata apa yang sering muncul pada kelas Positif, Netral, dan Negatif.
3. Untuk komentar baru, model menghitung kelas mana yang paling cocok berdasarkan kata-kata di dalamnya.
4. Kelas dengan nilai tertinggi dipilih sebagai prediksi.

Model **tidak** memahami makna kalimat seperti manusia. Model hanya mengenali pola kata dari data latihan.

---

## 6. Definisi Kelas Sentimen

| Kelas | Arti | Contoh |
|---|---|---|
| **Positif** | Lega, senang, mendukung, berharap baik; ungkapan syukur, doa, pujian | *"Alhamdulillah hujan turun, semoga asap segera padam"* |
| **Netral** | Hanya informasi atau pertanyaan faktual; juga komentar yang tidak memuat kata kamus mana pun | *"BMKG melaporkan 120 titik panas di Sumatera Selatan"* |
| **Negatif** | Marah, sedih, kecewa, mengeluh, menyalahkan; kritik dan keprihatinan | *"Asap makin parah, sesak napas, penanganan pemerintah lambat"* |

> Catatan penting: kata topik seperti "asap", "bakar", "kabut" sengaja **tidak** dimasukkan ke kamus sentimen, karena kata-kata itu netral terhadap perasaan — yang membedakan sentimen adalah kata di sekitarnya.

---

## 7. Kerangka Berpikir / Alur Pipeline

```mermaid
flowchart TD
    A["Pengumpulan data<br/>YouTube Data API v3<br/>30.014 komentar mentah"] --> B["Exploratory Data Analysis<br/>cek jumlah, duplikat,<br/>panjang teks, distribusi"]
    B --> C["Pelabelan otomatis<br/>kamus sentimen (41 positif, 46 negatif)<br/>tanpa kata kamus → Netral"]
    C --> D["Cleaning data<br/>buang kosong/duplikat,<br/>komentar < 3 kata, non-Indonesia<br/>→ 27.906 komentar"]
    D --> E["Preprocessing teks<br/>case folding → cleaning → normalisasi slang<br/>→ tokenisasi → stopword removal<br/>(negasi dipertahankan) → stemming<br/>→ 27.582 komentar siap model"]
    E --> F["Split data 80:20 stratified<br/>latih 22.065 · uji 5.517"]
    F --> G["Pipeline di dalam CV 5 lipatan:<br/>TF-IDF → oversampling → Naive Bayes<br/>GridSearchCV (F1 makro)"]
    G --> H["Evaluasi data uji<br/>Accuracy, Precision, Recall, F1<br/>+ confusion matrix"]
    H --> I["Inference<br/>prediksi komentar baru<br/>+ probabilitas"]
```

Alur lengkapnya — dari komentar mentah sampai keputusan sentimen:

```text
Scraping YouTube → EDA → Labeling kamus → Cleaning tabel → Preprocessing teks
→ Bagi latih/uji 80:20 → TF-IDF + Oversampling + Naive Bayes (di dalam pipeline)
→ GridSearchCV → Evaluasi → Uji kalimat baru → Simpan model
```

---

## 8. Metode secara Ringkas

| Tahap | Yang dilakukan | Keterangan kunci |
|---|---|---|
| Pengumpulan data | YouTube Data API v3, kata kunci seperti *"karhutla kebakaran hutan lahan"*, *"titik panas karhutla BMKG BNPB"* | Maks. 50 komentar/video dibatasi agar satu video viral tidak mendominasi |
| EDA | Jumlah komentar, duplikat, rentang tanggal, video/channel unik, panjang teks, `likeCount`/`viewCount` | 30.014 komentar, 283 video, 87 kanal, rentang 2015–2026 |
| Pelabelan | Rule-based dengan `rule-auto-label` + kamus berstatus `final` | 41 kata/frasa positif, 46 negatif; tidak ada kata kamus → Netral |
| Cleaning | Buang baris kosong/duplikat, filter Bahasa Indonesia, buang komentar < 3 kata | 30.014 → 27.906 |
| Preprocessing | Case folding, hapus URL/mention/simbol, normalisasi slang (*yg→yang*, *gak→tidak*, *kalsel→kalimantan selatan*), tokenisasi, stopword removal (negasi *tidak, bukan, jangan, belum* dipertahankan), stemming Sastrawi | 27.906 → 27.582 |
| Splitting | 80:20 stratified, `random_state=42` | Latih 22.065 · Uji 5.517 |
| Penyeimbangan | Random oversampling di dalam pipeline, hanya pada data latih | Data uji tidak diubah |
| Feature extraction | TF-IDF unigram + bigram, `min_df=2` | Vectorizer dipelajari dari data latih saja |
| Training | Multinomial Naive Bayes + GridSearchCV 5-fold, metrik F1 makro | Alpha, `max_features`, `sublinear_tf`, rasio oversampling dicari |
| Evaluasi | Accuracy, Precision, Recall, F1 per kelas + makro, confusion matrix | Dibandingkan juga dengan baseline kelas mayoritas |
| Inference | Prediksi 3 komentar baru + probabilitasnya | Kalimat baru melewati preprocessing yang sama |

Penempatan TF-IDF dan oversampling **di dalam** pipeline penting agar kosakata dan penggandaan sampel hanya dihitung dari lipatan latih — data uji tidak bocor ke pelatihan.

---

## 9. Hasil Pokok

| Hal | Hasil |
|---|---|
| Data mentah | 30.014 komentar → dibersihkan menjadi **27.582** komentar siap model |
| Cakupan kamus | Kamus memberi label Positif/Negatif pada 8.455 komentar mentah (**28,2%**); sisanya Netral |
| Distribusi sentimen | **Netral 80,40%** (22.177) · Positif 12,91% (3.560) · Negatif 6,69% (1.845) |
| Parameter terbaik | `alpha = 0,1` (GridSearchCV, CV 5 lipatan, skor F1 makro 0,8353) |
| Accuracy data uji | **74,52%** — di bawah baseline kelas mayoritas (80,40%), karena model juga belajar mengenali kelas minoritas |
| Macro F1 data uji | **0,62** (Weighted F1 0,77) — metrik yang lebih tepat dibaca daripada accuracy |
| Kinerja per kelas | Netral: F1 0,83 (Precision 0,94) · Positif: F1 0,64 · Negatif: F1 0,41 (Precision 0,28) — kelas tersulit |

**Pembacaan hasil yang jujur:** dominasi Netral bukan murni karakter percakapan publik — kelas ini juga menampung semua komentar yang kosakatanya tidak terdaftar di kamus (sindiran, bahasa gaul, ungkapan baru). Angka kinerja di atas mengukur seberapa baik model meniru label kamus, **bukan** ketepatan terhadap penilaian manusia.

---

## 10. Asumsi dan Keterbatasan

1. **Label berasal dari kamus kecil yang belum divalidasi manual.** Model pada dasarnya belajar meniru aturan kamus; kinerja terhadap penilaian manusia belum diketahui.
2. **Cakupan kamus hanya 28,2%.** Sebagian besar komentar langsung berlabel Netral karena tidak memuat kata kamus.
3. **Label bahasa Indonesia diasumsikan** dari parameter pencarian API, bukan dari deteksi bahasa yang pasti — perlu verifikasi.
4. **Kelas Negatif paling sulit dikenali** (F1 0,41, Precision 0,28): model rajin memprediksi Negatif, tetapi banyak yang meleset.
5. **Negasi dan bahasa gaul belum ditangani khusus**, misalnya sarkasme dan kata gaul di luar kamus.

---

## 11. Ruang Lingkup

- **Objek:** komentar YouTube berbahasa Indonesia bertema karhutla.
- **Keluaran kelas:** hanya tiga — Positif, Netral, Negatif.
- **Algoritme:** hanya satu — Multinomial Naive Bayes dengan fitur TF-IDF.
- **Tidak mencakup:** perbandingan algoritme lain, anotasi manual, dan analisis kesalahan per kelas yang mendalam.

---

## 12. Manfaat dan Pengembangan Selanjutnya

**Manfaat:** pemerintah, peneliti, dan jurnalis dapat memantau respons publik terhadap karhutla secara otomatis dan cepat, tanpa membaca ribuan komentar satu per satu.

**Pengembangan yang disarankan:**

1. Labeli sampel komentar secara manual oleh lebih dari satu anotator dan ukur kesepakatannya, agar kinerja bisa dibandingkan dengan penilaian manusia.
2. Perluas kamus, misalnya dengan InSet, dan tangani negasi serta bahasa gaul.
3. Gunakan toolbox imbalance seperti `imbalanced-learn`.
4. Bandingkan dengan algoritme lain: SVM, regresi logistik, atau model *transformer* berbahasa Indonesia.
5. Sajikan analisis kesalahan per kelas dari confusion matrix.

---

## Referensi Singkat

- Adriani et al. (2007) — stemming Bahasa Indonesia (Sastrawi).
- Chawla et al. (2002) — oversampling / SMOTE.
- Koto & Rahmaningtyas (2017) — kamus sentimen InSet.
- Liu (2012); Pang & Lee (2008) — analisis sentimen dan opinion mining.
- McCallum & Nigam (1998) — Multinomial Naive Bayes untuk klasifikasi teks.
- Salton & Buckley (1988); Spärck Jones (1972) — TF-IDF.
- Pedregosa et al. (2011) — scikit-learn.

Detail implementasi: `docs/artikel_analisis_sentimen_karhutla.md`, `docs/alur_presentasi.md`, `docs/penjelasan_notebook.md`, dan `notebook/analisis_sentimen_karhutla_nb.ipynb`.
