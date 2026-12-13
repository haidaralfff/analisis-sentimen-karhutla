# Panduan Lengkap Notebook Analisis Sentimen Kebakaran Hutan

Dokumen ini menjelaskan langkah demi langkah apa yang terjadi di dalam notebook `notebook/analisis_sentimen_karhutla_nb.ipynb` dengan bahasa yang sederhana.

---

## Gambaran Besar Proyek
Proyek ini bertujuan untuk mengetahui **bagaimana pendapat atau perasaan masyarakat di media sosial X (Twitter)** tentang isu **kebakaran hutan dan lahan (karhutla)** — apakah cenderung **Positif**, **Negatif**, atau **Netral** — menggunakan metode **Multinomial Naive Bayes**.

---

## Tahapan dari Awal sampai Akhir

### 1. Memanggil Library (`Section 0`)
Di bagian paling awal, kita memanggil alat-alat (*library*) Python yang dibutuhkan:
- `pandas` & `numpy`: untuk membaca dan mengolah tabel data (seperti Excel).
- `matplotlib` & `seaborn`: untuk membuat grafik.
- `scikit-learn`: untuk mengubah teks menjadi angka (TF-IDF), melatih model Naive Bayes, dan menghitung nilai akurasinya.

---

### 2. Membaca Data Mentah (`Section 1`)
Notebook membaca file gabungan hasil scraping di `dataset/dataset_karhutla_merged_v2.csv` yang berisi **444 tweet unik**.

---

### 3. Membersihkan Tabel Data (`Section 2`)
Data mentah hasil scraping punya sangat banyak kolom yang tidak terpakai. Di tahap ini kita merapikannya:
1. **Ambil kolom penting saja:** hanya menyisakan 11 kolom inti seperti `id`, `createdAt` (waktu), `username`, `fullText` (isi tweet), `lang` (bahasa), dan `searchTerm` (kata kunci).
2. **Isi data kosong:** jika ada `username` yang kosong diisi `'unknown'`, dan jika `searchTerm` kosong diisi `'lainnya'`.
3. **Hapus duplikat:** membuang tweet yang kembar agar tidak dihitung dua kali.
4. **Filter bahasa & bot:** hanya mengambil tweet berbahasa Indonesia (`lang == 'in'`), membuang akun bot (`grok`), dan membuang tweet yang terlalu pendek (kurang dari 3 kata).
5. **Simpan:** hasilnya disimpan ke `data/01_cleaned_tweets.csv`.

---

### 4. Melihat Gambaran Data dengan Grafik (`Section 3`)
Notebook membuat 2 grafik batang sederhana untuk melihat:
- Kata kunci apa yang paling banyak muncul (`searchTerm`).
- Akun siapa yang paling sering mengirim tweet tentang karhutla.

---

### 5. Membersihkan Teks Tweet (`Section 4`)
Komputer tidak bisa langsung membaca kalimat yang berantakan. Jadi setiap isi tweet (`fullText`) dibersihkan menjadi `clean_text` lewat 4 langkah:
1. **Huruf kecil semua (*Case Folding*):** supaya kata `"ASAP"` dan `"asap"` dianggap sama.
2. **Hapus bagian yang tidak perlu (*Cleaning*):** membuang link (`https://...`), mention (`@nama`), tanda `#`, angka, dan tanda baca.
3. **Rapikan kata singkatan (*Normalisasi Slang*):** mengubah bahasa gaul/singkatan menjadi kata baku, misalnya `yg` → `yang`, `gak` → `tidak`, `karhutla` → `kebakaran hutan dan lahan`.
4. **Hapus kata umum (*Stopword Removal*):** membuang kata sambung seperti `yang`, `di`, `dan` karena tidak menunjukkan perasaan. **Catatan penting:** kata negasi seperti `tidak`, `bukan`, `jangan`, `belum` **tidak dihapus** agar arti kalimat tidak terbalik.

Setelah bersih, tweet yang `clean_text`-nya kembar dihapus lagi agar tidak bocor ke data uji.

---

### 6. Memberi Label Sentimen (`Section 5`)
Model Naive Bayes butuh contoh jawaban (**Positif**, **Negatif**, atau **Netral**) untuk belajar:
- Jika Anda sudah membuat file label manual di `data/02_labeled_tweets.csv`, notebook otomatis memakai file tersebut.
- Jika belum ada, notebook otomatis memberi label sementara menggunakan kamus kata (*lexicon*) dan menyimpannya ke `data/02_labeled_template_prelabeled.csv`.

---

### 7. Melatih & Menguji Model Naive Bayes (`Section 6`)
Di sinilah proses *Machine Learning* berjalan:
1. **Bagi Data (80% Latih, 20% Uji):** 80% data dipakai untuk mengajari model, dan 20% sisanya disimpan sebagai soal ujian untuk mengetes kepintaran model.
2. **Ubah Teks Jadi Angka (TF-IDF):** komputer menghitung seberapa penting suatu kata (dan gabungan 2 kata berurutan) di setiap tweet.
3. **Seimbangkan Data Latih (*Random Oversampling*):** karena tweet `Negatif` jauh lebih banyak daripada `Positif`, jumlah data `Positif` dan `Netral` di data latih disamakan jumlahnya agar model tidak berat sebelah.
4. **Cari Pengaturan Terbaik (*Hyperparameter Tuning*):** `GridSearchCV` mencoba beberapa nilai `alpha` (*Laplace Smoothing*) untuk mencari pengaturan Naive Bayes yang paling akurat.
5. **Ukur Nilai Model:** model dites pada 20% data uji untuk melihat:
   - **Accuracy:** berapa persen tebakan yang benar secara keseluruhan.
   - **Precision, Recall, F1-Score:** seberapa bagus model menebak masing-masing kelas (`Positif`, `Negatif`, `Netral`).
   - **Confusion Matrix:** tabel kotak yang menunjukkan tebakan benar vs tebakan yang tertukar.

---

### 8. Uji Coba Kalimat Baru (`Section 7`)
Di bagian terakhir, kita memasukkan 3 contoh kalimat baru. Kalimat tersebut dibersihkan dengan cara yang sama, lalu model menebak sentimennya beserta persentase keyakinannya (`predict_proba`), misalnya `[Positif | 85.2%]`.
