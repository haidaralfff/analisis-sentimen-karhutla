# Analisis Sentimen Karhutla pada Komentar YouTube Menggunakan TF-IDF dengan Multinomial Naive Bayes

*Sentiment Analysis of Karhutla in YouTube Comments Using TF-IDF with Multinomial Naive Bayes*

Penulis¹, Penulis²

Afiliasi Penulis¹, Afiliasi Penulis²

email: email penulis¹

**ABSTRAK**

Kebakaran hutan dan lahan (karhutla) memicu percakapan publik yang intens di YouTube. Penelitian ini menganalisis sentimen komentar berbahasa Indonesia tentang karhutla dan mengevaluasi Multinomial Naive Bayes dengan fitur TF-IDF untuk mengklasifikasikannya ke dalam kelas Positif, Netral, dan Negatif. Sebanyak 30.014 komentar dikumpulkan melalui YouTube Data API v3, dibersihkan menjadi 27.582 komentar, dan dilabeli otomatis menggunakan kamus sentimen. Data dibagi 80:20 secara terstratifikasi, sedangkan penyeimbangan kelas dan pembobotan TF-IDF dihitung hanya dari data latih di dalam validasi silang lima lipatan. Sentimen Netral mendominasi (80,40%), diikuti Positif (12,91%) dan Negatif (6,69%). Model yang dievaluasi mencapai akurasi 74,52% dan F1 makro 0,62 pada data uji; akurasi ini berada di bawah *baseline* kelas mayoritas (80,40%), sehingga Macro F1 dan hasil per kelas merupakan ringkasan yang lebih tepat. Hasil ini bergantung pada label kamus yang belum divalidasi secara manual.

**Kata Kunci:** analisis sentimen; kebakaran hutan dan lahan; TF-IDF; Multinomial Naive Bayes; komentar YouTube

***ABSTRACT***

*Forest and land fires (karhutla) trigger intensive public discussion on YouTube. This study analyzes the sentiment of Indonesian-language comments about karhutla and evaluates Multinomial Naive Bayes with TF-IDF features for classifying them as Positive, Neutral, or Negative. A total of 30,014 comments were collected through the YouTube Data API v3, cleaned into 27,582 comments, and labeled automatically using a sentiment lexicon. The data were split 80:20 with stratification, while class balancing and TF-IDF weighting were computed only from training data inside five-fold cross-validation. Neutral sentiment dominates (80.40%), followed by Positive (12.91%) and Negative (6.69%). The evaluated model reaches 74.52% accuracy and a 0.62 macro F1 on the test data; this accuracy is below the majority-class baseline (80.40%), so Macro F1 and per-class results provide a more appropriate summary. These results depend on lexicon labels that have not been validated manually.*

***Keywords:** sentiment analysis; forest and land fires; TF-IDF; Multinomial Naive Bayes; YouTube comments*

## PENDAHULUAN

Kebakaran hutan dan lahan (karhutla) merupakan bencana lingkungan yang berulang di Indonesia, terutama pada musim kemarau dan di lahan gambut Kalimantan dan Sumatera. Karhutla merusak ekosistem dan keanekaragaman hayati, serta menimbulkan kabut asap yang mengganggu kesehatan, jarak pandang, transportasi, pendidikan, dan aktivitas ekonomi. Karena dampaknya luas dan berulang, karhutla hampir selalu menjadi isu publik yang ramai diperbincangkan.

Percakapan publik tentang karhutla tidak hanya terjadi di media massa, tetapi juga di platform video seperti YouTube. Pengguna menyampaikan laporan kejadian, keluhan atas kabut asap, kritik terhadap penanganan pemerintah, apresiasi kepada petugas pemadam, dan informasi faktual dari lembaga seperti BMKG. Komentar-komentar tersebut menyimpan informasi tentang cara publik memandang isu karhutla, tetapi jumlahnya besar dan berbentuk teks bebas sehingga sulit dianalisis secara manual.

Analisis sentimen, yaitu cabang penambangan teks (*text mining*) yang mengklasifikasikan teks berdasarkan opini atau perasaan yang dikandungnya, menjadi pendekatan yang lazim untuk persoalan ini. Pada penelitian ini teks diklasifikasikan ke dalam tiga kelas: Positif, Netral, dan Negatif. Hasilnya dapat membantu pemerintah, peneliti, dan jurnalis memantau respons publik dan mengevaluasi komunikasi publik selama kejadian karhutla.

Untuk bahasa Indonesia, sumber daya yang tersedia mencakup kamus sentimen seperti InSet yang disusun dari data *microblog* dan algoritme *stemming* untuk menghasilkan bentuk dasar kata. Kamus sentimen memungkinkan pelabelan otomatis tanpa anotasi manual, tetapi label yang dihasilkan hanya mencerminkan kata yang tercantum dalam kamus. Pada klasifikasi teks, pembobotan TF-IDF (*Term Frequency-Inverse Document Frequency*) mengubah teks menjadi representasi numerik dengan memberi bobot lebih besar pada kata yang khas bagi suatu dokumen. Multinomial Naive Bayes kemudian memodelkan hubungan kata dan kelas secara probabilistik dan umum dipakai dalam klasifikasi teks. Kombinasi keduanya dipilih karena sederhana, cepat dilatih, dan hasilnya mudah ditafsirkan.

Data penelitian berupa komentar YouTube tentang karhutla yang dikumpulkan melalui YouTube Data API v3 dengan pembatasan jumlah komentar per video, sehingga satu video viral tidak mendominasi dataset. Masalah penelitian dirumuskan untuk mengetahui karakteristik komentar YouTube berbahasa Indonesia tentang karhutla setelah pembersihan data, distribusi sentimen publik pada komentar tersebut, serta seberapa baik Multinomial Naive Bayes dengan fitur TF-IDF mengklasifikasikan sentimen komentar karhutla.

Penelitian ini bertujuan menerapkan alur analisis sentimen yang lengkap, mulai dari pembersihan dan eksplorasi data, praproses teks, pelabelan, dan ekstraksi fitur, hingga penanganan ketimpangan kelas serta pelatihan dan evaluasi model. Hasil dan keterbatasan penelitian dibahas pada bagian Hasil dan Pembahasan. Ruang lingkup penelitian dibatasi pada komentar YouTube berbahasa Indonesia bertema karhutla, tiga kelas sentimen, dan satu algoritme klasifikasi.

## METODE

Penelitian ini menggunakan pendekatan kuantitatif dengan klasifikasi teks berbasis pembelajaran mesin (*machine learning*). Sumber data adalah komentar publik pada video YouTube berbahasa Indonesia yang bertema karhutla. Dataset mentah terdiri atas 30.014 komentar unik dari 283 video dan 87 kanal, dengan rentang waktu 9 Oktober 2015 sampai 16 Desember 2026. Setiap baris memuat identitas dan isi komentar, waktu pembuatan, bahasa, kata kunci pencarian, metrik interaksi (jumlah suka dan balasan), serta konteks video seperti judul, kanal, dan jumlah tayangan.

Pengumpulan data dilakukan melalui YouTube Data API v3. Video dicari berdasarkan sejumlah kata kunci, misalnya "karhutla kebakaran hutan lahan", "kebakaran hutan indonesia asap", dan "titik panas karhutla BMKG BNPB", kemudian komentar teratas setiap video diambil. Kunci API disimpan terpisah dari kode program. API tidak memberi label bahasa secara pasti, sehingga label bahasa Indonesia diasumsikan dari parameter pencarian dan diverifikasi sebelum pemodelan.

Pembersihan data dilakukan dalam beberapa langkah. Baris tanpa identitas atau teks dibuang, nama pengguna kosong diisi "unknown", dan kata kunci pencarian kosong dikelompokkan sebagai "lainnya". Deduplikasi dilakukan berdasarkan identitas dan isi komentar, kemudian hanya komentar berbahasa Indonesia yang dipertahankan. Komentar yang terdiri atas kurang dari tiga kata dibuang karena terlalu pendek untuk dinilai sentimennya. Tahap ini menyisakan 27.906 komentar.

Praproses (*preprocessing*) teks dilakukan melalui pengubahan ke huruf kecil (*case folding*), penghapusan tautan, sebutan pengguna, simbol tagar, angka, tanda baca, dan karakter nonalfabet, normalisasi kata tidak baku dan singkatan dengan kamus, misalnya "yg" menjadi "yang", "gak" menjadi "tidak", dan "kalsel" menjadi "kalimantan selatan", tokenisasi, penghapusan kata henti (*stopword*) dengan mempertahankan kata negasi seperti "tidak", "bukan", "jangan", "belum", "kurang", dan "tanpa" agar makna kalimat tidak berubah, serta *stemming* dengan stemmer Sastrawi. Komentar yang menjadi kosong setelah praproses dibuang, dan deduplikasi atas teks bersih dilakukan kembali agar komentar yang sama tidak muncul di data latih dan data uji.

Pelabelan sentimen dilakukan secara otomatis dengan aturan berbasis kamus. Kamus memuat 41 kata atau frasa positif dan 46 kata atau frasa negatif berstatus final, mencakup ungkapan syukur, doa, dan pujian untuk kelas Positif serta keluhan, kritik terhadap korupsi, dan ungkapan keprihatinan untuk kelas Negatif. Kata yang berfungsi sebagai topik dan bukan penanda perasaan, seperti "asap", "bakar", dan "kabut", sengaja dikeluarkan dari kamus. Komentar yang memuat kata kamus diberi label sesuai kategori kata tersebut, sedangkan komentar tanpa kata kamus diberi label Netral. Label kemudian digabungkan dengan data bersih berdasarkan identitas komentar, sehingga diperoleh 27.582 komentar siap pemodelan.

Data dibagi menjadi data latih dan data uji dengan rasio 80:20 secara terstratifikasi dan benih acak 42, sehingga proporsi kelas pada kedua bagian sebanding. Seluruh tahap yang menyesuaikan diri terhadap data latih disatukan dalam satu *pipeline* yang dievaluasi dengan validasi silang (*cross-validation*) lima lipatan. Tahap tersebut adalah pembobotan TF-IDF (unigram dan bigram, frekuensi dokumen minimum dua), penyeimbangan kelas dengan *oversampling* acak, dan Multinomial Naive Bayes. Dengan susunan ini, penggandaan sampel kelas minoritas dilakukan, dan kosakata serta bobot TF-IDF dihitung, hanya dari lipatan latih pada setiap iterasi, sehingga data validasi tidak bocor ke proses pelatihan.

Parameter dipilih melalui pencarian grid (*GridSearchCV*) dengan metrik F1 makro. Ruang pencariannya meliputi jumlah fitur maksimum TF-IDF (3.000, 5.000, dan 8.000), penskalaan frekuensi sublinear (ya atau tidak), parameter penghalusan alpha (0,1; 0,5; dan 1,0), serta rasio *oversampling* (tanpa *oversampling*, 0,3, dan 0,5 dari jumlah kelas mayoritas). Model terbaik dievaluasi pada data uji menggunakan akurasi, presisi, *recall*, dan F1 per kelas, serta rata-rata makro. Sebagai pembanding, akurasi model dibandingkan dengan *baseline* yang selalu memprediksi kelas mayoritas. Terakhir, model diuji pada tiga komentar baru yang diproses dengan langkah praproses yang sama, dan probabilitas prediksinya dilaporkan.

## HASIL DAN PEMBAHASAN

### Karakteristik Data

Dari 30.014 komentar mentah, tidak ditemukan komentar kosong maupun duplikat, dan seluruhnya berlabel bahasa Indonesia. Median panjang komentar adalah 9 kata dengan rata-rata 12,9 kata, yang mencerminkan sifat komentar YouTube yang singkat. Setelah komentar kurang dari tiga kata dibuang tersisa 27.906 komentar, dan setelah praproses serta deduplikasi teks bersih diperoleh 27.582 komentar untuk pemodelan.

Kamus sentimen memberi label Positif atau Negatif pada 8.455 dari 30.014 komentar mentah (cakupan 28,2%), terdiri atas 4.526 komentar Positif dan 3.929 komentar Negatif. Sisanya diberi label Netral. Distribusi kelas pada data siap pemodelan disajikan pada Tabel 1 dan divisualisasikan pada Gambar 1.

**Tabel 1.** Distribusi kelas sentimen pada data siap pemodelan

| Kelas sentimen | Jumlah | Persentase |
| --- | ---: | ---: |
| Netral | 22.177 | 80,40% |
| Positif | 3.560 | 12,91% |
| Negatif | 1.845 | 6,69% |
| Total | 27.582 | 100% |

![Distribusi label sentimen](gambar/distribusi_label.png)

**Gambar 1.** Distribusi label sentimen pada data siap pemodelan (27.582 komentar).

Dominasi kelas Netral perlu dibaca dengan hati-hati. Kelas ini mencakup komentar informatif, tetapi juga setiap komentar yang tidak memuat kata kamus, termasuk komentar bernada positif atau negatif yang menggunakan kosakata di luar kamus, seperti sindiran, bahasa gaul, atau ungkapan yang tidak terdaftar. Persentase Netral yang tinggi karenanya merupakan perpaduan antara karakter percakapan dan keterbatasan cakupan kamus, dan keduanya belum dapat dipisahkan tanpa label manual.

### Pelatihan dan Pemilihan Parameter

Pembagian terstratifikasi menghasilkan 22.065 komentar latih dan 5.517 komentar uji dengan proporsi kelas yang sebanding (Tabel 2).

**Tabel 2.** Jumlah komentar per kelas pada data latih dan data uji

| Kelas sentimen | Data latih | Data uji |
| --- | ---: | ---: |
| Netral | 17.741 | 4.436 |
| Positif | 2.848 | 712 |
| Negatif | 1.476 | 369 |
| Total | 22.065 | 5.517 |

Pencarian grid dengan validasi silang lima lipatan memilih alpha 0,1. Skor CV terbaik (F1 makro) yang tersimpan pada output notebook adalah 0,8353. Karena penyeimbangan kelas dan TF-IDF ditempatkan di dalam pipeline, pemilihan parameter dilakukan melalui validasi silang pada data latih.

### Evaluasi pada Data Uji

Pada data uji yang tidak digunakan selama pelatihan dan pemilihan parameter, model mencapai akurasi 74,52%. Nilai ini berada di bawah *baseline* kelas mayoritas yang akurasinya 80,40% (4.436 dari 5.517 komentar), karena model juga belajar mengenali kelas minoritas. Rata-rata makro presisi, *recall*, dan F1 masing-masing adalah 0,59, 0,76, dan 0,62, sedangkan F1 rata-rata tertimbang adalah 0,77. Skor CV terbaik yang tersimpan pada output notebook adalah 0,8353. Rincian per kelas disajikan pada Tabel 3.

**Tabel 3.** Kinerja model pada data uji per kelas

| Kelas sentimen | Presisi | *Recall* | F1 | Jumlah data uji |
| --- | ---: | ---: | ---: | ---: |
| Negatif | 0,28 | 0,74 | 0,41 | 369 |
| Netral | 0,94 | 0,74 | 0,83 | 4.436 |
| Positif | 0,54 | 0,80 | 0,64 | 712 |
| Rata-rata makro | 0,59 | 0,76 | 0,62 | 5.517 |

![Confusion matrix](gambar/confusion_matrix.png)

**Gambar 2.** Confusion matrix model pada data uji.

Kelas Netral memiliki precision tertinggi (0,94) dengan F1 0,83, sejalan dengan jumlahnya yang dominan. Kelas Negatif adalah yang tersulit (F1 0,41): recall-nya 0,74, tetapi precision-nya hanya 0,28, sehingga banyak prediksi Negatif yang tidak tepat. Kelas Positif berada di antara keduanya dengan F1 0,64. Pola kesalahan antar-kelas ditunjukkan pada Gambar 2 dan tidak dianalisis lebih lanjut dalam penelitian ini.

Perlu ditekankan bahwa akurasi dan F1 di atas mengukur kesesuaian prediksi model dengan label kamus, bukan dengan penilaian manusia. Model belajar dari label yang dihasilkan aturan kamus, dan fitur teksnya memuat kata yang sama dengan yang dipakai aturan tersebut, sehingga sebagian kemampuan model berasal dari kemampuannya meniru aturan itu. Angka kinerja karenanya tidak boleh ditafsirkan sebagai ketepatan model dalam menilai sentimen sebenarnya. Pada komentar yang tidak memuat kata kamus, kinerja model terhadap penilaian manusia belum diketahui.

### Uji Prediksi Komentar Baru

Model diuji pada tiga komentar baru. Komentar "Alhamdulillah hujan turun di Kalimantan, semoga asap karhutla segera padam" diprediksi Positif dengan keyakinan 99,9%. Komentar "Asap kebakaran hutan makin parah, sesak napas dan pemerintah lambat menangani" diprediksi Negatif dengan keyakinan 99,4%. Laporan faktual "BMKG melaporkan adanya 120 titik panas di wilayah Sumatera Selatan hari ini" diprediksi Netral dengan keyakinan 62,2%. Ketiganya sesuai dengan penilaian manusia, tetapi dua komentar pertama memuat kata yang juga terdapat dalam kamus pelabelan, sehingga uji ini bersifat ilustratif dan tidak membuktikan kemampuan generalisasi.

## SIMPULAN

Alur analisis sentimen karhutla pada komentar YouTube berhasil dijalankan dari pengumpulan 30.014 komentar hingga model Multinomial Naive Bayes dengan fitur TF-IDF. Sentimen komentar didominasi kelas Netral (80,40%), diikuti Positif (12,91%) dan Negatif (6,69%), dengan catatan bahwa kelas Netral juga menampung komentar yang tidak terjangkau kamus. Model yang dievaluasi mencapai akurasi 74,52% dan F1 makro 0,62 pada data uji, berada di bawah *baseline* kelas mayoritas (80,40%), dengan kelas Negatif sebagai kelas yang paling sulit dikenali (F1 0,41).

Penelitian ini menempatkan penyeimbangan kelas dan TF-IDF di dalam lipatan validasi silang. Skor CV terbaik yang tersimpan pada output notebook adalah 0,8353, sedangkan Macro F1 pada data uji adalah 0,62, sehingga angka kinerja perlu dibaca dengan hati-hati. Keterbatasan utama penelitian ini adalah label berasal dari kamus berukuran kecil yang belum divalidasi manual, cakupan kamus hanya 28,2%, dan kinerja model terhadap penilaian manusia belum diukur.

Penelitian selanjutnya disarankan untuk melabeli sampel komentar secara manual oleh lebih dari satu anotator dan mengukur kesepakatannya, agar kinerja dapat dibandingkan dengan penilaian manusia, memperluas kamus, misalnya dengan InSet, dan menangani negasi serta bahasa gaul, membandingkan Multinomial Naive Bayes dengan algoritme lain seperti SVM, regresi logistik, atau model *transformer* berbahasa Indonesia, serta menyajikan matriks kebingungan dan analisis kesalahan per kelas.

## REFERENSI
