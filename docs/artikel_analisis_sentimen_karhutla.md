# Analisis Sentimen Karhutla di Media Sosial X Menggunakan TF-IDF dengan Multinomial Naive Bayes

Penulis¹, Penulis²

Afiliasi Penulis¹, Afiliasi Penulis²

email: email penulis¹

**ABSTRAK**

Kebakaran hutan dan lahan (karhutla) berulang menimbulkan kabut asap yang berdampak pada kesehatan, transportasi, pendidikan, dan perekonomian, sekaligus memicu percakapan intens di media sosial X. Penelitian ini bertujuan menganalisis sentimen masyarakat terhadap isu karhutla pada tweet berbahasa Indonesia serta mengevaluasi kemampuan Multinomial Naive Bayes dengan fitur TF-IDF dalam mengklasifikasikannya ke dalam kelas Positif, Netral, dan Negatif. Data diperoleh melalui *scraping* Apify dan digabung menjadi 444 tweet, kemudian dibersihkan menjadi 423 tweet, dipraproses, dan dilabeli sementara menggunakan leksikon. Model dilatih dengan pembagian data 80:20, TF-IDF unigram-bigram, *random oversampling*, dan *GridSearchCV*. Hasil menunjukkan sentimen Negatif mendominasi (63,36%), diikuti Netral (31,91%) dan Positif (4,73%). Model terpilih (alpha = 0,1) memperoleh akurasi 67,06% dan *macro F1* 0,55 pada data uji, hanya sedikit di atas *baseline* mayoritas (63,53%). Temuan ini menunjukkan percakapan publik didominasi keluhan, tetapi kinerja model masih terbatas oleh label leksikon dan ukuran data yang kecil.

**Kata Kunci:** analisis sentimen; kebakaran hutan dan lahan; TF-IDF; Multinomial Naive Bayes; media sosial X

***ABSTRACT***

*Recurring forest and land fires (karhutla) produce haze affecting health, transportation, education, and the economy, while triggering intensive conversation on social media X. This study analyzes public sentiment toward karhutla in Indonesian-language tweets and evaluates Multinomial Naive Bayes with TF-IDF features for classifying tweets as Positive, Neutral, or Negative. Data were obtained through Apify scraping and merged into 444 tweets, then cleaned into 423 tweets, preprocessed, and tentatively lexicon-labeled. The model was trained with an 80:20 data split, unigram-bigram TF-IDF, random oversampling, and GridSearchCV. Results show that Negative sentiment dominates (63.36%), followed by Neutral (31.91%) and Positive (4.73%). The selected model (alpha = 0.1) achieved 67.06% accuracy and a macro F1 of 0.55 on the test data, only slightly above the majority baseline (63.53%). These findings show public conversation is dominated by complaints, but performance remains limited by lexicon labels and the small dataset.*

***Keywords:** sentiment analysis; forest and land fires; TF-IDF; Multinomial Naive Bayes; social media X*

## PENDAHULUAN

Kebakaran hutan dan lahan (karhutla) merupakan salah satu bencana lingkungan yang berulang terjadi di Indonesia, terutama pada musim kemarau dan di lahan gambut wilayah Kalimantan dan Sumatera. Karhutla tidak hanya merusak ekosistem dan keanekaragaman hayati, tetapi juga menimbulkan kabut asap yang mengganggu kesehatan masyarakat, jarak pandang, transportasi, pendidikan, hingga aktivitas ekonomi. Karena dampaknya luas dan berulang, karhutla hampir selalu menjadi isu publik yang hangat diperbincangkan.

Di era media sosial, percakapan publik tentang karhutla tidak hanya terjadi di media massa, tetapi juga di platform seperti X (Twitter). Masyarakat menyampaikan laporan kejadian di lapangan, keluhan atas kabut asap, kritik terhadap penanganan pemerintah, apresiasi terhadap petugas pemadam, hingga informasi faktual dari lembaga seperti BMKG dan kantor berita. Percakapan yang sangat banyak dan bergerak cepat ini menyimpan informasi berharga tentang bagaimana publik memandang isu karhutla: apakah cenderung mengeluh dan marah, sekadar melaporkan fakta, atau memberikan dukungan dan harapan.

Informasi tersebut sulit digali secara manual karena jumlahnya besar dan tidak terstruktur dalam bentuk teks bebas (*tweets*). Oleh karena itu diperlukan teknik *text mining*, khususnya analisis sentimen, yaitu pengklasifikasian teks ke dalam kelas sentimen tertentu — dalam penelitian ini **Positif**, **Negatif**, dan **Netral**. Hasil analisis sentimen dapat membantu pemerintah, peneliti, dan jurnalis memahami respons publik secara cepat, memantau perubahan opini selama kejadian karhutla, serta mengevaluasi efektivitas komunikasi publik. Berdasarkan latar belakang tersebut, pemanfaatan media sosial X sebagai sumber data opini publik mengenai karhutla menjadi relevan untuk diteliti lebih lanjut.

Dataset yang digunakan merupakan gabungan hasil *scraping* tweet bertema karhutla. Pengumpulan data dilakukan menggunakan platform **Apify** untuk mengambil (*scraping*) tweet dari media sosial X berdasarkan sejumlah kata kunci terkait karhutla, misalnya "kebakaran hutan", "kabut asap", "pembakaran hutan", dan "titik panas". Hasil dari beberapa *batch* pengambilan data melalui Apify tersebut kemudian digabungkan (*merged*) menjadi satu berkas `dataset/dataset_karhutla_merged_v2.csv`, yang selanjutnya diolah melalui notebook `notebook/analisis_sentimen_karhutla_nb.ipynb`.

Untuk keperluan tersebut, metode yang digunakan dalam proyek ini adalah kombinasi ekstraksi fitur **TF-IDF** (*Term Frequency–Inverse Document Frequency*) dan klasifikasi **Multinomial Naive Bayes**. TF-IDF mengubah teks menjadi representasi numerik dengan memberi bobot lebih besar pada kata yang penting dan khas dalam suatu dokumen (Salton & Buckley, 1988). Multinomial Naive Bayes kemudian mempelajari hubungan antara kata dan kelas sentimen berdasarkan probabilitas, dan merupakan pendekatan yang umum digunakan untuk klasifikasi teks (McCallum & Nigam, 1998). Kombinasi ini dipilih karena sederhana, cepat, tetap bekerja baik pada data teks berukuran kecil, dan hasilnya mudah ditafsirkan.

Berdasarkan uraian tersebut, rumusan masalah dalam penelitian ini adalah: (1) bagaimana karakteristik data tweet berbahasa Indonesia tentang karhutla di platform X setelah melalui proses pembersihan; (2) bagaimana distribusi sentimen masyarakat (Positif, Negatif, Netral) terhadap isu karhutla; dan (3) seberapa baik model Multinomial Naive Bayes dengan fitur TF-IDF mengklasifikasikan sentimen tweet karhutla. Tujuan penelitian ini adalah menerapkan pipeline analisis sentimen secara end-to-end — mulai dari pemuatan dan pembersihan data, eksplorasi data, *preprocessing* teks Bahasa Indonesia, pelabelan sentimen, ekstraksi fitur TF-IDF, hingga pelatihan dan evaluasi Multinomial Naive Bayes — serta melaporkan hasil dan keterbatasannya secara jujur. Ruang lingkup penelitian dibatasi pada tweet berbahasa Indonesia bertema karhutla, tiga kelas sentimen, dan satu algoritme klasifikasi, yaitu Multinomial Naive Bayes.

## METODE

Penelitian ini menggunakan pendekatan kuantitatif dengan metode klasifikasi teks (*text classification*) berbasis *machine learning* untuk analisis sentimen. Sumber data adalah tweet berbahasa Indonesia di media sosial X yang bertema kebakaran hutan dan lahan. Data mentah diperoleh dari berkas `dataset/dataset_karhutla_merged_v2.csv` yang berisi **444 baris × 4.110 kolom**, dengan 443 ID unik tidak kosong (satu baris memiliki ID dan teks kosong). Rentang waktu tweet (`createdAt`) adalah **11 Oktober 2026 sampai 13 Desember 2026**. Distribusi bahasa pada data mentah didominasi Bahasa Indonesia (`lang == 'in'`) sebanyak 430 tweet, diikuti Bahasa Inggris sebanyak 6 tweet, dan 8 tweet berbahasa/kode lain.

Teknik pengumpulan data dilakukan melalui *scraping* menggunakan platform **Apify** untuk mengambil tweet dari media sosial X berdasarkan sejumlah kata kunci terkait karhutla, misalnya "kebakaran hutan", "kabut asap", "pembakaran hutan", dan "titik panas". Hasil dari beberapa *batch* pengambilan data melalui Apify kemudian digabungkan (*merged*) menjadi satu berkas data mentah. Selanjutnya, dari 4.110 kolom mentah, hanya 11 kolom inti yang dipertahankan, yaitu `id`, `createdAt`, `author/userName` (diganti nama menjadi `username`), `fullText`, `lang`, `searchTerm`, `isReply`, `likeCount`, `retweetCount`, `replyCount`, dan `url`. Nilai `username` yang kosong diisi `'unknown'` dan `searchTerm` yang kosong diisi `'lainnya'`. Selanjutnya dilakukan deduplikasi berdasarkan `id` dan `fullText`, penyaringan tweet berbahasa Indonesia (`lang == 'in'`), penghapusan akun bot AI (`grok`), serta penghapusan tweet yang terlalu pendek (kurang dari 3 kata). Hasil tahap ini disimpan ke `data/01_cleaned_tweets.csv`. Exploratory Data Analysis (EDA) kemudian dilakukan untuk memahami karakteristik data bersih melalui dua visualisasi batang: (1) top 10 kata kunci pencarian (`searchTerm`) dan (2) top 10 akun pengirim tweet (`username`).

Teks `fullText` dibersihkan menjadi `clean_text` melalui empat langkah *preprocessing* Bahasa Indonesia: (1) *case folding* ke huruf kecil; (2) penghapusan URL, *mention* (`@user`), simbol hashtag (`#`), angka, tanda baca, dan karakter non-alfabet; (3) normalisasi slang/singkatan ke kata baku menggunakan kamus slang, misalnya `yg` → `yang`, `gak` → `tidak`, `karhutla` → `kebakaran hutan dan lahan`, `kalteng` → `kalimantan tengah`; dan (4) *stopword removal* untuk kata umum seperti `yang`, `dan`, `di`, `untuk`, dan `sudah`. Kata negasi seperti `tidak`, `bukan`, `jangan`, `belum`, `kurang`, dan `tanpa` **dipertahankan** agar makna kalimat tidak terbalik. Tweet dengan `clean_text` kosong dibuang dan deduplikasi `clean_text` dilakukan kembali untuk mencegah kebocoran data yang sama antara data latih dan data uji.

Pelabelan sentimen dirancang untuk menggunakan label manual apabila berkas `data/02_labeled_tweets.csv` tersedia. Karena berkas tersebut belum ada, digunakan *lexicon pre-labeling* sementara: tweet diberi label Positif atau Negatif apabila jumlah kata dari daftar kata positif/negatif lebih banyak, dan Netral apabila imbang atau tidak ada kata dari kedua daftar. Daftar kata positif antara lain `alhamdulillah`, `syukur`, `semoga`, `hujan`, `padam`, `berhasil`, `bantu`, dan `apresiasi`. Daftar kata negatif antara lain `asap`, `kabut`, `sesak`, `sakit`, `parah`, `darurat`, `bakar`, `terbakar`, `lambat`, `gagal`, `tidak`, `belum`, dan `bahaya`. Hasil pelabelan ini disimpan sebagai templat untuk dikoreksi manual ke `data/02_labeled_template_prelabeled.csv`.

Pengukuran variabel dalam penelitian ini adalah kelas sentimen tweet (Positif, Netral, Negatif) sebagai variabel target. Data dibagi menjadi data latih dan data uji dengan rasio **80:20** menggunakan `train_test_split` terstratifikasi (`stratify=y`, `random_state=42`) agar proporsi kelas pada kedua bagian sebanding. Fitur teks diekstraksi dengan `TfidfVectorizer(ngram_range=(1, 2), max_features=3000, min_df=2)` yang di-*fit* hanya pada data latih, menggunakan implementasi scikit-learn (Pedregosa et al., 2011). Karena kelas Positif sangat sedikit, ketimpangan kelas pada data latih ditangani dengan *random oversampling* hingga setiap kelas berjumlah sama. Parameter *smoothing* `alpha` pada Multinomial Naive Bayes kemudian dicari melalui `GridSearchCV` dengan 5-fold *cross-validation* dan skoring *macro F1*. Model terpilih dievaluasi pada data uji menggunakan *accuracy*, *classification report* (precision, recall, F1-score per kelas), dan *confusion matrix*. Selain itu dilakukan evaluasi tambahan berupa stratified 5-fold *cross-validation* pada seluruh data. Terakhir, model diuji pada tiga kalimat baru dengan fungsi *preprocessing* yang sama, dilengkapi probabilitas prediksi (`predict_proba`). Angka-angka pada bagian Hasil diperoleh dengan menjalankan kode pipeline pada notebook yang sama persis (parameter `random_state=42`), karena sel-sel output pada berkas `.ipynb` belum dieksekusi dan tersimpan kosong.

## HASIL DAN PEMBAHASAN

### Pembersihan Data dan EDA

Tahap pembersihan mengurangi 444 baris mentah menjadi 423 tweet bersih yang berbahasa Indonesia dan siap dilabeli, sebagaimana ditunjukkan pada Tabel 1.

**Tabel 1.** Tahapan pembersihan data

| Tahap | Jumlah baris |
| --- | ---: |
| Data mentah | 444 |
| Setelah deduplikasi `id`/`fullText` | 444 |
| Setelah filter `lang == 'in'` | 430 |
| Setelah hapus bot `grok` (6) dan tweet < 3 kata (1) | 423 |
| Setelah *preprocessing* dan deduplikasi `clean_text` | 423 |

Visualisasi EDA menunjukkan kata kunci pencarian terbanyak adalah `"kebakaran hutan"` (97 tweet), `"kabut asap"` (88), `lainnya` (52), `"pembakaran hutan"` (41), dan `"asap kebakaran"` (36). Sebanyak 260 akun unik berkontribusi, dengan pengirim terbanyak adalah `unknown` (52 tweet, akibat username kosong yang diisi manual), `kompascom` (12), dan `Metro_TV` (9). Panjang tweet berkisar 3–476 kata, dengan rata-rata 53,6 kata dan median 36 kata. Keputusan *preprocessing* turut membentuk hasil: dipertahankannya kata negasi menjaga arah sentimen, normalisasi singkatan wilayah (`kalteng`, `kalsel`, dan sebagainya) menyeragamkan istilah, dan *bigram* TF-IDF menangkap frasa seperti `titik panas`. Namun penghapusan angka menghilangkan informasi kuantitatif ("120 titik panas" menjadi sekadar "titik panas") dan ukuran data yang kecil (423 tweet) membatasi generalisasi model.

### Distribusi Label Sentimen

Pelabelan leksikon pada 423 tweet bersih menghasilkan distribusi yang sangat timpang, sebagaimana ditunjukkan pada Tabel 2.

**Tabel 2.** Distribusi kelas sentimen hasil pelabelan leksikon

| Kelas sentimen | Jumlah | Persentase |
| --- | ---: | ---: |
| Negatif | 268 | 63,36% |
| Netral | 135 | 31,91% |
| Positif | 20 | 4,73% |
| **Total** | **423** | **100%** |

Dominasi sentimen Negatif (63,36%) mencerminkan konteks karhutla sebagai bencana sekaligus bias kata kunci dan bias leksikon: kata seperti `asap`, `bakar`, dan `terbakar` langsung masuk daftar kata negatif, sehingga tweet informatif yang sekadar menyebut asap atau kebakaran cenderung otomatis berlabel Negatif. Dengan kata lain, label leksikon — bukan label manual manusia — menjadi "kebenaran" yang dipelajari model. Ini menimbulkan sirkularitas: model pada dasarnya meniru aturan leksikon yang dipakai melabeli data latihnya sendiri. Akibatnya, nilai *cross-validation* pada data latih yang sudah di-*oversampling* terlihat sangat tinggi, tetapi tidak boleh dibaca sebagai kinerja dunia nyata.

### Pelatihan Model

Pembagian terstratifikasi 80:20 menghasilkan 338 data latih (Negatif 214, Netral 108, Positif 16) dan 85 data uji (Negatif 54, Netral 27, Positif 4). TF-IDF unigram+bigram menghasilkan **2.755 fitur**. Setelah *random oversampling*, data latih menjadi 642 baris seimbang (214 per kelas). `GridSearchCV` memilih **alpha = 0,1** sebagai *smoothing* terbaik, dengan skor per alpha ditunjukkan pada Tabel 3.

**Tabel 3.** Hasil *tuning* parameter alpha dengan *GridSearchCV*

| Alpha | Skor CV (macro F1, data latih ter-oversampling) |
| ---: | ---: |
| **0,1 (terbaik)** | **0,9293** |
| 0,5 | 0,9006 |
| 1,0 | 0,8765 |
| 1,5 | 0,8573 |
| 2,0 | 0,8448 |

Namun, prosedur *oversampling* diterapkan pada seluruh data latih **sebelum** `GridSearchCV` membagi data ke dalam lipatan validasi. Duplikasi baris kelas minoritas dengan demikian dapat bocor antar-lipatan, sehingga skor CV tuning menjadi optimistis. Cara yang lebih benar adalah melakukan *oversampling* di dalam setiap lipatan CV (misalnya melalui `Pipeline` `imblearn`) atau menggunakan penyeimbangan berbasis `class_weight`.

### Evaluasi pada Data Uji

Pada 85 data uji yang tidak pernah dilihat model, Multinomial Naive Bayes memperoleh **accuracy 0,6706 (67,06%)**, dengan *macro average* precision 0,56, recall 0,56, dan F1-score 0,55. Rincian per kelas ditunjukkan pada Tabel 4, sedangkan pola tebakan benar dan tertukar ditunjukkan pada Tabel 5.

**Tabel 4.** *Classification report* pada data uji

| Kelas | Precision | Recall | F1-score | Support |
| --- | ---: | ---: | ---: | ---: |
| Negatif | 0,72 | 0,85 | 0,78 | 54 |
| Netral | 0,56 | 0,33 | 0,42 | 27 |
| Positif | 0,40 | 0,50 | 0,44 | 4 |
| **Macro average** | **0,56** | **0,56** | **0,55** | **85** |
| **Weighted average** | **0,65** | **0,67** | **0,65** | **85** |

**Tabel 5.** *Confusion matrix* pada data uji (baris = aktual, kolom = prediksi)

| Aktual \ Prediksi | Negatif | Netral | Positif |
| --- | ---: | ---: | ---: |
| Negatif | 46 | 6 | 2 |
| Netral | 17 | 9 | 1 |
| Positif | 1 | 1 | 2 |

Sebanyak 57 dari 85 tweet diprediksi benar. Model paling baik mengenali kelas Negatif, sedangkan kelas Netral dan Positif masih sering tertukar. Kelas Netral adalah kelas tersulit: banyak tweet Netral (17 dari 27) diprediksi sebagai Negatif. Hal ini masuk akal karena batas antara "fakta tentang asap/kebakaran" dan "keluhan negatif" memang tipis, dan aturan leksikon (skor nol = Netral) mudah menghasilkan label Netral untuk tweet yang kemudian oleh model dibaca sebagai Negatif. Di sisi lain, *oversampling* berhasil menaikkan recall Positif menjadi 0,50 meskipun kelasnya hanya 20 data, walaupun presisinya rendah (0,40) dan jumlah data uji Positif hanya 4 tweet sehingga metrik kelas ini sangat tidak stabil.

Perbandingan dengan *baseline* mayoritas penting untuk kejujuran evaluasi. Apabila model selalu memprediksi Negatif pada data uji, akurasinya sudah 63,53% (54 dari 85). Model Naive Bayes hanya sedikit di atasnya (67,06%), sehingga dominasi kelas Negatif membuat *accuracy* menjadi metrik yang menyesatkan; *macro F1* (0,55 pada data uji) adalah ukuran yang lebih adil. Sebagai evaluasi tambahan, stratified 5-fold *cross-validation* pada seluruh data dengan alpha = 1,0 menghasilkan **macro F1 = 0,3049 ± 0,0196** — jauh lebih pesimistis dibandingkan skor tuning pada Tabel 3. Perbedaan ini menegaskan bahwa skor CV pada data latih ter-*oversampling* (0,9293) tidak boleh dibaca sebagai kinerja dunia nyata, sedangkan akurasi pada data uji bersih hanya 67,06%.

### Uji Prediksi Kalimat Baru

Model juga diuji pada tiga kalimat baru dengan fungsi *preprocessing* yang sama, dan hasilnya ditunjukkan pada Tabel 6.

**Tabel 6.** Uji prediksi pada kalimat baru

| Kalimat baru | Prediksi | Keyakinan |
| --- | --- | ---: |
| "Alhamdulillah hujan turun di Kalimantan, semoga asap karhutla segera padam." | Positif | 99,1% |
| "Asap kebakaran hutan makin parah, sesak napas dan pemerintah lambat menangani!" | Negatif | 99,2% |
| "BMKG melaporkan adanya 120 titik panas di wilayah Sumatera Selatan hari ini." | Netral | 75,0% |

Ketiga kalimat contoh diklasifikasikan sesuai intuisi manusia, walaupun keyakinan yang sangat tinggi pada dua kalimat pertama sebagian berasal dari tumpang tindih kata dengan daftar leksikon pelabelan (misalnya `alhamdulillah`, `hujan`, `padam`, `asap`, `sesak`, `lambat`).

## SIMPULAN

Pipeline analisis sentimen karhutla pada notebook berhasil dijalankan end-to-end: dari 444 tweet mentah hasil *scraping* Apify, diperoleh 423 tweet berbahasa Indonesia yang bersih, yang kemudian dilabeli, diubah menjadi fitur TF-IDF, dan diklasifikasikan menggunakan Multinomial Naive Bayes. Temuan utama penelitian ini adalah sentimen masyarakat di platform X terhadap karhutla didominasi **Negatif (63,36%)**, diikuti Netral (31,91%), dan Positif yang sangat kecil (4,73%). Hal ini menunjukkan bahwa percakapan publik tentang karhutla terutama berisi keluhan, kekhawatiran, dan kritik, disusul laporan faktual, dan hanya sedikit dukungan atau harapan.

Secara model, *GridSearchCV* memilih alpha = 0,1, dan pada data uji model mencapai akurasi 67,06% dengan macro F1 0,55 — hanya sedikit di atas *baseline* mayoritas 63,53%. Kebaruan temuan ini terletak pada kuantifikasi hubungan antara dominasi kelas Negatif, bias leksikon pelabelan, dan keterbatasan evaluasi *oversampling* sebelum *cross-validation*, yang membuat skor tuning tampak lebih baik daripada kinerja sebenarnya pada data uji. Keterbatasan utama penelitian ini adalah label masih berupa *pre-labeling* leksikon (belum label manual), ukuran data yang kecil dengan kelas Positif hanya 20 tweet, dan prosedur *oversampling* sebelum CV yang membuat skor tuning optimistis.

Pengembangan penelitian selanjutnya disarankan untuk: (1) melabeli data secara manual dan melibatkan lebih dari satu anotator; (2) memperbanyak data, terutama kelas Positif; (3) melakukan *oversampling* di dalam lipatan CV atau menggunakan `Pipeline` yang benar; dan (4) membandingkan Multinomial Naive Bayes dengan algoritme lain seperti SVM, Logistic Regression, atau model transformer Bahasa Indonesia.

## REFERENSI

Apify. (t.t.). *Apify*: Scraping dan otomasi web. https://docs.apify.com

McCallum, A., & Nigam, K. (1998). A comparison of event models for Naive Bayes text classification. Dalam *Proceedings of the AAAI-98 Workshop on Learning for Text Categorization* (hlm. 41–48).

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.

Salton, G., & Buckley, C. (1988). Term-weighting approaches in automatic text retrieval. *Information Processing & Management, 24*(5), 513–523.
