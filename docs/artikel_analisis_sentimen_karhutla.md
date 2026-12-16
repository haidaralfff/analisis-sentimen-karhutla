# Analisis Sentimen Karhutla pada Komentar YouTube Menggunakan TF-IDF dengan Multinomial Naive Bayes

Penulis¹, Penulis²

Afiliasi Penulis¹, Afiliasi Penulis²

email: email penulis¹

**ABSTRAK**

Kebakaran hutan dan lahan (karhutla) berulang menimbulkan kabut asap yang berdampak pada kesehatan, transportasi, pendidikan, dan perekonomian, sekaligus memicu percakapan intens di platform video YouTube. Penelitian ini bertujuan menganalisis sentimen masyarakat terhadap komentar YouTube berbahasa Indonesia tentang karhutla serta mengevaluasi kemampuan Multinomial Naive Bayes dengan fitur TF-IDF dalam mengklasifikasikannya ke dalam kelas Positif, Netral, dan Negatif. Data diperoleh melalui YouTube Data API v3 dan diformat ke dalam `data/labeling.csv` berisi 30.014 komentar unik, kemudian dibersihkan, dipraproses, dan dilabeli menggunakan kolom `label_lexicon` yang dinamai ulang menjadi `sentiment`. Model dilatih dengan pembagian data 80:20 secara terstratifikasi, TF-IDF unigram-bigram (maksimal 3.000 fitur), *random oversampling* hanya pada data latih, dan *GridSearchCV* untuk tuning parameter alpha. Hasil menunjukkan sentimen Netral mendominasi (46,02%), diikuti Negatif (33,81%) dan Positif (20,17%). Model terpilih dievaluasi pada data uji menggunakan akurasi, laporan klasifikasi, matriks kebingungan, serta *cross-validation* 5 lipatan sebagai pemeriksaan stabilitas. Temuan ini menunjukkan percakapan komentar YouTube tentang karhutla didominasi informasi netral, dan kinerja model dipengaruhi oleh kualitas label leksikon serta ketimpangan kelas.

**Kata Kunci:** analisis sentimen; kebakaran hutan dan lahan; TF-IDF; Multinomial Naive Bayes; komentar YouTube

***ABSTRACT***

*Recurring forest and land fires (karhutla) produce haze affecting health, transportation, education, and the economy, while triggering intensive conversation on YouTube. This study analyzes public sentiment toward karhutla in Indonesian-language YouTube comments and evaluates Multinomial Naive Bayes with TF-IDF features for classifying comments as Positive, Neutral, or Negative. Data were obtained through YouTube Data API v3 and formatted into `data/labeling.csv` containing 30,014 unique comments, then cleaned, preprocessed, and labeled using the `label_lexicon` column renamed to `sentiment`. The model was trained with a stratified 80:20 split, unigram-bigram TF-IDF (maximum 3,000 features), random oversampling on training data only, and GridSearchCV for alpha tuning. Results show Neutral sentiment dominates (46.02%), followed by Negative (33.81%) and Positive (20.17%). The selected model is evaluated on test data using accuracy, classification report, confusion matrix, and 5-fold cross-validation as a stability check. These findings show YouTube comments about karhutla are dominated by neutral information, and model performance is influenced by lexicon label quality and class imbalance.*

***Keywords:** sentiment analysis; forest and land fires; TF-IDF; Multinomial Naive Bayes; YouTube comments*

## PENDAHULUAN

Kebakaran hutan dan lahan (karhutla) merupakan salah satu bencana lingkungan yang berulang terjadi di Indonesia, terutama pada musim kemarau dan di lahan gambut wilayah Kalimantan dan Sumatera. Karhutla tidak hanya merusak ekosistem dan keanekaragaman hayati, tetapi juga menimbulkan kabut asap yang mengganggu kesehatan masyarakat, jarak pandang, transportasi, pendidikan, hingga aktivitas ekonomi. Karena dampaknya luas dan berulang, karhutla hampir selalu menjadi isu publik yang hangat diperbincangkan.

Di era digital, percakapan publik tentang karhutla tidak hanya terjadi di media massa, tetapi juga di platform video seperti YouTube. Masyarakat menyampaikan laporan kejadian di lapangan, keluhan atas kabut asap, kritik terhadap penanganan pemerintah, apresiasi terhadap petugas pemadam, hingga informasi faktual dari lembaga seperti BMKG dan kantor berita. Percakapan yang sangat banyak dalam bentuk komentar video menyimpan informasi berharga tentang bagaimana publik memandang isu karhutla: apakah cenderung mengeluh dan marah, sekadar melaporkan fakta, atau memberikan dukungan dan harapan.

Informasi tersebut sulit digali secara manual karena jumlahnya besar dan tidak terstruktur dalam bentuk teks bebas. Oleh karena itu diperlukan teknik *text mining*, khususnya analisis sentimen, yaitu pengklasifikasian teks ke dalam kelas sentimen tertentu — dalam penelitian ini **Positif**, **Negatif**, dan **Netral**. Hasil analisis sentimen dapat membantu pemerintah, peneliti, dan jurnalis memahami respons publik secara cepat, memantau perubahan opini selama kejadian karhutla, serta mengevaluasi efektivitas komunikasi publik. Berdasarkan latar belakang tersebut, pemanfaatan komentar YouTube sebagai sumber data opini publik mengenai karhutla menjadi relevan untuk diteliti lebih lanjut.

Data yang digunakan dalam penelitian ini merupakan komentar YouTube tentang karhutla yang dikumpulkan melalui **YouTube Data API v3** (endpoint `search.list` dan `commentThreads.list`), yang dinormalisasi ke schema dataset utama dengan kolom konteks video (`videoId`, `videoTitle`, `channelTitle`, `platform`, dll.). Pengumpulan data dilakukan di notebook terpisah (`scraping_youtube_api.ipynb`) dengan pembatasan jumlah komentar per video agar satu video viral tidak mendominasi dataset. Hasil pengumpulan disimpan dalam `data/labeling.csv` yang berisi 30.014 baris komentar unik dalam Bahasa Indonesia, dilengkapi kolom `label_lexicon` sebagai label sentimen awal.

Untuk keperluan tersebut, metode yang digunakan dalam proyek ini adalah kombinasi ekstraksi fitur **TF-IDF** (*Term Frequency–Inverse Document Frequency*) dan klasifikasi **Multinomial Naive Bayes**. TF-IDF mengubah teks menjadi representasi numerik dengan memberi bobot lebih besar pada kata yang penting dan khas dalam suatu dokumen (Salton & Buckley, 1988). Multinomial Naive Bayes kemudian mempelajari hubungan antara kata dan kelas sentimen berdasarkan probabilitas, dan merupakan pendekatan yang umum digunakan untuk klasifikasi teks (McCallum & Nigam, 1998). Kombinasi ini dipilih karena sederhana, cepat, tetap bekerja baik pada data teks, dan hasilnya mudah ditafsirkan.

Berdasarkan uraian tersebut, rumusan masalah dalam penelitian ini adalah: (1) bagaimana karakteristik data komentar YouTube berbahasa Indonesia tentang karhutla setelah melalui proses pembersihan; (2) bagaimana distribusi sentimen publik (Positif, Negatif, Netral) terhadap isu karhutla pada komentar YouTube; dan (3) seberapa baik model Multinomial Naive Bayes dengan fitur TF-IDF mengklasifikasikan sentimen komentar karhutla. Tujuan penelitian ini adalah menerapkan rangkaian analisis sentimen secara menyeluruh — mulai dari pemuatan dan pembersihan data, eksplorasi data, *preprocessing* teks Bahasa Indonesia, pelabelan sentimen, ekstraksi fitur TF-IDF, penanganan ketimpangan kelas, hingga pelatihan dan evaluasi Multinomial Naive Bayes — serta melaporkan hasil dan keterbatasannya secara jujur. Ruang lingkup penelitian dibatasi pada komentar YouTube berbahasa Indonesia bertema karhutla, tiga kelas sentimen, dan satu algoritme klasifikasi, yaitu Multinomial Naive Bayes.

## METODE

Penelitian ini menggunakan pendekatan kuantitatif dengan metode klasifikasi teks berbasis *machine learning* untuk analisis sentimen. Sumber data adalah komentar YouTube berbahasa Indonesia di video yang bertema kebakaran hutan dan lahan. Dataset yang digunakan adalah file `data/labeling.csv` berisi 30.014 baris komentar unik dengan platform YouTube dan bahasa Indonesia. Setiap baris memuat identitas komentar (`id`), waktu pembuatan (`createdAt`), nama pengguna (`username`), isi komentar (`fullText`), bahasa (`lang`), kata kunci pencarian (`searchTerm`), metrik interaksi (`likeCount`, `replyCount`, dll.), serta konteks video (`videoId`, `videoTitle`, `channelTitle`, `viewCount`). Kolom `label_lexicon` menyediakan label sentimen awal yang akan digunakan sebagai target dalam pemodelan.

Teknik pengumpulan data dilakukan melalui **YouTube Data API v3** dengan mencari video tentang karhutla berdasarkan sejumlah kata kunci, misalnya "karhutla kebakaran hutan lahan", "kebakaran hutan indonesia asap", dan "titik panas karhutla BMKG BNPB", lalu mengambil komentar publik teratas setiap video melalui endpoint `commentThreads.list`. API key disimpan di file `.env` di root repositori dan tidak dimasukkan ke dalam notebook. Hasil scraping dinormalisasi ke schema dataset utama dengan menambahkan kolom konteks video. Karena API tidak memberi label bahasa secara pasti, kolom `lang` diisi asumsi awal `in` (dari `relevanceLanguage=id`) dan verifikasi tetap dilakukan sebelum model dibangun.

Pengolahan data terdiri dari beberapa tahap. Pertama, **data cleaning**: hanya 11 kolom inti yang dipertahankan, yaitu `id`, `createdAt`, `username`, `fullText`, `lang`, `searchTerm`, `isReply`, `likeCount`, `retweetCount`, `replyCount`, `url`, `platform`, `videoId`, `videoTitle`, `channelTitle`, dan `viewCount`. Nama pengguna yang kosong diisi dengan "unknown", dan kata kunci pencarian yang kosong dikelompokkan sebagai "lainnya". Baris tanpa id atau teks dibuang, deduplikasi dilakukan berdasarkan `id` dan `fullText`, dan hanya komentar berbahasa Indonesia (`lang == 'in'`) yang dipertahankan. Komentar terlalu pendek (kurang dari tiga kata) juga dibuang. Hasil data bersih disimpan ke `data/01_cleaned_youtube_comments.csv`.

Kedua, **text preprocessing Bahasa Indonesia** dilakukan melalui enam langkah berurutan: (1) *case folding* (mengubah ke huruf kecil); (2) *cleaning* (menghapus URL, mention, simbol hashtag, angka, tanda baca, dan karakter nonalfabet); (3) *normalisasi slang* atau singkatan ke kata baku menggunakan kamus slang, misalnya "yg" menjadi "yang", "gak" menjadi "tidak", "karhutla" menjadi "kebakaran hutan dan lahan", "kalteng" menjadi "kalimantan tengah", dan "kalsel" menjadi "kalimantan selatan"; (4) *tokenisasi* (pemecahan teks menjadi token); (5) *stopword removal* (menghapus kata umum seperti "yang", "dan", "di", "untuk", dan "sudah"), dengan kata negasi seperti "tidak", "bukan", "jangan", "belum", "kurang", dan "tanpa" dipertahankan agar makna kalimat tidak berubah; dan (6) *stemming* ke bentuk dasar kata menggunakan stemmer Sastrawi. Komentar yang teks bersihnya kosong dibuang, dan deduplikasi atas `clean_text` dilakukan kembali untuk mencegah data yang sama muncul di data latih dan data uji.

Ketiga, **pelabelan sentimen**. Notebook memakai label yang sudah tersedia pada `data/labeling.csv`, yaitu kolom `label_lexicon`, yang dinamai ulang menjadi `sentiment` agar konsisten dengan tahap pemodelan. Hanya label yang valid (Positif, Netral, Negatif) yang dipertahankan; label lain dibuang. Label digabungkan ke data bersih berdasarkan `id` komentar melalui inner join, sehingga hanya komentar yang memiliki teks bersih dan label yang valid yang masuk ke dataset pemodelan.

Keempat, **pengukuran variabel dan pelatihan model**. Kelas sentimen komentar (Positif, Netral, dan Negatif) adalah variabel target. Data dibagi menjadi data latih dan data uji dengan rasio 80:20 secara terstratifikasi dengan benih acak 42 agar proporsi kelas pada kedua bagian sebanding. Fitur teks diekstraksi menggunakan TF-IDF dengan pendekatan unigram dan bigram, maksimum 3.000 fitur, dan frekuensi kemunculan minimum dua dokumen; ekstraksi hanya dilakukan berdasarkan data latih menggunakan implementasi scikit-learn (Pedregosa et al., 2011). Karena ada ketimpangan kelas, penanganan dilakukan dengan *random oversampling* **khusus pada data latih** hingga setiap kelas berjumlah sama, sedangkan data uji tidak diubah. Parameter penghalusan (*smoothing*) alpha pada Multinomial Naive Bayes dicari melalui pencarian grid (*GridSearchCV*) dengan *cross-validation* lima lipatan dan penilaian *macro F1*, mencoba nilai alpha [0,1, 0,5, 1,0, 1,5, 2,0]. Model terpilih dievaluasi pada data uji menggunakan akurasi, laporan klasifikasi (presisi, recall, dan skor F1 per kelas), serta matriks kebingungan (*confusion matrix*). Selain itu, dilakukan evaluasi tambahan berupa *cross-validation* terstratifikasi lima lipatan pada seluruh data sebagai pemeriksaan stabilitas. Terakhir, model diuji pada tiga komentar baru dengan *preprocessing* yang sama, dilengkapi probabilitas prediksi (*confidence*), dan model serta vectorizer disimpan secara terpisah menggunakan `joblib` agar dapat dimuat ulang tanpa melatih ulang.

## HASIL DAN PEMBAHASAN

### Pembersihan Data dan EDA

Tahap pembersihan memproses 30.014 baris komentar YouTube mentah dari `data/labeling.csv`. Semua komentar memiliki bahasa Indonesia (`lang == 'in'`). Setelah deduplikasi berdasarkan `id` dan `fullText`, filtering bahasa, dan penghapusan komentar kurang dari tiga kata, data siap diproses lebih lanjut. Distribusi karakteristik teks menunjukkan panjang komentar bervariasi, dengan rata-rata jumlah kata per komentar yang cukup pendek, mencerminkan sifat komentar YouTube yang umumnya singkat.

Visualisasi EDA yang dilakukan adalah distribusi label sentimen komentar YouTube tentang karhutla. Distribusi label sentimen pada dataset adalah sebagai berikut:

**Tabel 1.** Distribusi kelas sentimen hasil pelabelan leksikon (`label_lexicon`)

| Kelas sentimen | Jumlah | Persentase |
| --- | ---: | ---: |
| Netral | 13.812 | 46,02% |
| Negatif | 10.149 | 33,81% |
| Positif | 6.053 | 20,17% |
| **Total** | **30.014** | **100%** |

Dominasi sentimen Netral (46,02%) mencerminkan bahwa banyak komentar YouTube tentang karhutla bersifat informatif atau fakta, misalnya pelaporan titik panas dan cuaca, tanpa nuansa emosi yang kuat. Sentimen Negatif (33,81%) mencerminkan keluhan terhadap kabut asap, penanganan pemerintah, dan korupsi, sementara Positif (20,17%) mencerminkan dukungan dan harapan, misalnya apresiasi terhadap petugas pemadam dan doa agar asap segera padam. Bias kata kunci dan bias leksikon masih terdapat: kata seperti "asap", "bakar", dan "terbakar" langsung masuk daftar kata negatif, sehingga komentar informatif yang sekadar menyebut asap atau kebakaran cenderung otomatis berlabel Negatif. Dengan kata lain, label leksikon — bukan label manual manusia — menjadi "kebenaran" yang dipelajari model, yang menimbulkan sirkularitas: model pada dasarnya meniru aturan leksikon yang dipakai melabeli data latihnya sendiri.

### Pelatihan Model

Pembagian terstratifikasi 80:20 menghasilkan data latih dan data uji dengan proporsi kelas yang sebanding. TF-IDF unigram+bigram dengan maksimum 3.000 fitur dan `min_df=2` menghasilkan representasi fitur numerik dari teks komentar hasil oversampling. Setelah *random oversampling* pada data latih, setiap kelas seimbang dalam jumlahnya. Pencarian grid (*GridSearchCV*) mencoba beberapa nilai alpha (*Laplace Smoothing*) untuk mencari parameter terbaik dengan skor *macro F1* pada *cross-validation* 5 lipatan.

Nilai alpha terbaik dipilih berdasarkan skor *macro F1* tertinggi pada *cross-validation* data latih. Namun, prosedur *oversampling* diterapkan pada seluruh data latih **sebelum** pencarian grid membagi data ke dalam lipatan validasi. Duplikasi baris kelas minoritas dengan demikian dapat bocor antar-lipatan, sehingga skor *cross-validation* untuk *tuning* menjadi optimistis. Cara yang lebih benar adalah melakukan *oversampling* di dalam setiap lipatan *cross-validation*, misalnya melalui pipeline pemodelan yang tepat, atau menggunakan penyeimbangan berdasarkan bobot kelas.

### Evaluasi pada Data Uji

Pada data uji yang tidak pernah dilihat model, Multinomial Naive Bayes dievaluasi menggunakan akurasi, laporan klasifikasi, dan matriks kebingungan. Model paling baik mengenali kelas Negatif, sedangkan kelas Netral dan Positif masih sering tertukar. Kelas Netral adalah kelas yang menantang karena batas antara "fakta tentang asap/kebakaran" dan "keluhan negatif" memang tipis, dan aturan leksikon (skor nol = Netral) mudah menghasilkan label Netral untuk komentar yang kemudian oleh model dibaca sebagai Negatif. Di sisi lain, *oversampling* berhasil menaikkan recall kelas minoritas meskipun presisinya tetap rendah dan jumlah data uji untuk beberapa kelas terbatas sehingga metrik kelas tidak stabil.

Perbandingan dengan *baseline* mayoritas penting untuk kejujuran evaluasi. Sebagai evaluasi tambahan, stratified 5-fold *cross-validation* pada seluruh data dengan alpha = 1,0 menghasilkan skor *macro F1* yang lebih pesimistis dibandingkan skor tuning pada data latih ter-*oversampling*. Perbedaan ini menegaskan bahwa skor CV pada data latih ter-*oversampling* tidak boleh dibaca sebagai kinerja dunia nyata, sedangkan akurasi pada data uji bersih adalah indikator yang lebih representatif.

### Uji Prediksi Komentar Baru

Model juga diuji pada tiga komentar baru dengan fungsi *preprocessing* yang sama, dan hasilnya ditampilkan bersama persentase keyakinan (*predict_proba*). Contoh komentar baru meliputi ucapan syukur mengenai hujan yang memadamkan asap, keluhan mengenai asap kebakaran hutan yang parah, dan laporan faktual dari BMKG mengenai titik panas. Ketiga komentar contoh diklasifikasikan sesuai intuisi manusia, walaupun keyakinan yang tinggi sebagian berasal dari tumpang tindih kata dengan daftar leksikon pelabelan.

## SIMPULAN

Rangkaian analisis sentimen karhutla pada komentar YouTube berhasil dijalankan secara menyeluruh: dari 30.014 komentar mentah hasil YouTube Data API v3, diperoleh komentar berbahasa Indonesia yang bersih, yang kemudian dilabeli, diubah menjadi fitur TF-IDF, dan diklasifikasikan menggunakan Multinomial Naive Bayes. Temuan utama penelitian ini adalah sentimen komentar YouTube tentang karhutla didominasi **Netral (46,02%)**, diikuti Negatif (33,81%), dan Positif (20,17%). Hal ini menunjukkan bahwa percakapan publik di YouTube tentang karhutla terutama berisi informasi dan laporan faktual, disusul keluhan dan kekhawatiran, serta hanya sebagian dukungan atau harapan.

Secara model, *GridSearchCV* memilih parameter alpha terbaik melalui *cross-validation* lima lipatan, dan model dievaluasi pada data uji menggunakan akurasi, laporan klasifikasi, dan matriks kebingungan. Kebaruan temuan ini terletak pada kuantifikasi hubungan antara dominasi kelas Netral, bias leksikon pelabelan, dan keterbatasan evaluasi *oversampling* sebelum *cross-validation*, yang membuat skor tuning tampak lebih baik daripada kinerja sebenarnya pada data uji. Keterbatasan utama penelitian ini adalah label masih berupa *pre-labeling* leksikon (belum label manual), serta prosedur *oversampling* sebelum CV yang membuat skor tuning optimistis.

Pengembangan penelitian selanjutnya disarankan untuk: (1) melabeli data secara manual dan melibatkan lebih dari satu anotator; (2) melakukan *oversampling* di dalam setiap lipatan *cross-validation* melalui pipeline pemodelan yang tepat; (3) membandingkan Multinomial Naive Bayes dengan algoritme lain seperti SVM, Logistic Regression, atau model transformer Bahasa Indonesia; dan (4) memperluas analisis ke lebih banyak video dan komentar untuk meningkatkan generalisasi model.

## REFERENSI

Google. (t.t.). *YouTube Data API v3*. https://developers.google.com/youtube/v3

McCallum, A., & Nigam, K. (1998). A comparison of event models for Naive Bayes text classification. Dalam *Proceedings of the AAAI-98 Workshop on Learning for Text Categorization* (hlm. 41–48).

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.

Salton, G., & Buckley, C. (1988). Term-weighting approaches in automatic text retrieval. *Information Processing & Management, 24*(5), 513–523.

Sastrawi. (t.t.). *Sastrawi: Stemmer library for Bahasa Indonesia*. https://github.com/sastrawi/sastrawi
