Perhitungan kasus dari NIM
Langkah menentukan kasus dari NIM:
1. Jumlahkan seluruh digit NIM.
2. Hitung sisa bagi jumlah tersebut dengan 10 (mod 10).
3. Jika sisanya 0, kasus = 10. Selain itu, kasus = sisanya.
4. Kerjakan hanya kasus dengan nomor tersebut.
Contoh untuk NIM 19552011024:
1. Jumlah digit = 1+9+5+5+2+0+1+1+0+2+4 = 30
2. 30 mod 10 = 0
3. Sisa 0, maka kasus = 10
4. Kerjakan Kasus 10 (kasus10_titanic.csv, target survived).
Pemilihan dataset berdasarkan NIM
Dataset yang dikerjakan ditentukan oleh jumlah seluruh digit NIM, lalu sisa bagi 10 (mod 10). Jika sisanya 0,
gunakan Kasus 10.
Sisa jumlah digit NIM mod 10 Kasus Dataset Target
1 Kasus 1 kasus01_wine.csv kultivar
2 Kasus 2 kasus02_breast_cance
r.csv
diagnosis
3 Kasus 3 kasus03_penguins.csv species
4 Kasus 4 kasus04_birthwt.csv low
5 Kasus 5 kasus05_seattle_weat
her.csv
weather
6 Kasus 6 kasus06_cars.csv Origin
7 Kasus 7 kasus07_pima_diabete
s.csv
type
8 Kasus 8 kasus08_infert.csv case
9 Kasus 9 kasus09_mode_choice.
csv
mode (diturunkan dari
choice)
0 Kasus 10 kasus10_titanic.csv survived
NIM 19552011024: jumlah digitnya 1+9+5+5+2+0+1+1+0+2+4 = 30, dan 30 mod 10 = 0, sehingga mengerjakan Kasus
10 (kasus10_titanic.csv).
Soal untuk kesepuluh kasus disertakan di bawah. Hanya kerjakan kasus yang sesuai dengan NIM Anda.
Tahapan wajib
Setiap kasus harus mencakup keenam tahapan berikut:
1. Feature engineering. Audit data (duplikat, missing value, nilai tidak wajar, tipe data), lalu buat fitur baru dan ubah
fitur yang ada. Jelaskan setiap keputusan.
2. Model klasifikasi. Bandingkan minimal dua algoritma (misalnya Logistic Regression dan Random Forest)
menggunakan pipeline scikit-learn.
3. Metrik evaluasi. Laporkan metrik yang sesuai dengan jenis klasifikasi dan jelaskan maknanya.
4. Deploy dengan joblib. Simpan pipeline lengkap beserta metadata yang dibutuhkan aplikasi.
5. Aplikasi Streamlit. Buat aplikasi yang menerima input mentah, menampilkan prediksi beserta probabilitasnya, dan
menampilkan metrik evaluasi. File app.py wajib ada.
6. Notebook Google Colab. Notebook yang melakukan training dan menjalankan aplikasi Streamlit di Colab wajib
ada.
Aturan yang wajib dipatuhi
• Lakukan pembagian data train dan test sebelum imputasi, scaling, atau encoding. Semua statistik preprocessing
harus dihitung dari data train saja.
• Tentukan sendiri kolom yang layak dijadikan fitur, dan jelaskan kolom mana yang dibuang beserta alasannya
(misalnya ID, kolom yang hanya diketahui setelah kejadian, atau kolom yang redundan).
• Evaluasi model pada data test sebanyak satu kali. Pemilihan model dilakukan dengan cross-validation di data train.
• Simpan model di folder models/ dan jangan menulis kredensial atau path absolut di dalam kode.
Yang dikumpulkan
• fitur.py: fungsi feature engineering.
• latih.py: skrip pelatihan, evaluasi, dan penyimpanan model.
• models/*.joblib: hasil penyimpanan pipeline (dibuat ulang saat latih.py dijalankan).
• app.py (wajib): aplikasi Streamlit.
• Notebook Google Colab untuk training dan aplikasi (notebook/<kasus>_colab.ipynb) (wajib).
• Laporan singkat (1–2 halaman) berisi temuan feature engineering, perbandingan model, hasil metrik, dan interpretasi.

Tugas khusus: 
•  Dari Name, ekstrak merek mobil. Jelaskan apakah merek bisa menjadi fitur yang valid.
•  Dari Year, buat fitur tahun. Tangani nilai kosong pada Horsepower.
