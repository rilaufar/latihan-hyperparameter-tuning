# latihan-hyperparameter-tuning

A. Hyperparameter Tuning.

LATIHAN 1: RANDOM SEARCH DENGAN BATCH SIZE 

Pada latihan pertama dilakukan pengembangan Random Search dengan menambahkan batch size sebagai hyperparameter baru. Sebelumnya batch size ditetapkan sebesar 32, sedangkan pada eksperimen ini digunakan tiga pilihan,          yaitu 16, 32, dan 64.
Dari 12 percobaan yang dilakukan, hasil terbaik diperoleh dengan learning rate 0.000817, units 128, dropout 0.177635, dan batch size 64. Kombinasi tersebut menghasilkan validation accuracy sebesar 98,61%.
Penambahan batch size memberikan variasi konfigurasi yang dapat dieksplorasi oleh Random Search. Namun, karena beberapa parameter berubah secara bersamaan, pengaruh batch size secara individual belum dapat dipastikan.

<img width="391" height="387" alt="image" src="https://github.com/user-attachments/assets/abb3007f-f059-426f-948f-99afaa9db61a" />

LATIHAN 2: GRID SEARCH

Berdasarkan hasil pengujian Grid Search terhadap 12 kombinasi hyperparameter, diperoleh konfigurasi terbaik dengan learning rate 0.001, units 256, dropout 0.2, dan batch size 32. Konfigurasi tersebut menghasilkan validation accuracy sebesar 98,05%.

Jika dibandingkan dengan Random Search pada latihan pertama, Grid Search menghasilkan akurasi sedikit lebih rendah. Random Search memperoleh 98,61%, sedangkan Grid Search memperoleh 98,05%. Perbedaan ini terjadi dalam ruang pencarian yang berbeda, karena Random Search menguji empat hyperparameter, sedangkan Grid Search hanya menguji learning rate dan units.

Grid Search memiliki keunggulan dalam menguji seluruh kombinasi yang sudah ditentukan secara sistematis, sedangkan Random Search lebih fleksibel dalam mengeksplorasi ruang hyperparameter.

<img width="980" height="489" alt="image" src="https://github.com/user-attachments/assets/29715eda-f348-4921-a152-e08fe664d288" />

<img width="940" height="566" alt="image" src="https://github.com/user-attachments/assets/4a83e9f0-7987-4758-af92-cd91921b86aa" />


LATIHAN 3 - optuna.pruners.HyperbandPruner

Pada latihan ketiga dilakukan penerapan HyperbandPruner menggunakan framework Optuna untuk meningkatkan efisiensi proses hyperparameter tuning. Eksperimen dilakukan dengan 12 trial dan maksimal 40 epoch pada setiap trial.
Berdasarkan hasil eksperimen, terdapat 7 trial yang berhasil diselesaikan dan 5 trial yang dihentikan lebih awal melalui mekanisme pruning. Konfigurasi hyperparameter terbaik diperoleh dengan learning rate sebesar 0.001329, units sebanyak 256, dan dropout sebesar 0.365997.
Konfigurasi tersebut menghasilkan validation accuracy sebesar 98,9% dengan waktu eksekusi 202,11 detik.
Hasil ini menunjukkan bahwa Hyperband dapat menghentikan percobaan yang kurang menjanjikan sehingga tidak semua trial harus menyelesaikan seluruh epoch. Dengan demikian, mekanisme pruning dapat membantu mengoptimalkan penggunaan sumber daya komputasi.
Dibandingkan hasil Random Search dan Grid Search sebelumnya, penerapan TPE dengan Hyperband memperoleh validation accuracy tertinggi dalam eksperimen ini. Namun, perbedaan ruang pencarian dan mekanisme pelatihan perlu diperhatikan sebelum menyimpulkan bahwa metode tersebut selalu lebih unggul.

<img width="658" height="130" alt="image" src="https://github.com/user-attachments/assets/821411d7-c629-48cc-939e-7ebce52bc2bc" />

B. Hyperparameter Tuning Optuna

Latihan 1: Perbandingan Random Search dan Optuna

Berdasarkan hasil eksperimen, Random Search dengan penambahan batch size memperoleh validation accuracy sebesar 98,61%, sedangkan Optuna dengan TPE dan Hyperband memperoleh validation accuracy sebesar 98,9%.
Optuna menghasilkan akurasi lebih tinggi dengan selisih sekitar 0,29 poin persentase. Pada eksperimen Optuna, dari 12 trial terdapat 9 trial yang selesai dan 3 trial yang dihentikan melalui mekanisme pruning.
Perbedaan utama kedua metode terletak pada mekanisme pencarian hyperparameter. Random Search memilih kombinasi secara acak, sedangkan TPE pada Optuna memanfaatkan informasi dari percobaan sebelumnya untuk membantu menentukan kombinasi berikutnya. Selain itu, Hyperband dapat menghentikan trial yang kurang menjanjikan.
Hasil eksperimen menunjukkan bahwa Optuna memperoleh validation accuracy sedikit lebih tinggi dibandingkan Random Search. Namun, perbandingan ini belum sepenuhnya setara karena Random Search menggunakan batch size yang bervariasi, sedangkan Optuna menggunakan batch size tetap 32.

<img width="789" height="490" alt="image" src="https://github.com/user-attachments/assets/20fd1769-fb49-4195-9447-ea228248b36f" />

LATIHAN 2: RANDOM SAMPLER + HYPERBAND

Pada latihan kedua dilakukan perubahan sampler pada Optuna, yaitu dari TPESampler menjadi RandomSampler. Tujuan percobaan ini adalah mengetahui perbedaan performa kedua metode dalam mencari kombinasi hyperparameter terbaik.
Berdasarkan hasil eksperimen, TPE memperoleh validation accuracy sebesar 98,89%, sedangkan RandomSampler memperoleh 98,61%. Dengan demikian, TPE menghasilkan akurasi sekitar 0,28 poin persentase lebih tinggi dibandingkan RandomSampler.
Dari sisi waktu eksekusi, TPE membutuhkan waktu 106,31 detik, sedangkan RandomSampler membutuhkan waktu sekitar 106,31 detik. Kedua metode memiliki waktu eksekusi yang hampir sama.
Pada penggunaan HyperbandPruner, TPE menyelesaikan 9 trial dan memangkas 3 trial, sedangkan RandomSampler menyelesaikan 7 trial dan memangkas 5 trial.
Hasil ini menunjukkan bahwa TPE memberikan performa akurasi yang sedikit lebih baik dibandingkan RandomSampler pada eksperimen yang dilakukan. Hal tersebut dapat terjadi karena TPE memanfaatkan informasi dari percobaan sebelumnya untuk menentukan kombinasi hyperparameter berikutnya, sedangkan RandomSampler memilih kombinasi secara acak.

<img width="691" height="451" alt="image" src="https://github.com/user-attachments/assets/8d3fa58e-4a58-4801-b6b6-dad21d407e61" />

Latihan 3: Perbandingan Hyperband dan NopPruner

Pada latihan ketiga dilakukan perubahan pruner dari HyperbandPruner menjadi NopPruner. Tujuan percobaan ini adalah mengetahui pengaruh mekanisme pruning terhadap performa model dan waktu komputasi.
Berdasarkan hasil eksperimen, Hyperband memperoleh validation accuracy sebesar 98,89%, sedangkan NopPruner memperoleh 98,33%. Dengan demikian, Hyperband menghasilkan akurasi sekitar 0,56 poin persentase lebih tinggi pada eksperimen ini.
Dari sisi waktu eksekusi, Hyperband membutuhkan waktu 106,31 detik, sedangkan NopPruner membutuhkan waktu 160,34 detik. Terdapat selisih sekitar 54,03 detik atau penghematan waktu sekitar 33,69% dengan menggunakan Hyperband.
Hyperband menyelesaikan 9 trial dan memangkas 3 trial. Sementara itu, NopPruner menyelesaikan seluruh 12 trial tanpa melakukan pruning.
Hasil ini menunjukkan bahwa Hyperband dapat meningkatkan efisiensi komputasi dengan menghentikan percobaan yang kurang menjanjikan. Pada eksperimen ini, Hyperband juga menghasilkan validation accuracy lebih tinggi dibandingkan NopPruner.
Dengan demikian, penggunaan pruner dapat menjadi salah satu strategi untuk menghemat sumber daya komputasi dalam proses hyperparameter tuning. Namun, hasil tersebut hanya berlaku pada konfigurasi dan eksperimen yang dilakukan, bukan berarti Hyperband selalu menghasilkan akurasi lebih tinggi.


<img width="789" height="490" alt="image" src="https://github.com/user-attachments/assets/42ae61ed-c40d-4467-99cd-4b591f303357" />





