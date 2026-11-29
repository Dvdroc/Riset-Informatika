# UAS - topik sentimen (TF-IDF + SVM vs IndoBERT, SmSA)

Paket ini sengaja dipisah dari folder `Riset-Informatika/` karena isi folder itu di sandbox sudah berubah menjadi topik lain.

| Berkas | Status |
|---|---|
| `Kode/eksperimen_svm.py` | Sudah dijalankan (E1, E2, E5, E6 + ablasi B_norm dan B_stop). Hasil: `Kode/hasil/svm_hasil.json` dan `cm_svm_*.png` |
| `Kode/eksperimen_indobert_colab.ipynb` | **Belum dijalankan.** Perlu GPU Colab; sandbox tidak bisa mengunduh model dari Hugging Face. Tidak diuji di sini |
| `Draft-Paper/Draft-Paper.md` dan `.docx` | Draft IEEE. Hasil SVM asli; hasil IndoBERT bertanda **[ISI SETELAH COLAB]** |
| Dataset-Final | Belum dibuat; pakai `UTS/02-Dataset/download_smsa.py` |
| Presentasi minggu 13-16 | Belum dibuat; menunggu hasil IndoBERT |

Cara menjalankan SVM: `pip install pandas scikit-learn scipy matplotlib` lalu `python eksperimen_svm.py` dari folder `Kode`.
