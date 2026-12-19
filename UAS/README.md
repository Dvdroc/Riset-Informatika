# UAS - Sentimen SmSA: TF-IDF + SVM vs IndoBERT

Paket ini berisi eksperimen, naskah final, validasi referensi, dan presentasi untuk topik analisis sentimen bahasa Indonesia pada dataset SmSA. Perbandingan utama: TF-IDF + SVM sebagai baseline dan IndoBERT yang di-fine-tune.

## Status Berkas

| Komponen | Status |
|---|---|
| `Kode/eksperimen_svm.py` | Selesai. E1, E2, E5, E6, serta ablasi B_norm dan B_stop. Hasil di `Kode/hasil/`. |
| `Kode/eksperimen_indobert_local.py` | Selesai. Fine-tuning IndoBERT untuk skenario A/B, seed 42/43/44, di GPU lokal. Hasil di `Kode/hasil/`. |
| `Kode/eksperimen_indobert_colab.ipynb` | Tidak dipakai. Runner lokal menggantikan versi Colab. |
| `Kode/hasil/` | Lengkap: `svm_hasil.json`, `indobert_hasil.json`, `indobert_ringkasan.csv`, `mcnemar_indobert_vs_svm.json`, prediksi CSV, dan confusion matrix SVM. |
| `Draft-Paper/Risdfor-final.docx` | Naskah final 7 halaman, 55 paragraf, 3 tabel. Salinan dari `C:\Users\Mochamad David Nur R\Downloads\Risdfor.docx`. |
| `Draft-Paper/Risdfor-final.pdf` | Preview PDF naskah final. |
| `Draft-Paper/validasi-referensi.md` | Laporan validasi 16 referensi, status DOI/URL, dan koreksi metadata. |
| `Presentasi/Presentasi-UAS-Sentimen-SmSA.pptx` | Presentasi final 15 slide, 16:9, dengan speaker notes dan slide Research Gap. |
| `Presentasi/Presentasi-UAS-Sentimen-SmSA.pdf` | Preview PDF presentasi. |
| `Presentasi/assets/` | Lima grafik: distribusi kelas, perbandingan SVM, IndoBERT, per kelas, dan E5. |
| `Dataset-Final/` | Tidak dipakai. Dataset diunduh langsung saat eksperimen dari repo IndoNLP. |
| `Pernyataan-Penggunaan-AI.pdf` | Pernyataan penggunaan AI (Claude, DeepSeek, ChatGPT) untuk penyusunan karya. |

## Hasil Utama

| Model | Skenario | Macro F1 | Catatan |
|---|---|---|---|
| TF-IDF + SVM | A (minimal) | 0,755 | Baseline |
| TF-IDF + SVM | B (+ normalisasi + stopword) | 0,779 | Selisih vs A tidak signifikan (p = 0,100) |
| TF-IDF + SVM | B_norm | 0,753 | Normalisasi saja |
| TF-IDF + SVM | B_stop | 0,773 | Stopword saja |
| IndoBERT | A (minimal) | 0,903 +/- 0,010 | Tiga seed |
| IndoBERT | B (normalisasi saja) | 0,891 +/- 0,001 | Tiga seed |

- McNemar IndoBERT vs SVM: A `p = 6,78e-11`; B `p = 2,25e-6`.
- E5 subset informal (n = 101): SVM A `0,580`; IndoBERT A `0,855`.
- E6 penurunan: SVM A `0,019`; IndoBERT A `0,007`.
- Waktu latih IndoBERT A `276,2 +/- 6,7 s` (GPU); SVM A `14,7 s` (CPU). Angka waktu menunjukkan skala biaya, bukan perbandingan efisiensi setara.

## Cara Menjalankan

Jalankan dari folder `Kode`:

```powershell
python eksperimen_svm.py
python eksperimen_indobert_local.py
```

- SVM memakai `pandas`, `scikit-learn`, `scipy`, dan `matplotlib`.
- IndoBERT memakai `torch`, `transformers`, `pandas`, `scikit-learn`, dan `scipy`.
- Model `indobenchmark/indobert-base-p1` sudah tersedia di cache `D:\hf_cache\huggingface`.
- Batch 16 dipakai karena batch 32 melebihi VRAM 6 GB.
- Dataset SmSA diunduh dari `https://github.com/IndoNLP/indonlu/tree/master/dataset/smsa_doc-sentiment-prosa`.

## Catatan

- Tabel I naskah memakai waktu SVM dari eksekusi CPU awal; metrik sama dengan eksekusi ulang, tetapi waktu bergantung perangkat keras.
- Baris B pada E6 bernilai 0 karena B memakai data uji yang sama dengan data latih, bukan karena model sempurna.
- Referensi [12] sudah memakai versi jurnal `Applied Soft Computing`, vol. 151, 2024, bukan preprint arXiv.
- Semua 16 referensi sudah dikutip dan divalidasi; rincian ada di `Draft-Paper/validasi-referensi.md`.
