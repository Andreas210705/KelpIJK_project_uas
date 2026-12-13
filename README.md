# KelpIJK – Deteksi Ujaran Kebencian Berbasis Agama pada Tweet Berbahasa Indonesia

Proyek UAS mata kuliah Pemrosesan Bahasa Alami, Program Studi Informatika, Universitas Atma Jaya Yogyakarta, Tahun Akademik 2026/2027.

| Nama | NPM |
|---|---|
| Viriya Anatta Djasawibawa | 240712836 |
| Tan, Gabriel Sava G. | 240713031 |
| Andreas Dwitara Sidabariba | 240712850 |

Proyek ini memakai *gold dataset* hasil UTS (875 *tweet*) untuk membangun dua model:

1. **Proyek A – Klasifikasi multilabel** jenis serangan: INSULT, DEROGATION, STEREOTYPING, DELEGITIMIZATION, EXCLUSION, INCITEMENT, dan NO_RELIGIOUS_HATE.
2. **Proyek B – Named Entity Recognition (NER)** untuk sasaran serangan: RELIGIOUS_GROUP, RELIGIOUS_FIGURE, RELIGIOUS_ORGANIZATION, RELIGIOUS_BELIEF, dan SACRED_REFERENCE.

Hasil kedua model kemudian dibandingkan pada *tweet* yang sama dan digabungkan dalam aplikasi Streamlit.

## Tautan

| Isi | Tautan |
|---|---|
| Aplikasi Streamlit (sudah *deploy*) | https://kelpijk-nlp-app.streamlit.app/ |
| *Repository* GitHub | https://github.com/Andreas210705/KelpIJK_project_uas |
| Model NER terbaik (IndoBERT) | https://huggingface.co/AndreasDwitara/KelpIJK-NER-IndoBERT |
| Video demo | lihat `KelpIJK_anggota.txt` |

## Struktur folder

```
project_uas/
├── README.md                         ← berkas ini
├── KelpIJK_anggota.txt               ← anggota, kontribusi, dan tautan
├── requirements.txt                  ← pustaka untuk aplikasi Streamlit
├── dataset/
│   ├── KelpIJK_dataset_annotation.jsonl      ← gold dataset UTS (sumber)
│   ├── KelpIJK_multilabel_{train,val,test}.csv
│   └── KelpIJK_ner_{train,val,test}.jsonl    ← split yang sama dengan multilabel
├── notebook/
│   ├── KelpIJK_multilabel_modeling.ipynb     ← Proyek A
│   └── KelpIJK_NER_modeling.ipynb            ← Proyek B + analisis hubungan kedua model
├── models/
│   ├── KelpIJK_best_multilabel_model.joblib  ← model multilabel terbaik
│   ├── KelpIJK_IndoBERT_multilabel_pembanding.json
│   └── KelpIJK_best_NER_model/               ← IndoBERT NER (juga ada di Hugging Face)
├── streamlit/
│   └── KelpIJK_NLP_app.py                    ← aplikasi
├── code_pdf/
│   └── KelpIJK_code_export_UAS.pdf           ← ekspor kode kedua notebook dan aplikasi
└── report/
    └── KelpIJK_laporan_UAS.pdf               ← laporan akhir
```

## Ringkasan hasil

Semua pemilihan model dilakukan dengan data validasi. Data uji hanya dipakai satu kali di akhir.

| Proyek | Model terbaik | Metrik utama (validasi) | Hasil di data uji |
|---|---|---|---|
| Multilabel | TF-IDF *n-gram* karakter + LinearSVC + *Classifier Chain*, C=0,5, *threshold* per label | *macro-F1* 0,534 | *macro-F1* 0,490, *micro-F1* 0,658 |
| NER | IndoBERT *token classification* (`indobenchmark/indobert-base-p1`) | F1 entitas 0,736 | F1 entitas 0,728 (P 0,727, R 0,730) |

Pembanding: IndoBERT multilabel (*macro-F1* validasi 0,485), *baseline* kamus NER (0,670), CRF fitur A (0,710), dan CRF fitur B (0,717). Pembahasan lengkap ada di Bab IV laporan.

## Cara menjalankan
o
### 1. Siapkan lingkungan Python

Gunakan Python 3.11 atau lebih baru. Dari folder `project_uas`:

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate

pip install jupyter
```

Pustaka lain tidak perlu dipasang manual. Sel pertama di setiap notebook (Tahap 0 – Persiapan) memeriksa dan memasang sendiri pustaka yang belum ada, termasuk PyTorch versi GPU jika komputer memiliki GPU NVIDIA.

### 2. Jalankan notebook secara berurutan

Buka notebook dengan Jupyter atau VS Code, pilih *kernel* `.venv`, lalu pilih **Run All**.

1. `notebook/KelpIJK_multilabel_modeling.ipynb` dijalankan lebih dulu. Notebook ini memvalidasi data, membuat berkas *split* di `dataset/`, menjalankan 54 konfigurasi model klasik, membandingkannya dengan IndoBERT, mengevaluasi model terbaik di data uji, lalu menyimpan model ke `models/`.
2. `notebook/KelpIJK_NER_modeling.ipynb` dijalankan setelahnya karena memakai *split* yang sama dan model multilabel untuk analisis hubungan pada Tahap 8.

Catatan tentang IndoBERT:

- Jika folder `models/KelpIJK_best_NER_model/` dan berkas `models/KelpIJK_IndoBERT_multilabel_pembanding.json` sudah ada, notebook **memuat hasil tersimpan** dan tidak melatih ulang. Dengan begitu kedua notebook dapat dijalankan tanpa GPU.
- Untuk melatih ulang IndoBERT, hapus folder atau berkas tersebut. Pelatihan ulang sebaiknya memakai GPU. Kami memakai NVIDIA RTX 4060.
- Folder model NER tidak disimpan di GitHub karena ukurannya 237 MB. Jika menjalankan dari hasil *clone* GitHub, model dapat diunduh dari Hugging Face dengan perintah Python berikut:

```python
from huggingface_hub import snapshot_download
snapshot_download("AndreasDwitara/KelpIJK-NER-IndoBERT", local_dir="models/KelpIJK_best_NER_model")
```

Semua proses acak memakai `SEED = 42`, sehingga hasil yang diperoleh sama dengan yang dilaporkan. Hasil IndoBERT yang dilatih ulang dapat sedikit berbeda karena perbedaan GPU.

### 3. Jalankan aplikasi Streamlit

```bash
pip install -r requirements.txt
streamlit run streamlit/KelpIJK_NLP_app.py
```

Aplikasi akan terbuka di `http://localhost:8501`. Model multilabel dibaca dari `models/`. Model NER dibaca dari `models/KelpIJK_best_NER_model/` jika ada, dan jika tidak ada akan diunduh otomatis dari Hugging Face. Versi yang sudah diterbitkan dapat langsung dibuka di https://kelpijk-nlp-app.streamlit.app/.

Aplikasi memiliki empat menu:

| Menu | Isi |
|---|---|
| Prediksi Multilabel | label yang terdeteksi, skor dan *threshold* setiap label, serta penjelasan singkat |
| Prediksi NER | entitas yang disorot dengan warna, tabel teks, label, dan posisi karakter |
| *Integrated Analysis* | hasil kedua model pada teks yang sama beserta status konsistensinya |
| Tentang Model | konfigurasi, metrik validasi dan uji, pemetaan *tag*, serta versi pustaka |

Contoh kalimat untuk dicoba tersedia pada pilihan "Contoh teks" di setiap menu prediksi.

## Panduan pemeriksaan

| Yang diperiksa | Tempat |
|---|---|
| Validasi data dan pembagian latih/validasi/uji 70/15/15 tanpa kebocoran | Notebook multilabel Tahap 1 dan 4, laporan Subbab 3.3 dan 4.1 |
| EDA multilabel (frekuensi label, MeanIR, korelasi antarlabel) | Notebook multilabel Tahap 3, laporan Subbab 4.2.1 |
| Konversi *span* ke BIO, *tag mapping*, dan EDA entitas | Notebook NER Tahap 2–3, laporan Subbab 3.4.2 dan 4.2.2 |
| Perbandingan representasi, model, dan strategi multilabel | Notebook multilabel Tahap 5, laporan Subbab 4.3.1–4.3.2 |
| Perbandingan *baseline*, CRF, dan IndoBERT untuk NER | Notebook NER Tahap 4–5B, laporan Subbab 4.3.3 |
| Evaluasi data uji dan analisis kesalahan | Tahap 6 kedua notebook, laporan Subbab 4.4 dan 4.6 |
| Analisis hubungan hasil multilabel dan NER | Notebook NER Tahap 8, laporan Subbab 4.7 |
| Model tersimpan dan *deployment* | Tahap 7 kedua notebook, folder `models/`, laporan Subbab 4.9 |
| Pembagian kontribusi anggota | `KelpIJK_anggota.txt` dan Lampiran 1 laporan |
