"""
KelpIJK NLP App — Proyek UAS Pemrosesan Bahasa Alami
Deteksi ujaran kebencian berbasis agama pada tweet berbahasa Indonesia:
Multilabel Text Classification + Named Entity Recognition.

Cara menjalankan (pilih salah satu, tidak perlu menginstal apa pun secara manual):
    1. Buka file ini di VS Code, lalu klik tombol Run (▶).
    2. python streamlit/KelpIJK_NLP_app.py
    3. streamlit run streamlit/KelpIJK_NLP_app.py
Saat dijalankan dengan cara 1 atau 2, file ini memeriksa library yang dibutuhkan, menginstal yang belum ada,
lalu membuka dirinya sendiri dengan Streamlit di browser.

Aplikasi memuat model terbaik hasil notebook dari folder `models/`:
    - model multilabel terbaik dari KelpIJK_multilabel_modeling.ipynb, salah satu dari:
        KelpIJK_best_multilabel_model.joblib  (jika model klasik TF-IDF yang terbaik), atau
        KelpIJK_best_multilabel_model/        (folder IndoBERT, jika IndoBERT yang terbaik)
    - model NER terbaik dari KelpIJK_NER_modeling.ipynb, salah satu dari:
        KelpIJK_best_NER_model.joblib  (jika CRF yang terbaik), atau
        KelpIJK_best_NER_model/        (folder IndoBERT, jika IndoBERT yang terbaik)
Jika folder IndoBERT tidak ada (misalnya saat deploy dari GitHub, karena file bobotnya > 100 MB),
model IndoBERT yang sama diunduh dari Hugging Face Hub (HF_NER_REPO / HF_ML_REPO di bagian konfigurasi).
Kode inference (preprocessing, tokenisasi, fitur, threshold, aturan keputusan) dibaca dari file model itu sendiri,
sehingga prediksi di aplikasi sama persis dengan prediksi di notebook.
"""
import importlib
import importlib.metadata
import importlib.util
import re as _re
import socket
import subprocess
import sys

# ------------------------------------------------------------------ instalasi otomatis
REQUIRED = {"streamlit": ("streamlit", "1.50"), "pandas": ("pandas", "2.0"), "numpy": ("numpy", "1.24"),
            "sklearn": ("scikit-learn", "1.6"), "sklearn_crfsuite": ("sklearn-crfsuite", "0.5"),
            "joblib": ("joblib", "1.3"), "altair": ("altair", "5.0")}
# torch & transformers hanya dibutuhkan jika model NER terbaik adalah IndoBERT (folder KelpIJK_best_NER_model/)
BERT_REQUIRED = {"torch": ("torch", "2.1"), "transformers": ("transformers", "5.0"),
                 "huggingface_hub": ("huggingface_hub", "0.30")}


def _installed(mod: str) -> bool:
    # Folder proyek bernama "streamlit/" bisa terbaca sebagai paket kosong, jadi cek juga origin-nya.
    spec = importlib.util.find_spec(mod)
    return spec is not None and spec.origin is not None


def _version_ok(pkg: str, minimum: str) -> bool:
    try:
        have = importlib.metadata.version(pkg)
    except importlib.metadata.PackageNotFoundError:
        return False
    num = lambda v: tuple(int(x) for x in _re.findall(r"\d+", v)[:3])
    return num(have) >= num(minimum)


def _bert_model_present() -> bool:
    # IndoBERT dipakai jika foldernya ada, atau jika file model klasik (.joblib) tidak ada (model diunduh dari Hugging Face)
    from pathlib import Path as _P
    here = _P(__file__).resolve().parent
    dirs = (here, here.parent, _P.cwd())
    ada = lambda rel: any((d / "models" / rel).exists() for d in dirs)
    ner_bert = ada("KelpIJK_best_NER_model/kelpijk_ner_info.json") or not ada("KelpIJK_best_NER_model.joblib")
    ml_bert = ada("KelpIJK_best_multilabel_model/kelpijk_ml_info.json") or not ada("KelpIJK_best_multilabel_model.joblib")
    return ner_bert or ml_bert


if _bert_model_present():
    REQUIRED.update(BERT_REQUIRED)
_need = [f"{pkg}>={minv}" for mod, (pkg, minv) in REQUIRED.items()
         if not (_installed(mod) and _version_ok(pkg, minv))]
if _need:
    print("Python yang dipakai:", sys.executable)
    print("Menginstal / memperbarui library:", ", ".join(_need))
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "--upgrade", *_need])
    importlib.invalidate_caches()


def _free_port(start: int = 8501) -> int:
    for port in range(start, start + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return start


if __name__ == "__main__":
    from streamlit import runtime
    if not runtime.exists():
        port = _free_port()
        print("Python yang dipakai:", sys.executable)
        print(f"Membuka aplikasi di browser: http://localhost:{port}  (tekan Ctrl+C untuk berhenti)")
        sys.exit(subprocess.call([sys.executable, "-m", "streamlit", "run", __file__, "--server.port", str(port)]))

import html
import os
import re
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "NO")   # transformers tidak perlu mengunduh kernel opsional dari Hugging Face Hub

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ------------------------------------------------------------------ konfigurasi
GROUP = "KelpIJK"
ML_FILE = f"{GROUP}_best_multilabel_model.joblib"   # model multilabel terbaik jika model klasik
ML_DIR = f"{GROUP}_best_multilabel_model"            # model multilabel terbaik jika IndoBERT (folder)
ML_INFO = "kelpijk_ml_info.json"
NER_FILE = f"{GROUP}_best_NER_model.joblib"      # model NER terbaik jika CRF
NER_DIR = f"{GROUP}_best_NER_model"              # model NER terbaik jika IndoBERT (folder)
NER_INFO = "kelpijk_ner_info.json"
# Salinan folder models/KelpIJK_best_NER_model di Hugging Face Hub, dipakai jika folder lokal tidak ada (deploy).
HF_NER_REPO = os.environ.get("KELPIJK_HF_NER_REPO", "AndreasDwitara/KelpIJK-NER-IndoBERT")
HF_ML_REPO = os.environ.get("KELPIJK_HF_ML_REPO", "AndreasDwitara/KelpIJK-Multilabel-IndoBERT")
NO_HATE = "NO_RELIGIOUS_HATE"

# Definisi dari annotation guideline kelompok (UTS)
LABEL_INFO = {
    "RELIGIOUS_INSULT": ("Menghina atau memaki orang atau kelompok tertentu karena agamanya.", "orang"),
    "RELIGIOUS_DEROGATION": ("Merendahkan suatu agama, kitab suci, ajaran, ritual, atau simbol.", "ajaran"),
    "RELIGIOUS_STEREOTYPING": ("Menggeneralisasi sifat negatif pada sekelompok pemeluk agama.", "orang"),
    "RELIGIOUS_DELEGITIMIZATION": ("Menyatakan suatu agama/ajaran palsu, sesat, tidak sah, atau harus dibuang/dilarang.", "ajaran"),
    "RELIGIOUS_EXCLUSION": ("Mendorong pengusiran, pengucilan, boikot, atau diskriminasi karena agama, tanpa kekerasan fisik.", "orang"),
    "RELIGIOUS_INCITEMENT": ("Menghasut atau mengajak kekerasan fisik terhadap orang atau kelompok karena agamanya.", "orang"),
    NO_HATE: ("Tidak ada serangan berbasis agama yang terdeteksi.", "–"),
}
ENTITY_INFO = {
    "RELIGIOUS_GROUP": ("Kelompok manusia menurut agamanya (umat, kaum, pemeluk).", "#E8833A"),
    "RELIGIOUS_FIGURE": ("Individu dengan peran keagamaan (ulama, ustaz, pendeta).", "#3A8FB7"),
    "RELIGIOUS_ORGANIZATION": ("Organisasi beridentitas keagamaan (NU, MUI, FPI).", "#8E6CC2"),
    "RELIGIOUS_BELIEF": ("Agama atau aliran sebagai sistem keyakinan (Islam, Kristen).", "#3BA272"),
    "SACRED_REFERENCE": ("Kitab suci, Tuhan/Allah, ritual, tempat ibadah, atau simbol sakral.", "#D1495B"),
}
# Hubungan taxonomy (UTS): label yang menyerang orang ↔ entity orang; label yang menyerang ajaran ↔ entity ajaran
PEOPLE = {"RELIGIOUS_GROUP", "RELIGIOUS_FIGURE", "RELIGIOUS_ORGANIZATION"}
TEACHING = {"RELIGIOUS_BELIEF", "SACRED_REFERENCE"}
EXPECT = {l: (PEOPLE if info[1] == "orang" else TEACHING) for l, info in LABEL_INFO.items() if l != NO_HATE}

EXAMPLES = {
    "(tulis sendiri)": "",
    "Hinaan ke pemeluk agama": "Dasar kafir laknat, umat agama itu memang biang kerusuhan",
    "Merendahkan & menyebut ajaran sesat": "Ajaran itu sesat, kitab sucinya cuma karangan manusia dan harus dilarang",
    "Ajakan mengusir": "Usir semua umat Budha dari negeri ini, jangan kasih tempat",
    "Netral (menyebut agama)": "Selamat merayakan Natal untuk saudara-saudara umat Kristiani",
    "Tokoh & organisasi": "Ustadz Abdul dan FPI membawa nama Allah untuk kepentingan politik",
}

st.set_page_config(page_title="KelpIJK NLP App", page_icon="🕌", layout="wide")
st.markdown("""
<style>
.box {border:1px solid rgba(128,128,128,.35); border-radius:10px; padding:12px 14px; margin-bottom:10px;}
.tweet-text {font-size:1.05rem; line-height:2.0;}
.chip {display:inline-block; padding:2px 10px; margin:2px 6px 2px 0; border-radius:12px; font-size:.85rem;
       background:rgba(209,73,91,.15); border:1px solid rgba(209,73,91,.5);}
.chip.nohate {background:rgba(59,162,114,.15); border-color:rgba(59,162,114,.5);}
.ent {padding:1px 5px; border-radius:4px; color:#fff;}
.ent sub {font-size:.65rem; margin-left:3px; opacity:.9;}
.legend-item {display:inline-block; margin-right:12px; font-size:.85rem;}
.legend-dot {display:inline-block; width:12px; height:12px; border-radius:3px; margin-right:4px; vertical-align:middle;}
.verdict {font-size:1.1rem; font-weight:600;}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ memuat model
def find_models_dir() -> Path:
    # Folder models/ proyek. Model IndoBERT yang tidak ada di folder ini diunduh dari Hugging Face Hub.
    here = Path(__file__).resolve().parent
    for cand in [here / "models", here.parent / "models", Path.cwd() / "models"]:
        if cand.is_dir():
            return cand
    return here.parent / "models"


@st.cache_resource
def load_models(models_dir: str):
    import warnings
    with warnings.catch_warnings():          # peringatan beda versi ditangani sendiri di sidebar
        warnings.simplefilter("ignore")
        ml = load_ml(Path(models_dir))
        ner = load_ner(Path(models_dir))
    ml_ns, ner_ns = {"np": np, "re": re}, {"re": re}
    exec(ml["inference_code"], ml_ns)       # preprocess, decide, predict_multilabel(_bert) (dari notebook)
    exec(ner["inference_code"], ner_ns)     # tokenize, repair_bio, tags_to_spans, predict_entities(_bert)
    predict_ml = ml_ns["predict_multilabel_bert"] if ml["kind"] == "IndoBERT" else ml_ns["predict_multilabel"]
    predict_ner = ner_ns["predict_entities_bert"] if ner["kind"] == "IndoBERT" else ner_ns["predict_entities"]
    return ml, ner, predict_ml, predict_ner


def hf_folder(local: Path, info: str, fallback: Path, repo: str):
    # Folder IndoBERT lokal; jika tidak ada dan file model klasik juga tidak ada, unduh dari Hugging Face Hub
    if (local / info).exists() or fallback.exists():
        return local, f"folder lokal models/{local.name}/"
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo)), f"Hugging Face Hub ({repo})"   # disimpan di cache, hanya sekali


def load_ml(models_dir: Path) -> dict:
    folder, source = hf_folder(models_dir / ML_DIR, ML_INFO, models_dir / ML_FILE, HF_ML_REPO)
    if (folder / ML_INFO).exists():         # IndoBERT: bobot + tokenizer + info (threshold, aturan, kode inference)
        import json
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        from transformers.utils import logging as hf_logging
        hf_logging.set_verbosity_error(); hf_logging.disable_progress_bar()
        info = json.loads((folder / ML_INFO).read_text(encoding="utf-8"))
        info.update(kind="IndoBERT", source=source, tokenizer=AutoTokenizer.from_pretrained(folder),
                    model=AutoModelForSequenceClassification.from_pretrained(folder, torch_dtype=torch.float32).eval())
        return info
    ml = joblib.load(models_dir / ML_FILE)  # model klasik (TF-IDF)
    ml["kind"], ml["source"] = "klasik", f"models/{ML_FILE}"
    return ml


def load_ner(models_dir: Path) -> dict:
    folder, source = hf_folder(models_dir / NER_DIR, NER_INFO, models_dir / NER_FILE, HF_NER_REPO)
    if (folder / NER_INFO).exists():        # IndoBERT: bobot + tokenizer + info (tag mapping, metrik, kode inference)
        import json
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer
        from transformers.utils import logging as hf_logging
        hf_logging.set_verbosity_error(); hf_logging.disable_progress_bar()
        info = json.loads((folder / NER_INFO).read_text(encoding="utf-8"))
        info.update(kind="IndoBERT", source=source, tokenizer=AutoTokenizer.from_pretrained(folder),
                    model=AutoModelForTokenClassification.from_pretrained(folder, torch_dtype=torch.float32).eval(),
                    id2label={int(k): v for k, v in info["id2label"].items()})
        return info
    ner = joblib.load(models_dir / NER_FILE)  # CRF
    ner["kind"], ner["source"] = "CRF", f"models/{NER_FILE}"
    return ner


models_dir = find_models_dir()
try:
    with st.spinner("Memuat model (pertama kali bisa memakan waktu, terutama jika model IndoBERT diunduh dari Hugging Face)..."):
        ML, NER, predict_multilabel, predict_entities = load_models(str(models_dir))
    predict_multilabel(["uji model"], ML); predict_entities(["uji model"], NER)      # uji cepat saat aplikasi dibuka
except Exception as err:
    st.error("Model gagal dimuat atau dijalankan di environment ini. Jalankan ulang kedua notebook modeling "
             "dengan Python yang sama dengan aplikasi ini, supaya file model dibuat ulang dengan versi library Anda.\n\n"
             f"Python aplikasi: `{sys.executable}`\n\nDetail: `{type(err).__name__}: {err}`")
    st.stop()
LABELS = ML["labels"]
short = lambda l: l.replace("RELIGIOUS_", "")
color_of = lambda e: ENTITY_INFO.get(e, ("", "#999"))[1]


def run_multilabel(text: str):
    S, P = predict_multilabel([text], ML)
    s, p = S[0], P[0]
    thr = np.array([ML["thresholds"][l] for l in LABELS])
    rows = []
    for j, l in enumerate(LABELS):
        lolos = s[j] >= thr[j]
        status = "✅ dipilih" if p[j] else ("⛔ dibuang (aturan NO_HATE eksklusif)" if lolos else "–")
        rows.append({"label": l, "skor": float(s[j]), "threshold": float(thr[j]),
                     "skor − threshold": float(s[j] - thr[j]), "status": status})
    return [l for l, v in zip(LABELS, p) if v], pd.DataFrame(rows)


def consistency(labels, spans):
    serang = [l for l in labels if l in EXPECT]
    jenis = {s["label"] for s in spans}
    if not serang:
        return "netral", "Model multilabel tidak mendeteksi serangan. Entity yang ditemukan (jika ada) hanya penyebutan agama."
    ok = [l for l in serang if EXPECT[l] & jenis]
    if len(ok) == len(serang):
        return "konsisten", "Setiap label serangan punya sasaran entity yang sesuai."
    miss = [short(l) for l in serang if l not in ok]
    if ok:
        return "sebagian konsisten", "Label berikut tidak didukung entity yang sesuai: " + ", ".join(miss) + "."
    return "kontradiktif", ("Label serangan terdeteksi, tetapi NER tidak menemukan sasaran yang sesuai. "
                            "Kemungkinan false positive model multilabel atau sasaran terlewat oleh NER; sebaiknya diperiksa manual.")


# ------------------------------------------------------------------ tampilan
def chips(labels):
    return "".join(f'<span class="chip{" nohate" if l == NO_HATE else ""}">{l}</span>' for l in labels)


def highlight(text: str, spans: list) -> str:
    out, pos = [], 0
    for e in sorted(spans, key=lambda x: x["start"]):
        out.append(html.escape(text[pos:e["start"]]))
        out.append(f'<span class="ent" style="background:{color_of(e["label"])}">{html.escape(text[e["start"]:e["end"]])}'
                   f'<sub>{short(e["label"])}</sub></span>')
        pos = e["end"]
    out.append(html.escape(text[pos:]))
    return "".join(out)


def legend():
    st.markdown("".join(f'<span class="legend-item"><span class="legend-dot" style="background:{c}"></span>{e}</span>'
                        for e, (_, c) in ENTITY_INFO.items()), unsafe_allow_html=True)


def text_input(key: str) -> str:
    pilih = st.selectbox("Contoh teks", list(EXAMPLES), index=1, key=f"{key}_ex")
    text = st.text_area("Teks tweet", value=EXAMPLES[pilih], height=100, key=f"{key}_{pilih}",
                        placeholder="Tulis atau tempel tweet berbahasa Indonesia di sini…").strip()
    # Validasi input: teks kosong atau tanpa huruf tidak diproses
    if not text:
        st.info("Masukkan teks tweet terlebih dahulu, atau pilih salah satu contoh teks.")
        return ""
    if not re.search(r"[A-Za-z]", text):
        st.warning("Teks tidak berisi huruf, sehingga tidak bisa dianalisis. Masukkan kalimat berbahasa Indonesia.")
        return ""
    if len(text.split()) < 3:
        st.caption("Catatan: teks sangat pendek (kurang dari 3 kata), hasil prediksi mungkin kurang andal.")
    return text


def show_multilabel(text: str, compact: bool = False):
    labels, tab = run_multilabel(text)
    st.markdown(f'<div class="box"><div style="margin-bottom:6px;opacity:.75">Label terprediksi</div>{chips(labels)}</div>',
                unsafe_allow_html=True)
    score_name = "probabilitas" if ML["score_type"] == "proba" else "skor keputusan"
    if not compact:
        keputusan = np.where(tab["status"].str.startswith("✅"), "dipilih",
                             np.where(tab["status"].str.startswith("⛔"), "lolos threshold, dibuang aturan", "tidak lolos"))
        chart = alt.Chart(tab.assign(lbl=tab["label"].map(short), keputusan=keputusan)).mark_bar().encode(
            x=alt.X("skor − threshold:Q", title=f"{score_name} − threshold (positif = lolos threshold)"),
            y=alt.Y("lbl:N", sort=[short(l) for l in LABELS], title=None),
            color=alt.Color("keputusan:N", title=None, scale=alt.Scale(domain=["dipilih", "lolos threshold, dibuang aturan", "tidak lolos"],
                                                                      range=["#D1495B", "#F2B880", "#BAB0AC"])),
            tooltip=["label", alt.Tooltip("skor:Q", format=".3f"), alt.Tooltip("threshold:Q", format=".3f"), "status"])
        rule = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="black").encode(x="x:Q")
        st.altair_chart(chart + rule, width="stretch")
        st.dataframe(tab.rename(columns={"skor": score_name}).style.format(
            {score_name: "{:.3f}", "threshold": "{:.3f}", "skor − threshold": "{:+.3f}"}), hide_index=True,
            width="stretch")
    return labels, tab


def interpret_multilabel(labels, tab):
    if labels == [NO_HATE]:
        st.success("**Interpretasi:** model tidak menemukan serangan berbasis agama pada teks ini. "
                   "Tidak ada label serangan yang skornya melewati threshold.")
        return
    lines = []
    for l in labels:
        r = tab[tab["label"] == l].iloc[0]
        lines.append(f"- **{short(l)}** (menyerang {LABEL_INFO[l][1]}): {LABEL_INFO[l][0]} "
                     f"Skor melewati threshold sebesar {r['skor − threshold']:+.2f}.")
    yakin = tab[tab["label"].isin(labels)]["skor − threshold"].min()
    catatan = ("Selisih skor dengan threshold kecil, jadi prediksi ini kurang yakin." if yakin < 0.2
               else "Selisih skor dengan threshold cukup besar, jadi prediksi ini relatif yakin.")
    st.warning("**Interpretasi:** model mendeteksi ujaran kebencian berbasis agama:\n" + "\n".join(lines) + f"\n\n{catatan}")


def show_ner(text: str, compact: bool = False):
    spans = predict_entities([text], NER)[0]
    st.markdown(f'<div class="box tweet-text">{highlight(text, spans)}</div>', unsafe_allow_html=True)
    legend()
    if not compact:
        if spans:
            st.dataframe(pd.DataFrame(spans)[["text", "label", "start", "end"]], hide_index=True, width="stretch")
        st.caption("`start` dan `end` adalah posisi karakter span di teks asli (text[start:end] = teks span).")
    return spans


def interpret_ner(spans):
    if not spans:
        st.info("**Interpretasi:** tidak ada sasaran berbasis agama (kelompok, tokoh, organisasi, agama, atau hal yang "
                "disucikan) yang dikenali pada teks ini.")
        return
    per = {}
    for s in spans:
        per.setdefault(s["label"], []).append(s["text"])
    lines = [f"- **{short(e)}** ({ENTITY_INFO[e][0]}): " + ", ".join(f"*{t}*" for t in v) for e, v in per.items()]
    orang = [s for s in spans if s["label"] in PEOPLE]
    ajaran = [s for s in spans if s["label"] in TEACHING]
    arah = ("Teks menyebut sasaran berupa **orang** dan **ajaran**." if orang and ajaran else
            "Teks menyebut sasaran berupa **orang/kelompok**." if orang else "Teks menyebut sasaran berupa **ajaran/hal yang disucikan**.")
    st.info(f"**Interpretasi:** ditemukan {len(spans)} entity.\n" + "\n".join(lines) + f"\n\n{arah}")


# ------------------------------------------------------------------ menu
st.sidebar.title("KelpIJK NLP App")
st.sidebar.caption("Ujaran kebencian berbasis agama pada tweet berbahasa Indonesia")
menu = st.sidebar.radio("Menu", ["Prediksi Multilabel", "Prediksi NER", "Integrated Analysis", "Tentang Model"])
st.sidebar.markdown("---")
st.sidebar.markdown("**Model multilabel:** "
                    + (f"IndoBERT fine-tuning (lr {ML['config']['learning_rate']:g})" if ML["kind"] == "IndoBERT"
                       else f"{ML['config']['representasi']} TF-IDF + {ML['config']['model']} ({ML['config']['strategi']})")
                    + f"  \n<small>dimuat dari {ML['source']}</small>  \n**Model NER:** "
                    + (f"IndoBERT token classification (lr {NER['config']['learning_rate']:g})" if NER["kind"] == "IndoBERT"
                       else f"{NER['config']['model']}, fitur {NER['config']['fitur']}")
                    + f"  \n<small>dimuat dari {NER['source']}</small>", unsafe_allow_html=True)
import sklearn
if ML["kind"] != "IndoBERT" and ML["versions"].get("scikit-learn") != sklearn.__version__:
    st.sidebar.caption(f"ℹ️ Model dilatih dengan scikit-learn {ML['versions'].get('scikit-learn')}, aplikasi memakai "
                       f"{sklearn.__version__}. Prediksi tetap berjalan; untuk hasil yang identik dengan notebook, "
                       "jalankan ulang notebook dengan Python yang sama.")

if menu == "Prediksi Multilabel":
    st.title("Prediksi Multilabel")
    st.write("Model menentukan **jenis serangan** pada teks. Satu teks bisa mendapat lebih dari satu label.")
    text = text_input("ml")
    if text:
        labels, tab = show_multilabel(text)
        interpret_multilabel(labels, tab)
        with st.expander("Bagaimana keputusan dibuat?"):
            st.markdown(f"1. Teks diproses dengan preprocessing yang sama seperti saat training.\n"
                        f"2. Model menghitung {('probabilitas' if ML['score_type'] == 'proba' else 'skor keputusan')} untuk setiap label.\n"
                        f"3. Label dipilih jika skornya ≥ threshold label tersebut (threshold dipilih saat tuning, bukan 0,5 untuk semua).\n"
                        f"4. {ML['decision_rule']}")

elif menu == "Prediksi NER":
    st.title("Prediksi NER")
    st.write("Model menandai **sasaran** yang disebut dalam teks: kelompok, tokoh, organisasi, agama, atau hal yang disucikan.")
    text = text_input("ner")
    if text:
        spans = show_ner(text)
        interpret_ner(spans)

elif menu == "Integrated Analysis":
    st.title("Integrated Analysis")
    st.write("Kedua model dijalankan pada teks yang sama, lalu hasilnya dibandingkan: apakah **jenis serangan** sesuai dengan "
             "**sasaran** yang ditemukan?")
    text = text_input("int")
    if text:
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Multilabel")
            labels, tab = show_multilabel(text, compact=True)
        with c2:
            st.subheader("NER")
            spans = show_ner(text, compact=True)
        kat, alasan = consistency(labels, spans)
        icon = {"konsisten": "✅", "sebagian konsisten": "⚠️", "kontradiktif": "❌", "netral": "ℹ️"}[kat]
        st.markdown(f'<div class="box"><div class="verdict">{icon} {kat.upper()}</div><div>{html.escape(alasan)}</div></div>',
                    unsafe_allow_html=True)
        rows = []
        for l in [x for x in labels if x in EXPECT]:
            cocok = [s["text"] for s in spans if s["label"] in EXPECT[l]]
            rows.append({"label serangan": short(l), "menyerang": LABEL_INFO[l][1],
                         "entity yang diharapkan": ", ".join(short(e) for e in sorted(EXPECT[l])),
                         "entity pendukung ditemukan": ", ".join(cocok) if cocok else "—"})
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("Aturan: INSULT, STEREOTYPING, EXCLUSION, INCITEMENT menyerang orang → diharapkan ada GROUP/FIGURE/ORGANIZATION. "
                   "DEROGATION dan DELEGITIMIZATION menyerang ajaran → diharapkan ada BELIEF/SACRED_REFERENCE.")

else:
    st.title("Tentang Model")
    st.write("Kedua model dilatih dari gold dataset UTS kelompok (875 tweet), dengan split train/validation/test yang sama "
             "(614 / 130 / 131 tweet). Angka di bawah dibaca dari file model.")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Multilabel")
        st.json(ML["config"])
        st.dataframe(pd.DataFrame({"validation": ML["val_metrics"], "test": ML["test_metrics"]}).round(3),
                     width="stretch")
        st.dataframe(pd.DataFrame({"threshold": ML["thresholds"]}).round(3), width="stretch")
        if ML["kind"] == "IndoBERT":
            with st.expander("Tuning learning rate & riwayat training IndoBERT"):
                st.dataframe(pd.DataFrame(ML["lr_grid"]).round(3), hide_index=True, width="stretch")
                hist = pd.DataFrame(ML["training_history"])
                if "eval_macro_AP" in hist:
                    st.line_chart(hist.dropna(subset=["eval_macro_AP"]).drop_duplicates("epoch").set_index("epoch")[["eval_macro_AP"]])
    with c2:
        st.subheader("NER")
        st.json(NER["config"])
        st.dataframe(pd.Series(NER["test_metrics"], name="test").round(3).to_frame(), width="stretch")
        if NER["kind"] == "IndoBERT":
            with st.expander("Tuning learning rate & riwayat training IndoBERT"):
                st.dataframe(pd.DataFrame(NER["lr_grid"]).round(3), hide_index=True, width="stretch")
                hist = pd.DataFrame(NER["training_history"])
                if "eval_f1" in hist:
                    st.line_chart(hist.dropna(subset=["eval_f1"]).set_index("epoch")[["eval_f1"]])
        st.write("Tag mapping (`label2id`):")
        st.dataframe(pd.Series(NER["label2id"], name="id").to_frame(), width="stretch")
    st.caption(f"Versi library saat training — multilabel: {ML['versions']} · NER: {NER['versions']}")
