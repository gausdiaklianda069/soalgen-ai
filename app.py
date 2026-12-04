"""
SoalGen AI — Asisten Pembuat Soal & Evaluasi Otomatis
Tugas Pertemuan 11: Pemanfaatan Model Pretrained (LLM) + Streamlit + Deployment

Alur singkat:
1. Guru menempelkan ringkasan materi atau mengunggah file PDF/TXT.
2. Guru mengatur jumlah soal, jenis soal, jenjang, dan level Taksonomi Bloom.
3. Aplikasi mengirim materi + instruksi terstruktur (system prompt) ke LLM via Groq API.
4. LLM mengembalikan soal dalam format JSON, lalu ditampilkan rapi dan bisa diunduh.
"""

import csv
import io
import json
import os

import streamlit as st
from dotenv import load_dotenv
from groq import Groq, APIConnectionError, APIStatusError, AuthenticationError, RateLimitError
from pypdf import PdfReader

# ------------------------------------------------------------------
# Konfigurasi dasar
# ------------------------------------------------------------------
load_dotenv()  # membaca file .env saat dijalankan di komputer lokal

st.set_page_config(page_title="SoalGen AI", page_icon="📝", layout="wide")

# Urutan model yang diutamakan. Daftar model Groq sering berubah, jadi aplikasi
# juga mengambil daftar model yang benar-benar aktif dari akun (lihat get_models).
PREFERRED_MODELS = [
    "openai/gpt-oss-120b",
    "llama-3.3-70b-versatile",
    "openai/gpt-oss-20b",
    "llama-3.1-8b-instant",
]
# Model non-chat (suara, moderasi) yang tidak cocok untuk membuat soal
EXCLUDED_KEYWORDS = ("whisper", "tts", "guard", "orpheus", "playai", "compound", "safeguard")

BLOOM_LEVELS = {
    "C1 - Mengingat": "C1",
    "C2 - Memahami": "C2",
    "C3 - Menerapkan": "C3",
    "C4 - Menganalisis": "C4",
    "C5 - Mengevaluasi": "C5",
    "C6 - Mencipta": "C6",
}

MIN_CHARS = 150      # materi terlalu pendek -> soal tidak bermutu
MAX_CHARS = 12000    # batas aman agar tidak melebihi batas token model

SYSTEM_PROMPT = """Kamu adalah asisten guru profesional di Indonesia yang ahli menyusun soal evaluasi
berdasarkan Taksonomi Bloom revisi (C1 Mengingat, C2 Memahami, C3 Menerapkan,
C4 Menganalisis, C5 Mengevaluasi, C6 Mencipta).

Aturan wajib:
1. Buat soal HANYA berdasarkan materi yang diberikan pengguna. Jangan menambahkan fakta dari luar materi.
2. Gunakan Bahasa Indonesia yang baku, jelas, dan sesuai jenjang siswa.
3. Soal pilihan ganda memiliki tepat 4 opsi (A, B, C, D), hanya satu jawaban benar,
   dan pengecoh (distraktor) harus masuk akal.
4. Soal esai disertai kunci jawaban/pedoman penskoran singkat.
5. Setiap soal diberi level Bloom (C1-C6), tingkat kesulitan (Mudah/Sedang/Sulit),
   dan pembahasan singkat mengapa jawabannya benar.
6. Keluarkan jawaban HANYA dalam format JSON valid dengan struktur:
{
  "judul_materi": "string",
  "soal": [
    {
      "nomor": 1,
      "jenis": "Pilihan Ganda" atau "Esai",
      "pertanyaan": "string",
      "opsi": {"A": "string", "B": "string", "C": "string", "D": "string"},
      "kunci_jawaban": "A/B/C/D untuk pilihan ganda, atau uraian jawaban untuk esai",
      "level_bloom": "C1-C6",
      "tingkat_kesulitan": "Mudah/Sedang/Sulit",
      "pembahasan": "string"
    }
  ]
}
Untuk soal esai, isi "opsi" dengan objek kosong {}."""


# ------------------------------------------------------------------
# Fungsi bantu
# ------------------------------------------------------------------
def get_api_key() -> str | None:
    """Ambil API key dari st.secrets (Streamlit Cloud) atau .env (lokal). Tidak pernah di-hardcode."""
    try:
        if "GROQ_API_KEY" in st.secrets:
            return st.secrets["GROQ_API_KEY"]
    except Exception:
        pass  # st.secrets melempar error jika file secrets.toml tidak ada
    return os.getenv("GROQ_API_KEY")


@st.cache_data(ttl=3600, show_spinner=False)
def get_models(api_key: str | None) -> list[str]:
    """Ambil daftar model chat yang aktif dari akun Groq; jika gagal, pakai daftar bawaan."""
    if not api_key:
        return PREFERRED_MODELS
    try:
        ids = [m.id for m in Groq(api_key=api_key).models.list().data]
        ids = [i for i in ids if not any(k in i.lower() for k in EXCLUDED_KEYWORDS)]
        utama = [m for m in PREFERRED_MODELS if m in ids]
        lainnya = sorted(i for i in ids if i not in utama)
        return (utama + lainnya) or PREFERRED_MODELS
    except Exception:
        return PREFERRED_MODELS


def extract_text(uploaded_file) -> str:
    """Ekstrak teks dari file PDF atau TXT yang diunggah."""
    if uploaded_file.name.lower().endswith(".pdf"):
        reader = PdfReader(uploaded_file)
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages).strip()
    return uploaded_file.read().decode("utf-8", errors="ignore").strip()


def build_user_prompt(materi, jumlah, jenis, jenjang, levels) -> str:
    if jenis == "Campuran":
        komposisi = (f"campuran pilihan ganda dan esai (sekitar {max(1, round(jumlah * 0.7))} "
                     f"pilihan ganda, sisanya esai)")
    else:
        komposisi = f"semuanya {jenis.lower()}"
    return (
        f"Buatkan {jumlah} soal untuk siswa jenjang {jenjang}, {komposisi}.\n"
        f"Sebarkan soal ke level Bloom berikut: {', '.join(levels)}.\n"
        f"Urutkan soal dari yang paling mudah ke paling sulit.\n\n"
        f"MATERI:\n\"\"\"\n{materi}\n\"\"\""
    )


def generate_questions(api_key, model, temperature, user_prompt) -> dict:
    """Panggil LLM via Groq API dan kembalikan hasil dalam bentuk dict."""
    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model=model,
        temperature=temperature,
        max_tokens=4096,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    )
    data = json.loads(response.choices[0].message.content)
    if not isinstance(data.get("soal"), list) or not data["soal"]:
        raise ValueError("Format respons model tidak sesuai (daftar soal kosong).")
    return data


def to_text(data: dict, with_key: bool) -> str:
    lines = [f"SOAL EVALUASI: {data.get('judul_materi', 'Materi')}", ""]
    for s in data["soal"]:
        lines.append(f"{s.get('nomor')}. {s.get('pertanyaan')}  "
                     f"[{s.get('level_bloom')} | {s.get('tingkat_kesulitan')}]")
        for huruf, isi in (s.get("opsi") or {}).items():
            lines.append(f"   {huruf}. {isi}")
        lines.append("")
    if with_key:
        lines += ["", "KUNCI JAWABAN & PEMBAHASAN", ""]
        for s in data["soal"]:
            lines.append(f"{s.get('nomor')}. {s.get('kunci_jawaban')}")
            lines.append(f"   Pembahasan: {s.get('pembahasan')}")
    return "\n".join(lines)


def to_csv(data: dict) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["No", "Jenis", "Pertanyaan", "A", "B", "C", "D",
                     "Kunci", "Level Bloom", "Kesulitan", "Pembahasan"])
    for s in data["soal"]:
        o = s.get("opsi") or {}
        writer.writerow([s.get("nomor"), s.get("jenis"), s.get("pertanyaan"),
                         o.get("A", ""), o.get("B", ""), o.get("C", ""), o.get("D", ""),
                         s.get("kunci_jawaban"), s.get("level_bloom"),
                         s.get("tingkat_kesulitan"), s.get("pembahasan")])
    return buf.getvalue()


# ------------------------------------------------------------------
# Sidebar: pengaturan
# ------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Pengaturan Soal")
    jumlah = st.slider("Jumlah soal", 3, 20, 5)
    jenis = st.selectbox("Jenis soal", ["Pilihan Ganda", "Esai", "Campuran"])
    jenjang = st.selectbox("Jenjang siswa", ["SMP", "SMA", "SMK", "Perguruan Tinggi"], index=2)
    levels_label = st.multiselect("Level Taksonomi Bloom", list(BLOOM_LEVELS.keys()),
                                  default=list(BLOOM_LEVELS.keys())[:4])

    st.header("🤖 Pengaturan Model")
    model_name = st.selectbox(
        "Model LLM", get_models(get_api_key()),
        help="Daftar diambil langsung dari akun Groq. Model teratas direkomendasikan.",
    )
    temperature = st.slider(
        "Temperature", 0.0, 1.0, 0.4, 0.1,
        help="Rendah = jawaban lebih konsisten & faktual. Tinggi = soal lebih variatif/kreatif.",
    )
    st.caption("Model dijalankan melalui Groq API (LLM pretrained, tanpa pelatihan ulang).")

# ------------------------------------------------------------------
# Halaman utama
# ------------------------------------------------------------------
st.title("📝 SoalGen AI")
st.subheader("Asisten Pembuat Soal & Evaluasi Otomatis berbasis Taksonomi Bloom")

with st.expander("📖 Cara menggunakan", expanded=False):
    st.markdown(
        "1. Atur jumlah soal, jenis soal, jenjang, dan level Bloom di **sidebar**.\n"
        "2. Tempelkan ringkasan materi **atau** unggah file PDF/TXT.\n"
        "3. Klik **Buat Soal** dan tunggu beberapa detik.\n"
        "4. Periksa hasilnya, lalu unduh sebagai TXT, CSV (bisa dibuka di Excel), atau JSON.\n\n"
        "⚠️ Soal dibuat oleh AI. Guru tetap wajib **memeriksa ulang** sebelum dipakai di kelas."
    )

tab_input, tab_hasil, tab_tentang = st.tabs(["📥 Input Materi", "📋 Hasil Soal", "ℹ️ Tentang"])

with tab_input:
    col_teks, col_file = st.columns(2)
    with col_teks:
        teks_manual = st.text_area("Tempelkan ringkasan materi", height=260,
                                   placeholder="Contoh: Algoritma adalah langkah-langkah logis...")
    with col_file:
        uploaded = st.file_uploader("Atau unggah file materi", type=["pdf", "txt"])
        if uploaded:
            st.info(f"File terunggah: **{uploaded.name}**")

    if st.button("🚀 Buat Soal", type="primary", use_container_width=True):
        # --- Validasi input (penanganan error dasar) ---
        materi = teks_manual.strip()
        if uploaded:
            try:
                materi = extract_text(uploaded)
            except Exception as e:
                st.error(f"Gagal membaca file: {e}")
                st.stop()

        api_key = get_api_key()
        if not materi:
            st.warning("⚠️ Materi masih kosong. Tempelkan teks atau unggah file terlebih dahulu.")
        elif len(materi) < MIN_CHARS:
            st.warning(f"⚠️ Materi terlalu pendek (minimal {MIN_CHARS} karakter) agar soal berkualitas.")
        elif not levels_label:
            st.warning("⚠️ Pilih minimal satu level Taksonomi Bloom di sidebar.")
        elif not api_key:
            st.error("🔑 API key belum diatur. Tambahkan GROQ_API_KEY di file .env atau di Secrets Streamlit Cloud.")
        else:
            if len(materi) > MAX_CHARS:
                st.info(f"Materi dipotong menjadi {MAX_CHARS} karakter pertama agar tidak melebihi batas token.")
                materi = materi[:MAX_CHARS]

            levels = [BLOOM_LEVELS[l] for l in levels_label]
            prompt = build_user_prompt(materi, jumlah, jenis, jenjang, levels)

            with st.spinner("AI sedang menyusun soal... ⏳"):
                try:
                    st.session_state["hasil"] = generate_questions(
                        api_key, model_name, temperature, prompt)
                    st.success("✅ Soal berhasil dibuat! Buka tab **📋 Hasil Soal**.")
                except AuthenticationError:
                    st.error("🔑 API key tidak valid. Periksa kembali GROQ_API_KEY.")
                except RateLimitError:
                    st.error("⏱️ Batas penggunaan API tercapai. Tunggu sebentar lalu coba lagi.")
                except APIConnectionError:
                    st.error("🌐 Tidak dapat terhubung ke server API. Periksa koneksi internet.")
                except APIStatusError as e:
                    if e.status_code == 404:
                        st.error(f"❌ Model '{model_name}' tidak tersedia untuk akun ini. "
                                 "Pilih model lain di sidebar lalu coba lagi.")
                    else:
                        st.error(f"❌ Server API mengembalikan error ({e.status_code}). Coba lagi nanti.")
                    with st.expander("Detail error"):
                        st.code(str(e))
                except (json.JSONDecodeError, ValueError) as e:
                    st.error(f"⚠️ Respons AI tidak bisa dibaca ({e}). Klik Buat Soal sekali lagi.")

with tab_hasil:
    data = st.session_state.get("hasil")
    if not data:
        st.info("Belum ada soal. Masukkan materi di tab **📥 Input Materi** lalu klik **Buat Soal**.")
    else:
        st.markdown(f"### {data.get('judul_materi', 'Soal Evaluasi')}")
        soal = data["soal"]

        # Ringkasan sebaran level Bloom dan kesulitan
        m1, m2, m3 = st.columns(3)
        m1.metric("Total soal", len(soal))
        m2.metric("Pilihan ganda", sum(1 for s in soal if s.get("jenis") == "Pilihan Ganda"))
        m3.metric("Esai", sum(1 for s in soal if s.get("jenis") == "Esai"))

        tampil_kunci = st.toggle("Tampilkan kunci jawaban & pembahasan", value=True)

        for s in soal:
            with st.container(border=True):
                st.markdown(f"**{s.get('nomor')}. {s.get('pertanyaan')}**")
                st.caption(f"{s.get('jenis')} · Bloom {s.get('level_bloom')} · {s.get('tingkat_kesulitan')}")
                for huruf, isi in (s.get("opsi") or {}).items():
                    st.markdown(f"- **{huruf}.** {isi}")
                if tampil_kunci:
                    st.success(f"**Kunci:** {s.get('kunci_jawaban')}")
                    st.caption(f"💡 {s.get('pembahasan')}")

        st.divider()
        d1, d2, d3 = st.columns(3)
        d1.download_button("⬇️ Unduh TXT", to_text(data, with_key=True), "soal.txt", "text/plain",
                           use_container_width=True)
        d2.download_button("⬇️ Unduh CSV (Excel)", to_csv(data), "soal.csv", "text/csv",
                           use_container_width=True)
        d3.download_button("⬇️ Unduh JSON", json.dumps(data, ensure_ascii=False, indent=2),
                           "soal.json", "application/json", use_container_width=True)

with tab_tentang:
    st.markdown(
        "**SoalGen AI** memanfaatkan *Large Language Model* (LLM) pretrained berarsitektur "
        "Transformer (GPT-OSS dari OpenAI atau Llama dari Meta) yang dijalankan melalui **Groq API**. "
        "Model tidak dilatih ulang; kualitas keluaran dikendalikan lewat *prompt engineering*: "
        "system prompt terstruktur, parameter *temperature*, dan format keluaran JSON.\n\n"
        "**Keterbatasan:** AI dapat berhalusinasi (membuat fakta yang tidak ada di materi), "
        "kunci jawaban bisa keliru, dan materi yang terlalu panjang dipotong karena batas token. "
        "Selalu tinjau soal sebelum digunakan."
    )
