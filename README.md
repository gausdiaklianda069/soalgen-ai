# 📝 SoalGen AI — Asisten Pembuat Soal & Evaluasi Otomatis

Aplikasi web berbasis **Streamlit** yang membantu guru membuat soal pilihan ganda dan esai
lengkap dengan kunci jawaban, pembahasan, tingkat kesulitan, dan level **Taksonomi Bloom (C1–C6)**
dari ringkasan materi pelajaran (teks atau file PDF/TXT).

> Tugas Pertemuan 11 — Tema A: Asisten Pembuat Soal & Evaluasi Otomatis

🔗 **Demo aplikasi:** `https://<nama-app>.streamlit.app` *(ganti setelah deploy)*

## ✨ Fitur
- Input materi lewat teks atau unggah **PDF/TXT**
- Pengaturan jumlah soal, jenis soal (PG / Esai / Campuran), jenjang, dan level Bloom
- Pengaturan model LLM dan **temperature**
- Hasil ditampilkan rapi, kunci jawaban bisa disembunyikan
- Unduh hasil sebagai **TXT, CSV (Excel), atau JSON**
- Penanganan error: input kosong, materi terlalu pendek, API key salah, batas kuota, koneksi gagal

## 🧠 Model yang Digunakan
- **Llama 3.3 70B Versatile** dan **Llama 3.1 8B Instant** (Meta) melalui **Groq API**
- Model pretrained berarsitektur Transformer, digunakan tanpa pelatihan ulang
- Dikendalikan dengan *system prompt* terstruktur, *temperature*, dan keluaran **JSON mode**

## 📁 Struktur Proyek
```
soalgen-ai/
├── app.py                         # kode utama aplikasi Streamlit
├── requirements.txt               # daftar library
├── .env.example                   # contoh file kredensial (lokal)
├── .streamlit/
│   └── secrets.toml.example       # contoh secrets (Streamlit Cloud)
├── .gitignore                     # mencegah .env & secrets.toml ter-upload
└── README.md
```

## 🚀 Menjalankan di Lokal
```bash
git clone https://github.com/<username>/soalgen-ai.git
cd soalgen-ai
python -m venv venv
venv\Scripts\activate          # Windows  (Linux/Mac: source venv/bin/activate)
pip install -r requirements.txt
copy .env.example .env         # lalu isi GROQ_API_KEY di file .env
streamlit run app.py
```
API key gratis bisa dibuat di https://console.groq.com/keys

## ☁️ Deploy ke Streamlit Community Cloud
1. Upload proyek ke repositori GitHub (pastikan `.env` **tidak** ikut ter-upload).
2. Buka https://share.streamlit.io → **Create app** → pilih repositori, branch `main`, file `app.py`.
3. Buka **Advanced settings → Secrets**, isi:
   ```toml
   GROQ_API_KEY = "api_key_kamu"
   ```
4. Klik **Deploy** dan tunggu hingga aplikasi aktif.

## 🔐 Keamanan Kredensial
API key **tidak pernah ditulis di kode**. Aplikasi membaca key dari `st.secrets` (cloud)
atau dari file `.env` (lokal). Keduanya sudah tercantum di `.gitignore`.

## ⚠️ Keterbatasan
Soal dibuat oleh AI dan dapat mengandung kesalahan atau halusinasi. Guru tetap perlu
memeriksa soal sebelum digunakan.
