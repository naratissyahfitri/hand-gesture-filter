# RetroLens 🖐️✨

A real-time visual filter portal controlled by hand gestures, built with Python, OpenCV, and MediaPipe.

Spread both hands to open a portal and apply visual effects inside it, including dual-tone, thermal, sketch, glitch, and more. Switch between filters using a simple thumb-to-pinky pinch gesture.

---

## 🇮🇩 Indonesia

**Instalasi** (Python 3.8–3.11):

```bash
pip install -r requirements.txt
```

> ⚠️ Pengguna Apple Silicon: jangan upgrade MediaPipe dari versi yang sudah ditentukan (`0.10.9`) karena versi terbaru memiliki bug pada chip ARM Mac.

**Menjalankan program:**

```bash
python3 retro_lens.py   # Mac/Linux
python retro_lens.py    # Windows
```

**Kontrol:**
- Bentangkan kedua tangan → membuka portal.
- Pinch jempol dan kelingking → mengganti filter.
- Kepalkan kedua tangan atau tekan `C` → berganti mode 2D/3D.
- `N` / `P` → filter berikutnya/sebelumnya.
- `S` → mengambil screenshot.
- `Q` → keluar dari program.

Dibuat sebagai proyek pembelajaran Computer Vision menggunakan OpenCV dan MediaPipe.

---

## 🇬🇧 English

**Installation** (Python 3.8–3.11):

```bash
pip install -r requirements.txt
```

> ⚠️ Apple Silicon users: do not upgrade MediaPipe beyond the pinned version (`0.10.9`) due to compatibility issues with newer releases on ARM Macs.

**Run:**

```bash
python3 retro_lens.py   # Mac/Linux
python retro_lens.py    # Windows
```

**Controls:**
- Spread both hands → open the portal.
- Pinch thumb and pinky → switch filters.
- Make fists with both hands or press `C` → toggle 2D/3D mode.
- `N` / `P` → next/previous filter.
- `S` → take a screenshot.
- `Q` → quit.

Built as a learning project exploring Computer Vision with OpenCV and MediaPipe.

---

## License

MIT License