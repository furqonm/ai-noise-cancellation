# AI Noise Suppression Engine

Aplikasi *real-time* AI noise cancellation untuk mikrofon di Windows (GUI Desktop + CLI) dengan pilihan engine yang dapat diganti secara langsung (*live*):

1. **DeepFilterNet3 (`dfnet3`)** — Pure Rust `tract` CPU engine (`deep-filter-rt`), 48 kHz Full-Band, frame 10 ms, model tertanam langsung di binary.
2. **ONNX Runtime CPU (`ort-cpu`)** — `ort` (`CPUExecutionProvider`) menjalankan model streaming **GTCRN** (`models/gtcrn_simple.onnx`), frame 16 ms (resampling otomatis 48 kHz <-> 16 kHz).
3. **ONNX Runtime DirectML GPU (`ort-dml`)** — `ort` (`DmlExecutionProvider`) menjalankan model streaming **GTCRN** di GPU DirectX 12 bawaan (AMD Radeon / Intel / NVIDIA).
4. **Bypass (`bypass`)** — Passthrough tanpa AI untuk perbandingan A/B langsung.

## Cara Build dari Source

Pastikan [Rust toolchain](https://rustup.rs/) (dengan MSVC Build Tools di Windows) sudah terpasang. Cargo akan mengunduh seluruh crate dependensi dan binary ONNX Runtime (`ort-sys`) secara otomatis:

```powershell
# Build release (disarankan untuk performa real-time)
cargo build --release

# Jalankan unit test
cargo test --release
```

## Cara Menjalankan

### 1. Mode Desktop GUI (Default)
```powershell
.\target\release\ai-noise-suppressor.exe
```
Di GUI Anda bisa:
- Memilih dan mengganti **AI Engine** bahkan saat mikrofon sedang aktif.
- Memilih **Input Microphone** dan **Output Device** (atau Virtual Audio Cable).
- Mengatur **Attenuation Limit (dB)**, **Post-Filter Beta**, **Input Gain**, dan **Output Gain**.
- Memantau **Input/Output dBFS**, **Inference Latency (ms)**, **RTF**, **LSNR (dB)**, dan grafik level real-time.
- Menguji pembersihan file `.wav` atau menjalankan **Benchmark Semua Engine**.

### 2. Mode CLI
```powershell
# Lihat daftar perangkat audio
.\target\release\ai-noise-suppressor.exe devices

# Jalankan noise suppression live di terminal (pilih engine: dfnet3 | ort-cpu | ort-dml | bypass)
.\target\release\ai-noise-suppressor.exe run --engine dfnet3

# Proses file WAV offline
.\target\release\ai-noise-suppressor.exe wav --engine ort-cpu --in noisy.wav --out clean.wav

# Benchmark perbandingan semua engine
.\target\release\ai-noise-suppressor.exe bench
```

## Tips Penggunaan seperti RTX Voice (Discord / Zoom / OBS)
Untuk meneruskan hasil audio yang sudah bersih ke Discord, Zoom, atau OBS:
1. Pasang **VB-Audio Virtual Cable** (atau driver virtual audio sejenis).
2. Pilih **`CABLE Input`** sebagai **Output Device** di aplikasi ini.
3. Di Discord / Zoom / OBS, pilih **`CABLE Output`** sebagai perangkat mikrofon.
