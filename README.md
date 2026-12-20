# Shackleford & Strickland

**Rusty Shackleford (`shackleford`)** & **Strickland (`stricklandd`)** — a native Rust rebuild of [Hankify](https://github.com/AirBuddDwyer/hankify) designed to run fast and lean on a 4 GB NVIDIA GTX 1650 (`TU117` / `sm_75`) with zero Python runtime, zero Wine/`yabridge`, and zero `ffmpeg` subprocesses.

One `11 MB` Rust binary takes a song from raw audio to a mastered 320 kbps MP3 cover:

```text
Song (MP3/FLAC/WAV/M4A)
  ├──► Strickland NAS Vault (SHA-256 + 64-bit perceptual audio fingerprint)
  │      ├─ HIT:  stream lossless FLAC stems over LAN (~0.4s, 0s GPU)
  │      └─ MISS: shackleford-stem (MDX23C ONNX CUDA) -> cache back to vault
  ├──► shackleford-rvc (RMVPE -> HuBERT v2/v1 -> pure-Rust FAISS -> Voice net_g ONNX CUDA)
  ├──► shackleford-dsp (Soft Gate -> Split-Band De-Esser -> Offline Lookahead Vocal Rider
  │                     -> Dual Comps -> Dyn EQ -> Vocal Spectral Match -> Dattorro Plate
  │                     -> M/S Mid-Only Ducking -> 4x Oversampled True-Peak Master)
  └──► 320 kbps LAME MP3 + ID3v2.4 tags
```

## Workspace Crates

| Crate | Role |
|---|---|
| `crates/shackleford-audio` | Symphonia decode, zero-latency Rubato sinc resample, PyTorch-exact 8K-FFT STFT/iSTFT, RFC-9639 lossless FLAC & WAV output, SHA-256 & 64-bit perceptual spectral hash |
| `crates/shackleford-stem` | Native GPU 2-stem separation (`MDX23C-8KFFT-InstVoc_HQ_2`) via ONNX Runtime CUDA with dynamic CUDA 13 / cuDNN 9 preloading and TOML model manifests |
| `crates/shackleford-rvc` | Native RVC v2/v1 voice conversion: RMVPE F0 extraction, HuBERT ONNX, pure-Rust FAISS `IndexIVFFlat` (`IwFl`) reader + Rayon parallel kNN blending, quiet-window chunking with equal-power crossfades, and sequential CUDA session teardown for 4 GB VRAM safety |
| `crates/shackleford-dsp` | Pure-Rust `f64` in-memory mixing & mastering chain replacing `combine_stage.py`, Waves Vocal Rider (Wine/`yabridge`), `rvc-deesser`, and `tonal_match.py` |
| `crates/shackleford-cli` | Unified `shackleford` binary (`stem`, `vault`, `rvc`, `mix`, `rider`, `render`) |
| `strickland-vault` | Standalone `edition = "2021"` NAS HTTP + SQLite WAL stem vault server (`stricklandd`) for older distros/NAS hosts (`rustc 1.75+`) |

## Verified Benchmarks (NVIDIA GTX 1650 4 GB, Ryzen 5 4500)

| Stage | Result | Parity / Notes |
|---|---|---|
| **Stemming (`MDX23C-InstVoc HQ 2`, `overlap=6`)** | `1.14s/chunk`, `2,122 MiB` VRAM | `-61.6 dB` (Vocals) / `-70.6 dB` (Instrumental) RMS null-test vs PyTorch UVR5. FP32 is 4.5× faster than FP16 on `TU117` (no Tensor Cores). |
| **Strickland Vault (Gigabit LAN)** | `0.41s` exact SHA-256 hit / `0.32s` cross-format fingerprint hit (`hamming=2/64`) | `0s` GPU; matches across FLAC ↔ MP3 ↔ WAV re-encodes. |
| **Native RVC (`shackleford rvc`, 2:26 song)** | `18.3s` (`8.0× realtime`), FAISS `0.12s` (`21,159` × 768-D) | `r = 0.9815` RMS envelope corr, `0 ms` drift, `r = 0.935` log-STFT corr, `+0.15 dB` mean spectral tilt vs PyTorch RVC-WebUI. |
| **Offline Lookahead Vocal Rider** | `1.0–2.1s` (**10–19× faster** than Waves/Wine) | `r = 0.908` gain-curve tracking (`0.87 dB` MAD) vs Waves Vocal Rider + adds real instrumental mid-band sidechain. |
| **Full End-to-End `shackleford render` (3:32 song, vault hit)** | **`44.5s` total** (`0.4s` vault + `25.7s` RVC + `13.4s` mix/MP3) | `-10.3 LUFS`, `-1.0 dBTP` ceiling, `~2.1 GiB` GPU delta on 4 GB GTX 1650. |

## Quick Start

### 1. Build
```bash
cargo test --workspace
cargo build --release
# Binary: ./target/release/shackleford
```

### 2. Export ONNX Models (one-time, runs on CPU)
Model weights (`.onnx`, `.pth`, `.ckpt`, `.index`) are excluded from git. Export them once locally:

```bash
# MDX23C stemmer -> models/mdx23c_instvoc_hq2_fp32.onnx
python tools/export_mdx23c.py

# RVC shared models (HuBERT v2/v1 + RMVPE + exact librosa mel basis) -> models/rvc/
python tools/export_rvc.py --shared

# Any RVC voice .pth -> models/rvc/voices/<Voice>.onnx (+ .rvc.json)
# (Also runs automatically on first use if a .pth is found in RVC-WebUI/assets/weights/)
python tools/export_rvc.py --voice "/path/to/My Voice.pth"
```

Note: `tools/export_rvc.py` patches `MultiHeadAttention.attention` in-memory during ONNX export to replace upstream `int(length)` relative-position ops with fully dynamic gather ops, verified to `~1e-6` max abs error across arbitrary sequence lengths `T`.

### 3. CLI Usage
```bash
# One-command full cover (Strickland vault -> RVC -> DSP -> 320 kbps MP3)
# Presets: natural (default), rnb / hiphop, pop, cartoon
# Add --split-backing to keep original stereo adlibs/harmonies intact,
# or --convert-backing to convert lead AND stereo L/R backing/adlibs separately through RVC!
shackleford render song.flac \
  --voice "Donald Duck (SirLucas9090 Nash)" \
  --preset natural \
  --convert-backing \
  --f0-up-key -4 \
  --index-rate 0.80 \
  --output cover.mp3

# Standalone GPU stem separation (with Strickland vault lookup/cache-back)
shackleford stem song.mp3 --outdir ./stems --vault http://10.10.69.3:8765

# Standalone native RVC conversion
shackleford rvc --input vocals.flac --voice "My Voice" --f0-up-key 0 --output conv.wav

# Standalone pure-Rust DSP mix & master
shackleford mix --vocals conv.wav --instrumental inst.flac --reference-vocals vocals.flac --output master.mp3

# Strickland NAS vault status / lookup / legacy intermediates seeder
shackleford vault status
shackleford vault lookup song.mp3 --fingerprint
shackleford vault seed /mnt/music/processed/intermediates --limit 50
```

### 4. Deploy `stricklandd` on a NAS
```bash
cd strickland-vault
cargo build --release
./target/release/stricklandd --root /new-pool/stems --bind 0.0.0.0:8765
```
