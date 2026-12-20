#!/usr/bin/env python3
"""A/B test shackleford-dsp vs Waves Vocal Rider & combine_stage.py on real RVC stems."""
import json
import subprocess
import time
from pathlib import Path
import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
BIN = REPO_ROOT / "target/release/shackleford"
WAVES_PY = Path.home() / ".local/share/vocal-rider-host/.venv/bin/python"
WAVES_SCRIPT = Path.home() / ".local/share/song-pipeline/waves_rider.py"

DRIP_DIR = Path("/mnt/music/processed/intermediates/Lil Baby x Gunna - Drip Too Hard")
ADELE_DIR = Path("/mnt/music/processed/intermediates/05 - Adele - Hello (titan i0.60)")
OUT_DIR = Path("/mnt/music/processed/_review/shackleford_ab")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def gain_curve_db(inp, out, sr, hop_s=0.05):
    """Measure applied fader gain curve (dB) at 50 ms hops over voiced regions."""
    n = min(len(inp), len(out))
    a = inp[:n] if inp.ndim == 1 else inp[:n].mean(axis=1)
    b = out[:n] if out.ndim == 1 else out[:n].mean(axis=1)
    hop = int(sr * hop_s)
    nf = n // hop
    ra = np.sqrt(np.mean(a[:nf * hop].reshape(nf, hop) ** 2, axis=1) + 1e-12)
    rb = np.sqrt(np.mean(b[:nf * hop].reshape(nf, hop) ** 2, axis=1) + 1e-12)
    la = 20 * np.log10(ra + 1e-9)
    lb = 20 * np.log10(rb + 1e-9)
    voiced = la > np.percentile(la, 95) - 28.0
    return lb - la, la, lb, voiced


def compare_riders(label, vox_path):
    print(f"\n=== VOCAL RIDER A/B: {label} ===")
    waves_out = OUT_DIR / f"{label}_waves_rider.wav"
    rust_out = OUT_DIR / f"{label}_rust_rider.wav"

    t0 = time.time()
    subprocess.run([str(WAVES_PY), str(WAVES_SCRIPT), str(vox_path), str(waves_out), "--range", "3", "--attack", "Slow"], check=True)
    dt_waves = time.time() - t0

    t0 = time.time()
    r = subprocess.run([str(BIN), "rider", str(vox_path), str(rust_out), "--range", "3"], capture_output=True, text=True, check=True)
    dt_rust = time.time() - t0
    print(" ", r.stderr.strip())

    # Compare at 44.1kHz (resample input if needed)
    x, sr_x = sf.read(vox_path, dtype="float64")
    yw, sr_w = sf.read(waves_out, dtype="float64")
    yr, sr_r = sf.read(rust_out, dtype="float64")
    if sr_x != sr_r:
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(sr_x, sr_r)
        x_r = resample_poly(x, sr_r // g, sr_x // g, axis=0)
        yw_r = resample_poly(yw, sr_r // g, sr_w // g, axis=0)
    else:
        x_r, yw_r = x, yw

    gw, la, lw, voiced = gain_curve_db(x_r, yw_r, sr_r)
    gr, _, lr, _ = gain_curve_db(x_r, yr, sr_r)

    # Center gain curves around their own voiced median (target calibration difference is constant DC gain)
    gw_c = gw[voiced] - np.median(gw[voiced])
    gr_c = gr[voiced] - np.median(gr[voiced])
    corr = float(np.corrcoef(gw_c, gr_c)[0, 1])
    mad = float(np.mean(np.abs(gw_c - gr_c)))
    print(f"  Speed: Waves(Wine)={dt_waves:.2f}s  vs  Rust={dt_rust:.2f}s ({dt_waves/max(dt_rust,1e-4):.1f}x faster)")
    print(f"  Voiced level std: raw={np.std(la[voiced]):.2f} dB -> Waves={np.std(lw[voiced]):.2f} dB | Rust={np.std(lr[voiced]):.2f} dB")
    print(f"  Gain curve tracking (voiced, zero-mean): corr={corr:.3f}, mean_abs_diff={mad:.2f} dB")


def bench_full_mix():
    print("\n=== FULL MIX BENCHMARK: Donald Duck - Drip Too Hard ===")
    out_mp3 = OUT_DIR / "Lil Baby x Gunna - Drip Too Hard (Donald Duck - shackleford).mp3"
    t0 = time.time()
    r = subprocess.run([
        str(BIN), "mix",
        "--vocals", str(DRIP_DIR / "donald_f0_0_i0.80.wav"),
        "--instrumental", str(DRIP_DIR / "1_THcVOf1kNh0_(Instrumental).wav"),
        "--reference-vocals", str(DRIP_DIR / "1_THcVOf1kNh0_(Vocals).wav"),
        "--original", str(Path.home() / "Work/donald_yt/THcVOf1kNh0.wav"),
        "--artist", "Donald Duck",
        "--original-artist", "Lil Baby & Gunna",
        "--title", "Drip Too Hard",
        "--output", str(out_mp3),
    ], capture_output=True, text=True, check=True)
    dt = time.time() - t0
    print(f"  Total wall time (decode + full upgraded DSP + 320k MP3 + ID3): {dt:.2f}s")
    print(" ", r.stderr.strip())
    # Verify true peak & integrated LUFS via ffmpeg ebur128
    chk = subprocess.run(
        ["ffmpeg", "-nostats", "-i", str(out_mp3), "-af", "ebur128=peak=true", "-f", "null", "-"],
        capture_output=True, text=True,
    )
    for line in chk.stderr.splitlines():
        if "I:" in line or "Peak:" in line:
            print("  ffmpeg ebur128:", line.strip())


if __name__ == "__main__":
    compare_riders("drip_donald", DRIP_DIR / "donald_f0_0_i0.80.wav")
    adele_vox = list(ADELE_DIR.glob("*(Converted Vocals).wav"))
    if adele_vox:
        compare_riders("adele_hello", adele_vox[0])
    bench_full_mix()
