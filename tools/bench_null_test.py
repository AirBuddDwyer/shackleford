#!/usr/bin/env python3
"""Run shackleford stem on Drip Too Hard (THcVOf1kNh0.wav), measure peak VRAM + wall time,
and null-test against UVR5's MDX23C-InstVoc HQ 2 reference stems."""
import subprocess
import sys
import threading
import time
from pathlib import Path
import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
BIN = REPO_ROOT / "target/release/shackleford"
SRC = Path.home() / "Work/donald_yt/THcVOf1kNh0.wav"
REF_DIR = Path("/mnt/music/processed/intermediates/Lil Baby x Gunna - Drip Too Hard")
REF_VOX = REF_DIR / "1_THcVOf1kNh0_(Vocals).wav"
REF_INST = REF_DIR / "1_THcVOf1kNh0_(Instrumental).wav"
OUT_DIR = REPO_ROOT / "bench_out"


def poll_vram(stop_evt, peaks):
    while not stop_evt.is_set():
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-compute-apps=process_name,used_memory", "--format=csv,noheader,nounits"],
                text=True,
            )
            for line in out.splitlines():
                if "shackleford" in line:
                    mb = int(line.split(",")[-1].strip())
                    if mb > peaks[0]:
                        peaks[0] = mb
        except Exception:
            pass
        time.sleep(0.25)


def null_db(a, b):
    n = min(len(a), len(b))
    a = a[:n].astype(np.float64)
    b = b[:n].astype(np.float64)
    diff = a - b
    rms_diff = np.sqrt(np.mean(diff ** 2))
    rms_ref = np.sqrt(np.mean(b ** 2)) + 1e-12
    max_abs = np.max(np.abs(diff))
    return 20 * np.log10(rms_diff / rms_ref + 1e-12), max_abs


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    peaks = [0]
    t = threading.Thread(target=poll_vram, args=(stop, peaks), daemon=True)
    t.start()

    t0 = time.time()
    r = subprocess.run(
        [str(BIN), "stem", str(SRC), "--outdir", str(OUT_DIR), "--format", "flac", "--overlap", "6", "--subtract"],
        capture_output=True,
        text=True,
    )
    dt = time.time() - t0
    stop.set()
    t.join(timeout=1.0)

    print(r.stderr)
    print(r.stdout)
    if r.returncode != 0:
        sys.exit(r.returncode)

    vox_out = OUT_DIR / "THcVOf1kNh0_(Vocals).flac"
    inst_out = OUT_DIR / "THcVOf1kNh0_(Instrumental).flac"
    v_new, sr1 = sf.read(vox_out)
    v_ref, sr2 = sf.read(REF_VOX)
    i_new, _ = sf.read(inst_out)
    i_ref, _ = sf.read(REF_INST)

    v_db, v_max = null_db(v_new, v_ref)
    i_db, i_max = null_db(i_new, i_ref)
    print(f"=== SHACKLEFORD BENCHMARK & NULL TEST (GTX 1650 FP16) ===")
    print(f"Total wall time (incl. decode + GPU + FLAC encode): {dt:.2f}s (song 146.6s -> {146.6/dt:.2f}x realtime)")
    print(f"Peak shackleford VRAM: {peaks[0]} MiB")
    print(f"FLAC sizes: Vocals={vox_out.stat().st_size/1e6:.1f} MB, Instrumental={inst_out.stat().st_size/1e6:.1f} MB (vs UVR WAV 25.9 MB each)")
    print(f"Vocals null vs UVR5:       {v_db:+.1f} dB RMS (max_abs={v_max:.4f})")
    print(f"Instrumental null vs UVR5: {i_db:+.1f} dB RMS (max_abs={i_max:.4f})")


if __name__ == "__main__":
    main()
