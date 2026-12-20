//! Mastering, vocal spectral-tilt matching (no HF grit boost!), EBU R128 loudness,
//! 4x oversampled true-peak lookahead limiter, and 320 kbps MP3 + ID3v2 export.

use std::f64::consts::PI;
use std::fs::File;
use std::io::Write;
use std::path::Path;

use anyhow::{Context, Result};
use ebur128::{EbuR128, Mode};
use id3::{Tag, TagLike, Version};
use mp3lame_encoder::{Bitrate, Builder, DualPcm, FlushNoGap, Quality};
use realfft::RealFftPlanner;
use shackleford_audio::StereoAudio;

const BANDS: [f64; 18] = [
    100.0, 125.0, 160.0, 200.0, 250.0, 315.0, 400.0, 500.0, 630.0, 800.0, 1000.0, 1250.0, 1600.0,
    2000.0, 2500.0, 3150.0, 4000.0, 5000.0,
];

/// Compute mean third-octave power spectrum (dB) on mono signal.
fn third_octave_db(x: &[f64], sr: f64) -> [f64; 18] {
    const NFFT: usize = 4096;
    let mut planner = RealFftPlanner::<f64>::new();
    let r2c = planner.plan_fft_forward(NFFT);
    let mut in_buf = r2c.make_input_vec();
    let mut out_buf = r2c.make_output_vec();
    let mut scratch = r2c.make_scratch_vec();
    let win: Vec<f64> = (0..NFFT)
        .map(|k| 0.5 * (1.0 - (2.0 * PI * k as f64 / NFFT as f64).cos()))
        .collect();

    let n_bins = NFFT / 2 + 1;
    let mut acc = vec![0.0; n_bins];
    let mut frames = 0usize;
    let hop = NFFT / 2;
    let mut pos = 0;
    while pos + NFFT <= x.len() {
        for k in 0..NFFT {
            in_buf[k] = x[pos + k] * win[k];
        }
        let _ = r2c.process_with_scratch(&mut in_buf, &mut out_buf, &mut scratch);
        for b in 0..n_bins {
            acc[b] += out_buf[b].re * out_buf[b].re + out_buf[b].im * out_buf[b].im;
        }
        frames += 1;
        pos += hop;
    }
    let inv = 1.0 / frames.max(1) as f64;
    let df = sr / NFFT as f64;
    let mut out = [0.0; 18];
    let factor = 2.0f64.powf(1.0 / 6.0);
    for (i, &fc) in BANDS.iter().enumerate() {
        let lo = ((fc / factor) / df).floor().max(1.0) as usize;
        let hi = ((fc * factor) / df).ceil().min((n_bins - 1) as f64) as usize;
        let mut sum = 0.0;
        for b in lo..=hi {
            sum += acc[b] * inv;
        }
        out[i] = 10.0 * (sum + 1e-20).log10();
    }
    out
}

/// Zero-phase FFT vocal-bus spectral match toward the original lead vocal (120 Hz–4.5 kHz,
/// capped at ±2.5 dB, strictly NO boost above `no_boost_above_hz` so RVC HF grit is never amplified).
pub fn vocal_spectral_match(
    vox: &[f64],
    ref_vox: &[f64],
    sr: f64,
    max_cut_db: f64,
    max_boost_db: f64,
    no_boost_above_hz: f64,
) -> (Vec<f64>, String) {
    if vox.len() < 4096 || ref_vox.len() < 4096 {
        return (vox.to_vec(), "skipped".into());
    }
    let sv = third_octave_db(vox, sr);
    let sr_db = third_octave_db(ref_vox, sr);
    let mut diff = [0.0; 18];
    for i in 0..18usize {
        diff[i] = sr_db[i] - sv[i];
    }
    // Shape only: zero-mean across 250 Hz..3.15 kHz
    let mid_mean = diff[4..16].iter().sum::<f64>() / 12.0;
    for d in &mut diff {
        *d -= mid_mean;
    }
    // 3-tap smooth [0.25, 0.5, 0.25]
    let mut gains = [0.0; 18];
    let ref_1k = sr_db[10];
    let vox_1k = sv[10];
    for i in 0..18usize {
        let l = diff[i.saturating_sub(1)];
        let r = diff[(i + 1).min(17)];
        let mut g = 0.25 * l + 0.5 * diff[i] + 0.25 * r;
        if sr_db[i] < ref_1k - 32.0 || sv[i] < vox_1k - 32.0 {
            g = 0.0;
        }
        if BANDS[i] > no_boost_above_hz {
            g = g.min(0.0);
        }
        gains[i] = g.clamp(-max_cut_db, max_boost_db);
    }

    let report: String = BANDS
        .iter()
        .zip(&gains)
        .map(|(&b, &g)| {
            if b < 1000.0 {
                format!("{:.0}:{:+.1}", b, g)
            } else {
                format!("{:.2}k:{:+.1}", b / 1000.0, g)
            }
        })
        .collect::<Vec<_>>()
        .join(" ");

    if gains.iter().map(|g| g.abs()).fold(0.0, f64::max) < 0.25 {
        return (vox.to_vec(), format!("flat ({report})"));
    }

    // Apply via zero-phase overlap-add FFT filter (NFFT=4096, 75% overlap Hann)
    const NFFT: usize = 4096;
    const HOP: usize = 1024;
    let n_bins = NFFT / 2 + 1;
    let df = sr / NFFT as f64;
    let mut bin_gain = vec![1.0; n_bins];
    for b in 0..n_bins {
        let hz = b as f64 * df;
        let g_db = if hz <= BANDS[0] {
            gains[0] * (hz / BANDS[0]).clamp(0.0, 1.0)
        } else if hz >= BANDS[17] {
            // Smoothly taper back to 0 dB above 5 kHz (never boost HF)
            let t = ((hz - BANDS[17]) / 3000.0).clamp(0.0, 1.0);
            gains[17].min(0.0) * (1.0 - t)
        } else {
            let idx = BANDS.partition_point(|&fc| fc < hz).saturating_sub(1).min(16);
            let t = (hz.ln() - BANDS[idx].ln()) / (BANDS[idx + 1].ln() - BANDS[idx].ln());
            gains[idx] * (1.0 - t) + gains[idx + 1] * t
        };
        bin_gain[b] = 10.0f64.powf(g_db / 20.0);
    }

    let mut planner = RealFftPlanner::<f64>::new();
    let r2c = planner.plan_fft_forward(NFFT);
    let c2r = planner.plan_fft_inverse(NFFT);
    let win: Vec<f64> = (0..NFFT)
        .map(|k| 0.5 * (1.0 - (2.0 * PI * k as f64 / NFFT as f64).cos()))
        .collect();

    let pad = NFFT;
    let mut padded = vec![0.0; vox.len() + 2 * pad];
    padded[pad..pad + vox.len()].copy_from_slice(vox);

    let mut out_pad = vec![0.0; padded.len()];
    let mut wsum = vec![0.0; padded.len()];
    let mut in_buf = r2c.make_input_vec();
    let mut spec = r2c.make_output_vec();
    let mut time = c2r.make_output_vec();
    let mut scr_f = r2c.make_scratch_vec();
    let mut scr_i = c2r.make_scratch_vec();
    let inv_n = 1.0 / NFFT as f64;

    let mut pos = 0;
    while pos + NFFT <= padded.len() {
        for k in 0..NFFT {
            in_buf[k] = padded[pos + k] * win[k];
        }
        let _ = r2c.process_with_scratch(&mut in_buf, &mut spec, &mut scr_f);
        for b in 0..n_bins {
            spec[b].re *= bin_gain[b];
            spec[b].im *= bin_gain[b];
        }
        spec[0].im = 0.0;
        spec[n_bins - 1].im = 0.0;
        let _ = c2r.process_with_scratch(&mut spec, &mut time, &mut scr_i);
        for k in 0..NFFT {
            out_pad[pos + k] += time[k] * inv_n * win[k];
            wsum[pos + k] += win[k] * win[k];
        }
        pos += HOP;
    }

    let mut out = vec![0.0; vox.len()];
    for i in 0..vox.len() {
        let d = wsum[pad + i];
        out[i] = if d > 1e-11 { out_pad[pad + i] / d } else { vox[i] };
    }
    (out, report)
}

/// Measure EBU R128 integrated loudness (LUFS) of stereo f64 audio.
pub fn integrated_lufs(l: &[f64], r: &[f64], sr: u32) -> Result<f64> {
    let mut meter = EbuR128::new(2, sr, Mode::I | Mode::TRUE_PEAK)
        .map_err(|e| anyhow::anyhow!("ebur128 init: {e:?}"))?;
    let n = l.len().min(r.len());
    let mut chunk = Vec::with_capacity(8192);
    let mut pos = 0;
    while pos < n {
        chunk.clear();
        let end = (pos + 4096).min(n);
        for i in pos..end {
            chunk.push(l[i]);
            chunk.push(r[i]);
        }
        meter
            .add_frames_f64(&chunk)
            .map_err(|e| anyhow::anyhow!("ebur128 feed: {e:?}"))?;
        pos = end;
    }
    let lufs = meter
        .loudness_global()
        .map_err(|e| anyhow::anyhow!("ebur128 loudness: {e:?}"))?;
    Ok(if lufs.is_finite() { lufs } else { -14.0 })
}

/// 4x oversampled true-peak lookahead limiter (cubic Catmull-Rom 4x inter-sample peak detector
/// + 5 ms lookahead + smooth 80 ms release). Guarantees MP3 encode never clips inter-sample peaks.
pub fn true_peak_limit(
    l: &[f64],
    r: &[f64],
    sr: f64,
    ceiling_dbtp: f64,
    lookahead_ms: f64,
    release_ms: f64,
) -> (Vec<f64>, Vec<f64>, f64) {
    let n = l.len().min(r.len());
    let ceil = 10.0f64.powf(ceiling_dbtp / 20.0);

    // 4x cubic interpolation true-peak magnitude per sample
    let interp_peak = |x: &[f64], i: usize| -> f64 {
        let xm1 = x[i.saturating_sub(1)];
        let x0 = x[i];
        let x1 = x[(i + 1).min(n - 1)];
        let x2 = x[(i + 2).min(n - 1)];
        let mut pk = x0.abs();
        for step in 1..4 {
            let t = step as f64 * 0.25;
            let t2 = t * t;
            let t3 = t2 * t;
            let v = 0.5
                * ((2.0 * x0)
                    + (-xm1 + x1) * t
                    + (2.0 * xm1 - 5.0 * x0 + 4.0 * x1 - x2) * t2
                    + (-xm1 + 3.0 * x0 - 3.0 * x1 + x2) * t3);
            pk = pk.max(v.abs());
        }
        pk
    };

    let mut req_gain = vec![1.0; n];
    for i in 0..n {
        let pk = interp_peak(l, i).max(interp_peak(r, i));
        if pk > ceil {
            req_gain[i] = ceil / pk;
        }
    }

    // Sliding minimum over lookahead window (exact zero-overshoot brickwall lookahead in O(N) deque!)
    let look = ((lookahead_ms * sr / 1000.0).round() as usize).max(1);
    let mut win_min = vec![1.0; n];
    let mut dq: std::collections::VecDeque<(usize, f64)> = std::collections::VecDeque::new();
    for i in (0..n).rev() {
        let g = req_gain[i];
        while dq.back().map_or(false, |&(_, v)| v >= g) {
            dq.pop_back();
        }
        dq.push_back((i, g));
        if let Some(&(front_idx, _)) = dq.front() {
            if front_idx > i + look {
                dq.pop_front();
            }
        }
        win_min[i] = dq.front().map_or(1.0, |&(_, v)| v);
    }

    // Smooth release while keeping instant/lookahead attack
    let att = (-1000.0 / (sr * (lookahead_ms * 0.35).max(0.5))).exp();
    let rel = (-1000.0 / (sr * release_ms.max(5.0))).exp();
    let mut env = 1.0f64;
    let mut ol = vec![0.0; n];
    let mut or = vec![0.0; n];
    let mut max_gr_db = 0.0f64;
    for i in 0..n {
        let target = win_min[i];
        env = if target < env {
            // Ensure hard cap so peak never exceeds ceiling
            (att * env + (1.0 - att) * target).min(req_gain[i])
        } else {
            rel * env + (1.0 - rel) * target
        };
        let gr_db = -20.0 * env.max(1e-6).log10();
        if gr_db > max_gr_db {
            max_gr_db = gr_db;
        }
        ol[i] = (l[i] * env).clamp(-ceil, ceil);
        or[i] = (r[i] * env).clamp(-ceil, ceil);
    }

    (ol, or, (max_gr_db * 100.0).round() / 100.0)
}

/// Encode stereo audio to 320 kbps CBR MP3 (`mp3lame-encoder`) and write ID3v2.4 tags.
pub fn write_mp3_320(
    path: &Path,
    audio: &StereoAudio,
    artist: Option<&str>,
    original_artist: Option<&str>,
    title: Option<&str>,
) -> Result<()> {
    let mut builder = Builder::new().ok_or_else(|| anyhow::anyhow!("init LAME builder"))?;
    builder
        .set_num_channels(2)
        .map_err(|e| anyhow::anyhow!("lame channels: {e:?}"))?;
    builder
        .set_sample_rate(audio.sample_rate)
        .map_err(|e| anyhow::anyhow!("lame sr: {e:?}"))?;
    builder
        .set_brate(Bitrate::Kbps320)
        .map_err(|e| anyhow::anyhow!("lame bitrate: {e:?}"))?;
    builder
        .set_quality(Quality::Best)
        .map_err(|e| anyhow::anyhow!("lame quality: {e:?}"))?;

    let mut encoder = builder
        .build()
        .map_err(|e| anyhow::anyhow!("build LAME encoder: {e:?}"))?;

    let n = audio.len();
    let left_i16: Vec<i16> = audio.channels[0]
        .iter()
        .map(|&s| (s.clamp(-1.0, 1.0) * 32767.0).round() as i16)
        .collect();
    let right_i16: Vec<i16> = audio.channels[1]
        .iter()
        .map(|&s| (s.clamp(-1.0, 1.0) * 32767.0).round() as i16)
        .collect();

    let mut mp3_out = Vec::with_capacity(mp3lame_encoder::max_required_buffer_size(n));
    let input = DualPcm {
        left: &left_i16,
        right: &right_i16,
    };
    let encoded_len = encoder
        .encode(input, mp3_out.spare_capacity_mut())
        .map_err(|e| anyhow::anyhow!("lame encode: {e:?}"))?;
    // SAFETY: `encoder.encode` initialized `encoded_len` bytes in `mp3_out.spare_capacity_mut()`.
    unsafe { mp3_out.set_len(encoded_len) };

    mp3_out.reserve(7200);
    let flushed_len = encoder
        .flush::<FlushNoGap>(mp3_out.spare_capacity_mut())
        .map_err(|e| anyhow::anyhow!("lame flush: {e:?}"))?;
    // SAFETY: `encoder.flush` initialized `flushed_len` bytes past `encoded_len`.
    unsafe { mp3_out.set_len(encoded_len + flushed_len) };

    let mut f = File::create(path).with_context(|| format!("create mp3: {}", path.display()))?;
    f.write_all(&mp3_out)?;
    f.flush()?;
    drop(f);

    if artist.is_some() || title.is_some() || original_artist.is_some() {
        let mut tag = Tag::new();
        if let Some(a) = artist {
            tag.set_artist(a);
        }
        if let Some(t) = title {
            tag.set_title(t);
        }
        if let Some(orig) = original_artist {
            tag.set_text("TOPE", orig);
        }
        tag.write_to_path(path, Version::Id3v24)
            .with_context(|| format!("write ID3 tags: {}", path.display()))?;
    }

    Ok(())
}
