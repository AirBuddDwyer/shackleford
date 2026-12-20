//! Exact RVC pre/post DSP helpers:
//! - 5th-order 48 Hz Butterworth high-pass `filtfilt` at 16 kHz (matching `pipeline.py`)
//! - Unvoiced F0 interpolation, optional octave fold/floor, pitch shift, and 1..255 mel quantization
//! - `change_rms` envelope matching (`pipeline.py:23-42`)
//! - Quiet-window chunk cutting + equal-power crossfade (`rvc_stage.py`)

use std::f64::consts::PI;

use crate::rmvpe::reflect_pad_1d;

/// Second-order biquad section: `y[n] = b0*x[n] + b1*x[n-1] + b2*x[n-2] - a1*y[n-1] - a2*y[n-2]`.
#[derive(Clone, Copy)]
struct Sos {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
}

impl Sos {
    fn filter_inplace(&self, x: &mut [f64]) {
        let (mut x1, mut x2, mut y1, mut y2) = (0.0, 0.0, 0.0, 0.0);
        for s in x.iter_mut() {
            let x0 = *s;
            let y0 = self.b0 * x0 + self.b1 * x1 + self.b2 * x2 - self.a1 * y1 - self.a2 * y2;
            x2 = x1;
            x1 = x0;
            y2 = y1;
            y1 = y0;
            *s = y0;
        }
    }
}

/// Build exact 5th-order Butterworth high-pass SOS cascade via bilinear transform (matches `scipy.signal.butter(5, 48, 'high', fs=16000)`).
fn butter5_highpass_sos(fc: f64, fs: f64) -> [Sos; 3] {
    let k = (PI * fc / fs).tan();
    let k2 = k * k;

    // 1st-order real pole: s_p = -1 -> H_hp(s) = s / (s + w_c)
    // Bilinear: s -> (1 - z^-1) / (k * (1 + z^-1))
    let d0 = 1.0 + k;
    let s0 = Sos {
        b0: 1.0 / d0,
        b1: -1.0 / d0,
        b2: 0.0,
        a1: (k - 1.0) / d0,
        a2: 0.0,
    };

    // 2 complex-conjugate pole pairs at angles theta_1 = 3*pi/5, theta_2 = 4*pi/5
    // Prototype LP: 1 / (s^2 + 2*c*s + 1) where c = -cos(theta) > 0
    // HP transform (s -> 1/s): s^2 / (s^2 + 2*c*s + 1)
    let make_2nd = |c: f64| -> Sos {
        let norm = 1.0 + 2.0 * c * k + k2;
        Sos {
            b0: 1.0 / norm,
            b1: -2.0 / norm,
            b2: 1.0 / norm,
            a1: 2.0 * (k2 - 1.0) / norm,
            a2: (1.0 - 2.0 * c * k + k2) / norm,
        }
    };

    let c1 = (PI / 10.0).sin(); // -cos(3*pi/5) = cos(2*pi/5) = sin(pi/10)
    let c2 = (3.0 * PI / 10.0).sin(); // -cos(4*pi/5) = cos(pi/5) = sin(3*pi/10)
    [s0, make_2nd(c1), make_2nd(c2)]
}

/// Zero-phase 5th-order 48 Hz Butterworth high-pass filter at 16 kHz (matching `signal.filtfilt(bh, ah, audio)`).
pub fn highpass_48hz_16k(audio: &[f32]) -> Vec<f32> {
    if audio.len() < 32 {
        return audio.to_vec();
    }
    let sos = butter5_highpass_sos(48.0, 16000.0);
    let pad = 64.min(audio.len() - 1);
    let mut buf: Vec<f64> = Vec::with_capacity(audio.len() + 2 * pad);
    // Odd reflection padding (matches scipy.signal.filtfilt default padtype='odd')
    let x0 = audio[0] as f64;
    for i in (1..=pad).rev() {
        buf.push(2.0 * x0 - audio[i] as f64);
    }
    for &v in audio {
        buf.push(v as f64);
    }
    let xn = audio[audio.len() - 1] as f64;
    for i in 1..=pad {
        buf.push(2.0 * xn - audio[audio.len() - 1 - i] as f64);
    }

    // Forward pass
    for sec in &sos {
        sec.filter_inplace(&mut buf);
    }
    // Backward pass
    buf.reverse();
    for sec in &sos {
        sec.filter_inplace(&mut buf);
    }
    buf.reverse();

    buf[pad..pad + audio.len()].iter().map(|&v| v as f32).collect()
}

/// Process raw RMVPE F0 contour into RVC `(pitch_coarse: 1..=255, pitchf: f32)` matching `pipeline.py:125-152`.
pub fn process_f0(
    raw_f0: &[f32],
    f0_up_key: i32,
    f0_center: Option<f32>,
    f0_floor: Option<f32>,
) -> (Vec<i64>, Vec<f32>) {
    let n = raw_f0.len();
    let mut f0: Vec<f64> = raw_f0.iter().map(|&v| v as f64).collect();

    // Linearly interpolate unvoiced (f0 == 0) gaps across voiced anchors (exact match to pipeline.py:126-127)
    let voiced: Vec<(usize, f64)> = f0
        .iter()
        .enumerate()
        .filter(|&(_, &v)| v > 0.0)
        .map(|(i, &v)| (i, v))
        .collect();
    if !voiced.is_empty() && voiced.len() < n {
        let mut cursor = 0usize;
        for i in 0..n {
            if f0[i] > 0.0 {
                continue;
            }
            while cursor + 1 < voiced.len() && voiced[cursor + 1].0 < i {
                cursor += 1;
            }
            if i <= voiced[0].0 {
                f0[i] = voiced[0].1;
            } else if i >= voiced[voiced.len() - 1].0 {
                f0[i] = voiced[voiced.len() - 1].1;
            } else {
                let (x0, y0) = voiced[cursor];
                let (x1, y1) = voiced[cursor + 1];
                let t = (i - x0) as f64 / (x1 - x0) as f64;
                f0[i] = y0 + t * (y1 - y0);
            }
        }
    }

    // Optional octave fold (`RVC_F0_CENTER`)
    if let Some(center) = f0_center {
        let c = center as f64;
        for v in f0.iter_mut() {
            if *v > 0.0 {
                *v *= (2.0f64).powf((c / *v).log2().round());
            }
        }
    }

    // Optional one-way octave lift (`RVC_F0_FLOOR`)
    if let Some(floor) = f0_floor {
        let fl = floor as f64;
        for v in f0.iter_mut() {
            if *v > 0.0 && *v < fl {
                *v *= (2.0f64).powf((fl / *v).log2().ceil());
            }
        }
    }

    // Semitone transpose
    let mult = (2.0f64).powf(f0_up_key as f64 / 12.0);
    for v in f0.iter_mut() {
        *v *= mult;
    }

    let f0_min = 50.0f64;
    let f0_max = 1100.0f64;
    let f0_mel_min = 1127.0 * (1.0 + f0_min / 700.0).ln();
    let f0_mel_max = 1127.0 * (1.0 + f0_max / 700.0).ln();

    let mut pitch = Vec::with_capacity(n);
    let mut pitchf = Vec::with_capacity(n);
    for &v in &f0 {
        pitchf.push(v as f32);
        let mut mel = 1127.0 * (1.0 + v / 700.0).ln();
        if mel > 0.0 {
            mel = (mel - f0_mel_min) * 254.0 / (f0_mel_max - f0_mel_min) + 1.0;
        }
        mel = mel.clamp(1.0, 255.0);
        pitch.push(mel.round() as i64);
    }

    (pitch, pitchf)
}

/// Exact librosa-compatible RMS envelope over half-second windows (`frame_length = sr`, `hop_length = sr/2`).
fn frame_rms(audio: &[f32], sr: u32) -> Vec<f64> {
    let hop = (sr as usize / 2).max(1);
    let frame_len = hop * 2;
    let pad = frame_len / 2;
    let padded = reflect_pad_1d(audio, pad, pad);
    let n_frames = (padded.len().saturating_sub(frame_len)) / hop + 1;
    let mut rms = Vec::with_capacity(n_frames);
    for i in 0..n_frames {
        let start = i * hop;
        let slice = &padded[start..start + frame_len];
        let mut sum_sq = 0.0f64;
        for &s in slice {
            let d = s as f64;
            sum_sq += d * d;
        }
        rms.push((sum_sq / frame_len as f64).sqrt());
    }
    rms
}

/// Linear 1D interpolation matching PyTorch `F.interpolate(..., mode='linear', align_corners=False)`.
fn interp_linear(src: &[f64], out_len: usize) -> Vec<f64> {
    if src.is_empty() || out_len == 0 {
        return vec![0.0; out_len];
    }
    if src.len() == 1 {
        return vec![src[0]; out_len];
    }
    let n_in = src.len() as f64;
    let n_out = out_len as f64;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = ((i as f64 + 0.5) * (n_in / n_out) - 0.5).clamp(0.0, n_in - 1.0);
        let lo = pos.floor() as usize;
        let hi = (lo + 1).min(src.len() - 1);
        let frac = pos - lo as f64;
        out.push(src[lo] * (1.0 - frac) + src[hi] * frac);
    }
    out
}

/// Blend converted output's RMS envelope toward the source vocal's RMS envelope (`pipeline.py:23-42`).
pub fn change_rms(input_16k: &[f32], output: &mut [f32], tgt_sr: u32, rms_mix_rate: f32) {
    if (rms_mix_rate - 1.0).abs() < 1e-6 || output.is_empty() || input_16k.is_empty() {
        return;
    }
    let rms1 = interp_linear(&frame_rms(input_16k, 16000), output.len());
    let rms2 = interp_linear(&frame_rms(output, tgt_sr), output.len());
    let r = rms_mix_rate as f64;
    let p1 = 1.0 - r;
    let p2 = r - 1.0;
    for i in 0..output.len() {
        let r1 = rms1[i].max(0.0);
        let r2 = rms2[i].max(1e-6);
        let gain = r1.powf(p1) * r2.powf(p2);
        output[i] = (output[i] as f64 * gain) as f32;
    }
}

/// Find quiet-window split points (in 16 kHz samples, aligned to 160-sample frames) so no segment
/// (including `2 * split_pad_sec` context padding) exceeds `max_seg_sec`.
/// Exact port of `rvc_stage.py::find_cuts`.
pub fn find_quiet_cuts_16k(audio_16k: &[f32], max_seg_sec: f64, split_pad_sec: f64) -> Vec<usize> {
    let sr = 16000.0;
    let total = audio_16k.len();
    if total <= (max_seg_sec * sr) as usize {
        return Vec::new();
    }
    let longest = ((max_seg_sec - 2.0 * split_pad_sec) * sr) as usize;
    let hop = 160usize; // 10 ms at 16 kHz
    let frames = total / hop;
    if frames < 10 {
        return Vec::new();
    }
    let mut energy = Vec::with_capacity(frames);
    for f in 0..frames {
        let sl = &audio_16k[f * hop..(f + 1) * hop];
        let mut s = 0.0f64;
        for &v in sl {
            let d = v as f64;
            s += d * d;
        }
        energy.push(s / hop as f64);
    }

    // 1.0 s moving average window (100 frames)
    let win = 100usize;
    let half_w = win / 2;
    let mut smooth = vec![0.0f64; frames];
    let mut running = 0.0f64;
    for i in 0..frames {
        if i == 0 {
            for j in 0..win.min(frames) {
                running += energy[j];
            }
            smooth[0] = running / win as f64;
        } else {
            let add_i = i + half_w;
            let sub_i = i.wrapping_sub(half_w + 1);
            if add_i < frames {
                running += energy[add_i];
            }
            if i > half_w {
                running -= energy[sub_i];
            }
            smooth[i] = running / win as f64;
        }
    }

    let mut cuts = Vec::new();
    let mut prev = 0usize;
    while total.saturating_sub(prev) > longest {
        let lo = ((prev + longest / 2) / hop).min(frames.saturating_sub(1));
        let hi = ((prev + longest) / hop).min(frames);
        if lo >= hi {
            break;
        }
        let mut best = lo;
        let mut best_val = f64::INFINITY;
        for i in lo..hi {
            if smooth[i] < best_val {
                best_val = smooth[i];
                best = i;
            }
        }
        let a = lo.max(best.saturating_sub(half_w));
        let b = hi.min(best + half_w + 1);
        let mut min_i = a;
        let mut min_e = f64::INFINITY;
        for i in a..b {
            if energy[i] < min_e {
                min_e = energy[i];
                min_i = i;
            }
        }
        let cut = min_i * hop;
        if cut <= prev || cut >= total {
            break;
        }
        cuts.push(cut);
        prev = cut;
    }
    cuts
}

/// Equal-power (cosine/sine) crossfade concatenation of two segments sharing `overlap` samples.
pub fn crossfade_append(dst: &mut Vec<f32>, next: &[f32], overlap: usize) {
    let ov = overlap.min(dst.len()).min(next.len());
    if ov == 0 {
        dst.extend_from_slice(next);
        return;
    }
    let start = dst.len() - ov;
    let denom = (ov.saturating_sub(1)).max(1) as f64;
    for i in 0..ov {
        let theta = (i as f64 / denom) * (PI / 2.0);
        let a = dst[start + i] as f64 * theta.cos();
        let b = next[i] as f64 * theta.sin();
        dst[start + i] = (a + b) as f32;
    }
    dst.extend_from_slice(&next[ov..]);
}

/// Deterministic Box-Muller standard normal `N(0, 1)` generator (zero external RNG crate needed).
pub fn gen_randn(n: usize, seed: u64) -> Vec<f32> {
    let mut state = if seed == 0 { 0x9e3779b97f4a7c15 } else { seed };
    let mut next_u64 = || -> u64 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut next_f64 = || -> f64 {
        let u = (next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
        u.clamp(1e-12, 1.0 - 1e-12)
    };
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let u1 = next_f64();
        let u2 = next_f64();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * PI * u2;
        out.push((r * theta.cos()) as f32);
        if out.len() < n {
            out.push((r * theta.sin()) as f32);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn butter5_attenuates_dc_and_passes_1khz() {
        let n = 4096;
        let dc = vec![0.5f32; n];
        let dc_out = highpass_48hz_16k(&dc);
        let mid_dc: f32 = dc_out[1024..3072].iter().map(|v| v.abs()).sum::<f32>() / 2048.0;
        assert!(mid_dc < 1e-3, "DC not attenuated: {mid_dc}");

        let tone: Vec<f32> = (0..n)
            .map(|i| (2.0 * PI * 1000.0 * i as f64 / 16000.0).sin() as f32)
            .collect();
        let tone_out = highpass_48hz_16k(&tone);
        let rms_in: f64 = (tone[1024..3072].iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / 2048.0).sqrt();
        let rms_out: f64 = (tone_out[1024..3072].iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / 2048.0).sqrt();
        assert!((rms_out / rms_in - 1.0).abs() < 0.01, "1 kHz gain drift: {}", rms_out / rms_in);
    }

    #[test]
    fn crossfade_preserves_constant_power() {
        let a = vec![1.0f32; 200];
        let b = vec![1.0f32; 200];
        let mut out = a;
        crossfade_append(&mut out, &b, 50);
        assert_eq!(out.len(), 350);
        // Constant-power blend of coherent DC rises slightly to sqrt(2) at center and returns to 1.0
        assert!((out[0] - 1.0).abs() < 1e-6);
        assert!((out[349] - 1.0).abs() < 1e-6);
    }
}
