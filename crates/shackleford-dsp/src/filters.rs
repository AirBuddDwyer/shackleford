//! Textbook second-order sections (RBJ biquads, Butterworth, Linkwitz-Riley LR4, K-weighting)
//! with both causal and zero-phase (`filtfilt`) processing in f64.

use std::f64::consts::{PI, SQRT_2};

#[derive(Debug, Clone, Copy)]
pub struct Biquad {
    pub b0: f64,
    pub b1: f64,
    pub b2: f64,
    pub a1: f64,
    pub a2: f64,
}

impl Biquad {
    pub fn lowpass(fc: f64, q: f64, sr: f64) -> Self {
        let w0 = 2.0 * PI * (fc / sr).clamp(1e-5, 0.49);
        let cosw = w0.cos();
        let alpha = w0.sin() / (2.0 * q);
        let a0 = 1.0 + alpha;
        Self {
            b0: ((1.0 - cosw) * 0.5) / a0,
            b1: (1.0 - cosw) / a0,
            b2: ((1.0 - cosw) * 0.5) / a0,
            a1: (-2.0 * cosw) / a0,
            a2: (1.0 - alpha) / a0,
        }
    }

    pub fn highpass(fc: f64, q: f64, sr: f64) -> Self {
        let w0 = 2.0 * PI * (fc / sr).clamp(1e-5, 0.49);
        let cosw = w0.cos();
        let alpha = w0.sin() / (2.0 * q);
        let a0 = 1.0 + alpha;
        Self {
            b0: ((1.0 + cosw) * 0.5) / a0,
            b1: -(1.0 + cosw) / a0,
            b2: ((1.0 + cosw) * 0.5) / a0,
            a1: (-2.0 * cosw) / a0,
            a2: (1.0 - alpha) / a0,
        }
    }

    pub fn peaking(fc: f64, q: f64, gain_db: f64, sr: f64) -> Self {
        let a = 10.0f64.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * (fc / sr).clamp(1e-5, 0.49);
        let cosw = w0.cos();
        let alpha = w0.sin() / (2.0 * q);
        let a0 = 1.0 + alpha / a;
        Self {
            b0: (1.0 + alpha * a) / a0,
            b1: (-2.0 * cosw) / a0,
            b2: (1.0 - alpha * a) / a0,
            a1: (-2.0 * cosw) / a0,
            a2: (1.0 - alpha / a) / a0,
        }
    }

    pub fn highshelf(fc: f64, q: f64, gain_db: f64, sr: f64) -> Self {
        let a = 10.0f64.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * (fc / sr).clamp(1e-5, 0.49);
        let cosw = w0.cos();
        let alpha = w0.sin() / (2.0 * q);
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;
        let a0 = (a + 1.0) - (a - 1.0) * cosw + two_sqrt_a_alpha;
        Self {
            b0: (a * ((a + 1.0) + (a - 1.0) * cosw + two_sqrt_a_alpha)) / a0,
            b1: (-2.0 * a * ((a - 1.0) + (a + 1.0) * cosw)) / a0,
            b2: (a * ((a + 1.0) + (a - 1.0) * cosw - two_sqrt_a_alpha)) / a0,
            a1: (2.0 * ((a - 1.0) - (a + 1.0) * cosw)) / a0,
            a2: ((a + 1.0) - (a - 1.0) * cosw - two_sqrt_a_alpha) / a0,
        }
    }

    /// Transposed Direct Form II causal filtering.
    pub fn process_slice(&self, x: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; x.len()];
        let (mut z1, mut z2) = (0.0, 0.0);
        for (i, &v) in x.iter().enumerate() {
            let y = self.b0 * v + z1;
            z1 = self.b1 * v - self.a1 * y + z2;
            z2 = self.b2 * v - self.a2 * y;
            out[i] = y;
        }
        out
    }

    pub fn process_in_place(&self, x: &mut [f64]) {
        let (mut z1, mut z2) = (0.0, 0.0);
        for v in x.iter_mut() {
            let inp = *v;
            let y = self.b0 * inp + z1;
            z1 = self.b1 * inp - self.a1 * y + z2;
            z2 = self.b2 * inp - self.a2 * y;
            *v = y;
        }
    }
}

/// Cascade of 2nd-order sections.
#[derive(Debug, Clone)]
pub struct SosChain {
    pub sections: Vec<Biquad>,
}

impl SosChain {
    pub fn new(sections: Vec<Biquad>) -> Self {
        Self { sections }
    }

    /// Butterworth 4th-order lowpass (two cascaded biquads with exact Qs).
    pub fn butter4_lowpass(fc: f64, sr: f64) -> Self {
        let q1 = 1.0 / (2.0 * (PI / 8.0).cos());
        let q2 = 1.0 / (2.0 * (3.0 * PI / 8.0).cos());
        Self::new(vec![Biquad::lowpass(fc, q1, sr), Biquad::lowpass(fc, q2, sr)])
    }

    /// Butterworth 4th-order highpass.
    pub fn butter4_highpass(fc: f64, sr: f64) -> Self {
        let q1 = 1.0 / (2.0 * (PI / 8.0).cos());
        let q2 = 1.0 / (2.0 * (3.0 * PI / 8.0).cos());
        Self::new(vec![Biquad::highpass(fc, q1, sr), Biquad::highpass(fc, q2, sr)])
    }

    /// 4th-order bandpass = Butter4 HPF + Butter4 LPF (matches rvc-deesser's `filters.bandpass`).
    pub fn bandpass_4(lo_hz: f64, hi_hz: f64, sr: f64) -> Self {
        let mut s = Self::butter4_highpass(lo_hz, sr).sections;
        s.extend(Self::butter4_lowpass(hi_hz, sr).sections);
        Self::new(s)
    }

    /// Linkwitz-Riley 4th-order crossover pair (two cascaded 2nd-order Butterworths per band).
    /// Low + High sums to flat allpass magnitude.
    pub fn linkwitz_riley4(crossover_hz: f64, sr: f64) -> (Self, Self) {
        let q = 1.0 / SQRT_2;
        let lp = Biquad::lowpass(crossover_hz, q, sr);
        let hp = Biquad::highpass(crossover_hz, q, sr);
        (Self::new(vec![lp, lp]), Self::new(vec![hp, hp]))
    }

    /// Perceptual vocal-band K-weighted detector (300 Hz HPF + gentle presence shelf + 4 kHz LPF).
    pub fn vocal_presence_detector(sr: f64) -> Self {
        let q = 1.0 / SQRT_2;
        Self::new(vec![
            Biquad::highpass(300.0, q, sr),
            Biquad::highshelf(1500.0, 0.707, 3.0, sr),
            Biquad::lowpass(4000.0, q, sr),
        ])
    }

    pub fn process(&self, x: &[f64]) -> Vec<f64> {
        let mut buf = x.to_vec();
        for s in &self.sections {
            s.process_in_place(&mut buf);
        }
        buf
    }

    /// Zero-phase forward-backward filtering (no phase shift, doubles filter order).
    pub fn filtfilt(&self, x: &[f64]) -> Vec<f64> {
        let mut buf = x.to_vec();
        for s in &self.sections {
            s.process_in_place(&mut buf);
        }
        buf.reverse();
        for s in &self.sections {
            s.process_in_place(&mut buf);
        }
        buf.reverse();
        buf
    }
}

/// Helper: percentile of a slice (0.0..=100.0).
pub fn percentile(values: &[f64], pct: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let pos = (pct / 100.0) * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Asymmetric one-pole envelope smoother at sample/hop rate `rate_hz`.
pub fn smooth_envelope(x: &[f64], rate_hz: f64, att_ms: f64, rel_ms: f64) -> Vec<f64> {
    let a = if att_ms > 0.0 { (-1000.0 / (rate_hz * att_ms)).exp() } else { 0.0 };
    let r = if rel_ms > 0.0 { (-1000.0 / (rate_hz * rel_ms)).exp() } else { 0.0 };
    let mut out = vec![0.0; x.len()];
    let mut e = 0.0;
    for (i, &v) in x.iter().enumerate() {
        let c = if v > e { a } else { r };
        e = c * e + (1.0 - c) * v;
        out[i] = e;
    }
    out
}

/// Moving RMS with window `win` samples (centered via prefix sums — O(N)!).
pub fn moving_rms(x: &[f64], win: usize) -> Vec<f64> {
    let n = x.len();
    let w = win.max(1);
    let mut prefix = vec![0.0; n + 1];
    for i in 0..n {
        prefix[i + 1] = prefix[i] + x[i] * x[i];
    }
    let half = w / 2;
    let mut out = vec![0.0; n];
    for i in 0..n {
        let lo = i.saturating_sub(half);
        let hi = (i + w - half).min(n);
        let mean = (prefix[hi] - prefix[lo]) / (hi - lo).max(1) as f64;
        out[i] = mean.max(0.0).sqrt();
    }
    out
}
