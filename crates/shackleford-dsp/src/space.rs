//! Studio vocal ambience:
//!   - Automatic wetness / room-size estimator from the original isolated vocal stem
//!   - Classic Jon Dattorro (1997) stereo plate reverb (smooth, non-grainy)
//!   - Onset-autocorrelation BPM estimator + tempo-synced stereo delay (1/4 L, 3/8 R)
//!   - Vocal-ducked wet return (-2.5 dB while actively singing so tails bloom cleanly in gaps)

use crate::filters::{Biquad, SosChain, percentile, smooth_envelope};

struct DelayLine {
    buf: Vec<f64>,
    pos: usize,
}

impl DelayLine {
    fn new(len: usize) -> Self {
        Self {
            buf: vec![0.0; len.max(2)],
            pos: 0,
        }
    }

    #[inline]
    fn push(&mut self, v: f64) {
        self.buf[self.pos] = v;
        self.pos += 1;
        if self.pos >= self.buf.len() {
            self.pos = 0;
        }
    }

    #[inline]
    fn read(&self, delay: usize) -> f64 {
        let len = self.buf.len();
        let d = delay.min(len - 1);
        let idx = (self.pos + len - d) % len;
        self.buf[idx]
    }
}

struct Allpass {
    line: DelayLine,
    delay: usize,
    gain: f64,
}

impl Allpass {
    fn new(delay: usize, gain: f64) -> Self {
        Self {
            line: DelayLine::new(delay + 2),
            delay: delay.max(1),
            gain,
        }
    }

    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        let d = self.line.read(self.delay);
        let v = x - self.gain * d;
        self.line.push(v);
        d + self.gain * v
    }
}

/// Estimate original vocal stem wetness to scale reverb send & decay (dry rap vs lush 80s ballad).
/// Returns `(suggested_space_pct, decay_param_0_to_1)`.
pub fn estimate_vocal_space(ref_vox_l: &[f64], ref_vox_r: &[f64], sr: f64) -> (f64, f64) {
    let n = ref_vox_l.len().min(ref_vox_r.len());
    if n < (sr * 2.0) as usize {
        return (8.0, 0.55);
    }
    // Stereo side-to-mid ratio on voiced frames: dry mono rap has ~0 side energy; wet stereo plate has >0.20
    let mut mid_e = 0.0;
    let mut side_e = 0.0;
    for i in 0..n {
        let m = 0.5 * (ref_vox_l[i] + ref_vox_r[i]);
        let s = 0.5 * (ref_vox_l[i] - ref_vox_r[i]);
        mid_e += m * m;
        side_e += s * s;
    }
    let stereo_ratio = (side_e / (mid_e + 1e-12)).sqrt().clamp(0.0, 0.8);
    // Map stereo_ratio ~0.04 (bone dry rap) -> 5% / decay 0.45; ~0.35 (washy 80s) -> 13% / decay 0.72
    let t = ((stereo_ratio - 0.05) / 0.30).clamp(0.0, 1.0);
    let space_pct = (5.0 + t * 8.0).clamp(5.0, 14.0);
    let decay = (0.45 + t * 0.28).clamp(0.42, 0.75);
    ((space_pct * 10.0).round() / 10.0, (decay * 100.0).round() / 100.0)
}

/// Lightweight onset-strength autocorrelation BPM estimator (clamped to [72, 162] BPM).
pub fn estimate_bpm(inst_mono: &[f64], sr: f64) -> f64 {
    let hop = ((sr * 0.01).round() as usize).max(1); // 100 Hz onset envelope
    let nf = inst_mono.len() / hop;
    if nf < 400 {
        return 120.0;
    }
    // High-pass slightly so sub rumble doesn't blur beat transients
    let hp = Biquad::highpass(100.0, 0.707, sr);
    let sig = hp.process_slice(inst_mono);
    let mut env = vec![0.0; nf];
    for f in 0..nf {
        let s0 = f * hop;
        let mut p = 0.0;
        for k in 0..hop {
            p += sig[s0 + k] * sig[s0 + k];
        }
        env[f] = (p / hop as f64).sqrt();
    }
    // Positive first-order flux (onset strength)
    let mut flux = vec![0.0; nf];
    for f in 1..nf {
        flux[f] = (env[f] - env[f - 1]).max(0.0);
    }
    let mean = flux.iter().sum::<f64>() / nf as f64;
    for v in &mut flux {
        *v -= mean;
    }

    // Search lags corresponding to 72..162 BPM at 100 Hz -> lag = round(6000 / bpm) in [37..83]
    let min_lag = 37usize;
    let max_lag = 83usize;
    let mut best_lag = 50usize; // 120 BPM
    let mut best_score = f64::NEG_INFINITY;
    for lag in min_lag..=max_lag {
        let mut acc = 0.0;
        for i in 0..(nf - lag) {
            acc += flux[i] * flux[i + lag];
        }
        // Mild preference toward common 90..135 BPM zone to avoid octave errors
        let bpm = 6000.0 / lag as f64;
        let prior = 1.0 - 0.08 * ((bpm - 112.0) / 50.0).powi(2);
        let score = acc * prior;
        if score > best_score {
            best_score = score;
            best_lag = lag;
        }
    }
    ((6000.0 / best_lag as f64) * 10.0).round() / 10.0
}

/// Dattorro (1997) stereo plate reverb scaled to `sr`, with pre-delay and 300–6000 Hz Abbey-Road filtering.
pub fn dattorro_plate(vox: &[f64], sr: f64, decay: f64, predelay_ms: f64) -> (Vec<f64>, Vec<f64>) {
    let n = vox.len();
    let sc = sr / 29761.0; // Dattorro's original reference sample rate
    let s = |v: f64| -> usize { ((v * sc).round() as usize).max(1) };

    let pre_samples = ((predelay_ms * sr / 1000.0).round() as usize).max(1);
    let mut pre = DelayLine::new(pre_samples + 2);

    // Input diffusers
    let mut in_ap1 = Allpass::new(s(142.0), 0.75);
    let mut in_ap2 = Allpass::new(s(107.0), 0.75);
    let mut in_ap3 = Allpass::new(s(379.0), 0.625);
    let mut in_ap4 = Allpass::new(s(277.0), 0.625);

    // Tank A & B
    let mut dd_a1 = Allpass::new(s(672.0), -0.70);
    let mut d_a1 = DelayLine::new(s(4453.0) + 4);
    let mut dd_a2 = Allpass::new(s(1800.0), 0.50);
    let mut d_a2 = DelayLine::new(s(3720.0) + 4);

    let mut dd_b1 = Allpass::new(s(908.0), -0.70);
    let mut d_b1 = DelayLine::new(s(4217.0) + 4);
    let mut dd_b2 = Allpass::new(s(2656.0), 0.50);
    let mut d_b2 = DelayLine::new(s(3163.0) + 4);

    let damp = 0.35; // gentle high-frequency plate damping
    let mut damp_a = 0.0;
    let mut damp_b = 0.0;
    let mut tank_b = 0.0;

    let mut out_l = vec![0.0; n];
    let mut out_r = vec![0.0; n];

    let (t_b1_1, t_b1_2, t_b2_1, t_a1_1, t_a2_1) = (s(266.0), s(2974.0), s(1996.0), s(353.0), s(187.0));
    let (t_a1_2, t_a1_3, t_a2_2, t_b1_3, t_b2_2) = (s(3627.0), s(1990.0), s(1066.0), s(2111.0), s(121.0));
    let (da1_end, da2_end, db1_end, db2_end) = (s(4453.0), s(3720.0), s(4217.0), s(3163.0));

    for i in 0..n {
        pre.push(vox[i]);
        let mut x = pre.read(pre_samples);
        x = in_ap1.process(x);
        x = in_ap2.process(x);
        x = in_ap3.process(x);
        x = in_ap4.process(x);

        // Tank A
        let a_in = x + decay * tank_b;
        let a1 = dd_a1.process(a_in);
        d_a1.push(a1);
        let a1_out = d_a1.read(da1_end);
        damp_a = a1_out * (1.0 - damp) + damp_a * damp;
        let a2 = dd_a2.process(damp_a * decay);
        d_a2.push(a2);
        let tank_a = d_a2.read(da2_end);

        // Tank B
        let b_in = x + decay * tank_a;
        let b1 = dd_b1.process(b_in);
        d_b1.push(b1);
        let b1_out = d_b1.read(db1_end);
        damp_b = b1_out * (1.0 - damp) + damp_b * damp;
        let b2 = dd_b2.process(damp_b * decay);
        d_b2.push(b2);
        tank_b = d_b2.read(db2_end);

        // Multi-tap stereo outputs
        let l = 0.6 * (d_b1.read(t_b1_1) + d_b1.read(t_b1_2) - d_b2.read(t_b2_1)
            + d_a1.read(t_a1_1) - d_a2.read(t_a2_1));
        let r = 0.6 * (d_a1.read(t_a1_2) + d_a1.read(t_a1_3) - d_a2.read(t_a2_2)
            + d_b1.read(t_b1_3) - d_b2.read(t_b2_2));
        out_l[i] = l;
        out_r[i] = r;
    }

    // Abbey-Road reverb bandwidth shaping (300–6000 Hz)
    let bp = SosChain::bandpass_4(300.0, 6000.0, sr);
    (bp.process(&out_l), bp.process(&out_r))
}

/// Build vocal-ducked stereo space bus (Dattorro plate + BPM-synced stereo delay).
pub fn build_space_bus(
    vox: &[f64],
    inst_mono: &[f64],
    sr: f64,
    space_pct: f64,
    decay: f64,
    duck_wet_db: f64,
) -> (Vec<f64>, Vec<f64>, f64) {
    let n = vox.len();
    if space_pct <= 0.0 || n == 0 {
        return (vec![0.0; n], vec![0.0; n], 0.0);
    }

    let (mut pl, mut pr) = dattorro_plate(vox, sr, decay, 20.0);

    // RMS-match plate level to dry vocal * (space_pct / 100)
    let v_rms = (vox.iter().map(|s| s * s).sum::<f64>() / n as f64).sqrt();
    let p_rms = (0.5 * (pl.iter().map(|s| s * s).sum::<f64>() + pr.iter().map(|s| s * s).sum::<f64>()) / n as f64).sqrt();
    let p_scale = (v_rms / (p_rms + 1e-9)) * (space_pct / 100.0);
    for i in 0..n {
        pl[i] *= p_scale;
        pr[i] *= p_scale;
    }

    // Tempo-synced stereo delay (1/4 L, 3/8 R, 300–5000 Hz)
    let bpm = estimate_bpm(inst_mono, sr);
    let q4 = 60.0 / bpm;
    let d_bp = SosChain::bandpass_4(300.0, 5000.0, sr);
    let dsrc = d_bp.process(vox);
    let d_scale = space_pct * 0.55 / 100.0;
    for (dst, t_sec) in [(&mut pl, q4), (&mut pr, q4 * 1.5)] {
        let d = (t_sec * sr).round() as usize;
        for (k, &fb) in [1.0, 0.32].iter().enumerate() {
            let off = d * (k + 1);
            if off < n {
                for i in off..n {
                    dst[i] += dsrc[i - off] * fb * d_scale;
                }
            }
        }
    }

    // Duck wet reverb/delay slightly (-2.5 dB) while the vocal is actively singing so tails bloom cleanly
    if duck_wet_db > 0.0 {
        let ctl = ((0.01 * sr).round() as usize).max(1);
        let nf = (n / ctl).max(1);
        let mut ev_db = vec![-120.0; nf];
        for f in 0..nf {
            let s0 = f * ctl;
            let s1 = (s0 + ctl).min(n);
            let mut p = 0.0;
            for k in s0..s1 {
                p += vox[k] * vox[k];
            }
            ev_db[f] = 20.0 * ((p / (s1 - s0) as f64).sqrt() + 1e-9).log10();
        }
        let p95 = percentile(&ev_db, 95.0);
        let act_raw: Vec<f64> = ev_db
            .iter()
            .map(|&d| ((d - (p95 - 24.0)) / 10.0).clamp(0.0, 1.0))
            .collect();
        let act = smooth_envelope(&act_raw, 100.0, 15.0, 220.0);
        for i in 0..n {
            let fi = (i / ctl).min(nf - 1);
            let g = 10.0f64.powf(-duck_wet_db * act[fi] / 20.0);
            pl[i] *= g;
            pr[i] *= g;
        }
    }

    (pl, pr, bpm)
}
