//! Native offline Lookahead Vocal Rider with optional Instrumental Sidechain.
//!
//! Designed to match and surpass Waves Vocal Rider Mono without Wine/yabridge:
//!   1. Vocal-band (300 Hz-4 kHz K-weighted) detector — immune to plosives & sibilance.
//!   2. Offline ~60 ms lookahead — fader glides smoothly *before* loud belted notes hit.
//!   3. Optional instrumental mid-band sidechain — lifts vocal target slightly in dense choruses.
//!   4. Hysteresis voiced/unvoiced gate — relaxes cleanly to 0 dB in breaths & silences.

use std::f64::consts::PI;
use serde::Serialize;

use crate::filters::{SosChain, percentile};

const EPS: f64 = 1e-9;
const HOP_S: f64 = 0.01; // 100 Hz control rate

#[derive(Debug, Clone)]
pub struct RiderConfig {
    pub up_db: f64,
    pub down_db: f64,
    pub strength: f64,
    pub window_s: f64,
    pub attack_s: f64,
    pub release_s: f64,
    pub relax_s: f64,
    pub lookahead_s: f64,
    pub gate_open_below_p95_db: f64,
    pub gate_close_below_p95_db: f64,
    /// 0.0 = vocal-only (matches Waves Vocal Rider without sidechain);
    /// 0.25 = subtle music-aware riding (+1..2 dB in dense choruses).
    pub music_sensitivity: f64,
    pub music_max_shift_db: f64,
}

impl Default for RiderConfig {
    fn default() -> Self {
        Self {
            up_db: 3.0,
            down_db: 3.0,
            strength: 1.0,
            window_s: 0.28,
            attack_s: 0.08,
            release_s: 0.32,
            relax_s: 0.55,
            lookahead_s: 0.06,
            gate_open_below_p95_db: 28.0,
            gate_close_below_p95_db: 34.0,
            music_sensitivity: 0.20,
            music_max_shift_db: 1.5,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct RiderStats {
    pub target_db: f64,
    pub std_before_db: f64,
    pub std_after_db: f64,
    pub gain_min_db: f64,
    pub gain_max_db: f64,
    pub voiced_pct: f64,
    pub music_sidechain: bool,
}

/// Hanning-weighted RMS sampled at `hop` intervals.
fn hanning_rms_frames(x: &[f64], sr: f64, window_s: f64, hop: usize) -> Vec<f64> {
    let n = x.len();
    let win = ((sr * window_s).round() as usize).max(hop) | 1;
    let half = win / 2;
    let mut weights = vec![0.0; win];
    let mut wsum = 0.0;
    for k in 0..win {
        let w = 0.5 * (1.0 - (2.0 * PI * k as f64 / (win - 1).max(1) as f64).cos());
        weights[k] = w;
        wsum += w;
    }
    for w in &mut weights {
        *w /= wsum;
    }

    let n_frames = (n + hop - 1) / hop;
    let mut out = vec![0.0; n_frames];
    for f in 0..n_frames {
        let center = f * hop;
        let lo = center.saturating_sub(half);
        let hi = (center + half + 1).min(n);
        let w_off = half - (center - lo);
        let mut acc = 0.0;
        let mut norm = 0.0;
        for idx in lo..hi {
            let w = weights[w_off + (idx - lo)];
            acc += w * x[idx] * x[idx];
            norm += w;
        }
        out[f] = (acc / norm.max(1e-12)).max(0.0).sqrt();
    }
    out
}

/// Apply offline lookahead Vocal Rider to mono vocal `x`, optionally sidechained to mono instrumental `music`.
/// Returns `(ridden_vocal, gain_curve_db_at_100hz, stats)`.
pub fn ride_vocal(
    x: &[f64],
    music_mono: Option<&[f64]>,
    sr: f64,
    cfg: &RiderConfig,
) -> (Vec<f64>, Vec<f64>, RiderStats) {
    let n = x.len();
    if n == 0 {
        return (
            Vec::new(),
            Vec::new(),
            RiderStats {
                target_db: -20.0,
                std_before_db: 0.0,
                std_after_db: 0.0,
                gain_min_db: 0.0,
                gain_max_db: 0.0,
                voiced_pct: 0.0,
                music_sidechain: false,
            },
        );
    }

    let hop = ((sr * HOP_S).round() as usize).max(1);
    let det_filt = SosChain::vocal_presence_detector(sr);
    let det_vox = det_filt.process(x);
    let env = hanning_rms_frames(&det_vox, sr, cfg.window_s, hop);
    let level_db: Vec<f64> = env.iter().map(|&v| 20.0 * (v + EPS).log10()).collect();
    let max_lv = level_db.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    if max_lv < -80.0 {
        return (
            x.to_vec(),
            vec![0.0; level_db.len()],
            RiderStats {
                target_db: -20.0,
                std_before_db: 0.0,
                std_after_db: 0.0,
                gain_min_db: 0.0,
                gain_max_db: 0.0,
                voiced_pct: 0.0,
                music_sidechain: false,
            },
        );
    }

    // Hysteresis voiced/unvoiced gate (prevents chatter on breaths & phrase tails)
    let p95 = percentile(&level_db, 95.0);
    let open_th = p95 - cfg.gate_open_below_p95_db;
    let close_th = p95 - cfg.gate_close_below_p95_db;
    let mut voiced = vec![false; level_db.len()];
    let mut is_open = false;
    for i in 0..level_db.len() {
        if is_open {
            if level_db[i] < close_th {
                is_open = false;
            }
        } else if level_db[i] > open_th {
            is_open = true;
        }
        voiced[i] = is_open;
    }

    let voiced_levels: Vec<f64> = level_db
        .iter()
        .zip(&voiced)
        .filter_map(|(&lv, &v)| if v { Some(lv) } else { None })
        .collect();
    if voiced_levels.is_empty() {
        return (
            x.to_vec(),
            vec![0.0; level_db.len()],
            RiderStats {
                target_db: -20.0,
                std_before_db: 0.0,
                std_after_db: 0.0,
                gain_min_db: 0.0,
                gain_max_db: 0.0,
                voiced_pct: 0.0,
                music_sidechain: false,
            },
        );
    }

    let base_target = percentile(&voiced_levels, 50.0);

    // Optional music sidechain target offset (lifts vocal subtly when instrumental chorus gets dense)
    let mut target_curve = vec![base_target; level_db.len()];
    let mut used_music = false;
    if let Some(m) = music_mono {
        if cfg.music_sensitivity > 0.0 && m.len() >= hop {
            let det_m = det_filt.process(m);
            let m_env = hanning_rms_frames(&det_m, sr, cfg.window_s * 1.5, hop);
            let m_db: Vec<f64> = m_env.iter().map(|&v| 20.0 * (v + EPS).log10()).collect();
            let voiced_m: Vec<f64> = m_db
                .iter()
                .zip(&voiced)
                .filter_map(|(&md, &v)| if v { Some(md) } else { None })
                .collect();
            if !voiced_m.is_empty() {
                let m_med = percentile(&voiced_m, 50.0);
                for i in 0..target_curve.len().min(m_db.len()) {
                    let shift = ((m_db[i] - m_med) * cfg.music_sensitivity)
                        .clamp(-cfg.music_max_shift_db, cfg.music_max_shift_db);
                    target_curve[i] = base_target + shift;
                }
                used_music = true;
            }
        }
    }

    // Desired gain (clamped to [-down_db, +up_db]) + offline lookahead shift
    let mut desired = vec![0.0; level_db.len()];
    for i in 0..level_db.len() {
        desired[i] = (cfg.strength * (target_curve[i] - level_db[i])).clamp(-cfg.down_db, cfg.up_db);
    }

    let look_frames = ((cfg.lookahead_s / HOP_S).round() as usize).min(desired.len().saturating_sub(1));
    if look_frames > 0 {
        for i in 0..(desired.len() - look_frames) {
            // Look ahead only for cuts/transitions so loud notes get pre-tamed smoothly
            let future_v = voiced[i + look_frames];
            if future_v {
                desired[i] = desired[i].min(desired[i + look_frames]);
                voiced[i] = voiced[i] || future_v;
            }
        }
    }

    // Asymmetric one-pole fader smoothing (fast pull down, smooth lift up, gentle relax to 0 dB)
    let a_att = (-HOP_S / cfg.attack_s.max(1e-3)).exp();
    let a_rel = (-HOP_S / cfg.release_s.max(1e-3)).exp();
    let a_rlx = (-HOP_S / cfg.relax_s.max(1e-3)).exp();
    let mut g_db = vec![0.0; desired.len()];
    let mut cur = 0.0;
    for i in 0..desired.len() {
        let (a, tgt) = if voiced[i] {
            let coef = if desired[i] < cur { a_att } else { a_rel };
            (coef, desired[i])
        } else {
            (a_rlx, 0.0)
        };
        cur = a * cur + (1.0 - a) * tgt;
        g_db[i] = cur;
    }

    // Linearly interpolate 100 Hz gain curve to sample rate and apply
    let mut out = vec![0.0; n];
    let nf = g_db.len();
    for i in 0..n {
        let pos = i as f64 / hop as f64;
        let idx = (pos.floor() as usize).min(nf - 1);
        let next = (idx + 1).min(nf - 1);
        let frac = pos - idx as f64;
        let db = g_db[idx] * (1.0 - frac) + g_db[next] * frac;
        out[i] = x[i] * 10.0f64.powf(db / 20.0);
    }

    // Compute stats
    let std_dev = |vals: &[f64]| -> f64 {
        let m = vals.iter().sum::<f64>() / vals.len().max(1) as f64;
        (vals.iter().map(|v| (v - m).powi(2)).sum::<f64>() / vals.len().max(1) as f64).sqrt()
    };
    let after_voiced: Vec<f64> = level_db
        .iter()
        .zip(&g_db)
        .zip(&voiced)
        .filter_map(|((&lv, &gd), &v)| if v { Some(lv + gd) } else { None })
        .collect();

    let stats = RiderStats {
        target_db: (base_target * 10.0).round() / 10.0,
        std_before_db: (std_dev(&voiced_levels) * 100.0).round() / 100.0,
        std_after_db: (std_dev(&after_voiced) * 100.0).round() / 100.0,
        gain_min_db: (g_db.iter().cloned().fold(0.0, f64::min) * 10.0).round() / 10.0,
        gain_max_db: (g_db.iter().cloned().fold(0.0, f64::max) * 10.0).round() / 10.0,
        voiced_pct: ((voiced_levels.len() as f64 / level_db.len() as f64) * 1000.0).round() / 10.0,
        music_sidechain: used_music,
    };

    (out, g_db, stats)
}
