//! Split-band Linkwitz-Riley 4th-order de-esser (faithful Rust port of rvc-deesser + lookahead).

use serde::Serialize;

use crate::filters::{SosChain, moving_rms, percentile, smooth_envelope};

const EPS: f64 = 1e-12;

#[derive(Debug, Clone)]
pub struct DeesserConfig {
    pub detect_low_hz: f64,
    pub detect_high_hz: f64,
    pub crossover_hz: f64,
    pub ratio: f64,
    pub knee_db: f64,
    pub max_reduction_db: f64,
    pub attack_ms: f64,
    pub release_ms: f64,
    pub lookahead_ms: f64,
    pub rms_ms: f64,
    pub auto_percentile: f64,
    pub auto_target_db: f64,
    pub auto_floor_db: f64,
}

impl Default for DeesserConfig {
    fn default() -> Self {
        Self {
            detect_low_hz: 4000.0,
            detect_high_hz: 10000.0,
            crossover_hz: 5000.0,
            ratio: 4.0,
            knee_db: 3.0,
            max_reduction_db: 6.0,
            attack_ms: 2.0,
            release_ms: 70.0,
            lookahead_ms: 1.5,
            rms_ms: 3.0,
            auto_percentile: 99.0,
            auto_target_db: 4.0,
            auto_floor_db: -10.0,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct DeesserStats {
    pub threshold_db: f64,
    pub max_cut_db: f64,
    pub active_pct: f64,
}

/// Split-band de-ess mono f64 vocal audio.
pub fn deess_mono(x: &[f64], sr: f64, cfg: &DeesserConfig) -> (Vec<f64>, DeesserStats) {
    let n = x.len();
    if n == 0 {
        return (
            Vec::new(),
            DeesserStats {
                threshold_db: 0.0,
                max_cut_db: 0.0,
                active_pct: 0.0,
            },
        );
    }

    // 1. Sibilance detector band (4–10 kHz Butter4 bandpass)
    let det_filt = SosChain::bandpass_4(cfg.detect_low_hz, cfg.detect_high_hz, sr);
    let band = det_filt.process(x);
    let rms_win = ((cfg.rms_ms * sr / 1000.0).round() as usize).max(1);
    let det_rms = moving_rms(&band, rms_win);
    let level_db: Vec<f64> = det_rms.iter().map(|&v| 20.0 * v.max(EPS).log10()).collect();

    // 2. Auto threshold relative to voiced vocal body (never over-de-ess a dull vocal)
    let broad = moving_rms(x, ((0.025 * sr).round() as usize).max(1));
    let broad_db: Vec<f64> = broad.iter().map(|&v| 20.0 * v.max(EPS).log10()).collect();
    let p95 = percentile(&broad_db, 95.0);
    let active_cut = p95 - 30.0;

    let mut active_det = Vec::new();
    let mut body_pow_sum = 0.0;
    for i in 0..n {
        if broad_db[i] > active_cut {
            active_det.push(level_db[i]);
            body_pow_sum += broad[i] * broad[i];
        }
    }
    if active_det.is_empty() {
        return (
            x.to_vec(),
            DeesserStats {
                threshold_db: 0.0,
                max_cut_db: 0.0,
                active_pct: 0.0,
            },
        );
    }
    let body_db = 10.0 * (body_pow_sum / active_det.len() as f64).max(EPS * EPS).log10();
    let peak_db = percentile(&active_det, cfg.auto_percentile);
    let slope = (1.0 - 1.0 / cfg.ratio).max(1e-6);
    let above = cfg.auto_target_db / slope;
    let threshold_db = (peak_db - above).max(body_db + cfg.auto_floor_db);

    // 3. Soft-knee gain computer + lookahead shift
    let half_knee = cfg.knee_db * 0.5;
    let mut req = vec![0.0; n];
    for i in 0..n {
        let over = level_db[i] - threshold_db;
        let r = if cfg.knee_db > 0.0 {
            if over <= -half_knee {
                0.0
            } else if over >= half_knee {
                over * slope
            } else {
                slope * (over + half_knee).powi(2) / (2.0 * cfg.knee_db)
            }
        } else {
            over.max(0.0) * slope
        };
        req[i] = r.min(cfg.max_reduction_db);
    }

    let look = ((cfg.lookahead_ms * sr / 1000.0).round() as usize).min(n.saturating_sub(1));
    if look > 0 {
        for i in 0..(n - look) {
            req[i] = req[i + look];
        }
        for v in &mut req[(n - look)..] {
            *v = 0.0;
        }
    }

    let reduction_db = smooth_envelope(&req, sr, cfg.attack_ms, cfg.release_ms);

    // 4. LR4 split at crossover_hz -> apply gain reduction to high band only
    let (lp, hp) = SosChain::linkwitz_riley4(cfg.crossover_hz, sr);
    let low = lp.process(x);
    let high = hp.process(x);

    let mut out = vec![0.0; n];
    let mut max_cut = 0.0f64;
    let mut active_cnt = 0usize;
    for i in 0..n {
        let r = reduction_db[i];
        if r > max_cut {
            max_cut = r;
        }
        if r > 0.5 {
            active_cnt += 1;
        }
        let g = 10.0f64.powf(-r / 20.0);
        out[i] = low[i] + high[i] * g;
    }

    (
        out,
        DeesserStats {
            threshold_db: (threshold_db * 10.0).round() / 10.0,
            max_cut_db: (max_cut * 10.0).round() / 10.0,
            active_pct: ((active_cnt as f64 / n as f64) * 1000.0).round() / 10.0,
        },
    )
}
