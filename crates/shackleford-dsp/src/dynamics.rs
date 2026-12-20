//! Core vocal & bus dynamics:
//!   - Reference-guided soft artifact gate (silences RVC bleed hallucinations between phrases)
//!   - Soft-knee feed-forward compressors (mono & stereo-linked)
//!   - Dynamic presence EQ (2.5-4.5 kHz)
//!   - Parallel tanh saturation
//!   - Mid-only (M/S) instrumental ducking (1.5-4 kHz)

use crate::filters::{SosChain, moving_rms, percentile, smooth_envelope};

const EPS: f64 = 1e-12;

/// Reference-guided soft noise gate: smoothly attenuates `-atten_db` where BOTH the original
/// isolated vocal and the RVC vocal remain below `-floor_below_p95_db` for at least `hold_ms`.
pub fn reference_soft_gate(
    vox: &[f64],
    ref_vox: &[f64],
    sr: f64,
    floor_below_p95_db: f64,
    hold_ms: f64,
    atten_db: f64,
) -> (Vec<f64>, f64) {
    let n = vox.len();
    if n == 0 || ref_vox.is_empty() {
        return (vox.to_vec(), 0.0);
    }
    let hop = ((sr * 0.01).round() as usize).max(1);
    let win = hop * 2;
    let rv_rms = moving_rms(vox, win);
    let rf_rms = moving_rms(ref_vox, win);

    let nf = n / hop;
    if nf == 0 {
        return (vox.to_vec(), 0.0);
    }
    let mut v_db = vec![-120.0; nf];
    let mut r_db = vec![-120.0; nf];
    for f in 0..nf {
        let idx = f * hop;
        v_db[f] = 20.0 * rv_rms[idx].max(EPS).log10();
        r_db[f] = 20.0 * rf_rms[idx.min(rf_rms.len() - 1)].max(EPS).log10();
    }
    let v_th = percentile(&v_db, 95.0) - floor_below_p95_db;
    let r_th = percentile(&r_db, 95.0) - floor_below_p95_db;

    let hold_frames = ((hold_ms / 10.0).round() as usize).max(1);
    let mut silent = vec![false; nf];
    let mut run = 0usize;
    for f in 0..nf {
        if v_db[f] < v_th && r_db[f] < r_th {
            run += 1;
        } else {
            if run >= hold_frames {
                for k in (f - run)..f {
                    silent[k] = true;
                }
            }
            run = 0;
        }
    }
    if run >= hold_frames {
        for k in (nf - run)..nf {
            silent[k] = true;
        }
    }

    let target_cut: Vec<f64> = silent.iter().map(|&s| if s { atten_db } else { 0.0 }).collect();
    // Fast 15 ms open, gentle 60 ms close so phrase starts/breaths never clip
    let cut_env = smooth_envelope(&target_cut, 100.0, 60.0, 15.0);

    let mut out = vec![0.0; n];
    let mut gated_frames = 0usize;
    for &c in &cut_env {
        if c > 1.0 {
            gated_frames += 1;
        }
    }
    for i in 0..n {
        let fi = (i / hop).min(nf - 1);
        let g = 10.0f64.powf(-cut_env[fi] / 20.0);
        out[i] = vox[i] * g;
    }
    let gated_pct = ((gated_frames as f64 / nf as f64) * 1000.0).round() / 10.0;
    (out, gated_pct)
}

#[derive(Debug, Clone, Copy)]
pub struct CompConfig {
    pub threshold_db: f64,
    pub ratio: f64,
    pub attack_ms: f64,
    pub release_ms: f64,
    pub knee_db: f64,
}

fn compress_gain_curve(det: &[f64], sr: f64, cfg: CompConfig) -> Vec<f64> {
    let n = det.len();
    let att = (-1000.0 / (sr * cfg.attack_ms.max(0.1))).exp();
    let rel = (-1000.0 / (sr * cfg.release_ms.max(1.0))).exp();
    let slope = 1.0 - 1.0 / cfg.ratio.max(1.0);
    let half_knee = cfg.knee_db * 0.5;

    let mut gain = vec![1.0; n];
    let mut env_gr = 0.0f64;
    for i in 0..n {
        let lv_db = 20.0 * det[i].abs().max(EPS).log10();
        let over = lv_db - cfg.threshold_db;
        let gr_db = if cfg.knee_db > 0.0 {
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
        let coef = if gr_db > env_gr { att } else { rel };
        env_gr = coef * env_gr + (1.0 - coef) * gr_db;
        gain[i] = 10.0f64.powf(-env_gr / 20.0);
    }
    gain
}

pub fn compress_mono(x: &[f64], sr: f64, cfg: CompConfig) -> Vec<f64> {
    let rms_det = moving_rms(x, ((sr * 0.005).round() as usize).max(1));
    let g = compress_gain_curve(&rms_det, sr, cfg);
    x.iter().zip(&g).map(|(&s, &gv)| s * gv).collect()
}

pub fn compress_stereo(l: &[f64], r: &[f64], sr: f64, cfg: CompConfig) -> (Vec<f64>, Vec<f64>) {
    let n = l.len().min(r.len());
    let linked: Vec<f64> = (0..n).map(|i| l[i].abs().max(r[i].abs())).collect();
    let rms_det = moving_rms(&linked, ((sr * 0.008).round() as usize).max(1));
    let g = compress_gain_curve(&rms_det, sr, cfg);
    let ol: Vec<f64> = (0..n).map(|i| l[i] * g[i]).collect();
    let or: Vec<f64> = (0..n).map(|i| r[i] * g[i]).collect();
    (ol, or)
}

/// Reference-aware dynamic upper-mid harshness tamer (`1.2–2.5 kHz` honk + `2.5–5.0 kHz` shrillness).
///
/// Never touches `< 1 kHz` so warm/baritone voices keep full chest weight. Smoothly ducks only
/// genuinely harsh syllables (either spiking `> onset_db` above the vocal's own median, or exceeding
/// the original reference vocal's band-to-body ratio by `> ref_margin_db`), leaving normal lines raw.
pub fn dynamic_harshness_tamer(
    v: &[f64],
    ref_vox: Option<&[f64]>,
    sr: f64,
    max_cut_db: f64,
    onset_db: f64,
    ref_margin_db: f64,
) -> (Vec<f64>, f64, f64) {
    let n = v.len();
    let ctl = ((0.01 * sr).round() as usize).max(1);
    let nf = n / ctl;
    if nf == 0 || max_cut_db <= 0.0 {
        return (v.to_vec(), 0.0, 0.0);
    }

    let frame_rms_db = |sig: &[f64]| -> Vec<f64> {
        let m = sig.len().min(nf * ctl) / ctl;
        let mut out = vec![-120.0; nf];
        for f in 0..m {
            let s0 = f * ctl;
            let mut p = 0.0;
            for k in 0..ctl {
                let s = sig[s0 + k];
                p += s * s;
            }
            out[f] = 20.0 * ((p / ctl as f64).sqrt() + 1e-9).log10();
        }
        out
    };

    // Vocal body reference (150–1000 Hz) + two harsh upper-mid sub-bands
    let bp_body = SosChain::bandpass_4(150.0, 1000.0, sr);
    let bp_honk = SosChain::bandpass_4(1200.0, 2500.0, sr);
    let bp_bite = SosChain::bandpass_4(2500.0, 5000.0, sr);

    let v_body_sig = bp_body.filtfilt(v);
    let v_honk_sig = bp_honk.filtfilt(v);
    let v_bite_sig = bp_bite.filtfilt(v);

    let v_all_db = frame_rms_db(v);
    let v_body_db = frame_rms_db(&v_body_sig);
    let v_honk_db = frame_rms_db(&v_honk_sig);
    let v_bite_db = frame_rms_db(&v_bite_sig);

    let live_th_db = percentile(&v_all_db, 95.0) - 28.0;

    // Optional reference vocal band-to-body ratios (smoothed 80 ms so transient mismatches don't trigger)
    let ref_ratios = ref_vox.filter(|r| r.len() >= ctl * 4).map(|r| {
        let r_slice = &r[..r.len().min(n)];
        let rb = frame_rms_db(&bp_body.filtfilt(r_slice));
        let rh = frame_rms_db(&bp_honk.filtfilt(r_slice));
        let rbi = frame_rms_db(&bp_bite.filtfilt(r_slice));
        let ra = frame_rms_db(r_slice);
        let r_live_th = percentile(&ra, 95.0) - 28.0;
        let honk_r: Vec<f64> = (0..nf).map(|f| rh[f] - rb[f]).collect();
        let bite_r: Vec<f64> = (0..nf).map(|f| rbi[f] - rb[f]).collect();
        (
            smooth_envelope(&honk_r, 100.0, 40.0, 80.0),
            smooth_envelope(&bite_r, 100.0, 40.0, 80.0),
            ra,
            r_live_th,
        )
    });

    let compute_band_cut = |band_db: &[f64], ref_band: Option<&[f64]>| -> Vec<f64> {
        let ratio: Vec<f64> = (0..nf).map(|f| band_db[f] - v_body_db[f]).collect();
        let live_ratios: Vec<f64> = (0..nf)
            .filter_map(|f| if v_all_db[f] > live_th_db { Some(ratio[f]) } else { None })
            .collect();
        let med = if live_ratios.is_empty() {
            0.0
        } else {
            percentile(&live_ratios, 50.0)
        };
        let raw: Vec<f64> = (0..nf)
            .map(|f| {
                if v_all_db[f] <= live_th_db {
                    return 0.0;
                }
                let self_ex = (ratio[f] - med - onset_db).max(0.0);
                let ref_ex = match (ref_band, &ref_ratios) {
                    (Some(rb), Some((_, _, ra, r_th))) if ra[f] > *r_th => {
                        (ratio[f] - rb[f] - ref_margin_db).max(0.0)
                    }
                    _ => 0.0,
                };
                (self_ex.max(ref_ex) * 0.65).clamp(0.0, max_cut_db)
            })
            .collect();
        smooth_envelope(&raw, 100.0, 12.0, 120.0)
    };

    let cut_honk = compute_band_cut(&v_honk_db, ref_ratios.as_ref().map(|x| x.0.as_slice()));
    let cut_bite = compute_band_cut(&v_bite_db, ref_ratios.as_ref().map(|x| x.1.as_slice()));

    let mut out = vec![0.0; n];
    let mut max_c = 0.0f64;
    let mut active = 0usize;
    for f in 0..nf {
        let c = cut_honk[f].max(cut_bite[f]);
        if c > max_c {
            max_c = c;
        }
        if c > 0.5 {
            active += 1;
        }
    }
    for i in 0..n {
        let fi = (i / ctl).min(nf - 1);
        let gh = 10.0f64.powf(-cut_honk[fi] / 20.0);
        let gb = 10.0f64.powf(-cut_bite[fi] / 20.0);
        out[i] = v[i] + v_honk_sig[i] * (gh - 1.0) + v_bite_sig[i] * (gb - 1.0);
    }

    (
        out,
        (max_c * 100.0).round() / 100.0,
        ((active as f64 / nf as f64) * 1000.0).round() / 10.0,
    )
}

/// Legacy single-band dynamic presence EQ wrapper (kept for compatibility).
pub fn dynamic_presence_eq(v: &[f64], sr: f64, max_cut_db: f64) -> (Vec<f64>, f64, f64) {
    dynamic_harshness_tamer(v, None, sr, max_cut_db, 3.0, 99.0)
}

/// 25% parallel tanh saturation (adds warmth & density without audible distortion).
pub fn parallel_tanh_saturation(v: &[f64], mix: f64, drive: f64) -> Vec<f64> {
    let pk = v.iter().map(|x| x.abs()).fold(0.0f64, f64::max) + 1e-9;
    let norm = drive.tanh();
    v.iter()
        .map(|&s| (1.0 - mix) * s + mix * pk * (drive * s / pk).tanh() / norm)
        .collect()
}

/// M/S Mid-only dynamic pocket carving: ducks ONLY the Mid channel's 1.5–4 kHz band while vocal sings,
/// leaving panned Side guitars/synths completely untouched!
pub fn duck_instrumental_mid_only(
    inst_l: &[f64],
    inst_r: &[f64],
    vox: &[f64],
    sr: f64,
    duck_db: f64,
) -> (Vec<f64>, Vec<f64>) {
    let n = inst_l.len().min(inst_r.len()).min(vox.len());
    if duck_db <= 0.0 || n == 0 {
        return (inst_l[..n].to_vec(), inst_r[..n].to_vec());
    }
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
        .map(|&d| ((d - (p95 - 25.0)) / 12.0).clamp(0.0, 1.0))
        .collect();
    let act = smooth_envelope(&act_raw, 100.0, 15.0, 250.0);

    // Encode L/R -> Mid/Side
    let mut mid = vec![0.0; n];
    let mut side = vec![0.0; n];
    for i in 0..n {
        mid[i] = 0.5 * (inst_l[i] + inst_r[i]);
        side[i] = 0.5 * (inst_l[i] - inst_r[i]);
    }

    // Band-split Mid at 1.5–4 kHz (zero-phase so dry+wet sum cleanly) and duck ONLY Mid!
    let bp = SosChain::bandpass_4(1500.0, 4000.0, sr);
    let mid_band = bp.filtfilt(&mid);

    let mut out_l = vec![0.0; n];
    let mut out_r = vec![0.0; n];
    for i in 0..n {
        let fi = (i / ctl).min(nf - 1);
        let g = 10.0f64.powf(-duck_db * act[fi] / 20.0);
        let m_ducked = mid[i] + mid_band[i] * (g - 1.0);
        out_l[i] = m_ducked + side[i];
        out_r[i] = m_ducked - side[i];
    }
    (out_l, out_r)
}
