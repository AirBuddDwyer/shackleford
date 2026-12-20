//! shackleford-dsp — Upgraded pure-Rust in-memory vocal mixing & mastering chain.
//!
//! Replaces `combine_stage.py`, Waves Vocal Rider (Wine/yabridge), `rvc-deesser`, `tonal_match.py`,
//! and all temporary WAV/ffmpeg passes with a single ~1-second in-memory `f64` DSP pass.

pub mod deesser;
pub mod dynamics;
pub mod filters;
pub mod master;
pub mod rider;
pub mod space;

use std::time::Instant;

use anyhow::Result;
use serde::Serialize;
use shackleford_audio::StereoAudio;

use crate::deesser::{DeesserConfig, DeesserStats, deess_mono};
use crate::dynamics::{
    CompConfig, compress_mono, compress_stereo, duck_instrumental_mid_only, dynamic_harshness_tamer,
    parallel_tanh_saturation, reference_soft_gate,
};
use crate::filters::{Biquad, SosChain, moving_rms, percentile};
use crate::master::{integrated_lufs, true_peak_limit, vocal_spectral_match};
use crate::rider::{RiderConfig, RiderStats, ride_vocal};
use crate::space::{build_space_bus, estimate_vocal_space};

const BACKING_LOWPASS_HZ: f64 = 14500.0;

/// Genre / voice mixing preset for `MixConfig`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum MixPreset {
    /// Balanced default: keeps voice timbre natural, dynamic harsh-only taming, moderate space.
    Natural,
    /// Dry & upfront for R&B / hip-hop and warm baritones (+1.0 dB vocal, ~3% space, warm low-mids).
    Rnb,
    /// Lush adaptive reverb/delay space and smooth vocal polish for pop / ballads / rock.
    Pop,
    /// Extra upper-mid harshness control + vocal spectral match for shrill/nasal cartoon voices.
    Cartoon,
}

#[derive(Debug, Clone)]
pub struct MixConfig {
    /// Trim (dB) on top of automatic 300 Hz–3 kHz vocal-to-reference level match.
    pub vocal_gain_db: f64,
    /// Plate reverb send % (`None` = auto-estimate from original vocal stem).
    pub space_pct: Option<f64>,
    /// Target master loudness LUFS (`None` = match original song clamped to [-13.5, -10.0] LUFS, else -11.0).
    pub target_lufs: Option<f64>,
    /// Mid-only instrumental 1.5–4 kHz ducking depth (dB).
    pub duck_db: f64,
    /// Enable offline lookahead music-sidechained Vocal Rider.
    pub vocal_rider: bool,
    /// Enable static vocal-bus spectral match (off by default so deep voices keep natural timbre).
    pub vocal_spectral_match: bool,
    /// Enable reference-guided soft artifact gate.
    pub soft_gate: bool,
    /// Optional Waves-parity mode: disable music sidechain on Vocal Rider.
    pub rider_no_sidechain: bool,
    /// Corrective 280 Hz low-mid cut depth in dB (negative value, e.g. -1.0 dB).
    pub mud_cut_db: f64,
    /// Max cut (dB) for dynamic upper-mid harshness tamer (`1.2–5 kHz`, harsh moments only).
    pub harsh_max_cut_db: f64,
    /// Self-spike onset (dB above vocal's own median) for dynamic harshness tamer.
    pub harsh_onset_db: f64,
    /// Excess (dB above original vocal's ratio) before reference-triggered harshness taming engages.
    pub harsh_ref_margin_db: f64,
}

impl MixConfig {
    pub fn from_preset(preset: MixPreset) -> Self {
        match preset {
            MixPreset::Natural => Self {
                vocal_gain_db: 0.0,
                space_pct: None,
                target_lufs: None,
                duck_db: 1.5,
                vocal_rider: true,
                vocal_spectral_match: false,
                soft_gate: true,
                rider_no_sidechain: false,
                mud_cut_db: -1.0,
                harsh_max_cut_db: 4.5,
                harsh_onset_db: 3.0,
                harsh_ref_margin_db: 4.5,
            },
            MixPreset::Rnb => Self {
                vocal_gain_db: 1.0,
                space_pct: Some(3.0),
                target_lufs: None,
                duck_db: 1.5,
                vocal_rider: true,
                vocal_spectral_match: false,
                soft_gate: true,
                rider_no_sidechain: false,
                mud_cut_db: -0.5,
                harsh_max_cut_db: 4.0,
                harsh_onset_db: 3.2,
                harsh_ref_margin_db: 5.0,
            },
            MixPreset::Pop => Self {
                vocal_gain_db: 0.0,
                space_pct: None,
                target_lufs: None,
                duck_db: 1.8,
                vocal_rider: true,
                vocal_spectral_match: false,
                soft_gate: true,
                rider_no_sidechain: false,
                mud_cut_db: -1.5,
                harsh_max_cut_db: 4.5,
                harsh_onset_db: 2.8,
                harsh_ref_margin_db: 4.0,
            },
            MixPreset::Cartoon => Self {
                vocal_gain_db: 0.0,
                space_pct: None,
                target_lufs: None,
                duck_db: 1.5,
                vocal_rider: true,
                vocal_spectral_match: true,
                soft_gate: true,
                rider_no_sidechain: false,
                mud_cut_db: -1.5,
                harsh_max_cut_db: 6.0,
                harsh_onset_db: 2.5,
                harsh_ref_margin_db: 3.0,
            },
        }
    }
}

impl Default for MixConfig {
    fn default() -> Self {
        Self::from_preset(MixPreset::Natural)
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct MixReport {
    pub elapsed_secs: f64,
    pub gated_pct: f64,
    pub deesser: DeesserStats,
    pub rider: Option<RiderStats>,
    pub dyn_eq_max_cut_db: f64,
    pub dyn_eq_active_pct: f64,
    pub vocal_spectral_match: String,
    pub vocal_level_db: f64,
    pub space_pct: f64,
    pub plate_decay: f64,
    pub tempo_bpm: f64,
    pub target_lufs: f64,
    pub master_lufs: f64,
    pub limiter_max_gr_db: f64,
}

fn to_mono_f64(a: &StereoAudio) -> Vec<f64> {
    a.channels[0]
        .iter()
        .zip(&a.channels[1])
        .map(|(&l, &r)| 0.5 * (l as f64 + r as f64))
        .collect()
}

fn band_active_rms(x: &[f64], sr: f64, mask: &[bool]) -> f64 {
    let bp = SosChain::bandpass_4(300.0, 3000.0, sr);
    let b = bp.filtfilt(x);
    let n = b.len().min(mask.len());
    let mut sum = 0.0;
    let mut cnt = 0usize;
    for i in 0..n {
        if mask[i] {
            sum += b[i] * b[i];
            cnt += 1;
        }
    }
    (sum / cnt.max(1) as f64).sqrt()
}

fn active_mask(x: &[f64], sr: f64, floor_db: f64) -> Vec<bool> {
    let rms = moving_rms(x, ((0.04 * sr).round() as usize).max(1));
    let db: Vec<f64> = rms.iter().map(|&v| 20.0 * (v + 1e-9).log10()).collect();
    let th = percentile(&db, 95.0) - floor_db;
    db.iter().map(|&d| d > th).collect()
}

/// Run the full upgraded pure-Rust mixing & mastering pipeline in memory.
pub fn mix_track(
    vocals: &StereoAudio,
    instrumental: &StereoAudio,
    reference_vocals: Option<&StereoAudio>,
    backing_vocals: Option<&StereoAudio>,
    original_song: Option<&StereoAudio>,
    cfg: &MixConfig,
) -> Result<(StereoAudio, MixReport)> {
    mix_track_with_backing_ref(
        vocals,
        instrumental,
        reference_vocals,
        backing_vocals,
        None,
        original_song,
        cfg,
    )
}

/// Same as `mix_track`, with optional `backing_reference` (original un-converted backing stem)
/// used to soft-gate and band-level-match an RVC-converted backing track.
pub fn mix_track_with_backing_ref(
    vocals: &StereoAudio,
    instrumental: &StereoAudio,
    reference_vocals: Option<&StereoAudio>,
    backing_vocals: Option<&StereoAudio>,
    backing_reference: Option<&StereoAudio>,
    original_song: Option<&StereoAudio>,
    cfg: &MixConfig,
) -> Result<(StereoAudio, MixReport)> {
    let t0 = Instant::now();
    let sr = instrumental.sample_rate as f64;
    let n = instrumental.len().min(vocals.len());

    let mut v = to_mono_f64(vocals);
    v.truncate(n);
    let inst_l: Vec<f64> = instrumental.channels[0][..n].iter().map(|&s| s as f64).collect();
    let inst_r: Vec<f64> = instrumental.channels[1][..n].iter().map(|&s| s as f64).collect();
    let inst_mono: Vec<f64> = (0..n).map(|i| 0.5 * (inst_l[i] + inst_r[i])).collect();

    let ref_mono = reference_vocals.map(|rv| {
        let mut m = to_mono_f64(rv);
        m.truncate(n);
        m
    });

    // 1. Reference-guided soft gate (kills RVC dead-air bleed hallucinations before gain/compression)
    let gated_pct = if cfg.soft_gate {
        if let Some(ref rm) = ref_mono {
            let (vg, pct) = reference_soft_gate(&v, rm, sr, 40.0, 180.0, 14.0);
            v = vg;
            pct
        } else {
            0.0
        }
    } else {
        0.0
    };

    // 2. Clip gain: active singing RMS -> -20 dBFS
    let mask_v = active_mask(&v, sr, 40.0);
    let mut act_pow = 0.0;
    let mut act_cnt = 0usize;
    for i in 0..n {
        if mask_v[i] {
            act_pow += v[i] * v[i];
            act_cnt += 1;
        }
    }
    let cur_rms = (act_pow / act_cnt.max(1) as f64).sqrt().max(1e-9);
    let clip_gain = 10.0f64.powf(-20.0 / 20.0) / cur_rms;
    for s in &mut v {
        *s *= clip_gain;
    }

    // 3. Corrective EQ (80 Hz 2-pole HPF + gentle 280 Hz Q=1.0 mud cleanup)
    let corr_eq = SosChain::new(vec![
        Biquad::highpass(80.0, 0.7071, sr),
        Biquad::peaking(280.0, 1.0, cfg.mud_cut_db, sr),
    ]);
    v = corr_eq.process(&v);

    // 4. Built-in LR4 split-band de-esser (5 kHz split, 4-10 kHz detector)
    let (v_de, deesser_stats) = deess_mono(&v, sr, &DeesserConfig::default());
    v = v_de;

    // 5. Offline Lookahead Vocal Rider (with instrumental mid-band sidechain)
    let rider_stats = if cfg.vocal_rider {
        let mut rcfg = RiderConfig::default();
        if cfg.rider_no_sidechain {
            rcfg.music_sensitivity = 0.0;
        }
        let sidechain = if cfg.rider_no_sidechain { None } else { Some(inst_mono.as_slice()) };
        let (v_rid, _curve, stats) = ride_vocal(&v, sidechain, sr, &rcfg);
        v = v_rid;
        Some(stats)
    } else {
        None
    };

    // 6. Dual gentle serial soft-knee compressors (body leveling + peak catch, preserving verse-to-chorus dynamics)
    v = compress_mono(
        &v,
        sr,
        CompConfig {
            threshold_db: -19.0,
            ratio: 2.2,
            attack_ms: 20.0,
            release_ms: 100.0,
            knee_db: 6.0,
        },
    );
    v = compress_mono(
        &v,
        sr,
        CompConfig {
            threshold_db: -14.0,
            ratio: 2.0,
            attack_ms: 8.0,
            release_ms: 60.0,
            knee_db: 3.0,
        },
    );

    // 7. Dynamic upper-mid harshness tamer (1.2–5 kHz, harsh moments only — never touches < 1 kHz warmth!)
    let (v_dyneq, dyn_eq_max_cut_db, dyn_eq_active_pct) = dynamic_harshness_tamer(
        &v,
        ref_mono.as_deref(),
        sr,
        cfg.harsh_max_cut_db,
        cfg.harsh_onset_db,
        cfg.harsh_ref_margin_db,
    );
    v = v_dyneq;

    // 8. Gentle vocal-bus spectral match to original lead (120 Hz-4.5 kHz, NO HF grit boost!)
    let spectral_report = if cfg.vocal_spectral_match {
        if let Some(ref rm) = ref_mono {
            let (vm, rep) = vocal_spectral_match(&v, rm, sr, 2.5, 2.5, 3500.0);
            v = vm;
            rep
        } else {
            "no reference".into()
        }
    } else {
        "off".into()
    };

    // 9. Parallel tanh saturation (25%)
    v = parallel_tanh_saturation(&v, 0.25, 1.2);

    // 10. Band level match (300 Hz-3 kHz) to original lead + user trim
    let vocal_level_db = if let Some(ref rm) = ref_mono {
        let mr = active_mask(rm, sr, 40.0);
        let mv = active_mask(&v, sr, 40.0);
        let ref_b = band_active_rms(rm, sr, &mr);
        let vox_b = band_active_rms(&v, sr, &mv).max(1e-9);
        let g_db = 20.0 * (ref_b / vox_b).log10() + cfg.vocal_gain_db;
        let lin = 10.0f64.powf(g_db / 20.0);
        for s in &mut v {
            *s *= lin;
        }
        (g_db * 100.0).round() / 100.0
    } else {
        let lin = 10.0f64.powf(cfg.vocal_gain_db / 20.0);
        for s in &mut v {
            *s *= lin;
        }
        cfg.vocal_gain_db
    };

    // 11. Adaptive vocal space (Dattorro plate + BPM-synced delay, ducked -2.5 dB while singing)
    let (auto_space, plate_decay) = if let Some(rv) = reference_vocals {
        let rl: Vec<f64> = rv.channels[0][..n.min(rv.len())].iter().map(|&s| s as f64).collect();
        let rr: Vec<f64> = rv.channels[1][..n.min(rv.len())].iter().map(|&s| s as f64).collect();
        estimate_vocal_space(&rl, &rr, sr)
    } else {
        (8.0, 0.58)
    };
    let space_pct = cfg.space_pct.unwrap_or(auto_space);
    let (wet_l, wet_r, tempo_bpm) = build_space_bus(&v, &inst_mono, sr, space_pct, plate_decay, 2.5);

    // 12. Mid-only M/S instrumental pocket carving (1.5-4 kHz)
    let (mut mix_l, mut mix_r) = duck_instrumental_mid_only(&inst_l, &inst_r, &v, sr, cfg.duck_db);

    // 13. Sum lead vocal + stereo space + optional LPF'd backing vocals
    for i in 0..n {
        mix_l[i] += v[i] + wet_l[i];
        mix_r[i] += v[i] + wet_r[i];
    }
    if let Some(bk) = backing_vocals {
        let kn = n.min(bk.len());
        let mut bl: Vec<f64> = bk.channels[0][..kn].iter().map(|&s| s as f64).collect();
        let mut br: Vec<f64> = bk.channels[1][..kn].iter().map(|&s| s as f64).collect();
        if let Some(bref) = backing_reference {
            // RVC-converted backing vocals: HPF + soft-gate dead air + band-level-match to original backing
            let br_l: Vec<f64> = bref.channels[0][..kn.min(bref.len())].iter().map(|&s| s as f64).collect();
            let br_r: Vec<f64> = bref.channels[1][..kn.min(bref.len())].iter().map(|&s| s as f64).collect();
            let hpf = SosChain::new(vec![Biquad::highpass(90.0, 0.7071, sr)]);
            bl = hpf.process(&bl);
            br = hpf.process(&br);
            if cfg.soft_gate {
                let (gl, _) = reference_soft_gate(&bl, &br_l, sr, 38.0, 160.0, 16.0);
                let (gr, _) = reference_soft_gate(&br, &br_r, sr, 38.0, 160.0, 16.0);
                bl = gl;
                br = gr;
            }
            let match_ch = |cur: &mut [f64], rf: &[f64]| {
                let mr = active_mask(rf, sr, 40.0);
                let mc = active_mask(cur, sr, 40.0);
                let ref_b = band_active_rms(rf, sr, &mr);
                let cur_b = band_active_rms(cur, sr, &mc).max(1e-9);
                let gain = (ref_b / cur_b).clamp(0.15, 6.0);
                for s in cur.iter_mut() {
                    *s *= gain;
                }
            };
            match_ch(&mut bl, &br_l);
            match_ch(&mut br, &br_r);
        } else if sr > BACKING_LOWPASS_HZ * 2.05 {
            // Raw UVR backing stem: 14.5 kHz LPF to remove separation fizz
            let lpf = SosChain::butter4_lowpass(BACKING_LOWPASS_HZ, sr);
            bl = lpf.filtfilt(&bl);
            br = lpf.filtfilt(&br);
        }
        for i in 0..kn {
            mix_l[i] += bl[i];
            mix_r[i] += br[i];
        }
    }

    // 14. Mix bus: normalize to -18 LUFS -> gentle 1.5:1 peak glue compressor (leaves verses/bridges untouched)
    let pre_lufs = integrated_lufs(&mix_l, &mix_r, instrumental.sample_rate)?;
    let pre_gain = 10.0f64.powf((-18.0 - pre_lufs) / 20.0);
    for i in 0..n {
        mix_l[i] *= pre_gain;
        mix_r[i] *= pre_gain;
    }
    let (bus_l, bus_r) = compress_stereo(
        &mix_l,
        &mix_r,
        sr,
        CompConfig {
            threshold_db: -13.5,
            ratio: 1.5,
            attack_ms: 30.0,
            release_ms: 200.0,
            knee_db: 6.0,
        },
    );

    // 15. Target loudness: match original song (clamped [-13.5, -10.0] LUFS) or explicit --target-lufs
    let target_lufs = if let Some(t) = cfg.target_lufs {
        t
    } else if let Some(orig) = original_song {
        let ol: Vec<f64> = orig.channels[0].iter().map(|&s| s as f64).collect();
        let or: Vec<f64> = orig.channels[1].iter().map(|&s| s as f64).collect();
        integrated_lufs(&ol, &or, orig.sample_rate)
            .unwrap_or(-11.0)
            .clamp(-13.5, -10.0)
    } else {
        -11.0
    };

    // 16. Two-pass gain + 4x oversampled true-peak lookahead limiter (-1.0 dBTP)
    let bus_lufs = integrated_lufs(&bus_l, &bus_r, instrumental.sample_rate)?;
    let mut up_db = target_lufs - bus_lufs;
    let mut fin_l = Vec::new();
    let mut fin_r = Vec::new();
    let mut master_lufs = target_lufs;
    let mut max_gr = 0.0;

    for _ in 0..2 {
        let lin = 10.0f64.powf(up_db / 20.0);
        let scaled_l: Vec<f64> = bus_l.iter().map(|&s| s * lin).collect();
        let scaled_r: Vec<f64> = bus_r.iter().map(|&s| s * lin).collect();
        let (ll, rr, gr) = true_peak_limit(&scaled_l, &scaled_r, sr, -1.0, 5.0, 80.0);
        master_lufs = integrated_lufs(&ll, &rr, instrumental.sample_rate)?;
        up_db += target_lufs - master_lufs;
        fin_l = ll;
        fin_r = rr;
        max_gr = gr;
    }

    let out = StereoAudio {
        channels: [
            fin_l.into_iter().map(|s| s as f32).collect(),
            fin_r.into_iter().map(|s| s as f32).collect(),
        ],
        sample_rate: instrumental.sample_rate,
    };

    let report = MixReport {
        elapsed_secs: (t0.elapsed().as_secs_f64() * 100.0).round() / 100.0,
        gated_pct,
        deesser: deesser_stats,
        rider: rider_stats,
        dyn_eq_max_cut_db,
        dyn_eq_active_pct,
        vocal_spectral_match: spectral_report,
        vocal_level_db,
        space_pct,
        plate_decay,
        tempo_bpm,
        target_lufs: (target_lufs * 100.0).round() / 100.0,
        master_lufs: (master_lufs * 100.0).round() / 100.0,
        limiter_max_gr_db: max_gr,
    };

    Ok((out, report))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn rider_reduces_phrase_variance() {
        let sr = 44100.0;
        let n = (sr * 4.0) as usize;
        // 2s quiet sine (-26 dB) then 2s loud sine (-14 dB)
        let mut x = vec![0.0; n];
        for i in 0..n {
            let amp = if i < n / 2 { 0.05 } else { 0.25 };
            x[i] = amp * (2.0 * PI * 600.0 * i as f64 / sr).sin();
        }
        let (_, _, st) = ride_vocal(&x, None, sr, &RiderConfig::default());
        assert!(
            st.std_after_db < st.std_before_db * 0.7,
            "rider should reduce vocal level spread: before={} after={}",
            st.std_before_db,
            st.std_after_db
        );
    }

    #[test]
    fn limiter_enforces_true_peak_ceiling() {
        let sr = 44100.0;
        let n = 44100;
        let l: Vec<f64> = (0..n).map(|i| 2.0 * (2.0 * PI * 440.0 * i as f64 / sr).sin()).collect();
        let r = l.clone();
        let (ol, or, gr) = true_peak_limit(&l, &r, sr, -1.0, 5.0, 80.0);
        let ceil = 10.0f64.powf(-1.0 / 20.0) + 1e-6;
        let max_p = ol.iter().chain(&or).map(|v| v.abs()).fold(0.0, f64::max);
        assert!(max_p <= ceil, "peak {max_p} exceeded ceiling {ceil}");
        assert!(gr > 4.0, "expected >4 dB gain reduction, got {gr}");
    }

    #[test]
    fn harshness_tamer_spares_warm_body_and_cuts_harsh_spikes() {
        let sr = 44100.0;
        let n = (sr * 3.0) as usize;
        // 3s steady warm 350 Hz body + harsh 2 kHz burst ONLY during middle second (1s..2s)
        let mut x = vec![0.0; n];
        for i in 0..n {
            let t = i as f64 / sr;
            let body = 0.25 * (2.0 * PI * 350.0 * t).sin();
            let harsh = if t >= 1.0 && t < 2.0 {
                0.35 * (2.0 * PI * 2000.0 * t).sin()
            } else {
                0.02 * (2.0 * PI * 2000.0 * t).sin()
            };
            x[i] = body + harsh;
        }
        let (out, max_cut, active_pct) = dynamic_harshness_tamer(&x, None, sr, 5.0, 3.0, 99.0);
        // Should engage during the harsh middle second (~30-40%), NOT the warm first/last seconds!
        assert!(max_cut > 2.0, "expected >2 dB cut on harsh burst, got {max_cut}");
        assert!(active_pct > 20.0 && active_pct < 55.0, "unexpected active_pct: {active_pct}");
        // Warm first second (0.2s..0.8s) must be virtually untouched
        let s0 = (0.2 * sr) as usize;
        let s1 = (0.8 * sr) as usize;
        let warm_diff: f64 = (s0..s1).map(|i| (out[i] - x[i]).abs()).fold(0.0, f64::max);
        assert!(warm_diff < 0.01, "warm section altered by {warm_diff}");
    }
}
