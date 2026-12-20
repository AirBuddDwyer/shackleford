//! Native Rust RVC v2/v1 voice conversion engine via ONNX Runtime CUDA + pure-Rust FAISS `.index`.
//!
//! Designed for 4 GB VRAM GPUs (GTX 1650): runs RMVPE -> HuBERT -> FAISS -> Voice `net_g`
//! sequentially, dropping each ONNX CUDA session before loading the next so peak VRAM stays
//! comfortably under 2 GiB on arbitrarily long songs.

pub mod dsp_helpers;
pub mod faiss;
pub mod rmvpe;

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use ndarray::{Array1, Array2, Array3};
use ort::execution_providers::CUDAExecutionProvider;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::TensorRef;
use serde::{Deserialize, Serialize};
use shackleford_audio::{StereoAudio, resample_stereo};
use shackleford_stem::runtime::init_ort_runtime;

use crate::dsp_helpers::{
    change_rms, crossfade_append, find_quiet_cuts_16k, gen_randn, highpass_48hz_16k, process_f0,
};
use crate::faiss::FaissIvfFlat;
use crate::rmvpe::{RmvpeExtractor, reflect_pad_1d};

/// Resolve default models directory (`$SHACKLEFORD_MODELS_DIR`, `./models/rvc`, or `~/Work/shackleford/models/rvc`).
pub fn default_rvc_models_dir() -> PathBuf {
    if let Ok(p) = std::env::var("SHACKLEFORD_MODELS_DIR") {
        let pb = PathBuf::from(p).join("rvc");
        if pb.is_dir() {
            return pb;
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        for anc in exe.ancestors().skip(1).take(4) {
            let cand = anc.join("models/rvc");
            if cand.is_dir() {
                return cand;
            }
        }
    }
    let cwd = PathBuf::from("models/rvc");
    if cwd.is_dir() {
        return cwd;
    }
    PathBuf::from(std::env::var("HOME").unwrap_or_default()).join("Work/shackleford/models/rvc")
}

fn default_rvc_dir() -> PathBuf {
    if let Ok(p) = std::env::var("RVC_DIR") {
        return PathBuf::from(p);
    }
    PathBuf::from(std::env::var("HOME").unwrap_or_default()).join("Work/RVC-WebUI")
}

fn default_export_script() -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        for anc in exe.ancestors().skip(1).take(4) {
            let cand = anc.join("tools/export_rvc.py");
            if cand.is_file() {
                return cand;
            }
        }
    }
    let cwd = PathBuf::from("tools/export_rvc.py");
    if cwd.is_file() {
        return cwd;
    }
    PathBuf::from(std::env::var("HOME").unwrap_or_default()).join("Work/shackleford/tools/export_rvc.py")
}

/// Voice metadata written alongside each exported `.onnx` voice model.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct VoiceMeta {
    pub name: String,
    pub onnx: String,
    pub version: String,
    pub f0: i32,
    pub tgt_sr: u32,
    pub feat_dim: usize,
    pub inter_channels: usize,
    #[serde(default)]
    pub source_pth: Option<String>,
}

/// Resolved voice model assets (ONNX + metadata + optional FAISS `.index`).
#[derive(Debug, Clone)]
pub struct ResolvedVoice {
    pub name: String,
    pub onnx_path: PathBuf,
    pub meta: VoiceMeta,
    pub index_path: Option<PathBuf>,
}

/// RVC conversion parameters (matching Hankify / RVC-WebUI conventions).
#[derive(Debug, Clone)]
pub struct RvcConfig {
    pub f0_up_key: i32,
    pub index_rate: f32,
    pub rms_mix_rate: f32,
    pub protect: f32,
    pub f0_center: Option<f32>,
    pub f0_floor: Option<f32>,
    /// Max segment length (seconds, including padding) for 4 GB VRAM safety.
    pub max_segment_sec: f64,
    /// Context padding (seconds) on each side of quiet-window cuts.
    pub split_pad_sec: f64,
    /// Equal-power crossfade duration (seconds) at each quiet-window cut.
    pub join_xfade_sec: f64,
    /// Directory containing `hubert_v2.onnx`, `hubert_v1.onnx`, `rmvpe.onnx`, `rmvpe_mel_basis_128x513.f32`, and `voices/`.
    pub models_dir: PathBuf,
    /// Force CPU execution (skip CUDA).
    pub force_cpu: bool,
    /// Random seed for external synthesizer noise tensor `rnd`.
    pub seed: u64,
}

impl Default for RvcConfig {
    fn default() -> Self {
        Self {
            f0_up_key: 0,
            index_rate: 0.80,
            rms_mix_rate: 0.25,
            protect: 0.33,
            f0_center: None,
            f0_floor: None,
            max_segment_sec: 40.0,
            split_pad_sec: 2.0,
            join_xfade_sec: 0.05,
            models_dir: default_rvc_models_dir(),
            force_cpu: false,
            seed: 1337,
        }
    }
}

/// Telemetry returned by `convert_vocal`.
#[derive(Debug, Clone, Serialize)]
pub struct RvcReport {
    pub voice: String,
    pub version: String,
    pub tgt_sr: u32,
    pub segments: usize,
    pub index_used: Option<String>,
    pub index_vectors: usize,
    pub rmvpe_secs: f64,
    pub hubert_secs: f64,
    pub faiss_secs: f64,
    pub synth_secs: f64,
    pub total_secs: f64,
    pub provider: String,
}

/// Resolve a voice by name, `.onnx` path, or `.pth` path, auto-exporting `.pth -> .onnx` once if needed.
pub fn resolve_voice(
    voice_arg: &str,
    models_dir: &Path,
    explicit_index: Option<&Path>,
) -> Result<ResolvedVoice> {
    let voices_dir = models_dir.join("voices");
    let raw_path = Path::new(voice_arg);

    let (onnx_path, meta_path, voice_stem) = if raw_path.extension().and_then(|e| e.to_str()) == Some("onnx") && raw_path.is_file() {
        let stem = raw_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("voice")
            .to_string();
        let meta = raw_path.with_extension("rvc.json");
        (raw_path.to_path_buf(), meta, stem)
    } else {
        // Strip optional `.pth` / `.onnx` suffix to get canonical voice stem
        let stem = if voice_arg.ends_with(".pth") {
            voice_arg.trim_end_matches(".pth")
        } else if voice_arg.ends_with(".onnx") {
            voice_arg.trim_end_matches(".onnx")
        } else {
            voice_arg
        };
        let stem_name = Path::new(stem)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(stem)
            .to_string();

        let cached_onnx = voices_dir.join(format!("{stem_name}.onnx"));
        let cached_meta = voices_dir.join(format!("{stem_name}.rvc.json"));

        if !cached_onnx.is_file() || !cached_meta.is_file() {
            // Locate `.pth` checkpoint to auto-export on first use
            let rvc_dir = default_rvc_dir();
            let pth_path = if raw_path.is_file() {
                raw_path.to_path_buf()
            } else {
                let cand = rvc_dir.join("assets/weights").join(format!("{stem_name}.pth"));
                if cand.is_file() {
                    cand
                } else {
                    bail!(
                        "voice '{voice_arg}' not found at {} or {}",
                        cached_onnx.display(),
                        cand.display()
                    );
                }
            };
            let py_bin = rvc_dir.join(".venv/bin/python");
            let py_cmd = if py_bin.is_file() {
                py_bin
            } else {
                PathBuf::from("python3")
            };
            let export_script = default_export_script();
            eprintln!(
                "shackleford-rvc: first-time ONNX export for '{}' ({}) ...",
                stem_name,
                pth_path.display()
            );
            let status = Command::new(&py_cmd)
                .arg(&export_script)
                .arg("--voice")
                .arg(&pth_path)
                .arg("--outdir")
                .arg(models_dir)
                .status()
                .with_context(|| format!("invoke {}", export_script.display()))?;
            if !status.success() {
                bail!("export_rvc.py failed for {}", pth_path.display());
            }
        }
        (cached_onnx, cached_meta, stem_name)
    };

    let meta_text = std::fs::read_to_string(&meta_path)
        .with_context(|| format!("read voice metadata: {}", meta_path.display()))?;
    let meta: VoiceMeta = serde_json::from_str(&meta_text)
        .with_context(|| format!("parse voice metadata: {}", meta_path.display()))?;

    // Resolve `.index`: explicit override -> exact `<name>.index` -> substring match in DEFAULT_INDICES_DIR
    let index_path = if let Some(explicit) = explicit_index {
        if !explicit.is_file() {
            bail!("explicit .index not found: {}", explicit.display());
        }
        Some(explicit.to_path_buf())
    } else {
        find_matching_index(&voice_stem)
    };

    Ok(ResolvedVoice {
        name: voice_stem,
        onnx_path,
        meta,
        index_path,
    })
}

/// Fast 16-byte header peek: returns true iff `path` is a valid non-empty FAISS `IwFl` index (`ntotal > 0`).
fn is_nonempty_faiss_index(path: &Path) -> bool {
    use std::io::Read;
    let Ok(mut f) = std::fs::File::open(path) else {
        return false;
    };
    let mut hdr = [0u8; 16];
    if f.read_exact(&mut hdr).is_err() {
        return false;
    }
    if &hdr[0..4] != b"IwFl" {
        return false;
    }
    let ntotal = i64::from_le_bytes(hdr[8..16].try_into().unwrap_or([0; 8]));
    ntotal > 0
}

fn find_matching_index(voice_stem: &str) -> Option<PathBuf> {
    let dir = default_rvc_dir().join("assets/indices");
    if !dir.is_dir() {
        return None;
    }
    // 1. Exact stem match wins if non-empty (matches rvc_stage.py::_nonempty_index)
    let exact = dir.join(format!("{voice_stem}.index"));
    if exact.is_file() && is_nonempty_faiss_index(&exact) {
        return Some(exact);
    }
    // 2. Case-insensitive substring fallback, skipping empty (ntotal=0) leftover indices
    let needle = voice_stem.to_lowercase();
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(rd) = std::fs::read_dir(dir) {
        for entry in rd.flatten() {
            let p = entry.path();
            if p.extension().and_then(|e| e.to_str()) != Some("index") {
                continue;
            }
            if let Some(fname) = p.file_stem().and_then(|s| s.to_str()) {
                if fname.to_lowercase().contains(&needle) && is_nonempty_faiss_index(&p) {
                    candidates.push(p);
                }
            }
        }
    }
    candidates.sort();
    candidates.into_iter().next()
}

fn build_ort_session(onnx_path: &Path, force_cpu: bool) -> Result<(Session, &'static str)> {
    init_ort_runtime(!force_cpu)?;

    let builder = Session::builder()
        .map_err(|e| anyhow::anyhow!("create ORT session builder: {e}"))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| anyhow::anyhow!("set ORT opt level: {e}"))?
        .with_memory_pattern(false)
        .map_err(|e| anyhow::anyhow!("disable ORT memory pattern: {e}"))?;

    if !force_cpu {
        let cuda_ep = CUDAExecutionProvider::default()
            .with_device_id(0)
            .with_conv_algorithm_search(ort::execution_providers::cuda::ConvAlgorithmSearch::Heuristic)
            .with_conv_max_workspace(false)
            .build();
        match builder.with_execution_providers([cuda_ep]) {
            Ok(mut b) => {
                let sess = b
                    .commit_from_file(onnx_path)
                    .map_err(|e| anyhow::anyhow!("load CUDA ONNX {}: {e}", onnx_path.display()))?;
                return Ok((sess, "CUDA"));
            }
            Err(e) => {
                eprintln!("shackleford-rvc: CUDA EP unavailable ({e}), falling back to CPU");
            }
        }
    }

    let sess = Session::builder()
        .map_err(|e| anyhow::anyhow!("create CPU session builder: {e}"))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| anyhow::anyhow!("set CPU opt level: {e}"))?
        .commit_from_file(onnx_path)
        .map_err(|e| anyhow::anyhow!("load CPU ONNX {}: {e}", onnx_path.display()))?;
    Ok((sess, "CPU"))
}

struct SegmentSlice {
    /// Padded 16 kHz filtered vocal audio (multiple of 160 samples preferred, length `>= 160`).
    audio_16k: Vec<f32>,
    /// Leading context padding in 16 kHz samples.
    pad_l_16k: usize,
    /// Trailing context padding in 16 kHz samples.
    pad_r_16k: usize,
    /// Number of 10 ms frames (`audio_16k.len() / 160`).
    p_len: usize,
}

/// Convert a vocal stem into the target RVC voice. Returns mono-duplicated `StereoAudio` at `voice.meta.tgt_sr`
/// (or resampled to `output_sr` if requested).
pub fn convert_vocal(
    vocal: &StereoAudio,
    voice: &ResolvedVoice,
    cfg: &RvcConfig,
    output_sr: Option<u32>,
) -> Result<(StereoAudio, RvcReport)> {
    let t_total = Instant::now();

    // 1. Mix to mono and resample to 16 kHz
    let audio_16k_raw = if vocal.sample_rate == 16000 {
        vocal.channels[0]
            .iter()
            .zip(&vocal.channels[1])
            .map(|(&l, &r)| 0.5 * (l + r))
            .collect::<Vec<f32>>()
    } else {
        let [l16, r16] = resample_stereo(&vocal.channels, vocal.sample_rate, 16000)?;
        l16.iter()
            .zip(&r16)
            .map(|(&l, &r)| 0.5 * (l + r))
            .collect::<Vec<f32>>()
    };

    // 2. 5th-order 48 Hz Butterworth high-pass `filtfilt` (exact match to pipeline.py)
    let audio_16k = highpass_48hz_16k(&audio_16k_raw);
    let total_16k = audio_16k.len();
    if total_16k < 320 {
        bail!("input vocal too short ({total_16k} samples @ 16 kHz)");
    }

    // 3. Plan quiet-window segments with reflected edge padding on EVERY segment (matches pipeline.py:331)
    let cuts = find_quiet_cuts_16k(&audio_16k, cfg.max_segment_sec, cfg.split_pad_sec);
    let mut bounds = Vec::with_capacity(cuts.len() + 2);
    bounds.push(0usize);
    bounds.extend_from_slice(&cuts);
    bounds.push(total_16k);

    let pad_16k = ((cfg.split_pad_sec * 16000.0).round() as usize / 160) * 160;
    let padded_all = reflect_pad_1d(&audio_16k, pad_16k, pad_16k);
    let num_segs = bounds.len() - 1;
    let mut segments: Vec<SegmentSlice> = Vec::with_capacity(num_segs);
    for i in 0..num_segs {
        let b0 = bounds[i];
        let b1 = bounds[i + 1];
        // In `padded_all`, original index `k` sits at `k + pad_16k`, so `[b0 - pad_16k .. b1 + pad_16k]`
        // maps directly to `[b0 .. b1 + 2 * pad_16k]`.
        let mut slice = padded_all[b0..b1 + 2 * pad_16k].to_vec();
        // Round up to exact 160-sample frame boundary so trailing samples aren't truncated
        let rem = slice.len() % 160;
        let extra_tail = if rem > 0 { 160 - rem } else { 0 };
        if extra_tail > 0 {
            slice.resize(slice.len() + extra_tail, 0.0);
        }
        let p_len = (slice.len() / 160).max(1);
        segments.push(SegmentSlice {
            audio_16k: slice,
            pad_l_16k: pad_16k,
            pad_r_16k: pad_16k + extra_tail,
            p_len,
        });
    }

    // 4. Stage A: RMVPE F0 extraction (load -> infer all segments -> DROP session to free VRAM!)
    let t_rmvpe = Instant::now();
    let mut seg_f0: Vec<(Vec<i64>, Vec<f32>)> = Vec::with_capacity(num_segs);
    if voice.meta.f0 == 1 {
        let rmvpe_onnx = cfg.models_dir.join("rmvpe.onnx");
        let mel_basis = cfg.models_dir.join("rmvpe_mel_basis_128x513.f32");
        let (sess, _prov) = build_ort_session(&rmvpe_onnx, cfg.force_cpu)?;
        let mut rmvpe = RmvpeExtractor::new(sess, &mel_basis)?;
        for seg in &segments {
            let mut raw_f0 = rmvpe.infer_f0(&seg.audio_16k, 0.03)?;
            if raw_f0.len() < seg.p_len {
                let last = *raw_f0.last().unwrap_or(&0.0);
                raw_f0.resize(seg.p_len, last);
            } else {
                raw_f0.truncate(seg.p_len);
            }
            seg_f0.push(process_f0(&raw_f0, cfg.f0_up_key, cfg.f0_center, cfg.f0_floor));
        }
        // `rmvpe` dropped here -> frees RMVPE CUDA VRAM before HuBERT loads!
    }
    let rmvpe_secs = t_rmvpe.elapsed().as_secs_f64();

    // 5. Stage B: HuBERT feature extraction (load -> infer all segments -> DROP session to free VRAM!)
    let t_hub = Instant::now();
    let feat_dim = voice.meta.feat_dim;
    let hubert_fname = if voice.meta.version == "v1" {
        "hubert_v1.onnx"
    } else {
        "hubert_v2.onnx"
    };
    let hubert_onnx = cfg.models_dir.join(hubert_fname);
    let mut seg_feats: Vec<(Vec<f32>, usize)> = Vec::with_capacity(num_segs);
    {
        let (mut hub_sess, _prov) = build_ort_session(&hubert_onnx, cfg.force_cpu)?;
        for seg in &segments {
            let audio_arr = Array2::from_shape_vec((1, seg.audio_16k.len()), seg.audio_16k.clone())
                .context("shape HuBERT audio")?;
            let audio_tensor = TensorRef::from_array_view(audio_arr.view())?;
            let outputs = hub_sess.run(ort::inputs!["audio" => audio_tensor])?;
            let (shape, data) = outputs[0].try_extract_tensor::<f32>()?;
            let t_hub_frames = shape[1] as usize;
            let d_out = shape[2] as usize;
            if d_out != feat_dim {
                bail!("HuBERT output dim {d_out} != voice feat_dim {feat_dim}");
            }
            seg_feats.push((data.to_vec(), t_hub_frames));
        }
        // `hub_sess` dropped here -> frees HuBERT CUDA VRAM before voice `net_g` loads!
    }
    let hubert_secs = t_hub.elapsed().as_secs_f64();

    // 6. Stage C: Pure-Rust FAISS `.index` kNN retrieval & blending on CPU (rayon parallel)
    let t_faiss = Instant::now();
    let mut index_used: Option<String> = None;
    let mut index_vectors = 0usize;
    let mut seg_feats_orig: Vec<Option<Vec<f32>>> = vec![None; num_segs];
    let use_protect = cfg.protect < 0.5 && voice.meta.f0 == 1;

    if cfg.index_rate > 0.0 {
        if let Some(ref idx_path) = voice.index_path {
            match FaissIvfFlat::load(idx_path) {
                Ok(idx) if idx.ntotal > 0 && idx.d == feat_dim => {
                    index_used = idx_path.file_name().and_then(|s| s.to_str()).map(|s| s.to_string());
                    index_vectors = idx.ntotal;
                    for (i, (feats, _)) in seg_feats.iter_mut().enumerate() {
                        if use_protect {
                            seg_feats_orig[i] = Some(feats.clone());
                        }
                        idx.blend_features(feats, cfg.index_rate, 8)?;
                    }
                }
                Ok(idx) => {
                    eprintln!(
                        "shackleford-rvc: skipping index {} (ntotal={}, d={}, expected d={feat_dim})",
                        idx_path.display(),
                        idx.ntotal,
                        idx.d
                    );
                }
                Err(e) => {
                    eprintln!("shackleford-rvc: warning: could not load index {}: {e}", idx_path.display());
                }
            }
        }
    }
    let faiss_secs = t_faiss.elapsed().as_secs_f64();

    // 7. Stage D: Voice `net_g` synthesis (load -> synthesize all segments -> DROP session!)
    let t_synth = Instant::now();
    let tgt_sr = voice.meta.tgt_sr;
    let inter_ch = voice.meta.inter_channels;
    let mut seg_audios: Vec<Vec<f32>> = Vec::with_capacity(num_segs);
    let provider: &'static str;
    {
        let (mut synth_sess, prov) = build_ort_session(&voice.onnx_path, cfg.force_cpu)?;
        provider = prov;

        for i in 0..num_segs {
            let p_len = segments[i].p_len;
            let (ref feats_20ms, t_hub) = seg_feats[i];

            // Nearest-2x upsample from 20 ms HuBERT frames to 10 ms `p_len` frames
            // + anti-drift last-frame repeat (prevents 10-20 ms per-segment drift on long songs)
            let mut phone = upsample_2x_and_fit(feats_20ms, t_hub, feat_dim, p_len);

            // Apply `protect` blend on unvoiced frames if enabled
            if use_protect {
                if let Some(ref orig_20ms) = seg_feats_orig[i] {
                    let phone0 = upsample_2x_and_fit(orig_20ms, t_hub, feat_dim, p_len);
                    let pitchf = &seg_f0[i].1;
                    for t in 0..p_len {
                        let w = if pitchf[t] < 1.0 { cfg.protect } else { 1.0 };
                        if w < 1.0 {
                            let inv = 1.0 - w;
                            let base = t * feat_dim;
                            for j in 0..feat_dim {
                                phone[base + j] = phone[base + j] * w + phone0[base + j] * inv;
                            }
                        }
                    }
                }
            }

            let phone_arr = Array3::from_shape_vec((1, p_len, feat_dim), phone)?;
            let lengths_arr = Array1::from_vec(vec![p_len as i64]);
            let sid_arr = Array1::from_vec(vec![0i64]);
            let rnd_vec = gen_randn(inter_ch * p_len, cfg.seed.wrapping_add(i as u64 * 1009));
            let rnd_arr = Array3::from_shape_vec((1, inter_ch, p_len), rnd_vec)?;

            let outputs = if voice.meta.f0 == 1 {
                let pitch_arr = Array2::from_shape_vec((1, p_len), seg_f0[i].0.clone())?;
                let pitchf_arr = Array2::from_shape_vec((1, p_len), seg_f0[i].1.clone())?;
                synth_sess.run(ort::inputs![
                    "phone" => TensorRef::from_array_view(phone_arr.view())?,
                    "phone_lengths" => TensorRef::from_array_view(lengths_arr.view())?,
                    "pitch" => TensorRef::from_array_view(pitch_arr.view())?,
                    "pitchf" => TensorRef::from_array_view(pitchf_arr.view())?,
                    "sid" => TensorRef::from_array_view(sid_arr.view())?,
                    "rnd" => TensorRef::from_array_view(rnd_arr.view())?,
                ])?
            } else {
                synth_sess.run(ort::inputs![
                    "phone" => TensorRef::from_array_view(phone_arr.view())?,
                    "phone_lengths" => TensorRef::from_array_view(lengths_arr.view())?,
                    "sid" => TensorRef::from_array_view(sid_arr.view())?,
                    "rnd" => TensorRef::from_array_view(rnd_arr.view())?,
                ])?
            };

            let (_, audio_out) = outputs[0].try_extract_tensor::<f32>()?;
            seg_audios.push(audio_out.to_vec());
        }
    }
    let synth_secs = t_synth.elapsed().as_secs_f64();

    // 8. Trim context padding and stitch segments with equal-power crossfade right at each quiet cut
    let half_xfade = ((cfg.join_xfade_sec * 0.5) * tgt_sr as f64).round() as usize;
    let ratio = tgt_sr as f64 / 16000.0;
    let mut stitched: Vec<f32> = Vec::new();

    for i in 0..num_segs {
        let raw = &seg_audios[i];
        let pad_l_tgt = (segments[i].pad_l_16k as f64 * ratio).round() as usize;
        let pad_r_tgt = (segments[i].pad_r_16k as f64 * ratio).round() as usize;
        let lo = if i > 0 {
            pad_l_tgt.saturating_sub(half_xfade)
        } else {
            pad_l_tgt
        };
        let hi = if i + 1 < num_segs {
            raw.len().saturating_sub(pad_r_tgt).saturating_add(half_xfade).min(raw.len())
        } else {
            raw.len().saturating_sub(pad_r_tgt)
        };
        let trimmed = if lo < hi { &raw[lo..hi] } else { &raw[..0] };
        if i == 0 {
            stitched.extend_from_slice(trimmed);
        } else {
            crossfade_append(&mut stitched, trimmed, 2 * half_xfade);
        }
    }

    // 9. RMS envelope matching (`change_rms`) + 0.99 peak safety limiter (exact match to pipeline.py)
    change_rms(&audio_16k, &mut stitched, tgt_sr, cfg.rms_mix_rate);
    let peak = stitched.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    if peak > 0.99 {
        let scale = 0.99 / peak;
        for s in stitched.iter_mut() {
            *s *= scale;
        }
    }

    // 10. Package as StereoAudio (dual-mono) at `output_sr` (or `tgt_sr`)
    let out_audio = if let Some(target_sr) = output_sr.filter(|&sr| sr != tgt_sr) {
        let [l, r] = resample_stereo(&[stitched.clone(), stitched], tgt_sr, target_sr)?;
        StereoAudio {
            channels: [l, r],
            sample_rate: target_sr,
        }
    } else {
        StereoAudio {
            channels: [stitched.clone(), stitched],
            sample_rate: tgt_sr,
        }
    };

    let report = RvcReport {
        voice: voice.name.clone(),
        version: voice.meta.version.clone(),
        tgt_sr,
        segments: num_segs,
        index_used,
        index_vectors,
        rmvpe_secs: (rmvpe_secs * 100.0).round() / 100.0,
        hubert_secs: (hubert_secs * 100.0).round() / 100.0,
        faiss_secs: (faiss_secs * 100.0).round() / 100.0,
        synth_secs: (synth_secs * 100.0).round() / 100.0,
        total_secs: (t_total.elapsed().as_secs_f64() * 100.0).round() / 100.0,
        provider: provider.to_string(),
    };

    Ok((out_audio, report))
}

/// Nearest-2x upsample `[t_hub, d]` -> `[p_len, d]`, repeating the last frame if 1-2 frames short.
fn upsample_2x_and_fit(src: &[f32], t_hub: usize, d: usize, p_len: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; p_len * d];
    if t_hub == 0 {
        return out;
    }
    let doubled = t_hub * 2;
    let copy_frames = p_len.min(doubled);
    for t in 0..copy_frames {
        let src_t = t / 2;
        out[t * d..(t + 1) * d].copy_from_slice(&src[src_t * d..(src_t + 1) * d]);
    }
    if p_len > doubled {
        let last = &src[(t_hub - 1) * d..t_hub * d];
        for t in doubled..p_len {
            out[t * d..(t + 1) * d].copy_from_slice(last);
        }
    }
    out
}
