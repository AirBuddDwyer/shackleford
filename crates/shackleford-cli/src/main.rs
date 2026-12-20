mod vault;

use std::io::{self, Write};
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use shackleford_audio::{StereoAudio, decode_stereo, fingerprint_audio, sha256_file, write_flac, write_wav_f32, write_wav_i16};
use shackleford_dsp::{MixConfig, MixPreset, master::write_mp3_320, mix_track, mix_track_with_backing_ref, rider::{RiderConfig, ride_vocal}};
use shackleford_rvc::{RvcConfig, convert_vocal, default_rvc_models_dir, resolve_voice};
use shackleford_stem::Stemmer;

fn default_stem_model_toml() -> PathBuf {
    if let Ok(p) = std::env::var("SHACKLEFORD_STEM_MODEL") {
        return PathBuf::from(p);
    }
    if let Ok(exe) = std::env::current_exe() {
        for anc in exe.ancestors().skip(1).take(4) {
            let cand = anc.join("models/mdx23c_instvoc_hq2.toml");
            if cand.is_file() {
                return cand;
            }
        }
    }
    let cwd = PathBuf::from("models/mdx23c_instvoc_hq2.toml");
    if cwd.is_file() {
        return cwd;
    }
    PathBuf::from(std::env::var("HOME").unwrap_or_default())
        .join("Work/shackleford/models/mdx23c_instvoc_hq2.toml")
}

fn default_karaoke_model_toml() -> PathBuf {
    if let Ok(p) = std::env::var("SHACKLEFORD_KARAOKE_MODEL") {
        return PathBuf::from(p);
    }
    if let Ok(exe) = std::env::current_exe() {
        for anc in exe.ancestors().skip(1).take(4) {
            let cand = anc.join("models/uvr_mdxnet_kara_2.toml");
            if cand.is_file() {
                return cand;
            }
        }
    }
    let cwd = PathBuf::from("models/uvr_mdxnet_kara_2.toml");
    if cwd.is_file() {
        return cwd;
    }
    PathBuf::from(std::env::var("HOME").unwrap_or_default())
        .join("Work/shackleford/models/uvr_mdxnet_kara_2.toml")
}

#[derive(Parser)]
#[command(name = "shackleford", about = "Rusty Shackleford — native Rust GPU stemmer, RVC engine, pure-Rust DSP mixer & Strickland vault client")]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Clone, Copy, ValueEnum)]
enum OutFormat {
    Flac,
    Wav16,
    Wav32,
}

#[derive(Clone, Copy, ValueEnum)]
enum CliPreset {
    /// Balanced default: keeps voice timbre natural, dynamic harsh-only taming
    Natural,
    /// Dry & upfront for R&B / hip-hop and baritones (+1 dB vocal, ~3% space)
    #[value(alias = "hiphop")]
    Rnb,
    /// Lush adaptive reverb/delay for pop / ballads / rock
    Pop,
    /// Extra upper-mid harshness taming + vocal spectral match for shrill cartoon voices
    Cartoon,
}

impl From<CliPreset> for MixPreset {
    fn from(p: CliPreset) -> Self {
        match p {
            CliPreset::Natural => MixPreset::Natural,
            CliPreset::Rnb => MixPreset::Rnb,
            CliPreset::Pop => MixPreset::Pop,
            CliPreset::Cartoon => MixPreset::Cartoon,
        }
    }
}

#[derive(Subcommand)]
enum VaultCmd {
    /// Show Strickland vault health, track count, storage usage, and recent cached songs
    Status {
        #[arg(long, env = "STRICKLAND_VAULT", default_value = vault::DEFAULT_VAULT_URL)]
        vault: String,
    },
    /// Check if an audio file is cached in Strickland (SHA-256 + optional perceptual fingerprint)
    Lookup {
        input: PathBuf,
        #[arg(long, env = "STRICKLAND_VAULT", default_value = vault::DEFAULT_VAULT_URL)]
        vault: String,
        /// Also decode audio to match across different formats (MP3/FLAC/WAV) via perceptual fingerprint
        #[arg(long)]
        fingerprint: bool,
    },
    /// Seed existing UVR5 intermediates WAVs into Strickland as deduplicated lossless FLACs
    Seed {
        /// Directory of legacy intermediates (e.g. /mnt/music/processed/intermediates)
        #[arg(default_value = "/mnt/music/processed/intermediates")]
        dir: PathBuf,
        /// Max unique tracks to upload in this run
        #[arg(long, default_value_t = 10)]
        limit: usize,
        #[arg(long, env = "STRICKLAND_VAULT", default_value = vault::DEFAULT_VAULT_URL)]
        vault: String,
    },
}

#[derive(Subcommand)]
enum Command {
    /// Separate an audio track into stems (checks Strickland network vault first if configured)
    Stem {
        /// Input audio file (MP3, FLAC, WAV, M4A, OGG)
        input: PathBuf,

        /// Output directory for separated stems
        #[arg(short, long, default_value = ".")]
        outdir: PathBuf,

        /// Model manifest TOML path (default: auto-resolved models/mdx23c_instvoc_hq2.toml)
        #[arg(short, long)]
        model: Option<PathBuf>,

        /// Override ONNX model file (e.g. test fp32 vs fp16)
        #[arg(long)]
        onnx: Option<PathBuf>,

        /// Chunk overlap factor (higher = cleaner, slower; default from model TOML, e.g. 6)
        #[arg(long)]
        overlap: Option<usize>,

        /// Output format: flac (lossless 16-bit), wav16, or wav32
        #[arg(short, long, value_enum, default_value_t = OutFormat::Flac)]
        format: OutFormat,

        /// Derive Instrumental as (mix - Vocals) instead of direct 2nd stem output
        #[arg(long)]
        subtract: bool,

        /// Force CPU execution (skip CUDA)
        #[arg(long)]
        cpu: bool,

        /// Strickland vault URL to check before stemming (and upload new stems to on miss)
        #[arg(long, env = "STRICKLAND_VAULT")]
        vault: Option<String>,

        /// Skip uploading newly stemmed FLACs back to Strickland vault
        #[arg(long)]
        no_upload: bool,
    },

    /// Interact with the Strickland NAS stem vault (10.10.69.3)
    Vault {
        #[command(subcommand)]
        cmd: VaultCmd,
    },

    /// Mix converted RVC vocal + instrumental into a mastered 320 kbps MP3 (pure Rust DSP, no Wine/ffmpeg)
    Mix {
        /// Converted RVC vocal track (WAV/FLAC/MP3)
        #[arg(long)]
        vocals: PathBuf,

        /// Instrumental stem (WAV/FLAC/MP3)
        #[arg(long)]
        instrumental: PathBuf,

        /// Original lead vocal stem (level, gate, wetness & spectral-tilt reference)
        #[arg(long)]
        reference_vocals: Option<PathBuf>,

        /// Optional backing vocals stem (low-passed at 14.5 kHz)
        #[arg(long)]
        backing_vocals: Option<PathBuf>,

        /// Optional original full song (for automatic LUFS loudness matching)
        #[arg(long)]
        original: Option<PathBuf>,

        /// Output path (.mp3, .flac, or .wav)
        #[arg(short, long)]
        output: PathBuf,

        /// Mix preset (natural, rnb/hiphop, pop, cartoon); individual flags override preset defaults
        #[arg(long, value_enum, default_value_t = CliPreset::Natural)]
        preset: CliPreset,

        /// Vocal level trim (dB) on top of automatic 300 Hz-3 kHz band match (overrides preset)
        #[arg(long, allow_hyphen_values = true)]
        vocal_gain_db: Option<f64>,

        /// Reverb/delay space send % (default: preset/auto-estimated from original vocal)
        #[arg(long)]
        space: Option<f64>,

        /// Target loudness in LUFS (default: match original song clamped to [-13.5, -10.0], else -11.0)
        #[arg(long, allow_hyphen_values = true)]
        target_lufs: Option<f64>,

        /// Mid-only instrumental 1.5-4 kHz ducking depth (dB)
        #[arg(long)]
        duck_db: Option<f64>,

        /// Disable offline Vocal Rider
        #[arg(long)]
        no_vocal_rider: bool,

        /// Force-enable static vocal-bus spectral match (default: off except in --preset cartoon)
        #[arg(long)]
        spectral_match: bool,

        /// Force-disable static vocal-bus spectral match
        #[arg(long)]
        no_spectral_match: bool,

        /// Disable reference-guided soft noise gate
        #[arg(long)]
        no_soft_gate: bool,

        /// ID3 artist tag
        #[arg(long)]
        artist: Option<String>,

        /// ID3 original artist (TOPE) tag
        #[arg(long)]
        original_artist: Option<String>,

        /// ID3 title tag
        #[arg(long)]
        title: Option<String>,
    },

    /// Run standalone offline Lookahead Vocal Rider on a vocal file (for A/B testing vs Waves)
    Rider {
        input: PathBuf,
        output: PathBuf,
        #[arg(long)]
        instrumental: Option<PathBuf>,
        #[arg(long, default_value_t = 3.0)]
        range: f64,
    },

    /// Convert a vocal stem into a target RVC voice natively via ONNX Runtime CUDA + pure-Rust FAISS
    Rvc {
        /// Input vocal audio (WAV/FLAC/MP3)
        #[arg(short, long)]
        input: PathBuf,

        /// Voice name (e.g. "Donald Duck (SirLucas9090 Nash)"), .pth, or .onnx path
        #[arg(short, long)]
        voice: String,

        /// Output path (.wav or .flac)
        #[arg(short, long)]
        output: PathBuf,

        /// Explicit FAISS .index file override (default: auto-match voice name)
        #[arg(long)]
        index: Option<PathBuf>,

        /// Pitch shift in semitones
        #[arg(long, default_value_t = 0, allow_hyphen_values = true)]
        f0_up_key: i32,

        /// FAISS index feature blend ratio (0.0-1.0)
        #[arg(long, default_value_t = 0.80)]
        index_rate: f32,

        /// Output RMS envelope mix rate (0.0 = match input envelope, 1.0 = raw RVC envelope)
        #[arg(long, default_value_t = 0.25)]
        rms_mix_rate: f32,

        /// Unvoiced consonant protection (0.0-0.5)
        #[arg(long, default_value_t = 0.33)]
        protect: f32,

        /// Optional octave-fold target pitch center (Hz, for duets)
        #[arg(long)]
        f0_center: Option<f32>,

        /// Optional one-way octave-lift floor (Hz)
        #[arg(long)]
        f0_floor: Option<f32>,

        /// Directory containing hubert/rmvpe/voices ONNX models (default: auto-resolved models/rvc)
        #[arg(long)]
        models_dir: Option<PathBuf>,

        /// Force CPU execution (skip CUDA)
        #[arg(long)]
        cpu: bool,
    },

    /// End-to-end one-command song cover: Strickland vault/MDX23C stem -> RVC -> Pure-Rust DSP -> 320k MP3
    Render {
        /// Input song audio (MP3, FLAC, WAV, M4A, OGG)
        input: PathBuf,

        /// Target RVC voice name (e.g. "Donald Duck (SirLucas9090 Nash)"), .pth, or .onnx
        #[arg(short, long)]
        voice: String,

        /// Output path (.mp3, .flac, or .wav)
        #[arg(short, long)]
        output: PathBuf,

        /// Explicit FAISS .index override
        #[arg(long)]
        index: Option<PathBuf>,

        /// Pitch shift in semitones
        #[arg(long, default_value_t = 0, allow_hyphen_values = true)]
        f0_up_key: i32,

        /// FAISS index blend ratio (0.0-1.0)
        #[arg(long, default_value_t = 0.80)]
        index_rate: f32,

        /// RMS envelope mix rate
        #[arg(long, default_value_t = 0.25)]
        rms_mix_rate: f32,

        /// Unvoiced consonant protection
        #[arg(long, default_value_t = 0.33)]
        protect: f32,

        /// Optional octave-fold target pitch center (Hz)
        #[arg(long)]
        f0_center: Option<f32>,

        /// Optional one-way octave-lift floor (Hz)
        #[arg(long)]
        f0_floor: Option<f32>,

        /// Mix preset (natural, rnb/hiphop, pop, cartoon); individual flags override preset defaults
        #[arg(long, value_enum, default_value_t = CliPreset::Natural)]
        preset: CliPreset,

        /// Vocal trim (dB) on top of automatic band match (overrides preset)
        #[arg(long, allow_hyphen_values = true)]
        vocal_gain_db: Option<f64>,

        /// Reverb/delay space send % (default: preset/auto-estimated from original vocal)
        #[arg(long)]
        space: Option<f64>,

        /// Target loudness in LUFS (default: match original song)
        #[arg(long, allow_hyphen_values = true)]
        target_lufs: Option<f64>,

        /// Mid-only instrumental 1.5-4 kHz ducking depth (dB)
        #[arg(long)]
        duck_db: Option<f64>,

        /// Force-enable static vocal-bus spectral match (default: off except in --preset cartoon)
        #[arg(long)]
        spectral_match: bool,

        /// Force-disable static vocal-bus spectral match
        #[arg(long)]
        no_spectral_match: bool,

        /// Strickland vault URL (default: http://10.10.69.3:8765)
        #[arg(long, env = "STRICKLAND_VAULT", default_value = vault::DEFAULT_VAULT_URL)]
        vault: String,

        /// Skip Strickland vault lookup/upload (always stem locally)
        #[arg(long)]
        no_vault: bool,

        /// Stemmer model manifest TOML path (default: auto-resolved models/mdx23c_instvoc_hq2.toml)
        #[arg(long)]
        stem_model: Option<PathBuf>,

        /// Split vocals into lead + stereo backing/adlibs via UVR_MDXNET_KARA_2 (converts lead only, keeps original stereo adlibs)
        #[arg(long)]
        split_backing: bool,

        /// Convert backing vocals & adlibs through RVC too in true stereo L/R (implies --split-backing)
        #[arg(long)]
        convert_backing: bool,

        /// Optional separate pitch shift (semitones) for converted backing vocals (default: same as --f0-up-key)
        #[arg(long, allow_hyphen_values = true)]
        backing_f0_up_key: Option<i32>,

        /// Karaoke lead/backing model manifest TOML path (default: auto-resolved models/uvr_mdxnet_kara_2.toml)
        #[arg(long)]
        karaoke_model: Option<PathBuf>,

        /// RVC ONNX models directory (default: auto-resolved models/rvc)
        #[arg(long)]
        rvc_models_dir: Option<PathBuf>,

        /// Optional directory to keep intermediate stems + converted vocal
        #[arg(long)]
        keep_stems: Option<PathBuf>,

        /// Force CPU execution (skip CUDA)
        #[arg(long)]
        cpu: bool,

        /// ID3 artist tag (default: voice name)
        #[arg(long)]
        artist: Option<String>,

        /// ID3 original artist tag
        #[arg(long)]
        original_artist: Option<String>,

        /// ID3 title tag (default: input filename stem)
        #[arg(long)]
        title: Option<String>,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Command::Vault { cmd } => match cmd {
            VaultCmd::Status { vault: url } => vault::print_status(&url)?,
            VaultCmd::Lookup { input, vault: url, fingerprint } => {
                vault::cmd_lookup(&url, &input, fingerprint)?;
            }
            VaultCmd::Seed { dir, limit, vault: url } => {
                vault::cmd_seed(&url, &dir, limit)?;
            }
        },
        Command::Rider {
            input,
            output,
            instrumental,
            range,
        } => {
            let vox = decode_stereo(&input, 44100)?;
            let mono: Vec<f64> = vox.channels[0]
                .iter()
                .zip(&vox.channels[1])
                .map(|(&l, &r)| 0.5 * (l as f64 + r as f64))
                .collect();
            let music_mono = match instrumental {
                Some(p) => {
                    let m = decode_stereo(&p, 44100)?;
                    Some(
                        m.channels[0]
                            .iter()
                            .zip(&m.channels[1])
                            .map(|(&l, &r)| 0.5 * (l as f64 + r as f64))
                            .collect::<Vec<f64>>(),
                    )
                }
                None => None,
            };
            let mut rcfg = RiderConfig::default();
            rcfg.up_db = range;
            rcfg.down_db = range;
            if music_mono.is_none() {
                rcfg.music_sensitivity = 0.0;
            }
            let (out_mono, _curve, stats) = ride_vocal(&mono, music_mono.as_deref(), 44100.0, &rcfg);
            let out_f32: Vec<f32> = out_mono.into_iter().map(|s| s as f32).collect();
            let stereo = StereoAudio {
                channels: [out_f32.clone(), out_f32],
                sample_rate: 44100,
            };
            write_wav_f32(&output, &stereo)?;
            eprintln!("shackleford rider: {}", serde_json::to_string(&stats)?);
            println!("{}", output.display());
        }
        Command::Mix {
            vocals,
            instrumental,
            reference_vocals,
            backing_vocals,
            original,
            output,
            preset,
            vocal_gain_db,
            space,
            target_lufs,
            duck_db,
            no_vocal_rider,
            spectral_match,
            no_spectral_match,
            no_soft_gate,
            artist,
            original_artist,
            title,
        } => {
            if let Some(parent) = output.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)?;
                }
            }
            let inst_a = decode_stereo(&instrumental, 44100)?;
            let vox_a = decode_stereo(&vocals, inst_a.sample_rate)?;
            let ref_a = match reference_vocals {
                Some(p) => Some(decode_stereo(&p, inst_a.sample_rate)?),
                None => None,
            };
            let bk_a = match backing_vocals {
                Some(p) => Some(decode_stereo(&p, inst_a.sample_rate)?),
                None => None,
            };
            let orig_a = match original {
                Some(p) => Some(decode_stereo(&p, inst_a.sample_rate)?),
                None => None,
            };

            let mut cfg = MixConfig::from_preset(preset.into());
            if let Some(g) = vocal_gain_db {
                cfg.vocal_gain_db = g;
            }
            if let Some(s) = space {
                cfg.space_pct = Some(s);
            }
            if let Some(l) = target_lufs {
                cfg.target_lufs = Some(l);
            }
            if let Some(d) = duck_db {
                cfg.duck_db = d;
            }
            if no_vocal_rider {
                cfg.vocal_rider = false;
            }
            if spectral_match {
                cfg.vocal_spectral_match = true;
            }
            if no_spectral_match {
                cfg.vocal_spectral_match = false;
            }
            if no_soft_gate {
                cfg.soft_gate = false;
            }

            let (master, report) = mix_track(
                &vox_a,
                &inst_a,
                ref_a.as_ref(),
                bk_a.as_ref(),
                orig_a.as_ref(),
                &cfg,
            )?;

            match output.extension().and_then(|e| e.to_str()).map(|s| s.to_lowercase()).as_deref() {
                Some("flac") => write_flac(&output, &master, 16)?,
                Some("wav") => write_wav_f32(&output, &master)?,
                _ => write_mp3_320(
                    &output,
                    &master,
                    artist.as_deref(),
                    original_artist.as_deref(),
                    title.as_deref(),
                )?,
            }

            eprintln!("shackleford mix: {}", serde_json::to_string(&report)?);
            println!("{}", output.display());
        }
        Command::Rvc {
            input,
            voice,
            output,
            index,
            f0_up_key,
            index_rate,
            rms_mix_rate,
            protect,
            f0_center,
            f0_floor,
            models_dir,
            cpu,
        } => {
            if let Some(parent) = output.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)?;
                }
            }
            let models_dir = models_dir.unwrap_or_else(default_rvc_models_dir);
            let resolved = resolve_voice(&voice, &models_dir, index.as_deref())?;
            eprintln!(
                "shackleford rvc: voice='{}' ({}, f0={}, {} Hz), index={}",
                resolved.name,
                resolved.meta.version,
                resolved.meta.f0,
                resolved.meta.tgt_sr,
                resolved
                    .index_path
                    .as_deref()
                    .and_then(|p| p.file_name())
                    .and_then(|s| s.to_str())
                    .unwrap_or("none")
            );
            let vocal = decode_stereo(&input, 16000)?;
            let cfg = RvcConfig {
                f0_up_key,
                index_rate,
                rms_mix_rate,
                protect,
                f0_center,
                f0_floor,
                models_dir,
                force_cpu: cpu,
                ..RvcConfig::default()
            };
            let (converted, report) = convert_vocal(&vocal, &resolved, &cfg, None)?;
            match output.extension().and_then(|e| e.to_str()).map(|s| s.to_lowercase()).as_deref() {
                Some("flac") => write_flac(&output, &converted, 16)?,
                _ => write_wav_i16(&output, &converted)?,
            }
            eprintln!("shackleford rvc: {}", serde_json::to_string(&report)?);
            println!("{}", output.display());
        }
        Command::Render {
            input,
            voice,
            output,
            index,
            f0_up_key,
            index_rate,
            rms_mix_rate,
            protect,
            f0_center,
            f0_floor,
            preset,
            vocal_gain_db,
            space,
            target_lufs,
            duck_db,
            spectral_match,
            no_spectral_match,
            vault: vault_url,
            no_vault,
            stem_model,
            split_backing,
            convert_backing,
            backing_f0_up_key,
            karaoke_model,
            rvc_models_dir,
            keep_stems,
            cpu,
            artist,
            original_artist,
            title,
        } => {
            let t_all = Instant::now();
            if let Some(parent) = output.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)?;
                }
            }
            let split_backing = split_backing || convert_backing;
            let stem_model = stem_model.unwrap_or_else(default_stem_model_toml);
            let karaoke_model = karaoke_model.unwrap_or_else(default_karaoke_model_toml);
            let rvc_models_dir = rvc_models_dir.unwrap_or_else(default_rvc_models_dir);
            let base = input
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("track");
            let sha = sha256_file(&input)?;
            let orig_audio = decode_stereo(&input, 44100)?;

            // Stage 1: Acquire stems (Strickland vault hit OR local GPU MDX23C + vault upload)
            let work_dir = match keep_stems {
                Some(ref d) => {
                    std::fs::create_dir_all(d)?;
                    d.clone()
                }
                None => {
                    let d = std::env::temp_dir().join(format!("shackleford_render_{}", std::process::id()));
                    std::fs::create_dir_all(&d)?;
                    d
                }
            };

            let (vocals_stem, inst_stem, mut lead_opt, mut backing_opt, vault_sha, stem_source) = {
                let mut fetched: Option<(
                    StereoAudio,
                    StereoAudio,
                    Option<StereoAudio>,
                    Option<StereoAudio>,
                    String,
                    String,
                )> = None;
                if !no_vault {
                    let fp_hex = format!("{:016x}", fingerprint_audio(&orig_audio));
                    let dur_ms = (orig_audio.duration_secs() * 1000.0).round() as i64;
                    let hit = vault::lookup(&vault_url, &sha, None, None)
                        .ok()
                        .filter(|r| r.hit)
                        .or_else(|| {
                            vault::lookup(&vault_url, &sha, Some(&fp_hex), Some(dur_ms))
                                .ok()
                                .filter(|r| r.hit)
                        });
                    if let Some(found) = hit {
                        let matched_sha = found.sha256.clone().unwrap_or_else(|| sha.clone());
                        if let Some(stems) = found.stems {
                            if let (Some(v_rel), Some(i_rel)) = (stems.get("vocals"), stems.get("instrumental")) {
                                let t_dl = Instant::now();
                                let v_path = work_dir.join(format!("{base}_(Vocals).flac"));
                                let i_path = work_dir.join(format!("{base}_(Instrumental).flac"));
                                vault::download_blob(&vault_url, v_rel, &v_path)?;
                                vault::download_blob(&vault_url, i_rel, &i_path)?;
                                let mut l_aud = None;
                                let mut b_aud = None;
                                if split_backing {
                                    if let (Some(l_rel), Some(b_rel)) = (stems.get("lead"), stems.get("backing")) {
                                        let l_path = work_dir.join(format!("{base}_(Lead).flac"));
                                        let b_path = work_dir.join(format!("{base}_(Backing).flac"));
                                        vault::download_blob(&vault_url, l_rel, &l_path)?;
                                        vault::download_blob(&vault_url, b_rel, &b_path)?;
                                        l_aud = Some(decode_stereo(&l_path, 44100)?);
                                        b_aud = Some(decode_stereo(&b_path, 44100)?);
                                    }
                                }
                                eprintln!(
                                    "shackleford render: [1/3] Strickland vault HIT ({}{}) in {:.2}s (0s GPU)",
                                    found.match_kind.as_deref().unwrap_or("?"),
                                    if l_aud.is_some() { " + lead/backing" } else { "" },
                                    t_dl.elapsed().as_secs_f64()
                                );
                                fetched = Some((
                                    decode_stereo(&v_path, 44100)?,
                                    decode_stereo(&i_path, 44100)?,
                                    l_aud,
                                    b_aud,
                                    matched_sha,
                                    "strickland-vault".to_string(),
                                ));
                            }
                        }
                    }
                }

                if let Some(f) = fetched {
                    f
                } else {
                    // Scope Stemmer so MDX23C CUDA session is DROPPED before karaoke/RVC loads!
                    let (v_audio, i_audio, model_name, elapsed, prov) = {
                        eprintln!("shackleford render: [1/3] stemming locally on GPU ...");
                        let mut stemmer = Stemmer::load(&stem_model, cpu, None)?;
                        let res = stemmer.separate(&orig_audio, None, None, |done, total| {
                            eprint!("\r  stem chunk {done}/{total}");
                            let _ = io::stderr().flush();
                        })?;
                        eprintln!(
                            "\r  stemmed {} chunks in {:.2}s on {}",
                            res.chunks, res.elapsed_secs, res.provider
                        );
                        let mut v = None;
                        let mut inst = None;
                        for (name, audio) in res.stems {
                            if name.eq_ignore_ascii_case("vocals") {
                                v = Some(audio);
                            } else if name.eq_ignore_ascii_case("instrumental") {
                                inst = Some(audio);
                            }
                        }
                        (
                            v.context("stemmer did not produce Vocals")?,
                            inst.context("stemmer did not produce Instrumental")?,
                            stemmer.config.name.clone(),
                            res.elapsed_secs,
                            res.provider,
                        )
                    };
                    // Save stems & opportunistically upload to Strickland vault
                    let v_path = work_dir.join(format!("{base}_(Vocals).flac"));
                    let i_path = work_dir.join(format!("{base}_(Instrumental).flac"));
                    if keep_stems.is_some() || !no_vault {
                        write_flac(&v_path, &v_audio, 16)?;
                        write_flac(&i_path, &i_audio, 16)?;
                    }
                    if !no_vault {
                        let fp_hex = format!("{:016x}", fingerprint_audio(&orig_audio));
                        let dur_ms = (orig_audio.duration_secs() * 1000.0).round() as i64;
                        if vault::upload_blob(&vault_url, &sha, "vocals.flac", &v_path).is_ok()
                            && vault::upload_blob(&vault_url, &sha, "instrumental.flac", &i_path).is_ok()
                        {
                            let _ = vault::register_track(&vault_url, &sha, base, &model_name, dur_ms, 44100, &fp_hex);
                            eprintln!("  cached new stems in Strickland vault ({vault_url})");
                        }
                    }
                    (v_audio, i_audio, None, None, sha.clone(), format!("local-{prov} ({elapsed:.1}s)"))
                }
            };

            // Stage 1b (optional): Lazy on-demand karaoke split (`UVR_MDXNET_KARA_2.onnx`) + cache back to Strickland
            if split_backing && (lead_opt.is_none() || backing_opt.is_none()) {
                let (l_aud, b_aud) = {
                    eprintln!("shackleford render: [1b] splitting lead & stereo backing/adlibs (UVR_MDXNET_KARA_2) ...");
                    let mut kara = Stemmer::load(&karaoke_model, cpu, None)?;
                    let res = kara.separate(&vocals_stem, None, None, |done, total| {
                        eprint!("\r  karaoke chunk {done}/{total}");
                        let _ = io::stderr().flush();
                    })?;
                    eprintln!(
                        "\r  karaoke split {} chunks in {:.2}s on {}",
                        res.chunks, res.elapsed_secs, res.provider
                    );
                    let mut lead = None;
                    let mut back = None;
                    for (name, audio) in res.stems {
                        if name.eq_ignore_ascii_case("lead") {
                            lead = Some(audio);
                        } else if name.eq_ignore_ascii_case("backing") {
                            back = Some(audio);
                        }
                    }
                    (
                        lead.context("karaoke model did not produce Lead")?,
                        back.context("karaoke model did not produce Backing")?,
                    )
                };
                if keep_stems.is_some() || !no_vault {
                    let l_path = work_dir.join(format!("{base}_(Lead).flac"));
                    let b_path = work_dir.join(format!("{base}_(Backing).flac"));
                    write_flac(&l_path, &l_aud, 16)?;
                    write_flac(&b_path, &b_aud, 16)?;
                    if !no_vault {
                        if vault::upload_blob(&vault_url, &vault_sha, "lead.flac", &l_path).is_ok()
                            && vault::upload_blob(&vault_url, &vault_sha, "backing.flac", &b_path).is_ok()
                        {
                            eprintln!("  cached lead+backing in Strickland vault ({vault_url})");
                        }
                    }
                }
                lead_opt = Some(l_aud);
                backing_opt = Some(b_aud);
            }

            let target_vocal_stem = lead_opt.as_ref().unwrap_or(&vocals_stem);

            // Stage 2: Native Rust RVC voice conversion
            let resolved = resolve_voice(&voice, &rvc_models_dir, index.as_deref())?;
            eprintln!("shackleford render: [2/3] converting vocals -> '{}' ...", resolved.name);
            let rvc_cfg = RvcConfig {
                f0_up_key,
                index_rate,
                rms_mix_rate,
                protect,
                f0_center,
                f0_floor,
                models_dir: rvc_models_dir,
                force_cpu: cpu,
                ..RvcConfig::default()
            };
            let (conv_vocal, rvc_rep) = convert_vocal(target_vocal_stem, &resolved, &rvc_cfg, Some(44100))?;
            eprintln!(
                "  RVC done in {:.2}s (rmvpe={:.2}s, hubert={:.2}s, faiss={:.2}s, synth={:.2}s, {})",
                rvc_rep.total_secs,
                rvc_rep.rmvpe_secs,
                rvc_rep.hubert_secs,
                rvc_rep.faiss_secs,
                rvc_rep.synth_secs,
                rvc_rep.provider
            );
            if keep_stems.is_some() {
                let conv_path = work_dir.join(format!("{base}_({}).wav", resolved.name));
                write_wav_i16(&conv_path, &conv_vocal)?;
            }

            // Stage 2b (optional): Convert stereo backing/adlibs through RVC (L and R independently for true stereo!)
            let mut conv_backing_opt: Option<StereoAudio> = None;
            if convert_backing {
                if let Some(ref orig_bk) = backing_opt {
                    eprintln!("shackleford render: [2b] converting stereo backing & adlibs -> '{}' ...", resolved.name);
                    let mut bk_cfg = rvc_cfg.clone();
                    if let Some(k) = backing_f0_up_key {
                        bk_cfg.f0_up_key = k;
                    }
                    let left_in = StereoAudio {
                        channels: [orig_bk.channels[0].clone(), orig_bk.channels[0].clone()],
                        sample_rate: orig_bk.sample_rate,
                    };
                    let right_in = StereoAudio {
                        channels: [orig_bk.channels[1].clone(), orig_bk.channels[1].clone()],
                        sample_rate: orig_bk.sample_rate,
                    };
                    let (bk_l, rep_l) = convert_vocal(&left_in, &resolved, &bk_cfg, Some(44100))?;
                    bk_cfg.seed = bk_cfg.seed.wrapping_add(7919);
                    let (bk_r, rep_r) = convert_vocal(&right_in, &resolved, &bk_cfg, Some(44100))?;
                    let bn = bk_l.len().min(bk_r.len());
                    let stereo_bk = StereoAudio {
                        channels: [bk_l.channels[0][..bn].to_vec(), bk_r.channels[0][..bn].to_vec()],
                        sample_rate: 44100,
                    };
                    eprintln!(
                        "  backing RVC done in {:.2}s (L={:.1}s, R={:.1}s)",
                        rep_l.total_secs + rep_r.total_secs,
                        rep_l.total_secs,
                        rep_r.total_secs
                    );
                    if keep_stems.is_some() {
                        let bk_path = work_dir.join(format!("{base}_({} Backing).wav", resolved.name));
                        write_wav_i16(&bk_path, &stereo_bk)?;
                    }
                    conv_backing_opt = Some(stereo_bk);
                }
            }

            // Stage 3: Pure-Rust DSP mixing, Vocal Rider & mastering
            eprintln!("shackleford render: [3/3] mixing & mastering ...");
            let mut mix_cfg = MixConfig::from_preset(preset.into());
            if let Some(g) = vocal_gain_db {
                mix_cfg.vocal_gain_db = g;
            }
            if let Some(s) = space {
                mix_cfg.space_pct = Some(s);
            }
            if let Some(l) = target_lufs {
                mix_cfg.target_lufs = Some(l);
            }
            if let Some(d) = duck_db {
                mix_cfg.duck_db = d;
            }
            if spectral_match {
                mix_cfg.vocal_spectral_match = true;
            }
            if no_spectral_match {
                mix_cfg.vocal_spectral_match = false;
            }
            let (bk_for_mix, bk_ref_for_mix) = if conv_backing_opt.is_some() {
                (conv_backing_opt.as_ref(), backing_opt.as_ref())
            } else {
                (backing_opt.as_ref(), None)
            };
            let (master, mix_rep) = mix_track_with_backing_ref(
                &conv_vocal,
                &inst_stem,
                Some(target_vocal_stem),
                bk_for_mix,
                bk_ref_for_mix,
                Some(&orig_audio),
                &mix_cfg,
            )?;

            let tag_artist = artist.as_deref().unwrap_or(&resolved.name);
            let tag_title = title.as_deref().unwrap_or(base);
            match output.extension().and_then(|e| e.to_str()).map(|s| s.to_lowercase()).as_deref() {
                Some("flac") => write_flac(&output, &master, 16)?,
                Some("wav") => write_wav_f32(&output, &master)?,
                _ => write_mp3_320(
                    &output,
                    &master,
                    Some(tag_artist),
                    original_artist.as_deref(),
                    Some(tag_title),
                )?,
            }

            if keep_stems.is_none() {
                let _ = std::fs::remove_dir_all(&work_dir);
            }

            eprintln!(
                "shackleford render: COMPLETE in {:.2}s (stems={}, rvc={:.2}s, mix={:.2}s, {:.1} LUFS, lim_gr={:.1} dB)",
                t_all.elapsed().as_secs_f64(),
                stem_source,
                rvc_rep.total_secs,
                mix_rep.elapsed_secs,
                mix_rep.master_lufs,
                mix_rep.limiter_max_gr_db
            );
            println!("{}", output.display());
        }
        Command::Stem {
            input,
            outdir,
            model,
            onnx,
            overlap,
            format,
            subtract,
            cpu,
            vault: vault_url,
            no_upload,
        } => {
            std::fs::create_dir_all(&outdir)
                .with_context(|| format!("create outdir: {}", outdir.display()))?;

            let base = input
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("output");
            let sha = sha256_file(&input)?;

            // 1. Check Strickland network vault before touching the GPU!
            if let Some(ref url) = vault_url {
                let t0 = Instant::now();
                // Fast SHA-256 lookup first
                let mut hit = vault::lookup(url, &sha, None, None).ok().filter(|r| r.hit);
                // If SHA-256 missed, decode & try perceptual fingerprint match (catches MP3 <-> FLAC <-> WAV!)
                if hit.is_none() {
                    if let Ok(audio) = decode_stereo(&input, 44100) {
                        let fp = format!("{:016x}", fingerprint_audio(&audio));
                        let dur_ms = (audio.duration_secs() * 1000.0).round() as i64;
                        hit = vault::lookup(url, &sha, Some(&fp), Some(dur_ms))
                            .ok()
                            .filter(|r| r.hit);
                    }
                }
                if let Some(found) = hit {
                    if let Some(stems) = found.stems {
                        eprintln!(
                            "shackleford: STRICKLAND VAULT HIT ({}, {}) — downloading stems from {} ...",
                            found.match_kind.as_deref().unwrap_or("?"),
                            found.title.as_deref().unwrap_or(base),
                            url
                        );
                        let mut written = Vec::new();
                        for (stem_key, label) in [("vocals", "Vocals"), ("instrumental", "Instrumental")] {
                            if let Some(rel) = stems.get(stem_key) {
                                let dest = outdir.join(format!("{base}_({label}).flac"));
                                let bytes = vault::download_blob(url, rel, &dest)?;
                                eprintln!("  -> {} ({:.1} MB)", dest.display(), bytes as f64 / 1e6);
                                written.push((stem_key.to_string(), dest));
                            }
                        }
                        eprintln!(
                            "shackleford: fetched from Strickland vault in {:.2}s (0s GPU!)",
                            t0.elapsed().as_secs_f64()
                        );
                        print!("{{");
                        for (i, (name, path)) in written.iter().enumerate() {
                            if i > 0 {
                                print!(", ");
                            }
                            print!("\"{name}\": \"{}\"", path.display());
                        }
                        println!("}}");
                        return Ok(());
                    }
                } else {
                    eprintln!("shackleford: Strickland vault MISS — stemming locally on GPU");
                }
            }

            let model = model.unwrap_or_else(default_stem_model_toml);
            // 2. Local GPU separation
            eprintln!("shackleford: loading model {} ...", model.display());
            let mut stemmer = Stemmer::load(&model, cpu, onnx.as_deref())?;
            eprintln!(
                "shackleford: {} ready on {} (sr={} Hz, n_fft={}, dim_t={})",
                stemmer.config.name,
                stemmer.provider(),
                stemmer.config.sample_rate,
                stemmer.config.n_fft,
                stemmer.config.dim_t
            );

            let mix = decode_stereo(&input, stemmer.config.sample_rate)?;
            eprintln!(
                "shackleford: decoded {} ({:.2}s, {} samples @ {} Hz)",
                input.display(),
                mix.duration_secs(),
                mix.len(),
                mix.sample_rate
            );

            let sub_override = if subtract { Some(true) } else { None };
            let res = stemmer.separate(&mix, overlap, sub_override, |done, total| {
                eprint!("\rshackleford: chunk {done}/{total}");
                let _ = io::stderr().flush();
            })?;
            eprintln!(
                "\rshackleford: separated {} chunks in {:.2}s ({:.1}x realtime on {})",
                res.chunks,
                res.elapsed_secs,
                mix.duration_secs() / res.elapsed_secs.max(1e-6),
                res.provider
            );

            let ext = match format {
                OutFormat::Flac => "flac",
                OutFormat::Wav16 | OutFormat::Wav32 => "wav",
            };

            let mut written = Vec::new();
            for (stem_name, audio) in &res.stems {
                let path = outdir.join(format!("{base}_({stem_name}).{ext}"));
                match format {
                    OutFormat::Flac => write_flac(&path, audio, 16)?,
                    OutFormat::Wav16 => write_wav_i16(&path, audio)?,
                    OutFormat::Wav32 => write_wav_f32(&path, audio)?,
                }
                let mb = std::fs::metadata(&path)?.len() as f64 / 1e6;
                eprintln!("  -> {} ({:.1} MB)", path.display(), mb);
                written.push((stem_name.clone(), path));
            }

            // 3. Upload newly generated FLAC stems to Strickland vault so future runs hit cache
            if let (Some(url), false, OutFormat::Flac) = (&vault_url, no_upload, format) {
                let fp_hex = format!("{:016x}", fingerprint_audio(&mix));
                let dur_ms = (mix.duration_secs() * 1000.0).round() as i64;
                let mut ok = true;
                for (stem_name, path) in &written {
                    let fname = format!("{}.flac", stem_name.to_lowercase());
                    if let Err(e) = vault::upload_blob(url, &sha, &fname, path) {
                        eprintln!("shackleford: vault upload failed ({fname}): {e}");
                        ok = false;
                    }
                }
                if ok {
                    if let Err(e) = vault::register_track(
                        url,
                        &sha,
                        base,
                        &stemmer.config.name,
                        dur_ms,
                        stemmer.config.sample_rate as i64,
                        &fp_hex,
                    ) {
                        eprintln!("shackleford: vault register failed: {e}");
                    } else {
                        eprintln!("shackleford: uploaded & indexed in Strickland vault ({url})");
                    }
                }
            }

            print!("{{");
            for (i, (name, path)) in written.iter().enumerate() {
                if i > 0 {
                    print!(", ");
                }
                print!("\"{}\": \"{}\"", name.to_lowercase(), path.display());
            }
            println!("}}");
        }
    }
    Ok(())
}
