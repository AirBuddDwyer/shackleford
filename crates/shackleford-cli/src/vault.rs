//! HTTP client for the Strickland stem vault on blackbox (http://10.10.69.3:8765).

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use shackleford_audio::{StereoAudio, decode_stereo, fingerprint_audio, sha256_file, write_flac};

pub const DEFAULT_VAULT_URL: &str = "http://10.10.69.3:8765";

#[allow(dead_code)]
#[derive(Debug, Deserialize)]
pub struct LookupResponse {
    pub hit: bool,
    pub match_kind: Option<String>,
    pub hamming: Option<u32>,
    pub sha256: Option<String>,
    pub title: Option<String>,
    pub model: Option<String>,
    pub duration_ms: Option<i64>,
    pub sample_rate: Option<i64>,
    pub stems: Option<HashMap<String, String>>,
}

#[derive(Debug, Deserialize)]
pub struct TrackSummary {
    pub sha256: String,
    pub title: String,
    pub model: String,
    pub duration_ms: i64,
    pub stems: Vec<String>,
    pub total_bytes: i64,
}

#[derive(Debug, Deserialize)]
pub struct StatsResponse {
    pub vault: String,
    pub tracks: i64,
    pub total_bytes: i64,
    pub recent: Vec<TrackSummary>,
}

#[derive(Serialize)]
struct RegisterReq<'a> {
    sha256: &'a str,
    title: &'a str,
    model: &'a str,
    duration_ms: i64,
    sample_rate: i64,
    fp_hex: &'a str,
}

fn agent() -> ureq::Agent {
    ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(5))
        .timeout_read(Duration::from_secs(120))
        .timeout_write(Duration::from_secs(120))
        .build()
}

pub fn lookup(
    vault_url: &str,
    sha256: &str,
    fp_hex: Option<&str>,
    dur_ms: Option<i64>,
) -> Result<LookupResponse> {
    let base = vault_url.trim_end_matches('/');
    let mut url = format!("{base}/v1/lookup?sha256={sha256}");
    if let Some(fp) = fp_hex {
        url.push_str(&format!("&fp={fp}"));
    }
    if let Some(d) = dur_ms {
        url.push_str(&format!("&dur_ms={d}"));
    }
    let resp: LookupResponse = agent()
        .get(&url)
        .call()
        .with_context(|| format!("GET {url}"))?
        .into_json()
        .context("parse lookup JSON")?;
    Ok(resp)
}

pub fn download_blob(vault_url: &str, rel_path: &str, dest: &Path) -> Result<u64> {
    let url = format!("{}{}", vault_url.trim_end_matches('/'), rel_path);
    let resp = agent().get(&url).call().with_context(|| format!("GET {url}"))?;
    let mut reader = resp.into_reader();
    let mut out = File::create(dest).with_context(|| format!("create {}", dest.display()))?;
    let bytes = io::copy(&mut reader, &mut out)?;
    Ok(bytes)
}

pub fn upload_blob(vault_url: &str, sha256: &str, stem_fname: &str, local_path: &Path) -> Result<u64> {
    let url = format!("{}/v1/blobs/{sha256}/{stem_fname}", vault_url.trim_end_matches('/'));
    let file = File::open(local_path).with_context(|| format!("open {}", local_path.display()))?;
    let len = file.metadata()?.len();
    agent()
        .put(&url)
        .set("Content-Type", "audio/flac")
        .send(file)
        .with_context(|| format!("PUT {url}"))?;
    Ok(len)
}

pub fn register_track(
    vault_url: &str,
    sha256: &str,
    title: &str,
    model: &str,
    duration_ms: i64,
    sample_rate: i64,
    fp_hex: &str,
) -> Result<()> {
    let url = format!("{}/v1/tracks", vault_url.trim_end_matches('/'));
    agent()
        .post(&url)
        .send_json(serde_json::to_value(RegisterReq {
            sha256,
            title,
            model,
            duration_ms,
            sample_rate,
            fp_hex,
        })?)
        .with_context(|| format!("POST {url}"))?;
    Ok(())
}

pub fn print_status(vault_url: &str) -> Result<()> {
    let url = format!("{}/v1/stats", vault_url.trim_end_matches('/'));
    let stats: StatsResponse = agent()
        .get(&url)
        .call()
        .with_context(|| format!("GET {url}"))?
        .into_json()
        .context("parse stats JSON")?;

    println!(
        "Strickland vault @ {} ({})",
        vault_url, stats.vault
    );
    println!(
        "  Cached tracks: {}  |  Total storage: {:.1} MB",
        stats.tracks,
        stats.total_bytes as f64 / 1e6
    );
    for t in &stats.recent {
        println!(
            "  • {}  [{}]  {:.1}s  {:.1} MB  ({})  sha:{}..",
            t.title,
            t.stems.join("+"),
            t.duration_ms as f64 / 1000.0,
            t.total_bytes as f64 / 1e6,
            t.model,
            &t.sha256[..10]
        );
    }
    Ok(())
}

pub fn cmd_lookup(vault_url: &str, input: &Path, use_fp: bool) -> Result<()> {
    let t0 = Instant::now();
    let sha = sha256_file(input)?;
    let (fp_hex, dur_ms) = if use_fp {
        let audio = decode_stereo(input, 44100)?;
        let fp = format!("{:016x}", fingerprint_audio(&audio));
        let d = (audio.duration_secs() * 1000.0).round() as i64;
        (Some(fp), Some(d))
    } else {
        (None, None)
    };
    let res = lookup(vault_url, &sha, fp_hex.as_deref(), dur_ms)?;
    let ms = t0.elapsed().as_millis();
    if res.hit {
        println!(
            "HIT ({}, hamming={}) in {ms} ms -> {} [{}]",
            res.match_kind.as_deref().unwrap_or("?"),
            res.hamming.unwrap_or(0),
            res.title.as_deref().unwrap_or("?"),
            res.sha256.as_deref().unwrap_or("?"),
        );
        if let Some(stems) = &res.stems {
            for (k, v) in stems {
                println!("  {k}: {}{v}", vault_url.trim_end_matches('/'));
            }
        }
    } else {
        println!("MISS in {ms} ms (sha256={sha})");
    }
    Ok(())
}

#[derive(Deserialize)]
struct SourceJson {
    sha256: String,
}

/// Seed cached stems from legacy `/mnt/music/processed/intermediates/` into Strickland vault as lossless FLACs.
pub fn cmd_seed(vault_url: &str, intermediates_dir: &Path, limit: usize) -> Result<()> {
    if !intermediates_dir.is_dir() {
        bail!("intermediates dir not found: {}", intermediates_dir.display());
    }
    let mut entries: Vec<PathBuf> = fs::read_dir(intermediates_dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_dir())
        .collect();
    entries.sort();

    let mut seen_sha: HashSet<String> = HashSet::new();
    let mut uploaded = 0usize;
    let mut skipped_existing = 0usize;
    let tmp_dir = std::env::temp_dir().join("shackleford_seed");
    fs::create_dir_all(&tmp_dir)?;

    for dir in entries {
        if uploaded >= limit {
            break;
        }
        let sidecar = dir.join("source.json");
        let Ok(raw) = fs::read_to_string(&sidecar) else {
            continue;
        };
        let Ok(src) = serde_json::from_str::<SourceJson>(&raw) else {
            continue;
        };
        let sha = src.sha256.to_lowercase();
        if sha.len() != 64 || !seen_sha.insert(sha.clone()) {
            continue;
        }

        // Find Vocals and Instrumental wavs
        let mut vocals_wav = None;
        let mut inst_wav = None;
        if let Ok(rd) = fs::read_dir(&dir) {
            for f in rd.flatten() {
                let p = f.path();
                if let Some(name) = p.file_name().and_then(|s| s.to_str()) {
                    if name.ends_with("_(Vocals).wav") {
                        vocals_wav = Some(p);
                    } else if name.ends_with("_(Instrumental).wav") {
                        inst_wav = Some(p);
                    }
                }
            }
        }
        let (Some(v_path), Some(i_path)) = (vocals_wav, inst_wav) else {
            continue;
        };

        // Skip if already present in Strickland vault
        if let Ok(existing) = lookup(vault_url, &sha, None, None) {
            if existing.hit {
                skipped_existing += 1;
                continue;
            }
        }

        // Clean human title from folder name (strip trailing [Voice] or (params))
        let folder_name = dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("unknown");
        let title = folder_name
            .split(" [")
            .next()
            .unwrap_or(folder_name)
            .trim()
            .to_string();

        let t0 = Instant::now();
        eprint!("seeding [{}/{}] {} ... ", uploaded + 1, limit, title);
        let v_audio = decode_stereo(&v_path, 44100)?;
        let i_audio = decode_stereo(&i_path, 44100)?;

        // Sum Vocals + Instrumental to compute perceptual fingerprint of the original song!
        let n = v_audio.len().min(i_audio.len());
        let sum_l: Vec<f32> = (0..n).map(|k| v_audio.channels[0][k] + i_audio.channels[0][k]).collect();
        let sum_r: Vec<f32> = (0..n).map(|k| v_audio.channels[1][k] + i_audio.channels[1][k]).collect();
        let sum_audio = StereoAudio {
            channels: [sum_l, sum_r],
            sample_rate: 44100,
        };
        let fp_hex = format!("{:016x}", fingerprint_audio(&sum_audio));
        let dur_ms = (sum_audio.duration_secs() * 1000.0).round() as i64;

        let v_flac = tmp_dir.join("vocals.flac");
        let i_flac = tmp_dir.join("instrumental.flac");
        write_flac(&v_flac, &v_audio, 16)?;
        write_flac(&i_flac, &i_audio, 16)?;

        let vb = upload_blob(vault_url, &sha, "vocals.flac", &v_flac)?;
        let ib = upload_blob(vault_url, &sha, "instrumental.flac", &i_flac)?;
        register_track(
            vault_url,
            &sha,
            &title,
            "MDX23C-InstVoc HQ 2 (UVR5 seeded)",
            dur_ms,
            44100,
            &fp_hex,
        )?;
        let _ = fs::remove_file(&v_flac);
        let _ = fs::remove_file(&i_flac);

        uploaded += 1;
        eprintln!(
            "OK ({:.1} MB FLAC, fp={}, {:.1}s)",
            (vb + ib) as f64 / 1e6,
            fp_hex,
            t0.elapsed().as_secs_f64()
        );
    }

    let _ = fs::remove_dir_all(&tmp_dir);
    println!(
        "Seeded {} track(s) into {} (skipped {} already cached).",
        uploaded, vault_url, skipped_existing
    );
    Ok(())
}
