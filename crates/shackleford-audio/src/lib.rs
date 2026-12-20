//! Pure-Rust audio decoding, resampling, lossless FLAC/WAV encoding, and PyTorch-exact STFT/iSTFT.

pub mod stft;

use std::fs::File;
use std::io::BufWriter;
use std::path::Path;

use anyhow::{Context, Result, bail};
use flacenc::bitsink::ByteSink;
use flacenc::component::BitRepr;
use flacenc::config::Encoder as FlacConfig;
use flacenc::error::Verify;
use flacenc::source::MemSource;
use rubato::{Resampler, SincFixedIn, SincInterpolationParameters, SincInterpolationType, WindowFunction};
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::DecoderOptions;
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

/// Stereo audio buffer: `[left, right]` with identical lengths.
#[derive(Debug, Clone)]
pub struct StereoAudio {
    pub channels: [Vec<f32>; 2],
    pub sample_rate: u32,
}

impl StereoAudio {
    pub fn len(&self) -> usize {
        self.channels[0].len()
    }

    pub fn is_empty(&self) -> bool {
        self.channels[0].is_empty()
    }

    pub fn duration_secs(&self) -> f64 {
        self.len() as f64 / self.sample_rate as f64
    }
}

/// Decode any audio file supported by Symphonia (MP3, FLAC, WAV, M4A/AAC, OGG) into stereo f32,
/// resampling to `target_sr` if the source rate differs.
pub fn decode_stereo(path: &Path, target_sr: u32) -> Result<StereoAudio> {
    let file = File::open(path).with_context(|| format!("open audio: {}", path.display()))?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());

    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }

    let probed = symphonia::default::get_probe()
        .format(&hint, mss, &FormatOptions::default(), &MetadataOptions::default())
        .with_context(|| format!("probe audio format: {}", path.display()))?;

    let mut format = probed.format;
    let track = format
        .default_track()
        .or_else(|| format.tracks().iter().find(|t| t.codec_params.sample_rate.is_some()))
        .context("no audio track found")?;

    let track_id = track.id;
    let src_sr = track.codec_params.sample_rate.context("unknown sample rate")?;
    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .context("create audio decoder")?;

    let mut left = Vec::new();
    let mut right = Vec::new();
    let mut sample_buf: Option<SampleBuffer<f32>> = None;

    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(SymphoniaError::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(SymphoniaError::ResetRequired) => {
                decoder.reset();
                continue;
            }
            Err(e) => return Err(e).context("read audio packet"),
        };

        if packet.track_id() != track_id {
            continue;
        }

        let decoded = match decoder.decode(&packet) {
            Ok(d) => d,
            Err(SymphoniaError::DecodeError(_)) => continue,
            Err(SymphoniaError::IoError(_)) => break,
            Err(e) => return Err(e).context("decode audio packet"),
        };

        let spec = *decoded.spec();
        let ch = spec.channels.count();
        let frames = decoded.frames();
        if frames == 0 || ch == 0 {
            continue;
        }

        let buf = sample_buf.get_or_insert_with(|| SampleBuffer::<f32>::new(decoded.capacity() as u64, spec));
        if buf.capacity() < frames * ch {
            *buf = SampleBuffer::<f32>::new(decoded.capacity() as u64, spec);
        }
        buf.copy_interleaved_ref(decoded);
        let samples = buf.samples();

        left.reserve(frames);
        right.reserve(frames);
        if ch == 1 {
            for &s in samples.iter().take(frames) {
                left.push(s);
                right.push(s);
            }
        } else {
            for frame in samples.chunks_exact(ch) {
                left.push(frame[0]);
                right.push(frame[1]);
            }
        }
    }

    if left.is_empty() {
        bail!("decoded 0 audio samples from {}", path.display());
    }

    if src_sr == target_sr {
        return Ok(StereoAudio {
            channels: [left, right],
            sample_rate: target_sr,
        });
    }

    let resampled = resample_stereo(&[left, right], src_sr, target_sr)?;
    Ok(StereoAudio {
        channels: resampled,
        sample_rate: target_sr,
    })
}

/// High-quality sinc resampling of stereo audio from `src_sr` to `dst_sr`.
pub fn resample_stereo(channels: &[Vec<f32>; 2], src_sr: u32, dst_sr: u32) -> Result<[Vec<f32>; 2]> {
    let chunk_size = 4096usize;
    let params = SincInterpolationParameters {
        sinc_len: 128,
        f_cutoff: 0.95,
        interpolation: SincInterpolationType::Linear,
        oversampling_factor: 128,
        window: WindowFunction::BlackmanHarris2,
    };
    let mut resampler = SincFixedIn::<f32>::new(
        dst_sr as f64 / src_sr as f64,
        1.1,
        params,
        chunk_size,
        2,
    )
    .context("init resampler")?;

    let expected_len = ((channels[0].len() as f64) * (dst_sr as f64 / src_sr as f64)).round() as usize;
    let mut out_l = Vec::with_capacity(expected_len + 1024);
    let mut out_r = Vec::with_capacity(expected_len + 1024);

    let total = channels[0].len();
    let mut pos = 0;
    while pos + chunk_size <= total {
        let wave = [&channels[0][pos..pos + chunk_size], &channels[1][pos..pos + chunk_size]];
        let res = resampler.process(&wave, None).context("resample chunk")?;
        out_l.extend_from_slice(&res[0]);
        out_r.extend_from_slice(&res[1]);
        pos += chunk_size;
    }

    if pos < total {
        let wave = [&channels[0][pos..total], &channels[1][pos..total]];
        let res = resampler.process_partial(Some(&wave), None).context("resample tail")?;
        out_l.extend_from_slice(&res[0]);
        out_r.extend_from_slice(&res[1]);
    }
    // Flush tail frames; SincFixedIn aligns output t=0 without extra front-trim.
    let flush = resampler.process_partial::<&[f32]>(None, None).context("resample flush")?;
    out_l.extend_from_slice(&flush[0]);
    out_r.extend_from_slice(&flush[1]);

    let end = expected_len.min(out_l.len());
    Ok([out_l[..end].to_vec(), out_r[..end].to_vec()])
}

#[cfg(test)]
mod resample_tests {
    use super::*;

    #[test]
    fn resample_impulse_alignment() {
        let mut l = vec![0.0f32; 48000];
        l[24000] = 1.0; // exact t = 0.500s at 48kHz -> must peak at sample 22050 at 44.1kHz
        let r = l.clone();
        let [ol, _] = resample_stereo(&[l, r], 48000, 44100).unwrap();
        let peak_idx = ol
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().partial_cmp(&b.1.abs()).unwrap())
            .unwrap()
            .0;
        let err = (peak_idx as isize) - 22050;
        assert!(err.abs() <= 1, "impulse landed at {peak_idx} (expected 22050, err={err})");
    }

    #[test]
    fn flac_roundtrip_non_multiple_block_size() {
        // 5000 samples (not divisible by 4096) exercises the trailing short block STREAMINFO fix.
        let n = 5000usize;
        let l: Vec<f32> = (0..n).map(|i| (i as f32 * 0.05).sin() * 0.5).collect();
        let r: Vec<f32> = (0..n).map(|i| (i as f32 * 0.03).cos() * 0.5).collect();
        let audio = StereoAudio {
            channels: [l.clone(), r.clone()],
            sample_rate: 44100,
        };
        let p = std::env::temp_dir().join("shackleford_flac_rt_test.flac");
        write_flac(&p, &audio, 16).expect("write flac");
        let dec = decode_stereo(&p, 44100).expect("decode flac via symphonia");
        let _ = std::fs::remove_file(&p);
        assert_eq!(dec.len(), n);
        let max_err = l
            .iter()
            .zip(&dec.channels[0])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-4, "max 16-bit FLAC roundtrip err: {max_err}");
    }
}

/// Write stereo audio as 32-bit float WAV (exact precision for null-testing & DSP).
pub fn write_wav_f32(path: &Path, audio: &StereoAudio) -> Result<()> {
    let spec = hound::WavSpec {
        channels: 2,
        sample_rate: audio.sample_rate,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut writer = hound::WavWriter::create(path, spec)
        .with_context(|| format!("create wav: {}", path.display()))?;
    for (&l, &r) in audio.channels[0].iter().zip(audio.channels[1].iter()) {
        writer.write_sample(l)?;
        writer.write_sample(r)?;
    }
    writer.finalize().context("finalize wav")?;
    Ok(())
}

/// Write stereo audio as 16-bit PCM WAV (matches UVR5's default PCM_16 output).
pub fn write_wav_i16(path: &Path, audio: &StereoAudio) -> Result<()> {
    let spec = hound::WavSpec {
        channels: 2,
        sample_rate: audio.sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec)
        .with_context(|| format!("create wav: {}", path.display()))?;
    for (&l, &r) in audio.channels[0].iter().zip(audio.channels[1].iter()) {
        let li = (l.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        let ri = (r.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        writer.write_sample(li)?;
        writer.write_sample(ri)?;
    }
    writer.finalize().context("finalize wav")?;
    Ok(())
}

/// Write stereo audio as lossless 24-bit (or 16-bit) FLAC in pure Rust (`flacenc`).
pub fn write_flac(path: &Path, audio: &StereoAudio, bits_per_sample: usize) -> Result<()> {
    let scale = match bits_per_sample {
        16 => 32767.0f64,
        24 => 8388607.0f64,
        other => bail!("unsupported FLAC bit depth: {other} (use 16 or 24)"),
    };
    let n = audio.len();
    let mut interleaved = Vec::with_capacity(n * 2);
    for i in 0..n {
        let l = (audio.channels[0][i] as f64).clamp(-1.0, 1.0) * scale;
        let r = (audio.channels[1][i] as f64).clamp(-1.0, 1.0) * scale;
        interleaved.push(l.round() as i32);
        interleaved.push(r.round() as i32);
    }

    let config = FlacConfig::default()
        .into_verified()
        .map_err(|(_, e)| anyhow::anyhow!("flac config verify: {e:?}"))?;
    let source = MemSource::from_samples(&interleaved, 2, bits_per_sample, audio.sample_rate as usize);
    let flac_stream = flacenc::encode_with_fixed_block_size(&config, source, config.block_size)
        .map_err(|e| anyhow::anyhow!("flac encode failed: {e:?}"))?;

    let mut sink = ByteSink::new();
    flac_stream
        .write(&mut sink)
        .map_err(|e| anyhow::anyhow!("flac bitstream write failed: {e:?}"))?;

    // RFC 9639 §8.2: For fixed-blocksize streams, STREAMINFO `min_block_size` excludes the short
    // trailing block and MUST equal `max_block_size`. `flacenc 0.5` writes the last block's length
    // into bytes 8..10, causing strict decoders (Symphonia, libFLAC seek) to treat the stream as
    // variable-blocksize. Patch bytes 8..10 = bytes 10..12 to make the header 100% spec-compliant.
    let mut bytes = sink.as_slice().to_vec();
    if bytes.len() >= 12 && &bytes[0..4] == b"fLaC" {
        bytes[8] = bytes[10];
        bytes[9] = bytes[11];
    }

    use std::io::Write;
    let file = File::create(path).with_context(|| format!("create flac: {}", path.display()))?;
    let mut writer = BufWriter::new(file);
    writer.write_all(&bytes)?;
    writer.flush()?;
    Ok(())
}

/// Compute lowercase hex SHA-256 of any file on disk.
pub fn sha256_file(path: &Path) -> Result<String> {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    let mut f = File::open(path).with_context(|| format!("open for sha256: {}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{b:02x}");
    }
    Ok(hex)
}

/// Compute a 64-bit perceptual spectral difference hash from stereo audio (middle 60% of track).
/// Robust across MP3 / FLAC / WAV re-encodes so different formats of the same song match in Strickland.
pub fn fingerprint_audio(audio: &StereoAudio) -> u64 {
    let n = audio.len();
    if n < 8192 {
        return 0;
    }
    let start = n / 5;
    let end = n - n / 5;
    let span = end - start;
    // 17 time slices -> 16 temporal deltas x 4 log-frequency bands = 64 bits
    const SLICES: usize = 17;
    const NFFT: usize = 2048;
    let mut planner = realfft::RealFftPlanner::<f32>::new();
    let r2c = planner.plan_fft_forward(NFFT);
    let mut in_buf = r2c.make_input_vec();
    let mut out_buf = r2c.make_output_vec();
    let mut scratch = r2c.make_scratch_vec();

    // Frequency bands (Hz) for 44.1kHz-ish audio: [150-500, 500-1400, 1400-3500, 3500-9000]
    let sr = audio.sample_rate as f32;
    let bin = |hz: f32| ((hz * NFFT as f32 / sr).round() as usize).clamp(1, NFFT / 2);
    let bands = [
        (bin(150.0), bin(500.0)),
        (bin(500.0), bin(1400.0)),
        (bin(1400.0), bin(3500.0)),
        (bin(3500.0), bin(9000.0)),
    ];

    let mut energies = [[0.0f64; 4]; SLICES];
    let slice_len = span / SLICES;
    for s in 0..SLICES {
        let s0 = start + s * slice_len;
        let s1 = (s0 + slice_len).min(end);
        let mut frames = 0usize;
        let step = ((s1 - s0) / 8).max(NFFT / 2);
        let mut pos = s0;
        while pos + NFFT <= s1 {
            for k in 0..NFFT {
                let w = 0.5 * (1.0 - (2.0 * std::f32::consts::PI * k as f32 / NFFT as f32).cos());
                in_buf[k] = 0.5 * (audio.channels[0][pos + k] + audio.channels[1][pos + k]) * w;
            }
            let _ = r2c.process_with_scratch(&mut in_buf, &mut out_buf, &mut scratch);
            for (b_idx, &(lo, hi)) in bands.iter().enumerate() {
                let mut e = 0.0f64;
                for c in &out_buf[lo..hi] {
                    e += (c.re as f64) * (c.re as f64) + (c.im as f64) * (c.im as f64);
                }
                energies[s][b_idx] += e;
            }
            frames += 1;
            pos += step;
        }
        let inv = 1.0 / frames.max(1) as f64;
        for b_idx in 0..4 {
            energies[s][b_idx] = (energies[s][b_idx] * inv + 1e-12).ln();
        }
    }

    let mut hash = 0u64;
    let mut bit = 0u32;
    for s in 0..(SLICES - 1) {
        for b in 0..4 {
            if energies[s + 1][b] > energies[s][b] {
                hash |= 1u64 << bit;
            }
            bit += 1;
        }
    }
    hash
}
