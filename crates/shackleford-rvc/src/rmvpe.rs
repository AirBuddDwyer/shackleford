//! PyTorch-exact RMVPE log-mel frontend, ONNX inference, and 9-bin local-average cents F0 decoder.

use std::path::Path;

use anyhow::{Context, Result, bail};
use ndarray::Array3;
use ort::session::Session;
use ort::value::TensorRef;
use realfft::RealFftPlanner;

const N_FFT: usize = 1024;
const HOP_LENGTH: usize = 160;
const N_MELS: usize = 128;
const N_BINS: usize = N_FFT / 2 + 1; // 513

pub struct RmvpeExtractor {
    session: Session,
    /// Row-major `[128, 513]` Slaney mel filterbank exported from librosa/PyTorch.
    mel_basis: Vec<f32>,
    /// Periodic Hann window of length 1024.
    hann: Vec<f32>,
    /// Padded 368-entry cents mapping (`[0,0,0,0, 1997.3794..., 0,0,0,0]`).
    cents_mapping: [f64; 368],
}

impl RmvpeExtractor {
    pub fn new(session: Session, mel_basis_path: &Path) -> Result<Self> {
        let raw = std::fs::read(mel_basis_path)
            .with_context(|| format!("read RMVPE mel basis: {}", mel_basis_path.display()))?;
        if raw.len() != N_MELS * N_BINS * 4 {
            bail!(
                "unexpected RMVPE mel basis size: {} bytes (expected {})",
                raw.len(),
                N_MELS * N_BINS * 4
            );
        }
        let mut mel_basis = Vec::with_capacity(N_MELS * N_BINS);
        for c in raw.chunks_exact(4) {
            mel_basis.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }

        // Periodic Hann window matching `torch.hann_window(1024)` (periodic=True default)
        let hann: Vec<f32> = (0..N_FFT)
            .map(|n| 0.5 * (1.0 - (2.0 * std::f64::consts::PI * n as f64 / N_FFT as f64).cos()) as f32)
            .collect();

        let mut cents_mapping = [0.0f64; 368];
        for i in 0..360 {
            cents_mapping[i + 4] = 20.0 * (i as f64) + 1997.3794084376191;
        }

        Ok(Self {
            session,
            mel_basis,
            hann,
            cents_mapping,
        })
    }

    /// Compute log-mel spectrogram `[128, t_pad]` matching `infer/rmvpe.py::MelSpectrogram`.
    pub fn extract_log_mel(&self, audio_16k: &[f32]) -> (Vec<f32>, usize, usize) {
        let pad = N_FFT / 2;
        let padded = reflect_pad_1d(audio_16k, pad, pad);
        let n_frames = (padded.len() - N_FFT) / HOP_LENGTH + 1;
        let n_pad = 32 * ((n_frames - 1) / 32 + 1) - n_frames;
        let t_pad = n_frames + n_pad;

        let mut planner = RealFftPlanner::<f32>::new();
        let r2c = planner.plan_fft_forward(N_FFT);
        let mut in_buf = r2c.make_input_vec();
        let mut out_buf = r2c.make_output_vec();
        let mut scratch = r2c.make_scratch_vec();

        // Output `[128, t_pad]` zero-initialized (the trailing `n_pad` frames stay 0.0, exact match to F.pad constant 0)
        let mut mel = vec![0.0f32; N_MELS * t_pad];
        let mut mag = vec![0.0f32; N_BINS];

        for t in 0..n_frames {
            let off = t * HOP_LENGTH;
            for k in 0..N_FFT {
                in_buf[k] = padded[off + k] * self.hann[k];
            }
            let _ = r2c.process_with_scratch(&mut in_buf, &mut out_buf, &mut scratch);
            for b in 0..N_BINS {
                let c = out_buf[b];
                mag[b] = (c.re * c.re + c.im * c.im).sqrt();
            }
            for m in 0..N_MELS {
                let row = &self.mel_basis[m * N_BINS..(m + 1) * N_BINS];
                let mut acc = 0.0f32;
                for b in 0..N_BINS {
                    acc += row[b] * mag[b];
                }
                mel[m * t_pad + t] = acc.max(1e-5).ln();
            }
        }

        (mel, n_frames, t_pad)
    }

    /// Infer F0 contour (Hz, 0.0 = unvoiced) at 10 ms (160-sample @ 16 kHz) hop.
    pub fn infer_f0(&mut self, audio_16k: &[f32], thred: f32) -> Result<Vec<f32>> {
        let (mel_flat, n_frames, t_pad) = self.extract_log_mel(audio_16k);
        let mel_arr = Array3::from_shape_vec((1, N_MELS, t_pad), mel_flat)
            .context("shape RMVPE mel tensor")?;
        let mel_tensor = TensorRef::from_array_view(mel_arr.view())?;
        let outputs = self.session.run(ort::inputs!["mel" => mel_tensor])?;
        let (_, sal) = outputs[0].try_extract_tensor::<f32>()?;

        // `sal` is `[1, t_pad, 360]`, decode first `n_frames` frames
        let mut f0 = Vec::with_capacity(n_frames);
        let mut padded_row = [0.0f64; 368];
        for t in 0..n_frames {
            let row = &sal[t * 360..(t + 1) * 360];
            let mut max_idx = 0usize;
            let mut max_val = f32::NEG_INFINITY;
            for (i, &v) in row.iter().enumerate() {
                if v > max_val {
                    max_val = v;
                    max_idx = i;
                }
                padded_row[i + 4] = v as f64;
            }
            if max_val <= thred {
                f0.push(0.0);
                continue;
            }
            let center = max_idx + 4;
            let mut prod = 0.0f64;
            let mut wsum = 0.0f64;
            for j in (center - 4)..=(center + 4) {
                prod += padded_row[j] * self.cents_mapping[j];
                wsum += padded_row[j];
            }
            let cents = if wsum > 0.0 { prod / wsum } else { 0.0 };
            let hz = 10.0 * (2.0f64).powf(cents / 1200.0);
            f0.push(if (hz - 10.0).abs() < 1e-6 { 0.0 } else { hz as f32 });
        }

        Ok(f0)
    }
}

/// 1D reflection padding matching PyTorch `F.pad(..., mode='reflect')`.
pub fn reflect_pad_1d(x: &[f32], pad_l: usize, pad_r: usize) -> Vec<f32> {
    let n = x.len();
    let mut out = Vec::with_capacity(pad_l + n + pad_r);
    if n <= 1 {
        out.resize(pad_l + n + pad_r, if n == 1 { x[0] } else { 0.0 });
        return out;
    }
    let reflect_idx = |mut idx: isize| -> usize {
        let max_i = (n - 1) as isize;
        while idx < 0 || idx > max_i {
            if idx < 0 {
                idx = -idx;
            }
            if idx > max_i {
                idx = 2 * max_i - idx;
            }
        }
        idx as usize
    };
    for i in (1..=pad_l).rev() {
        out.push(x[reflect_idx(-(i as isize))]);
    }
    out.extend_from_slice(x);
    for i in 1..=pad_r {
        out.push(x[reflect_idx((n - 1 + i) as isize)]);
    }
    out
}
