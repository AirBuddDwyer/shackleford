//! PyTorch-exact STFT / iSTFT for MDX23C & MDX-Net models.
//!
//! Matches `torch.stft(..., n_fft=8192, hop_length=1024, window=torch.hann_window(n_fft, periodic=True), center=True)`
//! and `torch.istft(..., center=True)` to <1e-6 float32 precision.

use std::f64::consts::PI;
use std::sync::Arc;

use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use realfft::num_complex::Complex;

pub struct StftProcessor {
    pub n_fft: usize,
    pub hop_length: usize,
    pub dim_f: usize,
    pub dim_t: usize,
    window: Vec<f32>,
    r2c: Arc<dyn RealToComplex<f32>>,
    c2r: Arc<dyn ComplexToReal<f32>>,
}

impl StftProcessor {
    pub fn new(n_fft: usize, hop_length: usize, dim_f: usize, dim_t: usize) -> Self {
        let mut planner = RealFftPlanner::<f32>::new();
        let r2c = planner.plan_fft_forward(n_fft);
        let c2r = planner.plan_fft_inverse(n_fft);

        // Periodic Hann window matching `torch.hann_window(n_fft, periodic=True)`
        let window: Vec<f32> = (0..n_fft)
            .map(|k| (0.5 * (1.0 - (2.0 * PI * k as f64 / n_fft as f64).cos())) as f32)
            .collect();

        Self {
            n_fft,
            hop_length,
            dim_f,
            dim_t,
            window,
            r2c,
            c2r,
        }
    }

    pub fn chunk_size(&self) -> usize {
        self.hop_length * (self.dim_t - 1)
    }

    /// Forward STFT on stereo chunk `[left, right]` of length `chunk_size()`.
    /// Returns flattened `[4, dim_f, dim_t]` in row-major order:
    /// channel 0 = L_re, channel 1 = L_im, channel 2 = R_re, channel 3 = R_im.
    pub fn forward_stereo(&self, left: &[f32], right: &[f32]) -> Vec<f32> {
        let chunk_len = self.chunk_size();
        debug_assert_eq!(left.len(), chunk_len);
        debug_assert_eq!(right.len(), chunk_len);

        let pad = self.n_fft / 2;
        let padded_len = chunk_len + 2 * pad;
        let n_bins = self.n_fft / 2 + 1;
        let plane = self.dim_f * self.dim_t;
        let mut out = vec![0.0f32; 4 * plane];

        let mut padded = vec![0.0f32; padded_len];
        let mut frame_buf = self.r2c.make_input_vec();
        let mut spec_buf = self.r2c.make_output_vec();
        let mut scratch = self.r2c.make_scratch_vec();

        for (ch_idx, sig) in [left, right].iter().enumerate() {
            reflect_pad(sig, pad, &mut padded);
            let re_base = (ch_idx * 2) * plane;
            let im_base = (ch_idx * 2 + 1) * plane;

            for t in 0..self.dim_t {
                let start = t * self.hop_length;
                for k in 0..self.n_fft {
                    frame_buf[k] = padded[start + k] * self.window[k];
                }
                self.r2c
                    .process_with_scratch(&mut frame_buf, &mut spec_buf, &mut scratch)
                    .expect("r2c fft");
                debug_assert_eq!(spec_buf.len(), n_bins);
                for f in 0..self.dim_f {
                    let idx = f * self.dim_t + t;
                    out[re_base + idx] = spec_buf[f].re;
                    out[im_base + idx] = spec_buf[f].im;
                }
            }
        }
        out
    }

    /// Inverse iSTFT from one stem's flattened `[4, dim_f, dim_t]` spectrogram.
    /// Returns `[left, right]` each of length `chunk_size()`.
    pub fn inverse_stereo(&self, spec: &[f32]) -> [Vec<f32>; 2] {
        let plane = self.dim_f * self.dim_t;
        debug_assert_eq!(spec.len(), 4 * plane);

        let pad = self.n_fft / 2;
        let chunk_len = self.chunk_size();
        let full_len = self.n_fft + (self.dim_t - 1) * self.hop_length;
        debug_assert_eq!(full_len, chunk_len + 2 * pad);

        let n_bins = self.n_fft / 2 + 1;
        let inv_n = 1.0f32 / self.n_fft as f32;

        // Precompute window-squared overlap normalization once
        let mut win_sq = vec![0.0f32; full_len];
        for t in 0..self.dim_t {
            let start = t * self.hop_length;
            for k in 0..self.n_fft {
                let w = self.window[k];
                win_sq[start + k] += w * w;
            }
        }

        let mut spec_buf = self.c2r.make_input_vec();
        let mut time_buf = self.c2r.make_output_vec();
        let mut scratch = self.c2r.make_scratch_vec();

        let mut out_channels: [Vec<f32>; 2] = [vec![0.0f32; chunk_len], vec![0.0f32; chunk_len]];
        let mut accum = vec![0.0f32; full_len];

        for ch_idx in 0..2 {
            accum.fill(0.0);
            let re_base = (ch_idx * 2) * plane;
            let im_base = (ch_idx * 2 + 1) * plane;

            for t in 0..self.dim_t {
                spec_buf.fill(Complex::new(0.0, 0.0));
                for f in 0..self.dim_f {
                    let idx = f * self.dim_t + t;
                    spec_buf[f] = Complex::new(spec[re_base + idx], spec[im_base + idx]);
                }
                // Enforce purely real DC & Nyquist bins (realfft requirement)
                spec_buf[0].im = 0.0;
                spec_buf[n_bins - 1].im = 0.0;

                self.c2r
                    .process_with_scratch(&mut spec_buf, &mut time_buf, &mut scratch)
                    .expect("c2r fft");

                let start = t * self.hop_length;
                for k in 0..self.n_fft {
                    accum[start + k] += time_buf[k] * inv_n * self.window[k];
                }
            }

            let dst = &mut out_channels[ch_idx];
            for i in 0..chunk_len {
                let denom = win_sq[pad + i];
                dst[i] = if denom > 1e-11 { accum[pad + i] / denom } else { 0.0 };
            }
        }

        out_channels
    }
}

/// PyTorch-exact 1D reflect padding: `pad` samples mirrored around boundary endpoints (not repeating endpoint).
fn reflect_pad(src: &[f32], pad: usize, dst: &mut [f32]) {
    let n = src.len();
    debug_assert_eq!(dst.len(), n + 2 * pad);
    debug_assert!(pad < n, "reflect pad must be < signal length");
    for i in 0..pad {
        dst[i] = src[pad - i];
    }
    dst[pad..pad + n].copy_from_slice(src);
    for i in 0..pad {
        dst[pad + n + i] = src[n - 2 - i];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stft_istft_roundtrip_mdx23c() {
        let stft = StftProcessor::new(8192, 1024, 4096, 256);
        let n = stft.chunk_size();
        // Band-limited synthetic signal (below Nyquist so dropping bin 4096 has negligible energy)
        let left: Vec<f32> = (0..n)
            .map(|i| {
                let t = i as f32 / 44100.0;
                0.4 * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
                    + 0.3 * (2.0 * std::f32::consts::PI * 1760.0 * t).cos()
            })
            .collect();
        let right: Vec<f32> = (0..n)
            .map(|i| {
                let t = i as f32 / 44100.0;
                0.5 * (2.0 * std::f32::consts::PI * 330.0 * t).sin()
            })
            .collect();

        let spec = stft.forward_stereo(&left, &right);
        let [rec_l, rec_r] = stft.inverse_stereo(&spec);

        let max_err_l = left.iter().zip(&rec_l).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let max_err_r = right.iter().zip(&rec_r).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_err_l < 1e-4, "left roundtrip err too high: {max_err_l}");
        assert!(max_err_r < 1e-4, "right roundtrip err too high: {max_err_r}");
    }
}
