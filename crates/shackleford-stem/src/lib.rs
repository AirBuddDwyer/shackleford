//! Native Rust GPU stem separation (MDX23C & MDX-Net) via ONNX Runtime CUDA.

pub mod runtime;

use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use ndarray::Array4;
use ort::execution_providers::CUDAExecutionProvider;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::TensorRef;
use serde::Deserialize;
use shackleford_audio::StereoAudio;
use shackleford_audio::stft::StftProcessor;

fn default_input_name() -> String {
    "spec_in".to_string()
}

fn default_compensate() -> f32 {
    1.0
}

#[derive(Debug, Clone, Deserialize)]
pub struct ModelConfig {
    pub name: String,
    pub onnx: String,
    #[serde(default = "default_input_name")]
    pub input_name: String,
    pub sample_rate: u32,
    pub num_channels: usize,
    pub n_fft: usize,
    pub hop_length: usize,
    pub dim_f: usize,
    pub dim_t: usize,
    pub default_overlap: usize,
    #[serde(default = "default_compensate")]
    pub compensate: f32,
    pub stems: Vec<String>,
    #[serde(default)]
    pub subtract_instrumental: bool,
    /// Single-stem MDX-Net mode (e.g. `UVR_MDXNET_KARA_2.onnx`): ONNX outputs 1 stem (`[1, 4, F, T]`),
    /// scaled by `compensate`, and `stems[1]` is derived as `mix - stems[0]`.
    #[serde(default)]
    pub single_stem_subtract: bool,
}

#[derive(Debug)]
pub struct StemResult {
    pub stems: Vec<(String, StereoAudio)>,
    pub chunks: usize,
    pub elapsed_secs: f64,
    pub provider: &'static str,
}

pub struct Stemmer {
    pub config: ModelConfig,
    session: Session,
    stft: StftProcessor,
    provider: &'static str,
}

impl Stemmer {
    pub fn load(config_path: &Path, force_cpu: bool, onnx_override: Option<&Path>) -> Result<Self> {
        let text = std::fs::read_to_string(config_path)
            .with_context(|| format!("read model config: {}", config_path.display()))?;
        let config: ModelConfig = toml::from_str(&text)
            .with_context(|| format!("parse model config: {}", config_path.display()))?;

        let onnx_path = match onnx_override {
            Some(p) => p.to_path_buf(),
            None => runtime::resolve_model_path(config_path, &config.onnx)?,
        };

        runtime::init_ort_runtime(!force_cpu)?;

        let mut provider = "CPU";
        let mut builder = Session::builder()
            .map_err(|e| anyhow::anyhow!("create ORT session builder: {e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow::anyhow!("set ORT opt level: {e}"))?
            .with_memory_pattern(false)
            .map_err(|e| anyhow::anyhow!("disable ORT memory pattern: {e}"))?;

        let session = if !force_cpu {
            let cuda_ep = CUDAExecutionProvider::default()
                .with_device_id(0)
                .with_conv_algorithm_search(ort::execution_providers::cuda::ConvAlgorithmSearch::Heuristic)
                .with_conv_max_workspace(false)
                .build();
            match builder.with_execution_providers([cuda_ep]) {
                Ok(mut b) => {
                    provider = "CUDA";
                    b.commit_from_file(&onnx_path)
                        .map_err(|e| anyhow::anyhow!("load ONNX session (CUDA) {}: {e}", onnx_path.display()))?
                }
                Err(e) => {
                    eprintln!("shackleford-stem: CUDA EP unavailable ({e}), falling back to CPU");
                    Session::builder()
                        .map_err(|e| anyhow::anyhow!("create CPU session builder: {e}"))?
                        .with_optimization_level(GraphOptimizationLevel::Level3)
                        .map_err(|e| anyhow::anyhow!("set CPU opt level: {e}"))?
                        .commit_from_file(&onnx_path)
                        .map_err(|e| anyhow::anyhow!("load ONNX session (CPU) {}: {e}", onnx_path.display()))?
                }
            }
        } else {
            builder
                .commit_from_file(&onnx_path)
                .map_err(|e| anyhow::anyhow!("load ONNX session (CPU) {}: {e}", onnx_path.display()))?
        };

        let stft = StftProcessor::new(config.n_fft, config.hop_length, config.dim_f, config.dim_t);

        Ok(Self {
            config,
            session,
            stft,
            provider,
        })
    }

    pub fn provider(&self) -> &'static str {
        self.provider
    }

    /// Separate stereo audio using UVR5-exact MDX23C chunking & overlap-add.
    pub fn separate<F>(
        &mut self,
        mix: &StereoAudio,
        overlap: Option<usize>,
        subtract_override: Option<bool>,
        mut on_progress: F,
    ) -> Result<StemResult>
    where
        F: FnMut(usize, usize),
    {
        if mix.sample_rate != self.config.sample_rate {
            bail!(
                "sample rate mismatch: audio is {} Hz, model expects {} Hz",
                mix.sample_rate,
                self.config.sample_rate
            );
        }

        let t0 = Instant::now();
        let overlap = overlap.unwrap_or(self.config.default_overlap).max(1);
        let subtract_inst = subtract_override.unwrap_or(self.config.subtract_instrumental);
        let chunk_size = self.stft.chunk_size();
        let hop_size = chunk_size / overlap;
        let mix_len = mix.len();

        // Exact UVR5 `SeperateMDXC.demix` padding:
        // pad_size = hop_size - (mix_len - chunk_size) % hop_size  (Python floor-mod!)
        let rem = (mix_len as isize - chunk_size as isize).rem_euclid(hop_size as isize) as usize;
        let pad_size = hop_size - rem;
        let left_pad = chunk_size - hop_size;
        let right_pad = pad_size + chunk_size - hop_size;
        let padded_len = left_pad + mix_len + right_pad;

        let mut padded_l = vec![0.0f32; padded_len];
        let mut padded_r = vec![0.0f32; padded_len];
        padded_l[left_pad..left_pad + mix_len].copy_from_slice(&mix.channels[0]);
        padded_r[left_pad..left_pad + mix_len].copy_from_slice(&mix.channels[1]);

        let num_chunks = (padded_len - chunk_size) / hop_size + 1;
        let single_stem = self.config.single_stem_subtract;
        let out_stems = if single_stem { 1 } else { self.config.stems.len() };
        let mut acc: Vec<[Vec<f32>; 2]> = (0..out_stems)
            .map(|_| [vec![0.0f32; padded_len], vec![0.0f32; padded_len]])
            .collect();

        let dim_f = self.config.dim_f;
        let dim_t = self.config.dim_t;
        let stem_plane = 4 * dim_f * dim_t;
        let in_name = self.config.input_name.as_str();

        for c in 0..num_chunks {
            let start = c * hop_size;
            let spec_flat = self.stft.forward_stereo(
                &padded_l[start..start + chunk_size],
                &padded_r[start..start + chunk_size],
            );
            let input_arr = Array4::from_shape_vec((1, 4, dim_f, dim_t), spec_flat)
                .context("shape input spectrogram")?;
            let input_tensor = TensorRef::from_array_view(input_arr.view())?;
            let outputs = self.session.run(ort::inputs![in_name => input_tensor])?;
            let (_, out_slice) = outputs[0].try_extract_tensor::<f32>()?;

            if out_slice.len() != out_stems * stem_plane {
                bail!(
                    "unexpected output tensor size: got {}, expected {}",
                    out_slice.len(),
                    out_stems * stem_plane
                );
            }

            for s in 0..out_stems {
                let s_spec = &out_slice[s * stem_plane..(s + 1) * stem_plane];
                let [wl, wr] = self.stft.inverse_stereo(s_spec);
                let [acc_l, acc_r] = &mut acc[s];
                let dst_l = &mut acc_l[start..start + chunk_size];
                let dst_r = &mut acc_r[start..start + chunk_size];
                for i in 0..chunk_size {
                    dst_l[i] += wl[i];
                    dst_r[i] += wr[i];
                }
            }
            on_progress(c + 1, num_chunks);
        }

        let scale = self.config.compensate / overlap as f32;
        let mut stems: Vec<(String, StereoAudio)> = Vec::with_capacity(self.config.stems.len());
        for s in 0..out_stems {
            let mut l = Vec::with_capacity(mix_len);
            let mut r = Vec::with_capacity(mix_len);
            for i in 0..mix_len {
                l.push(acc[s][0][left_pad + i] * scale);
                r.push(acc[s][1][left_pad + i] * scale);
            }
            stems.push((
                self.config.stems[s].clone(),
                StereoAudio {
                    channels: [l, r],
                    sample_rate: self.config.sample_rate,
                },
            ));
        }

        if single_stem && self.config.stems.len() >= 2 {
            let p_l = &stems[0].1.channels[0];
            let p_r = &stems[0].1.channels[1];
            let sec_l: Vec<f32> = mix.channels[0].iter().zip(p_l).map(|(m, p)| m - p).collect();
            let sec_r: Vec<f32> = mix.channels[1].iter().zip(p_r).map(|(m, p)| m - p).collect();
            stems.push((
                self.config.stems[1].clone(),
                StereoAudio {
                    channels: [sec_l, sec_r],
                    sample_rate: self.config.sample_rate,
                },
            ));
        }

        // Optional UVR5 subtraction mode: Instrumental = mix - Vocals
        if subtract_inst && stems.len() == 2 && stems[0].0 == "Vocals" && stems[1].0 == "Instrumental" {
            let voc_l = &stems[0].1.channels[0];
            let voc_r = &stems[0].1.channels[1];
            let inst_l: Vec<f32> = mix.channels[0].iter().zip(voc_l).map(|(m, v)| m - v).collect();
            let inst_r: Vec<f32> = mix.channels[1].iter().zip(voc_r).map(|(m, v)| m - v).collect();
            stems[1].1.channels = [inst_l, inst_r];
        }

        Ok(StemResult {
            stems,
            chunks: num_chunks,
            elapsed_secs: t0.elapsed().as_secs_f64(),
            provider: self.provider,
        })
    }
}
