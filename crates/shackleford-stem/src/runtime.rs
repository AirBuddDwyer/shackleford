//! Dynamic discovery and preloading of ONNX Runtime + CUDA 13 / cuDNN 9 shared libraries.
//!
//! Keeps `shackleford` self-contained without requiring wrapper scripts or LD_LIBRARY_PATH hacks.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use anyhow::{Context, Result, bail};
use libloading::os::unix::{Library, RTLD_GLOBAL, RTLD_NOW};

static PRELOADED: OnceLock<Vec<Library>> = OnceLock::new();

/// Candidate directories containing CUDA 13 & cuDNN 9 shared libraries.
fn cuda_lib_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(extra) = std::env::var("SHACKLEFORD_CUDA_LIB_DIR") {
        for p in extra.split(':') {
            if !p.is_empty() {
                dirs.push(PathBuf::from(p));
            }
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let base = PathBuf::from(home)
            .join(".local/share/ultimatevocalremovergui/.venv/lib/python3.10/site-packages/nvidia");
        dirs.push(base.join("cu13/lib"));
        dirs.push(base.join("cudnn/lib"));
    }
    dirs.push(PathBuf::from("/opt/cuda/lib64"));
    dirs.push(PathBuf::from("/usr/local/cuda/lib64"));
    dirs.push(PathBuf::from("/usr/lib"));
    dirs
}

/// Candidate paths for `libonnxruntime.so` (matching `ort` 2.0.0-rc.12 / ORT 1.24).
fn ort_dylib_candidates() -> Vec<PathBuf> {
    let mut cands = Vec::new();
    if let Ok(p) = std::env::var("ORT_DYLIB_PATH") {
        cands.push(PathBuf::from(p));
    }
    cands.push(PathBuf::from("/usr/lib/voxtype/cuda-13/libonnxruntime.so"));
    cands.push(PathBuf::from("/usr/lib/voxtype/cuda-13/libonnxruntime.so.1.24.4"));
    cands.push(PathBuf::from("/usr/lib/libonnxruntime.so"));
    cands
}

/// Preload CUDA 13 + cuDNN 9 libs with RTLD_GLOBAL so `libonnxruntime_providers_cuda.so` resolves
/// its symbols cleanly without needing `LD_LIBRARY_PATH`.
pub fn init_ort_runtime(use_cuda: bool) -> Result<PathBuf> {
    if use_cuda {
        let _ = PRELOADED.get_or_init(|| {
            let dirs = cuda_lib_dirs();
            let wanted = [
                "libcudart.so.13",
                "libcublasLt.so.13",
                "libcublas.so.13",
                "libcufft.so.12",
                "libcurand.so.10",
                "libcudnn.so.9",
                "libcudnn_ops.so.9",
                "libcudnn_cnn.so.9",
                "libcudnn_adv.so.9",
                "libcudnn_graph.so.9",
                "libcudnn_heuristic.so.9",
                "libcudnn_engines_precompiled.so.9",
                "libcudnn_engines_runtime_compiled.so.9",
            ];
            let mut loaded = Vec::new();
            for lib_name in wanted {
                for dir in &dirs {
                    let path = dir.join(lib_name);
                    if path.is_file() {
                        // SAFETY: Loading standard NVIDIA CUDA/cuDNN shared libraries globally so
                        // ONNX Runtime's CUDA provider can resolve them dynamically.
                        if let Ok(lib) = unsafe { Library::open(Some(&path), RTLD_NOW | RTLD_GLOBAL) } {
                            loaded.push(lib);
                            break;
                        }
                    }
                }
            }
            loaded
        });
    }

    let dylib = ort_dylib_candidates()
        .into_iter()
        .find(|p| p.is_file())
        .context("could not find libonnxruntime.so (set ORT_DYLIB_PATH)")?;

    ort::init_from(&dylib)
        .with_context(|| format!("load ONNX Runtime from {}", dylib.display()))?
        .commit();

    Ok(dylib)
}

pub fn resolve_model_path(toml_path: &Path, onnx_rel: &str) -> Result<PathBuf> {
    let p = Path::new(onnx_rel);
    if p.is_absolute() && p.is_file() {
        return Ok(p.to_path_buf());
    }
    let beside = toml_path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join(p);
    if beside.is_file() {
        return Ok(beside);
    }
    // Fallback search in standard local UVR5 / Hankifier model caches
    if let (Ok(home), Some(fname)) = (std::env::var("HOME"), p.file_name()) {
        let h = PathBuf::from(home);
        for dir in [
            h.join(".cache/hankifier/separator-models"),
            h.join(".local/share/ultimatevocalremovergui/models/MDX_Net_Models"),
        ] {
            let cand = dir.join(fname);
            if cand.is_file() {
                return Ok(cand);
            }
        }
    }
    bail!("ONNX model file not found: {}", beside.display());
}
