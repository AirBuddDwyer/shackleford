//! Pure-Rust FAISS `IndexIVFFlat` (`IwFl`) binary reader and parallel kNN feature blender.
//!
//! Eliminates the C++/Python `faiss` runtime dependency: reads standard RVC `.index` files
//! directly and performs exact L2 kNN lookup + inverse-distance-squared weighted blending.

use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use anyhow::{Context, Result, bail};
use rayon::prelude::*;

/// In-memory representation of a FAISS `IndexIVFFlat` (`IwFl`) index.
#[derive(Debug)]
pub struct FaissIvfFlat {
    pub d: usize,
    pub ntotal: usize,
    pub nlist: usize,
    pub nprobe: usize,
    /// Coarse centroids, row-major `[nlist, d]`.
    pub centroids: Vec<f32>,
    /// Inverted lists: `lists[i]` holds `count_i * d` floats.
    pub lists: Vec<Vec<f32>>,
}

fn read_bytes<const N: usize>(r: &mut impl Read) -> Result<[u8; N]> {
    let mut buf = [0u8; N];
    r.read_exact(&mut buf)?;
    Ok(buf)
}

fn read_u8(r: &mut impl Read) -> Result<u8> {
    Ok(read_bytes::<1>(r)?[0])
}
fn read_i32(r: &mut impl Read) -> Result<i32> {
    Ok(i32::from_le_bytes(read_bytes::<4>(r)?))
}
fn read_i64(r: &mut impl Read) -> Result<i64> {
    Ok(i64::from_le_bytes(read_bytes::<8>(r)?))
}
fn read_u64(r: &mut impl Read) -> Result<u64> {
    Ok(u64::from_le_bytes(read_bytes::<8>(r)?))
}

fn read_f32_vec(r: &mut impl Read, n: usize) -> Result<Vec<f32>> {
    let mut raw = vec![0u8; n * 4];
    r.read_exact(&mut raw)?;
    let mut out = Vec::with_capacity(n);
    for chunk in raw.chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(out)
}

fn skip_bytes(r: &mut impl Read, mut n: usize) -> Result<()> {
    let mut buf = [0u8; 8192];
    while n > 0 {
        let take = n.min(buf.len());
        r.read_exact(&mut buf[..take])?;
        n -= take;
    }
    Ok(())
}

impl FaissIvfFlat {
    /// Load a FAISS `IndexIVFFlat` (`.index`) file from disk.
    pub fn load(path: &Path) -> Result<Self> {
        let file = File::open(path)
            .with_context(|| format!("open FAISS index: {}", path.display()))?;
        let mut r = BufReader::new(file);

        let magic = read_bytes::<4>(&mut r)?;
        if &magic != b"IwFl" {
            bail!(
                "unsupported FAISS index magic {:?} in {} (expected IwFl / IndexIVFFlat)",
                std::str::from_utf8(&magic).unwrap_or("????"),
                path.display()
            );
        }

        let d = read_i32(&mut r)? as usize;
        let ntotal = read_i64(&mut r)? as usize;
        let _dummy1 = read_i64(&mut r)?;
        let _dummy2 = read_i64(&mut r)?;
        let _is_trained = read_u8(&mut r)?;
        let _metric = read_i32(&mut r)?;
        let nlist = read_i64(&mut r)? as usize;
        let nprobe = (read_i64(&mut r)? as usize).max(1);

        // Coarse quantizer (IndexFlatL2 = "IxF2", or IndexFlatIP = "IxFI")
        let q_magic = read_bytes::<4>(&mut r)?;
        if &q_magic != b"IxF2" && &q_magic != b"IxFI" {
            bail!(
                "unsupported FAISS coarse quantizer {:?} in {}",
                std::str::from_utf8(&q_magic).unwrap_or("????"),
                path.display()
            );
        }
        let q_d = read_i32(&mut r)? as usize;
        let q_ntotal = read_i64(&mut r)? as usize;
        let _q_dummy1 = read_i64(&mut r)?;
        let _q_dummy2 = read_i64(&mut r)?;
        let _q_trained = read_u8(&mut r)?;
        let _q_metric = read_i32(&mut r)?;
        let n_floats = read_u64(&mut r)? as usize;
        if q_d != d || n_floats != q_ntotal * d {
            bail!(
                "FAISS quantizer mismatch in {}: d={d}/{q_d}, n_floats={n_floats}, q_ntotal={q_ntotal}",
                path.display()
            );
        }
        let centroids = read_f32_vec(&mut r, n_floats)?;

        // DirectMap
        let dm_type = read_u8(&mut r)?;
        let dm_arr_len = read_u64(&mut r)? as usize;
        if dm_arr_len > 0 {
            skip_bytes(&mut r, dm_arr_len * 8)?;
        }
        if dm_type == 2 {
            // Hashtable: vector of (int64, int64) pairs
            let ht_len = read_u64(&mut r)? as usize;
            if ht_len > 0 {
                skip_bytes(&mut r, ht_len * 16)?;
            }
        }

        // Inverted lists ("ilar" = ArrayInvertedLists)
        let inv_magic = read_bytes::<4>(&mut r)?;
        if &inv_magic != b"ilar" {
            bail!(
                "unsupported FAISS inverted lists {:?} in {}",
                std::str::from_utf8(&inv_magic).unwrap_or("????"),
                path.display()
            );
        }
        let inv_nlist = read_u64(&mut r)? as usize;
        let code_size = read_u64(&mut r)? as usize;
        if inv_nlist != nlist || code_size != d * 4 {
            bail!(
                "FAISS inverted list header mismatch in {}: nlist={inv_nlist}/{nlist}, code_size={code_size}/{}",
                path.display(),
                d * 4
            );
        }

        let list_type = read_bytes::<4>(&mut r)?;
        let mut sizes = vec![0usize; nlist];
        if &list_type == b"full" {
            let sizes_len = read_u64(&mut r)? as usize;
            if sizes_len != nlist {
                bail!("FAISS full sizes_len mismatch: {sizes_len} != {nlist}");
            }
            for s in sizes.iter_mut() {
                *s = read_u64(&mut r)? as usize;
            }
        } else if &list_type == b"sprs" {
            let pairs_len = read_u64(&mut r)? as usize;
            for _ in 0..(pairs_len / 2) {
                let idx = read_u64(&mut r)? as usize;
                let sz = read_u64(&mut r)? as usize;
                if idx < nlist {
                    sizes[idx] = sz;
                }
            }
        } else {
            bail!(
                "unsupported FAISS list_type {:?} in {}",
                std::str::from_utf8(&list_type).unwrap_or("????"),
                path.display()
            );
        }

        let mut lists = Vec::with_capacity(nlist);
        for &sz in &sizes {
            if sz == 0 {
                lists.push(Vec::new());
            } else {
                let vecs = read_f32_vec(&mut r, sz * d)?;
                // Skip sz int64 IDs (we retrieve vectors directly from the list)
                skip_bytes(&mut r, sz * 8)?;
                lists.push(vecs);
            }
        }

        Ok(Self {
            d,
            ntotal,
            nlist,
            nprobe,
            centroids,
            lists,
        })
    }

    /// Search for the `k` nearest neighbors of `query` (length `self.d`), returning
    /// `(squared_l2_dist, vector_slice)` sorted ascending by distance.
    pub fn search_one<'a>(&'a self, query: &[f32], k: usize, nprobe: usize) -> Vec<(f32, &'a [f32])> {
        let d = self.d;
        let np = nprobe.max(1).min(self.nlist);

        // 1. Find `np` nearest coarse centroids
        let mut best_lists: Vec<(f32, usize)> = Vec::with_capacity(np);
        for c_idx in 0..self.nlist {
            let cent = &self.centroids[c_idx * d..(c_idx + 1) * d];
            let dist = l2_sq(query, cent);
            if best_lists.len() < np {
                best_lists.push((dist, c_idx));
                if best_lists.len() == np {
                    best_lists.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                }
            } else if dist < best_lists[np - 1].0 {
                best_lists[np - 1] = (dist, c_idx);
                best_lists.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            }
        }
        if best_lists.len() < np {
            best_lists.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        }

        // 2. Scan all vectors in selected inverted lists, keeping top `k`
        let mut top: Vec<(f32, &'a [f32])> = Vec::with_capacity(k);
        for &(_, list_idx) in &best_lists {
            let list = &self.lists[list_idx];
            if list.is_empty() {
                continue;
            }
            for vec_slice in list.chunks_exact(d) {
                let dist = l2_sq(query, vec_slice);
                if top.len() < k {
                    top.push((dist, vec_slice));
                    if top.len() == k {
                        top.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                    }
                } else if dist < top[k - 1].0 {
                    top[k - 1] = (dist, vec_slice);
                    // Maintain sorted order (k=8 is tiny, linear bubble-down is fastest)
                    let mut j = k - 1;
                    while j > 0 && top[j].0 < top[j - 1].0 {
                        top.swap(j, j - 1);
                        j -= 1;
                    }
                }
            }
        }
        if top.len() < k {
            top.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        }
        top
    }

    /// Blend HuBERT feature matrix `[n_frames, d]` in-place using RVC's exact formula:
    /// `w_i = (1 / score_i)^2; w /= sum(w); feats = index_rate * sum(w_i * v_i) + (1 - index_rate) * feats`.
    pub fn blend_features(&self, feats: &mut [f32], index_rate: f32, k: usize) -> Result<()> {
        if self.ntotal == 0 || index_rate <= 0.0 {
            return Ok(());
        }
        let d = self.d;
        if feats.len() % d != 0 {
            bail!(
                "feature buffer length {} not divisible by index dim {d}",
                feats.len()
            );
        }
        let nprobe = self.nprobe;
        let inv_rate = 1.0 - index_rate;

        feats.par_chunks_exact_mut(d).for_each(|frame| {
            let neighbors = self.search_one(frame, k, nprobe);
            if neighbors.is_empty() {
                return;
            }
            let mut weights = [0.0f64; 16];
            let m = neighbors.len().min(weights.len());
            let mut w_sum = 0.0f64;
            for i in 0..m {
                let s = (neighbors[i].0 as f64).max(1e-12);
                let inv = 1.0 / s;
                let w = inv * inv;
                weights[i] = w;
                w_sum += w;
            }
            if w_sum <= 0.0 {
                return;
            }
            let inv_wsum = 1.0 / w_sum;
            for j in 0..d {
                let mut acc = 0.0f64;
                for i in 0..m {
                    acc += (neighbors[i].1[j] as f64) * (weights[i] * inv_wsum);
                }
                frame[j] = (acc as f32) * index_rate + frame[j] * inv_rate;
            }
        });

        Ok(())
    }
}

#[inline]
fn l2_sq(a: &[f32], b: &[f32]) -> f32 {
    // 8-way unrolled accumulation for clean SIMD vectorization
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut s4 = 0.0f32;
    let mut s5 = 0.0f32;
    let mut s6 = 0.0f32;
    let mut s7 = 0.0f32;
    let chunks_a = a.chunks_exact(8);
    let chunks_b = b.chunks_exact(8);
    let rem_a = chunks_a.remainder();
    let rem_b = chunks_b.remainder();
    for (ca, cb) in chunks_a.zip(chunks_b) {
        let d0 = ca[0] - cb[0]; s0 += d0 * d0;
        let d1 = ca[1] - cb[1]; s1 += d1 * d1;
        let d2 = ca[2] - cb[2]; s2 += d2 * d2;
        let d3 = ca[3] - cb[3]; s3 += d3 * d3;
        let d4 = ca[4] - cb[4]; s4 += d4 * d4;
        let d5 = ca[5] - cb[5]; s5 += d5 * d5;
        let d6 = ca[6] - cb[6]; s6 += d6 * d6;
        let d7 = ca[7] - cb[7]; s7 += d7 * d7;
    }
    let mut sum = (s0 + s1) + (s2 + s3) + (s4 + s5) + (s6 + s7);
    for (&x, &y) in rem_a.iter().zip(rem_b.iter()) {
        let d = x - y;
        sum += d * d;
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn load_real_index_if_present() {
        let home = std::env::var("HOME").unwrap_or_default();
        let p = Path::new(&home).join("Work/RVC-WebUI/assets/indices/Donald Duck (SirLucas9090 Nash).index");
        if !p.is_file() {
            return;
        }
        let idx = FaissIvfFlat::load(&p).expect("load FAISS index");
        assert_eq!(idx.d, 768);
        assert!(idx.ntotal > 10000);
        assert!(idx.nlist > 100);
        // Query using the very first stored vector from the first non-empty list:
        // nearest neighbor distance must be ~0.0.
        let first_vec = idx.lists.iter().find(|l| !l.is_empty()).unwrap();
        let q = &first_vec[..idx.d];
        let res = idx.search_one(q, 8, idx.nprobe);
        assert_eq!(res.len(), 8);
        assert!(res[0].0 < 1e-6, "exact self-query dist was {}", res[0].0);
    }
}
