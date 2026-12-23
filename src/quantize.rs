//! Offline zero-Python mixed-precision 4-bit + BF16 SVDQuant checkpoint quantizer.
//!
//! Converts dense (`BF16`/`F16`/`F32`) or `int8_tensorwise` (including ConvRot) DiT checkpoints
//! into MLX-native 4-bit affine + optional rank-R BF16 SVD residuals (`svdquant_int4`), keeping
//! sensitive layers protected per [`MixedPrecisionConfig`] and streaming output to disk in O(1) RAM.

use std::collections::{BTreeMap, HashSet};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use mlx_rs::ops::indexing::IndexOp;
use mlx_rs::{Array, Dtype};

use crate::apple;
use crate::config::MixedPrecisionConfig;
use crate::dit::log;
use crate::weights::SafeFile;

#[derive(Clone)]
pub struct QuantizeOptions {
    pub input: PathBuf,
    pub output: PathBuf,
    pub group_size: usize,
    pub svd_rank: usize,
    pub mixed_precision: MixedPrecisionConfig,
    /// Optional layer-level progress callback `(done, total)`.
    pub progress: Option<std::sync::Arc<dyn Fn(usize, usize) + Send + Sync>>,
}

#[derive(Debug, Clone)]
pub struct QuantizeReport {
    pub quantized_layers: usize,
    pub protected_layers: usize,
    pub input_bytes: u64,
    pub output_bytes: u64,
}

#[derive(serde::Serialize)]
struct HeaderEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

struct StreamingSafetensors {
    out_path: PathBuf,
    payload_path: PathBuf,
    payload: Option<BufWriter<std::fs::File>>,
    offset: u64,
    entries: BTreeMap<String, HeaderEntry>,
    metadata: BTreeMap<String, String>,
}

impl Drop for StreamingSafetensors {
    fn drop(&mut self) {
        self.payload.take();
        let _ = std::fs::remove_file(&self.payload_path);
    }
}

impl StreamingSafetensors {
    fn create(out_path: &Path, metadata: BTreeMap<String, String>) -> Result<Self> {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let payload_path = out_path.with_extension("safetensors.payload.tmp");
        let f = std::fs::File::create(&payload_path)
            .with_context(|| format!("creating temp payload {}", payload_path.display()))?;
        Ok(Self {
            out_path: out_path.to_path_buf(),
            payload_path,
            payload: Some(BufWriter::with_capacity(8 << 20, f)),
            offset: 0,
            entries: BTreeMap::new(),
            metadata,
        })
    }

    fn write_raw(&mut self, name: &str, dtype: &str, shape: &[usize], bytes: &[u8]) -> Result<()> {
        let start = self.offset;
        self.payload
            .as_mut()
            .context("payload writer already closed")?
            .write_all(bytes)?;
        let end = start + bytes.len() as u64;
        self.offset = end;
        self.entries.insert(
            name.to_string(),
            HeaderEntry {
                dtype: dtype.to_string(),
                shape: shape.to_vec(),
                data_offsets: [start, end],
            },
        );
        Ok(())
    }

    fn finish(mut self) -> Result<u64> {
        if let Some(mut payload) = self.payload.take() {
            payload.flush()?;
        }

        let mut header = serde_json::Map::new();
        if !self.metadata.is_empty() {
            let meta: serde_json::Map<String, serde_json::Value> = std::mem::take(&mut self.metadata)
                .into_iter()
                .map(|(k, v)| (k, serde_json::Value::String(v)))
                .collect();
            header.insert("__metadata__".to_string(), serde_json::Value::Object(meta));
        }
        for (k, v) in std::mem::take(&mut self.entries) {
            header.insert(k, serde_json::to_value(v)?);
        }
        let header_bytes = serde_json::to_vec(&header)?;
        let header_len = header_bytes.len() as u64;

        let out_tmp = self.out_path.with_extension("safetensors.tmp");
        let write_res = (|| -> Result<()> {
            let out_file = std::fs::File::create(&out_tmp)
                .with_context(|| format!("creating {}", out_tmp.display()))?;
            let mut w = BufWriter::with_capacity(16 << 20, out_file);
            w.write_all(&header_len.to_le_bytes())?;
            w.write_all(&header_bytes)?;

            let mut src = std::fs::File::open(&self.payload_path)?;
            let mut buf = vec![0u8; 16 << 20];
            loop {
                let n = src.read(&mut buf)?;
                if n == 0 {
                    break;
                }
                w.write_all(&buf[..n])?;
            }
            w.flush()?;
            drop(src);
            drop(w);
            std::fs::rename(&out_tmp, &self.out_path)
                .with_context(|| format!("renaming {} -> {}", out_tmp.display(), self.out_path.display()))?;
            Ok(())
        })();
        if write_res.is_err() {
            let _ = std::fs::remove_file(&out_tmp);
        }
        write_res?;
        let _ = std::fs::remove_file(&self.payload_path);
        Ok(std::fs::metadata(&self.out_path)?.len())
    }
}

fn array_to_le_bytes(arr: &Array) -> Result<(Vec<u8>, &'static str, Vec<usize>)> {
    let arr = arr.contiguous()?;
    arr.eval()?;
    let shape: Vec<usize> = arr.shape().iter().map(|&d| d as usize).collect();
    let flat = arr.reshape(&[-1])?;
    flat.eval()?;
    let (bytes, dt_name) = match flat.dtype() {
        Dtype::Uint32 => {
            let s = flat.try_as_slice::<u32>()?;
            let mut out = Vec::with_capacity(s.len() * 4);
            for &v in s {
                out.extend_from_slice(&v.to_le_bytes());
            }
            (out, "U32")
        }
        Dtype::Float32 => {
            let s = flat.try_as_slice::<f32>()?;
            let mut out = Vec::with_capacity(s.len() * 4);
            for &v in s {
                out.extend_from_slice(&v.to_le_bytes());
            }
            (out, "F32")
        }
        Dtype::Bfloat16 => {
            let s = flat.try_as_slice::<half::bf16>()?;
            let mut out = Vec::with_capacity(s.len() * 2);
            for &v in s {
                out.extend_from_slice(&v.to_le_bytes());
            }
            (out, "BF16")
        }
        Dtype::Float16 => {
            let s = flat.try_as_slice::<half::f16>()?;
            let mut out = Vec::with_capacity(s.len() * 2);
            for &v in s {
                out.extend_from_slice(&v.to_le_bytes());
            }
            (out, "F16")
        }
        other => bail!("unsupported serialized MLX dtype {other:?}"),
    };
    Ok((bytes, dt_name, shape))
}

fn load_dense_f32_mlx(file: &SafeFile, prefix: &str, is_int8: bool) -> Result<Array> {
    let wname = format!("{prefix}.weight");
    let info = file.info(&wname)?;
    let shape = &info.shape;
    let (n, k) = (shape[0], shape[1]);
    let arr = if is_int8 {
        let sname = format!("{prefix}.weight_scale");
        let s_info = file.info(&sname)?;
        let s_f32 = apple::array_from_safetensors_bytes(file.bytes(&sname)?, &s_info.dtype, &s_info.shape)?
            .as_dtype(Dtype::Float32)?;
        file.evict(&sname);
        let q_arr = apple::array_i8_from_bytes(file.bytes(&wname)?, &[n, k])?
            .as_dtype(Dtype::Float32)?;
        file.evict(&wname);
        let s_arr = if s_f32.size() == 1 {
            s_f32.reshape(&[1, 1])?
        } else {
            s_f32.reshape(&[n as i32, 1])?
        };
        q_arr.multiply(&s_arr)?
    } else {
        let a = apple::array_from_safetensors_bytes(file.bytes(&wname)?, &info.dtype, shape)?
            .as_dtype(Dtype::Float32)?;
        file.evict(&wname);
        a
    };
    arr.eval()?;
    Ok(arr)
}

fn finalize_svd_factors(
    w_f32: &Array,
    u_r: &Array,
    s_r: &Array,
    vt_r: &Array,
    r: usize,
) -> Result<(Array, Option<(Array, Array)>)> {
    let sqrt_s = s_r.sqrt()?;
    let up_f32 = u_r.multiply(&sqrt_s.reshape(&[1, r as i32])?)?;
    let down_f32 = vt_r.multiply(&sqrt_s.reshape(&[r as i32, 1])?)?;
    let w_res = w_f32.subtract(&up_f32.matmul(&down_f32)?)?;
    let down_bf16 = down_f32.as_dtype(Dtype::Bfloat16)?;
    let up_bf16 = up_f32.as_dtype(Dtype::Bfloat16)?;
    mlx_rs::transforms::eval([&w_res, &down_bf16, &up_bf16])?;
    Ok((w_res, Some((down_bf16, up_bf16))))
}

fn exact_svd_factors(
    w_f32: &Array,
    r: usize,
) -> Result<(Array, Option<(Array, Array)>)> {
    let (u, s, vt) = mlx_rs::with_device(mlx_rs::Device::cpu(), || mlx_rs::linalg::svd(w_f32))?;
    mlx_rs::transforms::eval([&u, &s, &vt])?;

    let u_r = u.index((.., 0..r as i32));
    let s_r = s.index(0..r as i32);
    let vt_r = vt.index((0..r as i32, ..));
    finalize_svd_factors(w_f32, &u_r, &s_r, &vt_r, r)
}

/// Halko-Martinsson-Tropp Randomized SVD: runs large matrix products on Metal GPU
/// and compresses via thin QR so CPU SVD runs only on an `[l, l]` matrix (`l = r + 16`).
fn randomized_svd_factors(
    w_f32: &Array,
    n: usize,
    k: usize,
    r: usize,
) -> Result<(Array, Option<(Array, Array)>)> {
    let oversample = 16usize;
    let l = (r + oversample).min(n).min(k);
    let q_iters = 2usize;

    let seed = 0x517c_c1b7_2722_0a95u64 ^ ((n as u64) << 32) ^ (k as u64);
    let key = mlx_rs::random::key(seed)?;
    let omega = mlx_rs::random::normal::<f32>(&[k as i32, l as i32], 0.0, 1.0, &key)?;

    let mut y = w_f32.matmul(&omega)?;
    y.eval()?;
    let (mut q, _) = mlx_rs::with_device(mlx_rs::Device::cpu(), || mlx_rs::linalg::qr(&y))?;
    q.eval()?;

    let wt = w_f32.transpose_axes(&[1, 0])?;
    for _ in 0..q_iters {
        let z = wt.matmul(&q)?;
        z.eval()?;
        let (zq, _) = mlx_rs::with_device(mlx_rs::Device::cpu(), || mlx_rs::linalg::qr(&z))?;
        zq.eval()?;
        y = w_f32.matmul(&zq)?;
        y.eval()?;
        (q, _) = mlx_rs::with_device(mlx_rs::Device::cpu(), || mlx_rs::linalg::qr(&y))?;
        q.eval()?;
    }

    // Reduce B = Q^T W ([l, k]) via thin QR of B^T = W^T Q ([k, l]) -> Q_b R_b, so B = R_b^T Q_b^T.
    let b_t = wt.matmul(&q)?;
    b_t.eval()?;
    let (q_b, r_b) = mlx_rs::with_device(mlx_rs::Device::cpu(), || mlx_rs::linalg::qr(&b_t))?;
    mlx_rs::transforms::eval([&q_b, &r_b])?;
    let r_bt = r_b.transpose_axes(&[1, 0])?;
    r_bt.eval()?;

    let (u_small, s, vt_small) =
        mlx_rs::with_device(mlx_rs::Device::cpu(), || mlx_rs::linalg::svd(&r_bt))?;
    mlx_rs::transforms::eval([&u_small, &s, &vt_small])?;

    let u_r = q.matmul(u_small.index((.., 0..r as i32)))?;
    let s_r = s.index(0..r as i32);
    let vt_r = vt_small
        .index((0..r as i32, ..))
        .matmul(q_b.transpose_axes(&[1, 0])?)?;
    finalize_svd_factors(w_f32, &u_r, &s_r, &vt_r, r)
}

fn compute_svd_factors(
    w_f32: &Array,
    rank: usize,
) -> Result<(Array, Option<(Array, Array)>)> {
    if rank == 0 {
        return Ok((w_f32.clone(), None));
    }
    let sh = w_f32.shape();
    let (n, k) = (sh[0] as usize, sh[1] as usize);
    let r = rank.min(n).min(k);
    if r == 0 {
        return Ok((w_f32.clone(), None));
    }
    if n.min(k) <= r + 24 {
        exact_svd_factors(w_f32, r)
    } else {
        randomized_svd_factors(w_f32, n, k, r)
    }
}

/// Benchmark exact CPU SVD vs Randomized Metal GPU + thin QR SVD on a synthetic `[n, k]`
/// heavy-tailed matrix (`rank`-dominated spectrum). Returns `(exact_ms, randomized_ms, cosine_similarity)`.
pub fn benchmark_svd(n: usize, k: usize, rank: usize) -> Result<(f64, f64, f64)> {
    apple::init()?;
    let r = rank.min(n).min(k);
    let mut u_seed = vec![0f32; n * r];
    let mut v_seed = vec![0f32; r * k];
    let mut noise = vec![0f32; n * k];
    let lcg = |idx: usize, salt: u64| -> f32 {
        let mut x = (idx as u64)
            .wrapping_mul(6364136223846793005)
            .wrapping_add(salt);
        x ^= x >> 30;
        x = x.wrapping_mul(0xbf58476d1ce4e5b9);
        x ^= x >> 31;
        ((x >> 40) as f32 / (1u64 << 23) as f32) - 1.0
    };
    for m in 0..r {
        let decay = 1.0 / (1.0 + m as f32 * 0.15);
        for row in 0..n {
            u_seed[row * r + m] = decay * lcg(row * r + m, 0x9e3779b97f4a7c15);
        }
        for col in 0..k {
            v_seed[m * k + col] = lcg(m * k + col, 0xbf58476d1ce4e5b9);
        }
    }
    for (idx, dst) in noise.iter_mut().enumerate() {
        *dst = lcg(idx, 0x94d049bb133111eb) * 0.005;
    }
    let u_a = Array::from_slice(&u_seed, &[n as i32, r as i32]);
    let v_a = Array::from_slice(&v_seed, &[r as i32, k as i32]);
    let w = u_a.matmul(&v_a)?.add(Array::from_slice(&noise, &[n as i32, k as i32]))?;
    w.eval()?;

    let t0 = std::time::Instant::now();
    let (_, exact_opt) = exact_svd_factors(&w, r)?;
    let exact_ms = t0.elapsed().as_secs_f64() * 1e3;

    let t1 = std::time::Instant::now();
    let (_, rand_opt) = randomized_svd_factors(&w, n, k, r)?;
    let rand_ms = t1.elapsed().as_secs_f64() * 1e3;

    let (Some((ed, eu)), Some((rd, ru))) = (exact_opt, rand_opt) else {
        return Ok((exact_ms, rand_ms, 1.0));
    };
    let e_rec = eu.as_dtype(Dtype::Float32)?.matmul(&ed.as_dtype(Dtype::Float32)?)?;
    let r_rec = ru.as_dtype(Dtype::Float32)?.matmul(&rd.as_dtype(Dtype::Float32)?)?;
    mlx_rs::transforms::eval([&e_rec, &r_rec])?;
    let ev = e_rec.try_as_slice::<f32>()?;
    let rv = r_rec.try_as_slice::<f32>()?;
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&a, &b) in rv.iter().zip(ev.iter()) {
        let (af, bf) = (a as f64, b as f64);
        dot += af * bf;
        na += af * af;
        nb += bf * bf;
    }
    let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
    Ok((exact_ms, rand_ms, cos))
}

/// Result of benchmarking a single dense linear layer in `Int8Weight` vs `SvdQ4Weight` on MLX.
pub struct LinearBenchReport {
    pub int8_ms: f64,
    pub svdq4_ms: f64,
    pub svdq4_build_ms: f64,
    pub int8_bytes: usize,
    pub svdq4_bytes: usize,
    pub cos: f64,
}

/// Benchmark `Int8Weight` vs `SvdQ4Weight` (built via Randomized SVD + 4-bit MLX quantize)
/// on a `[seq, in_f] -> [seq, out_f]` linear projection in BF16.
pub fn benchmark_linear_int8_vs_svdq4(
    seq: usize,
    out_f: usize,
    in_f: usize,
    group_size: usize,
    rank: usize,
) -> Result<LinearBenchReport> {
    apple::init()?;
    let mut w_f32 = vec![0f32; out_f * in_f];
    let mut scales = vec![0f32; out_f];
    let mut q_i8 = vec![0u8; out_f * in_f];
    let inv = 1.0 / (in_f as f32).sqrt();
    for r in 0..out_f {
        let mut max_a = 1e-6f32;
        for c in 0..in_f {
            let i = r * in_f + c;
            let mut z = (i as u64).wrapping_mul(6364136223846793005).wrapping_add(1);
            z ^= z >> 30;
            z = z.wrapping_mul(0xbf58476d1ce4e5b9);
            z ^= z >> 31;
            let v = (((z >> 40) as f32 / (1u64 << 23) as f32) * 2.0 - 1.0) * inv;
            w_f32[i] = v;
            max_a = max_a.max(v.abs());
        }
        let sc = max_a / 127.0;
        scales[r] = sc;
        for c in 0..in_f {
            q_i8[r * in_f + c] = ((w_f32[r * in_f + c] / sc).round().clamp(-127.0, 127.0) as i8) as u8;
        }
    }

    let x_vec: Vec<f32> = (0..seq * in_f)
        .map(|i| ((i as f32) * 0.013).sin() * 0.5)
        .collect();
    let x_mlx = Array::from_slice(&x_vec, &[seq as i32, in_f as i32]).as_dtype(Dtype::Bfloat16)?;
    x_mlx.eval()?;

    let w_i8 = apple::Int8Weight::from_raw_bytes(&q_i8, out_f, in_f, &scales)?;
    let _ = w_i8.forward_array_raw(&x_mlx)?;
    let t_i8 = std::time::Instant::now();
    let mut y_i8_out = None;
    for _ in 0..5 {
        let y = w_i8.forward_array_raw(&x_mlx)?;
        y.eval()?;
        y_i8_out = Some(y);
    }
    let int8_ms = t_i8.elapsed().as_secs_f64() * 1e3 / 5.0;
    let int8_bytes = w_i8.byte_len();

    let w_arr = Array::from_slice(&w_f32, &[out_f as i32, in_f as i32]);
    w_arr.eval()?;
    let t_build = std::time::Instant::now();
    let (w_res, svd) = compute_svd_factors(&w_arr, rank)?;
    let (svd_down, svd_up) = match svd {
        Some((d, u)) => (Some(d), Some(u)),
        None => (None, None),
    };
    let w_q4 = apple::SvdQ4Weight::quantize_dense_with_svd(&w_res, group_size, svd_down, svd_up)?;
    let svdq4_build_ms = t_build.elapsed().as_secs_f64() * 1e3;

    let _ = w_q4.forward_array_raw(&x_mlx)?;
    let t_q4 = std::time::Instant::now();
    let mut y_q4_out = None;
    for _ in 0..5 {
        let y = w_q4.forward_array_raw(&x_mlx)?;
        y.eval()?;
        y_q4_out = Some(y);
    }
    let svdq4_ms = t_q4.elapsed().as_secs_f64() * 1e3 / 5.0;
    let svdq4_bytes = w_q4.byte_len();

    let yi = y_i8_out.unwrap().as_dtype(Dtype::Float32)?.reshape(&[-1])?;
    let yq = y_q4_out.unwrap().as_dtype(Dtype::Float32)?.reshape(&[-1])?;
    mlx_rs::transforms::eval([&yi, &yq])?;
    let i_slice = yi.try_as_slice::<f32>()?;
    let q_slice = yq.try_as_slice::<f32>()?;
    let (mut dot, mut n1, mut n2) = (0.0f64, 0.0f64, 0.0f64);
    for (&a, &b) in q_slice.iter().zip(i_slice.iter()) {
        let (af, bf) = (a as f64, b as f64);
        dot += af * bf;
        n1 += af * af;
        n2 += bf * bf;
    }
    let cos = dot / (n1.sqrt() * n2.sqrt()).max(1e-12);
    Ok(LinearBenchReport {
        int8_ms,
        svdq4_ms,
        svdq4_build_ms,
        int8_bytes,
        svdq4_bytes,
        cos,
    })
}

/// Quantize a DiT safetensors checkpoint to mixed-precision 4-bit + BF16 SVDQuant (`svdquant_int4`).
pub fn quantize_checkpoint(opts: &QuantizeOptions) -> Result<QuantizeReport> {
    apple::init()?;
    anyhow::ensure!(
        matches!(opts.group_size, 32 | 64 | 128),
        "quantize group_size must be 32, 64, or 128 (got {})",
        opts.group_size
    );
    if opts.output.exists() && opts.input.canonicalize().ok() == opts.output.canonicalize().ok() {
        bail!("input and output paths must differ ({})", opts.input.display());
    }
    let f = SafeFile::open(&opts.input)?;
    let input_bytes = std::fs::metadata(&opts.input)?.len();
    let n_blocks = (0..)
        .take_while(|i| f.has(&format!("blocks.{i}.norm1.weight")))
        .count();
    let n_vae_blocks = if n_blocks == 0 {
        (0..)
            .take_while(|i| f.has(&format!("decoder.transformer_blocks.{i}.scale1")))
            .count()
    } else {
        0
    };

    let mut meta: BTreeMap<String, String> = f
        .metadata
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    meta.insert(
        "h3_quantize".to_string(),
        format!("svdquant_int4;group_size={};svd_rank={}", opts.group_size, opts.svd_rank),
    );

    let mut keys: Vec<String> = f.tensors.keys().cloned().collect();
    keys.sort();

    let mut writer = StreamingSafetensors::create(&opts.output, meta)?;
    let mut consumed = HashSet::new();
    let mut quantized_layers = 0usize;
    let mut protected_layers = 0usize;

    let mut targets: Vec<(String, usize, usize, bool, Option<serde_json::Value>)> = Vec::new();
    for key in &keys {
        let Some(prefix) = key.strip_suffix(".weight") else {
            continue;
        };
        let info = f.info(key)?;
        if info.shape.len() != 2 {
            continue;
        }
        let (n, k) = (info.shape[0], info.shape[1]);
        let conf = f.comfy_quant(prefix)?;
        let fmt = conf.as_ref().and_then(|c| c["format"].as_str());
        let is_int8 = fmt == Some("int8_tensorwise");
        let is_dense = fmt.is_none() && matches!(info.dtype.as_str(), "BF16" | "F16" | "F32");
        if !is_int8 && !is_dense {
            continue;
        }

        let is_protected = if n_blocks == 0 && n_vae_blocks > 0 {
            if let Some(rest) = prefix.strip_prefix("decoder.transformer_blocks.") {
                let idx = rest
                    .split('.')
                    .next()
                    .and_then(|s| s.parse::<usize>().ok());
                match idx {
                    Some(i) => {
                        i < opts.mixed_precision.protect_first_blocks
                            || i + opts.mixed_precision.protect_last_blocks >= n_vae_blocks
                    }
                    None => true,
                }
            } else {
                true
            }
        } else {
            opts.mixed_precision.is_dit_layer_protected(prefix, n_blocks)
                || prefix.starts_with("token_refiner.")
        };
        if is_protected || k % opts.group_size != 0 || k % 8 != 0 {
            protected_layers += 1;
            continue;
        }
        targets.push((prefix.to_string(), n, k, is_int8, conf));
    }

    let total_targets = targets.len();
    if let Some(cb) = &opts.progress {
        cb(0, total_targets);
    }
    for (idx, (prefix, n, k, is_int8, conf)) in targets.into_iter().enumerate() {
        log::info(&format!(
            "[quantize {}/{total_targets}] {prefix} ({n}x{k}, rank={})",
            idx + 1,
            opts.svd_rank
        ));
        consumed.insert(format!("{prefix}.weight"));
        consumed.insert(format!("{prefix}.weight_scale"));
        consumed.insert(format!("{prefix}.comfy_quant"));

        let w_f32 = load_dense_f32_mlx(&f, &prefix, is_int8)?;
        let (w_res, svd) = compute_svd_factors(&w_f32, opts.svd_rank)?;
        drop(w_f32);
        let (q, scales, biases) = mlx_rs::ops::quantize(&w_res, opts.group_size as i32, 4)?;
        drop(w_res);

        let (qb, qdt, qsh) = array_to_le_bytes(&q)?;
        let (sb, sdt, ssh) = array_to_le_bytes(&scales)?;
        let (bb, bdt, bsh) = array_to_le_bytes(&biases)?;
        writer.write_raw(&format!("{prefix}.weight"), qdt, &qsh, &qb)?;
        writer.write_raw(&format!("{prefix}.scales"), sdt, &ssh, &sb)?;
        writer.write_raw(&format!("{prefix}.biases"), bdt, &bsh, &bb)?;

        let mut actual_rank = 0usize;
        if let Some((down, up)) = svd {
            actual_rank = down.shape()[0] as usize;
            let (db, ddt, dsh) = array_to_le_bytes(&down)?;
            let (ub, udt, ush) = array_to_le_bytes(&up)?;
            writer.write_raw(&format!("{prefix}.lora_down"), ddt, &dsh, &db)?;
            writer.write_raw(&format!("{prefix}.lora_up"), udt, &ush, &ub)?;
        }

        let mut out_conf = serde_json::json!({
            "format": "svdquant_int4",
            "group_size": opts.group_size,
            "svd_rank": actual_rank,
        });
        if let Some(c) = &conf {
            if let Some(cr) = c.get("convrot") {
                out_conf["convrot"] = cr.clone();
            }
            if let Some(cg) = c.get("convrot_groupsize") {
                out_conf["convrot_groupsize"] = cg.clone();
            }
        }
        let conf_bytes = out_conf.to_string().into_bytes();
        writer.write_raw(&format!("{prefix}.comfy_quant"), "U8", &[conf_bytes.len()], &conf_bytes)?;

        quantized_layers += 1;
        if let Some(cb) = &opts.progress {
            cb(idx + 1, total_targets);
        }
        if quantized_layers.is_multiple_of(8) {
            let _ = mlx_rs::memory::clear_cache();
        }
    }

    for key in &keys {
        if consumed.contains(key) {
            continue;
        }
        let info = f.info(key)?;
        let bytes = f.bytes(key)?;
        writer.write_raw(key, &info.dtype, &info.shape, bytes)?;
        f.evict(key);
    }

    let output_bytes = writer.finish()?;
    let _ = mlx_rs::memory::clear_cache();
    log::info(&format!(
        "quantized {quantized_layers} layers (protected {protected_layers}): {:.2} GB -> {:.2} GB",
        input_bytes as f64 / 1e9,
        output_bytes as f64 / 1e9
    ));
    Ok(QuantizeReport {
        quantized_layers,
        protected_layers,
        input_bytes,
        output_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::MemoryConfig;
    use crate::dit::{Dit, DitCond, AUDIO_COND_TIMESTEP, VISUAL_COND_TIMESTEP};
    use crate::weights::{Held, Placement};
    use candle_core::{DType, Device, Tensor};
    use std::collections::HashMap;

    fn pseudo(idx: usize, seed: usize) -> f32 {
        let mut x = (idx as u64)
            .wrapping_mul(6364136223846793005)
            .wrapping_add((seed as u64).wrapping_mul(1442695040888963407) ^ 0x9e3779b97f4a7c15);
        x ^= x >> 30;
        x = x.wrapping_mul(0xbf58476d1ce4e5b9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94d049bb133111eb);
        x ^= x >> 31;
        ((x >> 40) as f32 / (1u64 << 23) as f32) - 1.0
    }

    fn insert_i8(
        map: &mut HashMap<String, Tensor>,
        prefix: &str,
        out: usize,
        in_f: usize,
        seed: usize,
        convrot: Option<usize>,
        with_bias: bool,
    ) -> Result<()> {
        // Build rank-16 outlier structure + smooth base so rank-16 SVD captures dominant signal cleanly
        let r = 16usize;
        let mut full = vec![0f32; out * in_f];
        for row in 0..out {
            for col in 0..in_f {
                let mut outlier = 0.0f32;
                for k in 0..r {
                    outlier += pseudo(row * r + k, seed + 5) * pseudo(k * in_f + col, seed + 6);
                }
                full[row * in_f + col] = outlier * 0.15 + pseudo(row * in_f + col, seed) * 0.04;
            }
        }
        let mut scales = vec![0f32; out];
        let mut q = vec![0u8; out * in_f];
        for row in 0..out {
            let max_abs = full[row * in_f..(row + 1) * in_f]
                .iter()
                .map(|v| v.abs())
                .fold(1e-6f32, f32::max);
            let sc = max_abs / 127.0;
            scales[row] = sc;
            for col in 0..in_f {
                let v = (full[row * in_f + col] / sc).round().clamp(-127.0, 127.0) as i8;
                q[row * in_f + col] = v as u8;
            }
        }
        map.insert(format!("{prefix}.weight"), Tensor::from_vec(q, (out, in_f), &Device::Cpu)?);
        map.insert(format!("{prefix}.weight_scale"), Tensor::from_vec(scales, (out, 1), &Device::Cpu)?);
        let mut quant = serde_json::json!({ "format": "int8_tensorwise" });
        if let Some(g) = convrot {
            quant["convrot"] = serde_json::json!(true);
            quant["convrot_groupsize"] = serde_json::json!(g);
        }
        let jb = quant.to_string().into_bytes();
        let jl = jb.len();
        map.insert(format!("{prefix}.comfy_quant"), Tensor::from_vec(jb, jl, &Device::Cpu)?);
        if with_bias {
            let b: Vec<f32> = (0..out).map(|row| pseudo(row, seed + 2) * 0.03).collect();
            map.insert(format!("{prefix}.bias"), Tensor::from_vec(b, out, &Device::Cpu)?);
        }
        Ok(())
    }

    fn insert_dense(
        map: &mut HashMap<String, Tensor>,
        prefix: &str,
        out: usize,
        in_f: usize,
        seed: usize,
        with_bias: bool,
    ) -> Result<()> {
        let inv = 1.0 / (in_f as f32).sqrt();
        let w: Vec<f32> = (0..out * in_f).map(|i| pseudo(i, seed) * inv).collect();
        map.insert(
            format!("{prefix}.weight"),
            Tensor::from_vec(w, (out, in_f), &Device::Cpu)?.to_dtype(DType::BF16)?,
        );
        if with_bias {
            let b: Vec<f32> = (0..out).map(|r| pseudo(r, seed + 1) * 0.03).collect();
            map.insert(format!("{prefix}.bias"), Tensor::from_vec(b, out, &Device::Cpu)?);
        }
        Ok(())
    }

    fn cos_tensors(a: &Tensor, b: &Tensor) -> Result<f64> {
        let av = a.to_dtype(DType::F32)?.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
        let bv = b.to_dtype(DType::F32)?.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in av.iter().zip(bv.iter()) {
            let (xf, yf) = (x as f64, y as f64);
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        Ok(dot / (na.sqrt() * nb.sqrt()).max(1e-12))
    }

    #[test]
    fn randomized_svd_matches_exact_svd_on_rectangular_matrices() -> Result<()> {
        apple::init()?;
        let r = 16usize;
        for (n, k, seed) in [(512usize, 128usize, 101usize), (128usize, 512usize, 202usize)] {
            let mut full = vec![0f32; n * k];
            for row in 0..n {
                for col in 0..k {
                    let mut signal = 0.0f32;
                    for m in 0..r {
                        let decay = 1.0 / (1.0 + m as f32 * 0.15);
                        signal += decay
                            * pseudo(row * r + m, seed + 1)
                            * pseudo(m * k + col, seed + 2);
                    }
                    full[row * k + col] = signal + pseudo(row * k + col, seed + 3) * 0.005;
                }
            }
            let w = Array::from_slice(&full, &[n as i32, k as i32]);
            let (_, exact_opt) = exact_svd_factors(&w, r)?;
            let (_, rand_opt) = randomized_svd_factors(&w, n, k, r)?;
            let (ed, eu) = exact_opt.expect("exact svd");
            let (rd, ru) = rand_opt.expect("rand svd");
            let e_rec = eu.as_dtype(Dtype::Float32)?.matmul(&ed.as_dtype(Dtype::Float32)?)?;
            let r_rec = ru.as_dtype(Dtype::Float32)?.matmul(&rd.as_dtype(Dtype::Float32)?)?;
            mlx_rs::transforms::eval([&e_rec, &r_rec])?;
            let ev = e_rec.try_as_slice::<f32>()?;
            let rv = r_rec.try_as_slice::<f32>()?;
            let (mut dot, mut ne, mut nr, mut diff2) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for (&a, &b) in rv.iter().zip(ev.iter()) {
                let (af, bf) = (a as f64, b as f64);
                dot += af * bf;
                nr += af * af;
                ne += bf * bf;
                let d = af - bf;
                diff2 += d * d;
            }
            let cos = dot / (nr.sqrt() * ne.sqrt()).max(1e-12);
            let rel = (diff2 / ne.max(1e-12)).sqrt();
            assert!(
                cos >= 0.9999 && rel < 1e-2,
                "randomized SVD parity ({n}x{k}): cos={cos:.6} rel={rel:.6}"
            );
        }
        Ok(())
    }

    #[test]
    fn quantize_synthetic_dit_and_verify_parity() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("h3_quantize_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;
        let src = dir.join("src_int8.safetensors");
        let dst = dir.join("dst_svdq4.safetensors");

        let (hidden, head_dim, ffn, t_dim, lat_dim, aud_dim) = (128usize, 128usize, 256usize, 64usize, 24usize, 32usize);
        let mut map = HashMap::new();
        map.insert("adaln_t_table".to_string(), Tensor::zeros((16, t_dim), DType::F32, &Device::Cpu)?);
        insert_dense(&mut map, "video_patch_proj", hidden, lat_dim * 4, 1, false)?;
        insert_dense(&mut map, "audio_patch_proj", hidden, aud_dim, 2, false)?;
        insert_dense(&mut map, "condition_proj", hidden, 64, 3, false)?;
        let inv_freq: Vec<f32> = (0..16).map(|i| 1.0 / 10000f32.powf(i as f32 / 16.0)).collect();
        map.insert("rope.inv_freq".to_string(), Tensor::from_vec(inv_freq, 16, &Device::Cpu)?);
        let ones_h = Tensor::ones(hidden, DType::BF16, &Device::Cpu)?;
        let ones_d = Tensor::ones(head_dim, DType::BF16, &Device::Cpu)?;
        map.insert("token_refiner.final_norm.weight".to_string(), ones_h.clone());
        for i in 0..3usize {
            let p = format!("blocks.{i}");
            map.insert(format!("{p}.norm1.weight"), ones_h.clone());
            map.insert(format!("{p}.norm2.weight"), ones_h.clone());
            map.insert(format!("{p}.attn.q_norm.weight"), ones_d.clone());
            map.insert(format!("{p}.attn.k_norm.weight"), ones_d.clone());
            insert_i8(&mut map, &format!("{p}.attn.qkv_proj"), 3 * hidden, hidden, 20 + i * 10, Some(64), true)?;
            insert_i8(&mut map, &format!("{p}.attn.out_proj"), hidden, hidden, 21 + i * 10, Some(64), true)?;
            insert_i8(&mut map, &format!("{p}.mlp.fc1"), 2 * ffn, hidden, 22 + i * 10, Some(64), false)?;
            insert_i8(&mut map, &format!("{p}.mlp.fc2"), hidden, ffn, 23 + i * 10, Some(64), false)?;
            insert_dense(&mut map, &format!("{p}.adaln_proj.linear"), 18 * hidden, t_dim, 24 + i * 10, true)?;
        }
        map.insert("final_layer.norm.weight".to_string(), ones_h);
        insert_dense(&mut map, "final_layer.adaln_proj.linear", 2 * hidden, t_dim, 90, true)?;
        insert_dense(&mut map, "final_layer.video_out", lat_dim * 4, hidden, 91, true)?;
        insert_dense(&mut map, "final_layer.audio_out", aud_dim, hidden, 92, true)?;
        candle_core::safetensors::save(&map, &src)?;

        let mut mp = MixedPrecisionConfig::default();
        mp.strict = true;
        let rep = quantize_checkpoint(&QuantizeOptions {
            input: src.clone(),
            output: dst.clone(),
            group_size: 64,
            svd_rank: 16,
            mixed_precision: mp.clone(),
            progress: None,
        })?;
        // 4 linears in block 1 quantized; blocks 0 & 2 + adaln + heads protected
        assert_eq!(rep.quantized_layers, 4);
        assert!(rep.output_bytes < rep.input_bytes);

        let dev = crate::backend::new_device(0)?;
        let mut mem = MemoryConfig::default();
        mem.dit_gpu_blocks = 3;
        mem.offload = Placement::Disk;
        mem.mixed_precision = mp;

        let dit_ref = Dit::load(src.to_str().unwrap(), &dev, &mem, &[])?;
        let dit_q4 = Dit::load(dst.to_str().unwrap(), &dev, &mem, &[])?;
        assert!(matches!(dit_q4.blocks[0].qkv.weight, Held::Mlx { .. }));
        assert!(matches!(dit_q4.blocks[1].qkv.weight, Held::MlxQ4 { .. }));
        assert!(matches!(dit_q4.blocks[2].qkv.weight, Held::Mlx { .. }));

        let text = Tensor::from_vec((0..6 * 64).map(|i| pseudo(i, 31) * 0.5).collect::<Vec<_>>(), (6, 64), &dev)?.to_dtype(DType::BF16)?;
        let v = Tensor::from_vec((0..24 * 1 * 4 * 4).map(|i| pseudo(i, 32) * 0.5).collect::<Vec<_>>(), (1, 24, 1, 4, 4), &dev)?;
        let a = Tensor::from_vec((0..32 * 2 * 3).map(|i| pseudo(i, 33) * 0.5).collect::<Vec<_>>(), (1, 32, 2, 3), &dev)?;
        let cond = DitCond {
            text,
            tags: None,
            keyframes: vec![],
            refs: vec![],
            seed: 9,
            visual_cond_noise_aug: VISUAL_COND_TIMESTEP,
            audio_cond_noise_aug: AUDIO_COND_TIMESTEP,
            denoise: None,
            control: None,
        };
        let run_ref = dit_ref.prepare(&cond, v.dims(), a.dim(3)?, vec![])?;
        let run_q4 = dit_q4.prepare(&cond, v.dims(), a.dim(3)?, vec![])?;
        let (ov_ref, oa_ref) = dit_ref.forward(&run_ref, &v, &a, 0.5)?;
        let (ov_q4, oa_q4) = dit_q4.forward(&run_q4, &v, &a, 0.5)?;

        let cv = cos_tensors(&ov_q4, &ov_ref)?;
        let ca = cos_tensors(&oa_q4, &oa_ref)?;
        assert!(cv >= 0.995 && ca >= 0.995, "quantized dit cos=({cv}, {ca})");

        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn quantize_rejects_same_input_and_output_and_cleans_tmp() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("h3_quant_guard_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;

        let p = dir.join("model.safetensors");
        let mut map = HashMap::new();
        map.insert("x".to_string(), Tensor::zeros((4, 4), DType::F32, &Device::Cpu)?);
        candle_core::safetensors::save(&map, &p)?;
        let before = std::fs::read(&p)?;

        let err = quantize_checkpoint(&QuantizeOptions {
            input: p.clone(),
            output: p.clone(),
            group_size: 128,
            svd_rank: 32,
            mixed_precision: MixedPrecisionConfig::default(),
            progress: None,
        })
        .unwrap_err();
        assert!(format!("{err:#}").contains("must differ"), "unexpected err: {err:#}");
        assert_eq!(std::fs::read(&p)?, before);

        // Verify StreamingSafetensors cleans up its `.payload.tmp` when dropped before finish().
        let out_p = dir.join("aborted.safetensors");
        let payload_p = out_p.with_extension("safetensors.payload.tmp");
        {
            let mut st = StreamingSafetensors::create(&out_p, BTreeMap::new())?;
            st.write_raw("t", "F32", &[2], &[0u8; 8])?;
            assert!(payload_p.is_file());
        }
        assert!(!payload_p.exists());
        assert!(!out_p.exists());

        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn quantize_video_vae_blocks_protects_endpoints() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("h3_quant_vvae_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;

        let src = dir.join("vvae_fp16.safetensors");
        let dst = dir.join("vvae_int4.safetensors");
        let mut map = HashMap::new();
        insert_dense(&mut map, "decoder.x_embedder", 128, 128, 1, true)?;
        insert_dense(&mut map, "decoder.proj_out", 128, 128, 2, true)?;
        for b in 0..3 {
            let p = format!("decoder.transformer_blocks.{b}");
            map.insert(format!("{p}.scale1"), Tensor::ones(128, DType::BF16, &Device::Cpu)?);
            insert_dense(&mut map, &format!("{p}.attn.to_qkv"), 384, 128, 10 + b, true)?;
            insert_dense(&mut map, &format!("{p}.attn.to_out"), 128, 128, 20 + b, true)?;
            insert_dense(&mut map, &format!("{p}.ff.w1"), 256, 128, 30 + b, true)?;
            insert_dense(&mut map, &format!("{p}.ff.w2"), 128, 128, 40 + b, false)?;
        }
        candle_core::safetensors::save(&map, &src)?;

        let mut mp = MixedPrecisionConfig::default();
        mp.protect_first_blocks = 1;
        mp.protect_last_blocks = 1;
        let events = std::sync::Arc::new(std::sync::Mutex::new(Vec::<(usize, usize)>::new()));
        let ev_cb = events.clone();
        let rep = quantize_checkpoint(&QuantizeOptions {
            input: src,
            output: dst.clone(),
            group_size: 128,
            svd_rank: 16,
            mixed_precision: mp,
            progress: Some(std::sync::Arc::new(move |done, total| {
                ev_cb.lock().unwrap().push((done, total));
            })),
        })?;
        // Only middle block 1 (4 linears) should be quantized; blocks 0, 2, x_embedder, proj_out protected.
        assert_eq!(rep.quantized_layers, 4);
        assert_eq!(*events.lock().unwrap(), vec![(0, 4), (1, 4), (2, 4), (3, 4), (4, 4)]);
        assert!(dst.is_file());

        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }
}
