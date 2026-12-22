//! Pure MLX Video VAE ViT3D decoder execution on Apple Silicon.
//!
//! Runs `decoder.transformer_blocks` inside MLX's Metal allocator so layer weights
//! bypass Candle Metal duplication and sub-batch activations stay unified.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use anyhow::{Context, Result};
use candle_core::{DType, Device, Tensor};
use mlx_rs::ops::indexing::IndexOp;
use mlx_rs::{Array, Dtype};

use crate::apple;
use crate::vae_video::{CpuVid, DecBlock};
use crate::weights::{Held, QFormat, QLinear, SafeFile};

/// Pure MLX Video VAE ViT3D decoder loop is enabled by default on Metal unless `H3_MLX_VAE=0`.
pub(crate) fn use_mlx_vae() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("H3_MLX_VAE").map(|v| v != "0").unwrap_or(true))
}

/// Async 1-block SSD prefetcher for streamed Video VAE decoder blocks (`H3_ASYNC_VAE=0` to disable).
pub(crate) fn async_vae_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("H3_ASYNC_VAE").map(|v| v != "0").unwrap_or(true))
}

pub(crate) fn mlx_dtype(dt: DType) -> Dtype {
    match dt {
        DType::F16 => Dtype::Float16,
        DType::BF16 => Dtype::Bfloat16,
        _ => Dtype::Float32,
    }
}

fn candle_dtype(dt: Dtype) -> DType {
    match dt {
        Dtype::Float16 => DType::F16,
        Dtype::Bfloat16 => DType::BF16,
        _ => DType::F32,
    }
}

/// Pre-transposed resident MLX weights for Video VAE decoder stem and output head.
pub(crate) struct DecoderHeadMlx {
    pub(crate) post_quant_wt: Array,
    pub(crate) post_quant_b: Option<Array>,
    pub(crate) x_embedder_wt: Array,
    pub(crate) x_embedder_b: Option<Array>,
    pub(crate) register_tokens: Array,
    pub(crate) norm_out_w: Array,
    pub(crate) norm_out_b: Array,
    pub(crate) proj_out_wt: Array,
    pub(crate) proj_out_b: Option<Array>,
    pub(crate) dtype: Dtype,
}

pub(crate) fn load_decoder_head_mlx(f: &SafeFile, mlx_dt: Dtype) -> Result<DecoderHeadMlx> {
    let pq_raw = load_tensor_mlx(f, "post_quant_conv.weight", Dtype::Float32)?;
    let pq_sh = pq_raw.shape().to_vec();
    let pq_2d = pq_raw.reshape(&[pq_sh[0], pq_sh[1]])?;
    let post_quant_wt = pq_2d.transpose_axes(&[1, 0])?.contiguous()?;
    let post_quant_b = if f.has("post_quant_conv.bias") {
        Some(load_tensor_mlx(f, "post_quant_conv.bias", Dtype::Float32)?)
    } else {
        None
    };

    let (x_embedder_wt, x_embedder_b) = load_linear_t_mlx(f, "decoder.x_embedder", mlx_dt)?;
    let reg_raw = load_tensor_mlx(f, "decoder.register_tokens", mlx_dt)?;
    let reg_sh = reg_raw.shape().to_vec();
    let register_tokens = if reg_sh.len() == 2 {
        reg_raw.reshape(&[1, reg_sh[0], reg_sh[1]])?
    } else {
        reg_raw
    };
    let norm_out_w = load_tensor_mlx(f, "decoder.norm_out.weight", Dtype::Float32)?;
    let norm_out_b = load_tensor_mlx(f, "decoder.norm_out.bias", Dtype::Float32)?;
    let (proj_out_wt, proj_out_b) = load_linear_t_mlx(f, "decoder.proj_out", mlx_dt)?;

    let mut evals: Vec<&Array> = vec![
        &post_quant_wt,
        &x_embedder_wt,
        &register_tokens,
        &norm_out_w,
        &norm_out_b,
        &proj_out_wt,
    ];
    if let Some(b) = &post_quant_b {
        evals.push(b);
    }
    if let Some(b) = &x_embedder_b {
        evals.push(b);
    }
    if let Some(b) = &proj_out_b {
        evals.push(b);
    }
    mlx_rs::transforms::eval(evals)?;

    Ok(DecoderHeadMlx {
        post_quant_wt,
        post_quant_b,
        x_embedder_wt,
        x_embedder_b,
        register_tokens,
        norm_out_w,
        norm_out_b,
        proj_out_wt,
        proj_out_b,
        dtype: mlx_dt,
    })
}
pub(crate) struct DecBlockMlx {
    pub(crate) norm1: Array,
    pub(crate) norm2: Array,
    pub(crate) scale1: Array,
    pub(crate) scale2: Array,
    pub(crate) wqkv_t: Array,
    pub(crate) bqkv: Option<Array>,
    pub(crate) wout_t: Array,
    pub(crate) bout: Option<Array>,
    pub(crate) w1_t: Array,
    pub(crate) bw1: Option<Array>,
    pub(crate) w2_t: Array,
    pub(crate) bw2: Option<Array>,
}

fn load_tensor_mlx(f: &SafeFile, name: &str, mlx_dt: Dtype) -> Result<Array> {
    let info = f.info(name)?;
    let arr = apple::array_from_safetensors_bytes(f.bytes(name)?, &info.dtype, &info.shape)?;
    f.evict(name);
    if arr.dtype() != mlx_dt {
        Ok(arr.as_dtype(mlx_dt)?)
    } else {
        Ok(arr)
    }
}

fn load_linear_t_mlx(f: &SafeFile, prefix: &str, mlx_dt: Dtype) -> Result<(Array, Option<Array>)> {
    let wt = dequant_vae_weight_from_file(f, prefix, mlx_dt)?.contiguous()?;
    let bname = format!("{prefix}.bias");
    let bias = if f.has(&bname) {
        Some(load_tensor_mlx(f, &bname, mlx_dt)?)
    } else {
        None
    };
    Ok((wt, bias))
}

fn dequant_vae_weight_from_file(f: &SafeFile, prefix: &str, mlx_dt: Dtype) -> Result<Array> {
    let wname = format!("{prefix}.weight");
    let winfo = f.info(&wname)?;
    let conf = f.comfy_quant(prefix)?;
    let fmt = conf.as_ref().and_then(|c| c["format"].as_str());
    let convrot = conf
        .as_ref()
        .filter(|c| c["convrot"].as_bool() == Some(true))
        .map(|c| c["convrot_groupsize"].as_u64().unwrap_or(256) as usize);

    let mut w = match fmt {
        Some("int8_tensorwise") => {
            let n = winfo.shape[0] as i32;
            let q = apple::array_i8_from_bytes(f.bytes(&wname)?, &winfo.shape)?
                .as_dtype(Dtype::Float32)?;
            f.evict(&wname);
            let sname = format!("{prefix}.weight_scale");
            let sc = load_tensor_mlx(f, &sname, Dtype::Float32)?;
            let sc = if sc.size() == 1 {
                sc.reshape(&[1, 1])?
            } else {
                sc.reshape(&[n, 1])?
            };
            q.multiply(&sc)?
        }
        Some("svdquant_int4") => {
            let gs = conf
                .as_ref()
                .and_then(|c| c["group_size"].as_u64())
                .unwrap_or(128) as usize;
            let arr_from = |key: &str| -> Result<Array> {
                let info = f.info(key)?;
                let a = apple::array_from_safetensors_bytes(f.bytes(key)?, &info.dtype, &info.shape)?;
                f.evict(key);
                Ok(a)
            };
            let q = arr_from(&wname)?;
            let scales = arr_from(&format!("{prefix}.scales"))?;
            let biases = arr_from(&format!("{prefix}.biases"))?;
            let svd_pair = [
                (format!("{prefix}.lora_down"), format!("{prefix}.lora_up")),
                (format!("{prefix}.svd_a"), format!("{prefix}.svd_b")),
                (format!("{prefix}.lora_A.weight"), format!("{prefix}.lora_B.weight")),
            ]
            .into_iter()
            .find(|(a, b)| f.has(a) && f.has(b));
            let (down, up) = match svd_pair {
                Some((da, ub)) => (Some(arr_from(&da)?), Some(arr_from(&ub)?)),
                None => (None, None),
            };
            let q4 = apple::SvdQ4Weight::from_mlx_arrays(q, scales, biases, gs, down, up)?;
            q4.dequant_array(Dtype::Float32)?
        }
        None => load_tensor_mlx(f, &wname, mlx_dt)?,
        Some(other) => anyhow::bail!("{prefix}: unsupported Video VAE quant format {other}"),
    };

    if let Some(group) = convrot {
        if w.shape().get(1).copied().unwrap_or(0) as usize % group == 0 {
            if w.dtype() != Dtype::Float32 {
                w = w.as_dtype(Dtype::Float32)?;
            }
            w = crate::mlx_dit::rotate_activation_mlx(&w, group)?;
        }
    }
    if w.dtype() != mlx_dt {
        w = w.as_dtype(mlx_dt)?;
    }
    Ok(w.transpose_axes(&[1, 0])?)
}

/// Load a decoder block directly from safetensors into pre-transposed MLX arrays without
/// allocating duplicate Candle Metal tensors.
pub(crate) fn load_dec_block_mlx(
    f: &SafeFile,
    prefix: &str,
    mlx_dt: Dtype,
) -> Result<DecBlockMlx> {
    let norm1 = load_tensor_mlx(f, &format!("{prefix}.norm1.weight"), mlx_dt)?;
    let norm2 = load_tensor_mlx(f, &format!("{prefix}.norm2.weight"), mlx_dt)?;
    let scale1 = load_tensor_mlx(f, &format!("{prefix}.scale1"), mlx_dt)?;
    let scale2 = load_tensor_mlx(f, &format!("{prefix}.scale2"), mlx_dt)?;
    let (wqkv_t, bqkv) = load_linear_t_mlx(f, &format!("{prefix}.attn.to_qkv"), mlx_dt)?;
    let (wout_t, bout) = load_linear_t_mlx(f, &format!("{prefix}.attn.to_out"), mlx_dt)?;
    let (w1_t, bw1) = load_linear_t_mlx(f, &format!("{prefix}.ff.w1"), mlx_dt)?;
    let (w2_t, bw2) = load_linear_t_mlx(f, &format!("{prefix}.ff.w2"), mlx_dt)?;
    let mut to_eval: Vec<&Array> = vec![
        &norm1, &norm2, &scale1, &scale2, &wqkv_t, &wout_t, &w1_t, &w2_t,
    ];
    if let Some(b) = &bqkv {
        to_eval.push(b);
    }
    if let Some(b) = &bout {
        to_eval.push(b);
    }
    if let Some(b) = &bw1 {
        to_eval.push(b);
    }
    if let Some(b) = &bw2 {
        to_eval.push(b);
    }
    mlx_rs::transforms::eval(to_eval)?;
    Ok(DecBlockMlx {
        norm1,
        norm2,
        scale1,
        scale2,
        wqkv_t,
        bqkv,
        wout_t,
        bout,
        w1_t,
        bw1,
        w2_t,
        bw2,
    })
}

/// Tiny per-block norms, residual scales, and linear biases (~2.2 MB total for 36 blocks)
/// pre-cached in MLX for streamed decoding so weights can stream asynchronously from SSD.
pub(crate) struct DecBlockSmallMlx {
    pub(crate) norm1: Array,
    pub(crate) norm2: Array,
    pub(crate) scale1: Array,
    pub(crate) scale2: Array,
    pub(crate) bqkv: Option<Array>,
    pub(crate) bout: Option<Array>,
    pub(crate) bw1: Option<Array>,
    pub(crate) bw2: Option<Array>,
}

fn load_bias_only_mlx(f: &SafeFile, prefix: &str, mlx_dt: Dtype) -> Result<Option<Array>> {
    let bname = format!("{prefix}.bias");
    if f.has(&bname) {
        Ok(Some(load_tensor_mlx(f, &bname, mlx_dt)?))
    } else {
        Ok(None)
    }
}

pub(crate) fn load_dec_block_small_mlx(
    f: &SafeFile,
    prefix: &str,
    mlx_dt: Dtype,
) -> Result<DecBlockSmallMlx> {
    let norm1 = load_tensor_mlx(f, &format!("{prefix}.norm1.weight"), mlx_dt)?;
    let norm2 = load_tensor_mlx(f, &format!("{prefix}.norm2.weight"), mlx_dt)?;
    let scale1 = load_tensor_mlx(f, &format!("{prefix}.scale1"), mlx_dt)?;
    let scale2 = load_tensor_mlx(f, &format!("{prefix}.scale2"), mlx_dt)?;
    let bqkv = load_bias_only_mlx(f, &format!("{prefix}.attn.to_qkv"), mlx_dt)?;
    let bout = load_bias_only_mlx(f, &format!("{prefix}.attn.to_out"), mlx_dt)?;
    let bw1 = load_bias_only_mlx(f, &format!("{prefix}.ff.w1"), mlx_dt)?;
    let bw2 = load_bias_only_mlx(f, &format!("{prefix}.ff.w2"), mlx_dt)?;
    let mut to_eval: Vec<&Array> = vec![&norm1, &norm2, &scale1, &scale2];
    for b in [&bqkv, &bout, &bw1, &bw2].into_iter().flatten() {
        to_eval.push(b);
    }
    mlx_rs::transforms::eval(to_eval)?;
    Ok(DecBlockSmallMlx {
        norm1,
        norm2,
        scale1,
        scale2,
        bqkv,
        bout,
        bw1,
        bw2,
    })
}

struct PrefetchedTensor {
    bytes: Vec<u8>,
    dtype: String,
    shape: Vec<usize>,
}

impl PrefetchedTensor {
    fn read(file: &SafeFile, name: &str) -> Result<Self> {
        let info = file.info(name)?;
        let bytes = file.bytes(name)?.to_vec();
        let dtype = info.dtype.clone();
        let shape = info.shape.clone();
        file.evict(name);
        Ok(Self { bytes, dtype, shape })
    }

    fn into_array(self) -> Result<Array> {
        apple::array_from_safetensors_bytes(&self.bytes, &self.dtype, &self.shape)
    }
}

struct DiskVaeLinearSpec {
    file: Arc<SafeFile>,
    fmt: QFormat,
    prefetch_names: Vec<String>,
}

impl DiskVaeLinearSpec {
    fn from_qlinear(lin: &QLinear) -> Option<Self> {
        if !lin.loras.is_empty() || lin.interleaved {
            return None;
        }
        let Held::File { file, .. } = &lin.weight else {
            return None;
        };
        let prefix = &lin.name;
        let prefetch_names = match lin.fmt {
            QFormat::Dense => vec![format!("{prefix}.weight")],
            QFormat::Int8 { .. } => {
                vec![format!("{prefix}.weight"), format!("{prefix}.weight_scale")]
            }
            QFormat::SvdQ4 { .. } => {
                let mut v = vec![
                    format!("{prefix}.weight"),
                    format!("{prefix}.scales"),
                    format!("{prefix}.biases"),
                ];
                for (da, ub) in [
                    (format!("{prefix}.lora_down"), format!("{prefix}.lora_up")),
                    (format!("{prefix}.svd_a"), format!("{prefix}.svd_b")),
                    (format!("{prefix}.lora_A.weight"), format!("{prefix}.lora_B.weight")),
                ] {
                    if file.has(&da) && file.has(&ub) {
                        v.push(da);
                        v.push(ub);
                        break;
                    }
                }
                v
            }
            _ => return None,
        };
        Some(Self {
            file: Arc::clone(file),
            fmt: lin.fmt.clone(),
            prefetch_names,
        })
    }

    fn prefetch(&self) {
        for n in &self.prefetch_names {
            self.file.prefetch(n);
        }
    }

    fn read_bytes(&self) -> Result<PrefetchedVaeWeight> {
        match self.fmt {
            QFormat::Dense => Ok(PrefetchedVaeWeight::Dense(PrefetchedTensor::read(
                &self.file,
                &self.prefetch_names[0],
            )?)),
            QFormat::Int8 { convrot } => Ok(PrefetchedVaeWeight::Int8 {
                q: PrefetchedTensor::read(&self.file, &self.prefetch_names[0])?,
                scale: PrefetchedTensor::read(&self.file, &self.prefetch_names[1])?,
                convrot,
            }),
            QFormat::SvdQ4 { group_size, convrot } => {
                let q = PrefetchedTensor::read(&self.file, &self.prefetch_names[0])?;
                let scales = PrefetchedTensor::read(&self.file, &self.prefetch_names[1])?;
                let biases = PrefetchedTensor::read(&self.file, &self.prefetch_names[2])?;
                let down = self
                    .prefetch_names
                    .get(3)
                    .map(|n| PrefetchedTensor::read(&self.file, n))
                    .transpose()?;
                let up = self
                    .prefetch_names
                    .get(4)
                    .map(|n| PrefetchedTensor::read(&self.file, n))
                    .transpose()?;
                Ok(PrefetchedVaeWeight::SvdQ4 {
                    q,
                    scales,
                    biases,
                    down,
                    up,
                    group_size,
                    convrot,
                })
            }
            _ => anyhow::bail!("unsupported DiskVaeLinearSpec format"),
        }
    }
}

enum PrefetchedVaeWeight {
    Dense(PrefetchedTensor),
    Int8 {
        q: PrefetchedTensor,
        scale: PrefetchedTensor,
        convrot: Option<usize>,
    },
    SvdQ4 {
        q: PrefetchedTensor,
        scales: PrefetchedTensor,
        biases: PrefetchedTensor,
        down: Option<PrefetchedTensor>,
        up: Option<PrefetchedTensor>,
        group_size: usize,
        convrot: Option<usize>,
    },
}

struct DiskVaeBlockSpec {
    qkv: Option<DiskVaeLinearSpec>,
    out: Option<DiskVaeLinearSpec>,
    w1: Option<DiskVaeLinearSpec>,
    w2: Option<DiskVaeLinearSpec>,
}

impl DiskVaeBlockSpec {
    fn from_block(blk: &DecBlock) -> Self {
        if blk.mlx.is_some() {
            return Self {
                qkv: None,
                out: None,
                w1: None,
                w2: None,
            };
        }
        Self {
            qkv: DiskVaeLinearSpec::from_qlinear(&blk.qkv),
            out: DiskVaeLinearSpec::from_qlinear(&blk.out),
            w1: DiskVaeLinearSpec::from_qlinear(&blk.w1),
            w2: DiskVaeLinearSpec::from_qlinear(&blk.w2),
        }
    }

    fn any(&self) -> bool {
        self.qkv.is_some() || self.out.is_some() || self.w1.is_some() || self.w2.is_some()
    }

    fn prefetch(&self) {
        for s in [&self.qkv, &self.out, &self.w1, &self.w2]
            .into_iter()
            .flatten()
        {
            s.prefetch();
        }
    }

    fn read_bytes(&self) -> Result<PrefetchedVaeBlock> {
        Ok(PrefetchedVaeBlock {
            qkv: self.qkv.as_ref().map(DiskVaeLinearSpec::read_bytes).transpose()?,
            out: self.out.as_ref().map(DiskVaeLinearSpec::read_bytes).transpose()?,
            w1: self.w1.as_ref().map(DiskVaeLinearSpec::read_bytes).transpose()?,
            w2: self.w2.as_ref().map(DiskVaeLinearSpec::read_bytes).transpose()?,
        })
    }
}

struct PrefetchedVaeBlock {
    qkv: Option<PrefetchedVaeWeight>,
    out: Option<PrefetchedVaeWeight>,
    w1: Option<PrefetchedVaeWeight>,
    w2: Option<PrefetchedVaeWeight>,
}

type CompiledSliceFn =
    Box<dyn FnMut(&[Array]) -> std::result::Result<Vec<Array>, mlx_rs::error::Exception>>;

thread_local! {
    static COMPILED_NAN_TO_NUM: RefCell<HashMap<i32, CompiledSliceFn>> = RefCell::new(HashMap::new());
    static COMPILED_SCALE_ADD: RefCell<Option<CompiledSliceFn>> = RefCell::new(None);
    static COMPILED_VAE_QK_NORM_ROPE: RefCell<HashMap<(u32, usize, usize, i32), CompiledSliceFn>> =
        RefCell::new(HashMap::new());
}

fn nan_to_num_uncompiled(
    x: &Array,
    max: f32,
    dt: Dtype,
) -> std::result::Result<Array, mlx_rs::error::Exception> {
    let mask = mlx_rs::ops::is_nan(x)?;
    let zero = Array::from(0.0f32).as_dtype(dt)?;
    let clean = mlx_rs::ops::select(&mask, &zero, x)?;
    mlx_rs::ops::clip(&clean, (-max, max))
}

fn nan_to_num_mlx(x: &Array) -> Result<Array> {
    let dt = x.dtype();
    let max = match dt {
        Dtype::Float16 => 65504.0f32,
        Dtype::Bfloat16 => 3.38e38f32,
        _ => 3.4e38f32,
    };
    if crate::mlx_dit::compile_enabled() {
        let out = COMPILED_NAN_TO_NUM.with(|cell| {
            let mut map = cell.borrow_mut();
            let f = map.entry(dt as i32).or_insert_with(|| {
                Box::new(mlx_rs::transforms::compile::compile(
                    move |args: &[Array]| -> std::result::Result<Vec<Array>, mlx_rs::error::Exception> {
                        Ok(vec![nan_to_num_uncompiled(&args[0], max, dt)?])
                    },
                    true,
                ))
            });
            f(std::slice::from_ref(x))
        })?;
        Ok(out.into_iter().next().unwrap())
    } else {
        Ok(nan_to_num_uncompiled(x, max, dt)?)
    }
}

fn scale_add_mlx(base: &Array, delta: &Array, scale: &Array) -> Result<Array> {
    if crate::mlx_dit::compile_enabled() {
        let out = COMPILED_SCALE_ADD.with(|cell| {
            let mut opt = cell.borrow_mut();
            let f = opt.get_or_insert_with(|| {
                Box::new(mlx_rs::transforms::compile::compile(
                    |args: &[Array]| -> std::result::Result<Vec<Array>, mlx_rs::error::Exception> {
                        Ok(vec![args[0].add(&args[1].multiply(&args[2])?)?])
                    },
                    true,
                ))
            });
            f(&[base.clone(), delta.clone(), scale.clone()])
        })?;
        Ok(out.into_iter().next().unwrap())
    } else {
        Ok(base.add(&delta.multiply(scale)?)?)
    }
}

fn qk_norm_rope_no_weight_uncompiled(
    t: &Array,
    eps: f32,
    cos: &Array,
    sin: &Array,
    rot: usize,
    d: usize,
    out_dt: Dtype,
) -> std::result::Result<Array, mlx_rs::error::Exception> {
    let t_f32 = if t.dtype() != Dtype::Float32 {
        t.as_dtype(Dtype::Float32)?
    } else {
        t.clone()
    };
    let mut y = mlx_rs::fast::rms_norm(&t_f32, None, eps)?;
    let half = rot / 2;
    if half > 0 {
        let half_i = half as i32;
        let rot_i = rot as i32;
        let a = y.index((.., .., 0..half_i));
        let b = y.index((.., .., half_i..rot_i));
        let left = a.multiply(cos)?.subtract(&b.multiply(sin)?)?;
        let right = a.multiply(sin)?.add(&b.multiply(cos)?)?;
        y = if rot < d {
            let tail = y.index((.., .., rot_i..(d as i32)));
            mlx_rs::ops::concatenate(&[&left, &right, &tail], 2)?
        } else {
            mlx_rs::ops::concatenate(&[&left, &right], 2)?
        };
    }
    if y.dtype() != out_dt {
        y.as_dtype(out_dt)
    } else {
        Ok(y)
    }
}

fn qk_norm_rope_no_weight_mlx_with(
    t: &Array,
    eps: f32,
    cos: &Array,
    sin: &Array,
    rot: usize,
    out_dt: Dtype,
    compiled: bool,
) -> Result<Array> {
    let d = t.shape()[2] as usize;
    if compiled {
        let key = (eps.to_bits(), rot, d, out_dt as i32);
        let out = COMPILED_VAE_QK_NORM_ROPE.with(|cell| {
            let mut map = cell.borrow_mut();
            let f = map.entry(key).or_insert_with(|| {
                Box::new(mlx_rs::transforms::compile::compile(
                    move |args: &[Array]| -> std::result::Result<Vec<Array>, mlx_rs::error::Exception> {
                        Ok(vec![qk_norm_rope_no_weight_uncompiled(
                            &args[0], eps, &args[1], &args[2], rot, d, out_dt,
                        )?])
                    },
                    false,
                ))
            });
            f(&[t.clone(), cos.clone(), sin.clone()])
        })?;
        Ok(out.into_iter().next().unwrap())
    } else {
        Ok(qk_norm_rope_no_weight_uncompiled(t, eps, cos, sin, rot, d, out_dt)?)
    }
}

fn qk_norm_rope_no_weight_mlx(
    t: &Array,
    eps: f32,
    cos: &Array,
    sin: &Array,
    rot: usize,
    out_dt: Dtype,
) -> Result<Array> {
    qk_norm_rope_no_weight_mlx_with(t, eps, cos, sin, rot, out_dt, crate::mlx_dit::compile_enabled())
}

fn apply_lin(x: &Array, wt: &Array, bias: Option<&Array>) -> Result<Array> {
    match bias {
        Some(b) if x.shape().len() == 2 => Ok(mlx_rs::ops::addmm(b, x, wt, None, None)?),
        Some(b) => Ok(x.matmul(wt)?.add(b)?),
        None => Ok(x.matmul(wt)?),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_dec_block_inner(
    xs_mlx: &mut [Array],
    tables_mlx: &[(Array, Array)],
    norm1: &Array,
    norm2: &Array,
    scale1: &Array,
    scale2: &Array,
    wqkv_t: &Array,
    bqkv: Option<&Array>,
    wout_t: &Array,
    bout: Option<&Array>,
    w1_t: &Array,
    bw1: Option<&Array>,
    w2_t: &Array,
    bw2: Option<&Array>,
    s: i32,
    dim: i32,
    heads: i32,
    hd: i32,
    rot: usize,
    attn_scale: f32,
    mlx_dt: Dtype,
) -> Result<()> {
    run_dec_block_inner_mode(
        xs_mlx, tables_mlx, norm1, norm2, scale1, scale2, wqkv_t, bqkv, wout_t, bout, w1_t, bw1,
        w2_t, bw2, s, dim, heads, hd, rot, attn_scale, mlx_dt, None,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_dec_block_inner_mode(
    xs_mlx: &mut [Array],
    tables_mlx: &[(Array, Array)],
    norm1: &Array,
    norm2: &Array,
    scale1: &Array,
    scale2: &Array,
    wqkv_t: &Array,
    bqkv: Option<&Array>,
    wout_t: &Array,
    bout: Option<&Array>,
    w1_t: &Array,
    bw1: Option<&Array>,
    w2_t: &Array,
    bw2: Option<&Array>,
    s: i32,
    dim: i32,
    heads: i32,
    hd: i32,
    rot: usize,
    attn_scale: f32,
    mlx_dt: Dtype,
    use_metal_override: Option<bool>,
) -> Result<()> {
    let clamp_max = match mlx_dt {
        Dtype::Float16 => 65504.0f32,
        Dtype::Bfloat16 => 3.38e38f32,
        _ => 3.4e38f32,
    };
    let use_metal = use_metal_override.unwrap_or_else(|| {
        crate::metal_kernels::custom_metal_enabled()
            && matches!(mlx_dt, Dtype::Float16 | Dtype::Bfloat16)
            && hd <= 128
            && rot.is_multiple_of(2)
    });

    for (xb, (cos, sin)) in xs_mlx.iter_mut().zip(tables_mlx) {
        let b = xb.shape()[0];
        let rows = b * s;
        let flat = xb.reshape(&[rows, dim])?;
        let n1 = mlx_rs::fast::rms_norm(&flat, Some(norm1), 1e-5)?;
        let qkv = apply_lin(&n1, wqkv_t, bqkv)?;
        let (qa, ka, va) = if use_metal {
            crate::metal_kernels::fused_qkv_qk_norm_rope_vae(
                &qkv,
                cos,
                sin,
                b as usize,
                s as usize,
                heads as usize,
                hd as usize,
                rot,
                1e-5,
            )?
        } else {
            let qkv3 = qkv.reshape(&[rows, heads, 3 * hd])?;
            let q_raw = qkv3.index((.., .., 0..hd));
            let k_raw = qkv3.index((.., .., hd..(2 * hd)));
            let v_raw = qkv3.index((.., .., (2 * hd)..(3 * hd)));

            let q = qk_norm_rope_no_weight_mlx(&q_raw, 1e-5, cos, sin, rot, mlx_dt)?;
            let k = qk_norm_rope_no_weight_mlx(&k_raw, 1e-5, cos, sin, rot, mlx_dt)?;

            let qa = q.reshape(&[b, s, heads, hd])?.transpose_axes(&[0, 2, 1, 3])?;
            let ka = k.reshape(&[b, s, heads, hd])?.transpose_axes(&[0, 2, 1, 3])?;
            let va = v_raw.reshape(&[b, s, heads, hd])?.transpose_axes(&[0, 2, 1, 3])?;
            (qa, ka, va)
        };

        let o = mlx_rs::fast::scaled_dot_product_attention(
            &qa,
            &ka,
            &va,
            attn_scale,
            None,
            None,
        )?;
        let (flat, n2) = if use_metal {
            let o_clean = crate::metal_kernels::fused_attn_out_clean(
                &o, b as usize, heads as usize, s as usize, hd as usize, clamp_max,
            )?;
            let o_proj = apply_lin(&o_clean, wout_t, bout)?;
            crate::metal_kernels::fused_scale_add_rmsnorm(
                &flat, &o_proj, scale1, norm2, 1e-5, clamp_max,
            )?
        } else {
            let o = o
                .transpose_axes(&[0, 2, 1, 3])?
                .reshape(&[rows, dim])?;
            let o = nan_to_num_mlx(&o)?;
            let o = apply_lin(&o, wout_t, bout)?;
            let flat = scale_add_mlx(&flat, &o, scale1)?;
            let n2 = mlx_rs::fast::rms_norm(&flat, Some(norm2), 1e-5)?;
            (flat, n2)
        };

        let hdn = apply_lin(&n2, w1_t, bw1)?;
        let sw = if use_metal {
            crate::metal_kernels::fused_swiglu(&hdn)?
        } else {
            crate::mlx_dit::swiglu_mlx(&hdn)?
        };
        let ff = apply_lin(&sw, w2_t, bw2)?;
        let out = if use_metal {
            crate::metal_kernels::fused_scale_add(&flat, &ff, scale2, clamp_max)?
        } else {
            scale_add_mlx(&flat, &ff, scale2)?
        };
        *xb = out.reshape(&[b, s, dim])?;
        mlx_rs::transforms::async_eval(std::slice::from_ref(&*xb))?;
    }
    Ok(())
}

/// Synthetic ViT3D Video VAE decoder block benchmark: returns `(stock_ms, fused_ms, cos)`.
pub fn benchmark_vae_block_mlx(
    b: usize,
    s: usize,
    dim: usize,
    heads: usize,
    hd: usize,
    rot: usize,
) -> Result<(f64, f64, f64)> {
    apple::init()?;
    let dt = Dtype::Float16;
    let half = rot / 2;
    let mk = |shape: &[i32], scale: f32, seed: usize| -> Result<Array> {
        let n: usize = shape.iter().map(|&x| x as usize).product();
        let v: Vec<half::f16> = (0..n)
            .map(|i| half::f16::from_f32((((i * 19 + seed) % 97) as f32 - 48.0) * scale))
            .collect();
        let a = Array::from_slice(&v, shape);
        a.eval()?;
        Ok(a)
    };
    let x0 = mk(&[b as i32, s as i32, dim as i32], 0.02, 1)?;
    let cos_v: Vec<f32> = (0..b * s * half).map(|i| ((i as f32) * 0.13).cos()).collect();
    let sin_v: Vec<f32> = (0..b * s * half).map(|i| ((i as f32) * 0.13).sin()).collect();
    let cos = Array::from_slice(&cos_v, &[(b * s) as i32, 1, half as i32]);
    let sin = Array::from_slice(&sin_v, &[(b * s) as i32, 1, half as i32]);
    mlx_rs::transforms::eval([&cos, &sin])?;
    let tables = vec![(cos, sin)];

    let norm1 = mk(&[dim as i32], 0.02, 2)?;
    let norm2 = mk(&[dim as i32], 0.02, 3)?;
    let scale1 = mk(&[dim as i32], 0.01, 4)?;
    let scale2 = mk(&[dim as i32], 0.01, 5)?;
    let wqkv_t = mk(&[dim as i32, (dim * 3) as i32], 0.004, 6)?;
    let wout_t = mk(&[dim as i32, dim as i32], 0.004, 7)?;
    let ffn = dim * 4; // typical SwiGLU pair width = 2 * (2 * dim)
    let w1_t = mk(&[dim as i32, ffn as i32], 0.004, 8)?;
    let w2_t = mk(&[(ffn / 2) as i32, dim as i32], 0.004, 9)?;
    let attn_scale = 1.0 / (hd as f32).sqrt();

    let run = |fused: bool| -> Result<(f64, Array)> {
        let mut xs = vec![x0.clone()];
        run_dec_block_inner_mode(
            &mut xs, &tables, &norm1, &norm2, &scale1, &scale2, &wqkv_t, None, &wout_t, None,
            &w1_t, None, &w2_t, None, s as i32, dim as i32, heads as i32, hd as i32, rot,
            attn_scale, dt, Some(fused),
        )?;
        xs[0].eval()?;
        let iters = 3usize;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            xs[0] = x0.clone();
            run_dec_block_inner_mode(
                &mut xs, &tables, &norm1, &norm2, &scale1, &scale2, &wqkv_t, None, &wout_t, None,
                &w1_t, None, &w2_t, None, s as i32, dim as i32, heads as i32, hd as i32, rot,
                attn_scale, dt, Some(fused),
            )?;
            xs[0].eval()?;
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
        Ok((ms, xs.pop().unwrap()))
    };

    let (stock_ms, out_stock) = run(false)?;
    let (fused_ms, out_fused) = run(true)?;
    let a = out_stock.as_dtype(Dtype::Float32)?.contiguous()?.reshape(&[-1])?;
    let b_arr = out_fused.as_dtype(Dtype::Float32)?.contiguous()?.reshape(&[-1])?;
    mlx_rs::transforms::eval([&a, &b_arr])?;
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.try_as_slice::<f32>()?.iter().zip(b_arr.try_as_slice::<f32>()?.iter()) {
        let (xf, yf) = (x as f64, y as f64);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let cos_sim = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
    Ok((stock_ms, fused_ms, cos_sim))
}

fn finish_vae_weight(mut w: Array, convrot: Option<usize>, mlx_dt: Dtype) -> Result<Array> {
    if let Some(group) = convrot {
        if w.shape().get(1).copied().unwrap_or(0) as usize % group == 0 {
            if w.dtype() != Dtype::Float32 {
                w = w.as_dtype(Dtype::Float32)?;
            }
            w = crate::mlx_dit::rotate_activation_mlx(&w, group)?;
        }
    }
    if w.dtype() != mlx_dt {
        w = w.as_dtype(mlx_dt)?;
    }
    Ok(w.transpose_axes(&[1, 0])?)
}

fn vae_weight_from_prefetched(
    pre: Option<PrefetchedVaeWeight>,
    lin: &QLinear,
    dev: &Device,
    candle_dt: DType,
    mlx_dt: Dtype,
) -> Result<Array> {
    if let Some(pw) = pre {
        return match pw {
            PrefetchedVaeWeight::Dense(t) => {
                let arr = t.into_array()?;
                finish_vae_weight(arr, None, mlx_dt)
            }
            PrefetchedVaeWeight::Int8 { q, scale, convrot } => {
                let n = q.shape[0] as i32;
                let q_arr = apple::array_i8_from_bytes(&q.bytes, &q.shape)?
                    .as_dtype(Dtype::Float32)?;
                let sc_arr = scale.into_array()?.as_dtype(Dtype::Float32)?;
                let sc_arr = if sc_arr.size() == 1 {
                    sc_arr.reshape(&[1, 1])?
                } else {
                    sc_arr.reshape(&[n, 1])?
                };
                let w = q_arr.multiply(&sc_arr)?;
                finish_vae_weight(w, convrot, mlx_dt)
            }
            PrefetchedVaeWeight::SvdQ4 {
                q,
                scales,
                biases,
                down,
                up,
                group_size,
                convrot,
            } => {
                let q_arr = q.into_array()?;
                let sc_arr = scales.into_array()?;
                let bi_arr = biases.into_array()?;
                let d_arr = down.map(PrefetchedTensor::into_array).transpose()?;
                let u_arr = up.map(PrefetchedTensor::into_array).transpose()?;
                let q4 = apple::SvdQ4Weight::from_mlx_arrays(
                    q_arr, sc_arr, bi_arr, group_size, d_arr, u_arr,
                )?;
                let deq_dt = if convrot.is_some() { Dtype::Float32 } else { mlx_dt };
                let w = q4.dequant_array(deq_dt)?;
                finish_vae_weight(w, convrot, mlx_dt)
            }
        };
    }
    prepare_vae_linear_weight(lin, dev, candle_dt, mlx_dt)
}

fn prepare_vae_linear_weight(
    lin: &QLinear,
    dev: &Device,
    candle_dt: DType,
    mlx_dt: Dtype,
) -> Result<Array> {
    if lin.loras.is_empty() && !lin.interleaved {
        if let Held::File { file, .. } = &lin.weight {
            return dequant_vae_weight_from_file(file, &lin.name, mlx_dt);
        }
    }
    let mut w = lin.dequant(dev, candle_dt)?;
    if let Some(group) = lin.fmt.convrot() {
        if w.dim(1)? % group == 0 {
            w = crate::weights::rotate_activation(&w, group)?;
        }
    }
    Ok(apple::array(&w)?.as_dtype(mlx_dt)?.transpose_axes(&[1, 0])?)
}

#[allow(clippy::too_many_arguments)]
fn run_streamed_dec_block(
    blk: &DecBlock,
    pre: Option<PrefetchedVaeBlock>,
    xs_mlx: &mut [Array],
    tables_mlx: &[(Array, Array)],
    si: i32,
    di: i32,
    hi: i32,
    hdi: i32,
    rot: usize,
    attn_scale: f32,
    candle_dt: DType,
    mlx_dt: Dtype,
    dev: &Device,
) -> Result<()> {
    let small = blk.mlx_small.as_ref().filter(|m| m.norm1.dtype() == mlx_dt);
    let (pre_qkv, pre_out, pre_w1, pre_w2) = match pre {
        Some(p) => (p.qkv, p.out, p.w1, p.w2),
        None => (None, None, None, None),
    };
    let opt_bias = |lin: &QLinear| -> Result<Option<Array>> {
        match &lin.bias {
            Some(b) => Ok(Some(apple::array(b)?.as_dtype(mlx_dt)?)),
            None => Ok(None),
        }
    };

    let clamp_max = match mlx_dt {
        Dtype::Float16 => 65504.0f32,
        Dtype::Bfloat16 => 3.38e38f32,
        _ => 3.4e38f32,
    };
    let use_metal = crate::metal_kernels::custom_metal_enabled()
        && matches!(mlx_dt, Dtype::Float16 | Dtype::Bfloat16)
        && hdi <= 128
        && rot.is_multiple_of(2);

    // Attention sub-block: load/drop qkv & out before MLP weights.
    {
        let wqkv_t = vae_weight_from_prefetched(pre_qkv, &blk.qkv, dev, candle_dt, mlx_dt)?;
        let wout_t = vae_weight_from_prefetched(pre_out, &blk.out, dev, candle_dt, mlx_dt)?;
        let (owned_norm1, owned_scale1, owned_bqkv, owned_bout);
        let (norm1, scale1, bqkv, bout): (&Array, &Array, Option<&Array>, Option<&Array>) =
            if let Some(sm) = small {
                mlx_rs::transforms::eval([&wqkv_t, &wout_t])?;
                (&sm.norm1, &sm.scale1, sm.bqkv.as_ref(), sm.bout.as_ref())
            } else {
                owned_norm1 = apple::array(&blk.norm1)?.as_dtype(mlx_dt)?;
                owned_scale1 = apple::array(&blk.scale1)?.as_dtype(mlx_dt)?;
                owned_bqkv = opt_bias(&blk.qkv)?;
                owned_bout = opt_bias(&blk.out)?;
                let mut evals = vec![&owned_norm1, &owned_scale1, &wqkv_t, &wout_t];
                if let Some(b) = &owned_bqkv {
                    evals.push(b);
                }
                if let Some(b) = &owned_bout {
                    evals.push(b);
                }
                mlx_rs::transforms::eval(evals)?;
                (&owned_norm1, &owned_scale1, owned_bqkv.as_ref(), owned_bout.as_ref())
            };

        for (xb, (cos, sin)) in xs_mlx.iter_mut().zip(tables_mlx) {
            let b = xb.shape()[0];
            let rows = b * si;
            let flat = xb.reshape(&[rows, di])?;
            let n1 = mlx_rs::fast::rms_norm(&flat, Some(norm1), 1e-5)?;
            let qkv = apply_lin(&n1, &wqkv_t, bqkv)?;
            let (qa, ka, va) = if use_metal {
                crate::metal_kernels::fused_qkv_qk_norm_rope_vae(
                    &qkv,
                    cos,
                    sin,
                    b as usize,
                    si as usize,
                    hi as usize,
                    hdi as usize,
                    rot,
                    1e-5,
                )?
            } else {
                let qkv3 = qkv.reshape(&[rows, hi, 3 * hdi])?;
                let q_raw = qkv3.index((.., .., 0..hdi));
                let k_raw = qkv3.index((.., .., hdi..(2 * hdi)));
                let v_raw = qkv3.index((.., .., (2 * hdi)..(3 * hdi)));
                let q = qk_norm_rope_no_weight_mlx(&q_raw, 1e-5, cos, sin, rot, mlx_dt)?;
                let k = qk_norm_rope_no_weight_mlx(&k_raw, 1e-5, cos, sin, rot, mlx_dt)?;
                let qa = q.reshape(&[b, si, hi, hdi])?.transpose_axes(&[0, 2, 1, 3])?;
                let ka = k.reshape(&[b, si, hi, hdi])?.transpose_axes(&[0, 2, 1, 3])?;
                let va = v_raw.reshape(&[b, si, hi, hdi])?.transpose_axes(&[0, 2, 1, 3])?;
                (qa, ka, va)
            };
            let o = mlx_rs::fast::scaled_dot_product_attention(
                &qa,
                &ka,
                &va,
                attn_scale,
                None,
                None,
            )?;
            let o_clean = if use_metal {
                crate::metal_kernels::fused_attn_out_clean(
                    &o, b as usize, hi as usize, si as usize, hdi as usize, clamp_max,
                )?
            } else {
                let o = o.transpose_axes(&[0, 2, 1, 3])?.reshape(&[rows, di])?;
                nan_to_num_mlx(&o)?
            };
            let o = apply_lin(&o_clean, &wout_t, bout)?;
            let out = if use_metal {
                crate::metal_kernels::fused_scale_add(&flat, &o, scale1, clamp_max)?
            } else {
                scale_add_mlx(&flat, &o, scale1)?
            };
            *xb = out.reshape(&[b, si, di])?;
            xb.eval()?;
        }
    }

    // MLP sub-block
    {
        let w1_t = vae_weight_from_prefetched(pre_w1, &blk.w1, dev, candle_dt, mlx_dt)?;
        let w2_t = vae_weight_from_prefetched(pre_w2, &blk.w2, dev, candle_dt, mlx_dt)?;
        let (owned_norm2, owned_scale2, owned_bw1, owned_bw2);
        let (norm2, scale2, bw1, bw2): (&Array, &Array, Option<&Array>, Option<&Array>) =
            if let Some(sm) = small {
                mlx_rs::transforms::eval([&w1_t, &w2_t])?;
                (&sm.norm2, &sm.scale2, sm.bw1.as_ref(), sm.bw2.as_ref())
            } else {
                owned_norm2 = apple::array(&blk.norm2)?.as_dtype(mlx_dt)?;
                owned_scale2 = apple::array(&blk.scale2)?.as_dtype(mlx_dt)?;
                owned_bw1 = opt_bias(&blk.w1)?;
                owned_bw2 = opt_bias(&blk.w2)?;
                let mut evals = vec![&owned_norm2, &owned_scale2, &w1_t, &w2_t];
                if let Some(b) = &owned_bw1 {
                    evals.push(b);
                }
                if let Some(b) = &owned_bw2 {
                    evals.push(b);
                }
                mlx_rs::transforms::eval(evals)?;
                (&owned_norm2, &owned_scale2, owned_bw1.as_ref(), owned_bw2.as_ref())
            };

        for xb in xs_mlx.iter_mut() {
            let b = xb.shape()[0];
            let rows = b * si;
            let flat = xb.reshape(&[rows, di])?;
            let n2 = mlx_rs::fast::rms_norm(&flat, Some(norm2), 1e-5)?;
            let hdn = apply_lin(&n2, &w1_t, bw1)?;
            let sw = if use_metal {
                crate::metal_kernels::fused_swiglu(&hdn)?
            } else {
                crate::mlx_dit::swiglu_mlx(&hdn)?
            };
            let ff = apply_lin(&sw, &w2_t, bw2)?;
            let out = if use_metal {
                crate::metal_kernels::fused_scale_add(&flat, &ff, scale2, clamp_max)?
            } else {
                scale_add_mlx(&flat, &ff, scale2)?
            };
            *xb = out.reshape(&[b, si, di])?;
            xb.eval()?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_dec_blocks_arrays(
    xs_mlx: &mut [Array],
    tables_mlx: &[(Array, Array)],
    blocks: &[DecBlock],
    s: usize,
    dim: usize,
    heads: usize,
    hd: usize,
    rot: usize,
    candle_dt: DType,
    mlx_dt: Dtype,
    dev: &Device,
) -> Result<()> {
    let attn_scale = 1.0 / (hd as f32).sqrt();
    let (si, di, hi, hdi) = (s as i32, dim as i32, heads as i32, hd as i32);

    let specs: Vec<DiskVaeBlockSpec> = blocks.iter().map(DiskVaeBlockSpec::from_block).collect();
    let use_async = async_vae_enabled() && specs.iter().any(DiskVaeBlockSpec::any);

    if use_async {
        return std::thread::scope(|scope| -> Result<()> {
            let (tx, rx) =
                std::sync::mpsc::sync_channel::<Result<PrefetchedVaeBlock>>(1);
            scope.spawn(move || {
                if let Some(first) = specs.first() {
                    first.prefetch();
                }
                for (bi, spec) in specs.iter().enumerate() {
                    if let Some(next) = specs.get(bi + 1) {
                        next.prefetch();
                    }
                    if tx.send(spec.read_bytes()).is_err() {
                        break;
                    }
                }
            });
            for (bi, blk) in blocks.iter().enumerate() {
                crate::progress::check()?;
                let pre = rx.recv().context("VAE SSD prefetcher channel closed")??;
                if let Some(m) = blk.mlx.as_ref().filter(|m| m.norm1.dtype() == mlx_dt) {
                    run_dec_block_inner(
                        xs_mlx,
                        tables_mlx,
                        &m.norm1,
                        &m.norm2,
                        &m.scale1,
                        &m.scale2,
                        &m.wqkv_t,
                        m.bqkv.as_ref(),
                        &m.wout_t,
                        m.bout.as_ref(),
                        &m.w1_t,
                        m.bw1.as_ref(),
                        &m.w2_t,
                        m.bw2.as_ref(),
                        si,
                        di,
                        hi,
                        hdi,
                        rot,
                        attn_scale,
                        mlx_dt,
                    )?;
                    if (bi + 1) % 6 == 0 || bi + 1 == blocks.len() {
                        mlx_rs::transforms::eval(xs_mlx.iter())?;
                    }
                } else {
                    run_streamed_dec_block(
                        blk,
                        Some(pre),
                        xs_mlx,
                        tables_mlx,
                        si,
                        di,
                        hi,
                        hdi,
                        rot,
                        attn_scale,
                        candle_dt,
                        mlx_dt,
                        dev,
                    )?;
                }
            }
            Ok(())
        });
    }

    for (bi, blk) in blocks.iter().enumerate() {
        crate::progress::check()?;
        if let Some(m) = blk.mlx.as_ref().filter(|m| m.norm1.dtype() == mlx_dt) {
            run_dec_block_inner(
                xs_mlx,
                tables_mlx,
                &m.norm1,
                &m.norm2,
                &m.scale1,
                &m.scale2,
                &m.wqkv_t,
                m.bqkv.as_ref(),
                &m.wout_t,
                m.bout.as_ref(),
                &m.w1_t,
                m.bw1.as_ref(),
                &m.w2_t,
                m.bw2.as_ref(),
                si,
                di,
                hi,
                hdi,
                rot,
                attn_scale,
                mlx_dt,
            )?;
            if (bi + 1) % 6 == 0 || bi + 1 == blocks.len() {
                mlx_rs::transforms::eval(xs_mlx.iter())?;
            }
        } else {
            run_streamed_dec_block(
                blk,
                None,
                xs_mlx,
                tables_mlx,
                si,
                di,
                hi,
                hdi,
                rot,
                attn_scale,
                candle_dt,
                mlx_dt,
                dev,
            )?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_dec_blocks_mlx(
    xs_candle: &mut [Tensor],
    tables: &[Tensor],
    blocks: &[DecBlock],
    s: usize,
    dim: usize,
    heads: usize,
    hd: usize,
    rot: usize,
    dev: &Device,
) -> Result<()> {
    if xs_candle.is_empty() {
        return Ok(());
    }
    let candle_dt = xs_candle[0].dtype();
    let mut xs_mlx: Vec<Array> = xs_candle
        .iter()
        .map(apple::array)
        .collect::<Result<Vec<_>>>()?;
    let mlx_dt = xs_mlx[0].dtype();
    let tables_mlx: Vec<(Array, Array)> = tables
        .iter()
        .map(crate::mlx_dit::rope_cos_sin)
        .collect::<Result<Vec<_>>>()?;
    for x in &xs_mlx {
        x.eval()?;
    }

    run_dec_blocks_arrays(
        &mut xs_mlx,
        &tables_mlx,
        blocks,
        s,
        dim,
        heads,
        hd,
        rot,
        candle_dt,
        mlx_dt,
        dev,
    )?;

    let target_dt = candle_dtype(mlx_dt);
    for (dst, src) in xs_candle.iter_mut().zip(&xs_mlx) {
        *dst = apple::tensor(src, dev, target_dt)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_tiles_mlx(
    z_candle: &Tensor,
    head: &DecoderHeadMlx,
    blocks: &[DecBlock],
    rope_candle: &Tensor,
    tile_batch: usize,
    candle_dt: DType,
    dev: &Device,
) -> Result<Vec<CpuVid>> {
    let mut out = Vec::with_capacity(z_candle.dim(0)?);
    decode_tiles_mlx_stream(z_candle, head, blocks, rope_candle, tile_batch, candle_dt, dev, |tile| {
        out.push(tile);
        Ok(())
    })?;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_tiles_mlx_stream<F>(
    z_candle: &Tensor,
    head: &DecoderHeadMlx,
    blocks: &[DecBlock],
    rope_candle: &Tensor,
    tile_batch: usize,
    candle_dt: DType,
    dev: &Device,
    on_tile: F,
) -> Result<()>
where
    F: FnMut(CpuVid) -> Result<()>,
{
    decode_tiles_mlx_with_heads_stream(
        z_candle, head, blocks, rope_candle, tile_batch, candle_dt, dev, 32, 64, 48, on_tile,
    )
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn decode_tiles_mlx_with_heads(
    z_candle: &Tensor,
    head: &DecoderHeadMlx,
    blocks: &[DecBlock],
    rope_candle: &Tensor,
    tile_batch: usize,
    candle_dt: DType,
    dev: &Device,
    heads: usize,
    hd: usize,
    rot: usize,
) -> Result<Vec<CpuVid>> {
    let mut out = Vec::with_capacity(z_candle.dim(0)?);
    decode_tiles_mlx_with_heads_stream(
        z_candle, head, blocks, rope_candle, tile_batch, candle_dt, dev, heads, hd, rot,
        |tile| {
            out.push(tile);
            Ok(())
        },
    )?;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn decode_tiles_mlx_with_heads_stream<F>(
    z_candle: &Tensor,
    head: &DecoderHeadMlx,
    blocks: &[DecBlock],
    rope_candle: &Tensor,
    tile_batch: usize,
    candle_dt: DType,
    dev: &Device,
    heads: usize,
    hd: usize,
    rot: usize,
    mut on_tile: F,
) -> Result<()>
where
    F: FnMut(CpuVid) -> Result<()>,
{
    let (n, c, t, h, w) = z_candle.dims5()?;
    let p = t * h * w;
    let s = p + 5;
    let mlx_dt = head.dtype;

    let tokens = apple::array(z_candle)?
        .as_dtype(Dtype::Float32)?
        .reshape(&[n as i32, c as i32, p as i32])?
        .transpose_axes(&[0, 2, 1])?; // [N, P, 24]
    let tokens = apply_lin(&tokens, &head.post_quant_wt, head.post_quant_b.as_ref())?
        .as_dtype(mlx_dt)?;
    let x = apply_lin(&tokens, &head.x_embedder_wt, head.x_embedder_b.as_ref())?; // [N, P, dim]
    let dim = x.shape()[2] as usize;
    let reg = mlx_rs::ops::broadcast_to(&head.register_tokens, &[n as i32, 4, dim as i32])?;
    let zero = Array::from(0.0f32).as_dtype(mlx_dt)?;
    let zero = mlx_rs::ops::broadcast_to(&zero, &[n as i32, 1, dim as i32])?;
    let x_full = mlx_rs::ops::concatenate(&[&x, &reg, &zero], 1)?;
    x_full.eval()?;

    let (cos_1, sin_1) = crate::mlx_dit::rope_cos_sin(rope_candle)?; // [S, 1, half]
    let half = cos_1.shape()[2];
    let sb_cap = tile_batch.max(1);
    let n_batches = n.div_ceil(sb_cap);
    let sb = n.div_ceil(n_batches);
    let mut xs_mlx = Vec::with_capacity(n_batches);
    let mut tables_mlx = Vec::with_capacity(n_batches);
    let mut start = 0usize;
    while start < n {
        let b = sb.min(n - start);
        let xb = x_full.index(((start as i32)..((start + b) as i32), .., ..));
        let cos_b = mlx_rs::ops::broadcast_to(
            &cos_1.reshape(&[1, s as i32, half])?,
            &[b as i32, s as i32, half],
        )?
        .reshape(&[(b * s) as i32, 1, half])?;
        let sin_b = mlx_rs::ops::broadcast_to(
            &sin_1.reshape(&[1, s as i32, half])?,
            &[b as i32, s as i32, half],
        )?
        .reshape(&[(b * s) as i32, 1, half])?;
        mlx_rs::transforms::eval([&cos_b, &sin_b])?;
        xs_mlx.push(xb);
        tables_mlx.push((cos_b, sin_b));
        start += b;
    }
    drop(x_full);

    run_dec_blocks_arrays(
        &mut xs_mlx,
        &tables_mlx,
        blocks,
        s,
        dim,
        heads,
        hd,
        rot,
        candle_dt,
        mlx_dt,
        dev,
    )?;
    drop(tables_mlx);

    let tile_elems = 3 * t * 4 * h * 16 * w * 16;
    for xb in xs_mlx {
        let b = xb.shape()[0] as usize;
        let y = mlx_rs::fast::layer_norm(
            &xb.as_dtype(Dtype::Float32)?,
            Some(&head.norm_out_w),
            Some(&head.norm_out_b),
            1e-5,
        )?
        .as_dtype(mlx_dt)?;
        drop(xb);
        let y = y.index((.., 0..(p as i32), ..));
        let y = apply_lin(&y, &head.proj_out_wt, head.proj_out_b.as_ref())?;
        let y = y
            .reshape(&[b as i32, t as i32, h as i32, w as i32, 3, 4, 16, 16])?
            .transpose_axes(&[0, 4, 1, 5, 2, 6, 3, 7])?
            .reshape(&[(b * tile_elems) as i32])?
            .as_dtype(Dtype::Float32)?
            .contiguous()?;
        y.eval()?;
        let data = y.try_as_slice::<f32>()?;
        for i in 0..b {
            let chunk = data[i * tile_elems..(i + 1) * tile_elems].to_vec();
            on_tile(CpuVid::from_vec(3, t * 4, h * 16, w * 16, chunk))?;
        }
    }
    Ok(())
}

// ----------------------------------------------------------------------------------------------
// Pre-cached Pure MLX Video VAE 3D Causal CNN Encoder

struct EncConvMlx {
    taps: Vec<Array>, // [Co, k, k, Ci] F32
    b: Array,         // [1, 1, 1, Co] F32
    k: usize,
    kt: usize,
}

struct EncGnMlx {
    w: Array, // [1, 1, 1, C] F32
    b: Array, // [1, 1, 1, C] F32
}

enum EncResBlockMlx {
    Full {
        n1: EncGnMlx,
        c1: EncConvMlx,
        n2: EncGnMlx,
        c2: EncConvMlx,
        short: Option<EncConvMlx>,
    },
    Shortcut(Option<EncConvMlx>),
}

/// Pre-transposed resident MLX weights for Video VAE 3D causal CNN encoder (`T=1` or causal clips).
pub(crate) struct EncoderMlx {
    conv_in: EncConvMlx,
    levels: Vec<(Vec<EncResBlockMlx>, Option<(EncConvMlx, usize)>)>,
    norm_out: EncGnMlx,
    conv_out: EncConvMlx,
    quant_conv: EncConvMlx,
}

impl EncConvMlx {
    fn load(f: &SafeFile, p: &str) -> Result<Self> {
        let w = load_tensor_mlx(f, &format!("{p}.weight"), Dtype::Float32)?;
        let sh = w.shape().to_vec();
        anyhow::ensure!(sh.len() == 5, "{p}: expected 5D conv3 weight, got {sh:?}");
        let (co, kt, k) = (sh[0], sh[2] as usize, sh[3] as usize);
        let mut taps = Vec::with_capacity(kt);
        for i in 0..kt {
            let tap = w
                .index((.., .., i as i32, .., ..))
                .transpose_axes(&[0, 2, 3, 1])?
                .contiguous()?;
            tap.eval()?;
            taps.push(tap);
        }
        let b = load_tensor_mlx(f, &format!("{p}.bias"), Dtype::Float32)?
            .reshape(&[1, 1, 1, co])?;
        b.eval()?;
        Ok(Self { taps, b, k, kt })
    }
}

impl EncGnMlx {
    fn load(f: &SafeFile, p: &str) -> Result<Self> {
        let wr = load_tensor_mlx(f, &format!("{p}.weight"), Dtype::Float32)?;
        let br = load_tensor_mlx(f, &format!("{p}.bias"), Dtype::Float32)?;
        let c = wr.shape()[0];
        let w = wr.reshape(&[1, 1, 1, c])?;
        let b = br.reshape(&[1, 1, 1, c])?;
        mlx_rs::transforms::eval([&w, &b])?;
        Ok(Self { w, b })
    }
}

fn reflect_pad_nhwc(
    x_nhwc: &Array,
    l: usize,
    r: usize,
    t_p: usize,
    b_p: usize,
) -> Result<Array> {
    let mut x = x_nhwc.clone();
    if l > 0 || r > 0 {
        let w = x.shape()[2] as usize;
        let mut parts: Vec<Array> = Vec::with_capacity(l + 1 + r);
        for i in (1..=l).rev() {
            let col = i as i32;
            parts.push(x.index((.., .., col..(col + 1), ..)));
        }
        parts.push(x.clone());
        for i in 0..r {
            let col = (w - 2 - i) as i32;
            parts.push(x.index((.., .., col..(col + 1), ..)));
        }
        let refs: Vec<&Array> = parts.iter().collect();
        x = mlx_rs::ops::concatenate(&refs, 2)?;
    }
    if t_p > 0 || b_p > 0 {
        let h = x.shape()[1] as usize;
        let mut parts: Vec<Array> = Vec::with_capacity(t_p + 1 + b_p);
        for i in (1..=t_p).rev() {
            let row = i as i32;
            parts.push(x.index((.., row..(row + 1), .., ..)));
        }
        parts.push(x.clone());
        for i in 0..b_p {
            let row = (h - 2 - i) as i32;
            parts.push(x.index((.., row..(row + 1), .., ..)));
        }
        let refs: Vec<&Array> = parts.iter().collect();
        x = mlx_rs::ops::concatenate(&refs, 1)?;
    }
    Ok(x)
}

fn causal_conv_nhwc_mlx(
    c: &EncConvMlx,
    x_nhwc: &Array,
    spatial: (usize, usize, usize, usize),
    ts: usize,
    ss: usize,
) -> Result<Array> {
    let x = if spatial != (0, 0, 0, 0) {
        reflect_pad_nhwc(x_nhwc, spatial.0, spatial.1, spatial.2, spatial.3)?
    } else {
        x_nhwc.clone()
    };
    let sh = x.shape().to_vec();
    let (t, h, w, ci) = (sh[0] as usize, sh[1], sh[2], sh[3]);
    let ssi = ss as i32;

    if t == 1 || c.kt == 1 {
        let y = mlx_rs::ops::conv2d(&x, &c.taps[c.kt - 1], (ssi, ssi), (0, 0), (1, 1), 1)?;
        return Ok(y.add(&c.b)?);
    }

    let front = (c.kt - 1) as i32;
    let z_front = mlx_rs::ops::zeros::<f32>(&[front, h, w, ci])?;
    let xp = mlx_rs::ops::concatenate(&[&z_front, &x], 0)?;
    let t_out = (t + (c.kt - 1) - c.kt) / ts + 1;

    let mut acc: Option<Array> = None;
    for k in 0..c.kt {
        let frames = if ts == 1 {
            xp.index(((k as i32)..((k + t_out) as i32), .., .., ..))
        } else {
            let idx: Vec<i32> = (0..t_out).map(|o| (o * ts + k) as i32).collect();
            let idx_a = Array::from_slice(&idx, &[t_out as i32]);
            mlx_rs::ops::indexing::take_axis(&xp, &idx_a, 0)?
        };
        let y = mlx_rs::ops::conv2d(&frames, &c.taps[k], (ssi, ssi), (0, 0), (1, 1), 1)?;
        acc = Some(match acc {
            None => y,
            Some(prev) => prev.add(&y)?,
        });
    }
    Ok(acc.unwrap().add(&c.b)?)
}

fn conv_same_nhwc_mlx(c: &EncConvMlx, x: &Array) -> Result<Array> {
    let p = c.k / 2;
    causal_conv_nhwc_mlx(c, x, (p, p, p, p), 1, 1)
}

fn group_norm_silu_per_frame_nhwc_mlx(x: &Array, gn: &EncGnMlx) -> Result<Array> {
    let sh = x.shape().to_vec();
    let (t, h, w, c) = (sh[0], sh[1], sh[2], sh[3]);
    let g = 32i32;
    let cpg = c / g;
    let grouped = x
        .reshape(&[t, h, w, g, cpg])?
        .transpose_axes(&[0, 3, 1, 2, 4])?
        .reshape(&[t, g, h * w * cpg])?;
    let mean = grouped.mean_axis(2, true)?;
    let xc = grouped.subtract(&mean)?;
    let var = xc.square()?.mean_axis(2, true)?;
    let norm = xc
        .divide(&var.add(Array::from(1e-6f32))?.sqrt()?)?
        .reshape(&[t, g, h, w, cpg])?
        .transpose_axes(&[0, 2, 3, 1, 4])?
        .reshape(&[t, h, w, c])?;
    let y = norm.multiply(&gn.w)?.add(&gn.b)?;
    Ok(mlx_rs::nn::silu(&y)?)
}

impl EncoderMlx {
    pub(crate) fn load(f: &SafeFile) -> Result<Self> {
        let mut levels = Vec::new();
        for l in 0.. {
            let p = format!("encoder.down.{l}");
            if !f.tensors.keys().any(|k| k.starts_with(&format!("{p}."))) {
                break;
            }
            let mut blocks = Vec::new();
            for b in 0..2 {
                let bp = format!("{p}.block.{b}");
                let short = if f.has(&format!("{bp}.nin_shortcut.weight")) {
                    Some(EncConvMlx::load(f, &format!("{bp}.nin_shortcut"))?)
                } else {
                    None
                };
                if f.has(&format!("{bp}.conv1.weight")) {
                    blocks.push(EncResBlockMlx::Full {
                        n1: EncGnMlx::load(f, &format!("{bp}.norm1"))?,
                        c1: EncConvMlx::load(f, &format!("{bp}.conv1"))?,
                        n2: EncGnMlx::load(f, &format!("{bp}.norm2"))?,
                        c2: EncConvMlx::load(f, &format!("{bp}.conv2"))?,
                        short,
                    });
                } else {
                    blocks.push(EncResBlockMlx::Shortcut(short));
                }
            }
            let tstride = if l == 1 || l == 2 { 2 } else { 1 };
            let ds = if f.has(&format!("{p}.downsample.conv.weight")) {
                Some((EncConvMlx::load(f, &format!("{p}.downsample.conv"))?, tstride))
            } else {
                None
            };
            levels.push((blocks, ds));
        }
        Ok(Self {
            conv_in: EncConvMlx::load(f, "encoder.conv_in")?,
            levels,
            norm_out: EncGnMlx::load(f, "encoder.norm_out")?,
            conv_out: EncConvMlx::load(f, "encoder.conv_out")?,
            quant_conv: EncConvMlx::load(f, "quant_conv")?,
        })
    }

    pub(crate) fn encode_tile(&self, x_candle: &Tensor, dev: &Device) -> Result<Tensor> {
        let x_arr = apple::array(x_candle)?.as_dtype(Dtype::Float32)?;
        let mut h = x_arr
            .squeeze_axes(&[0])?
            .transpose_axes(&[1, 2, 3, 0])?
            .contiguous()?; // [T, H, W, 3]
        h = conv_same_nhwc_mlx(&self.conv_in, &h)?;
        h.eval()?;
        for (blocks, ds) in &self.levels {
            for b in blocks {
                h = match b {
                    EncResBlockMlx::Full { n1, c1, n2, c2, short } => {
                        let y = conv_same_nhwc_mlx(c1, &group_norm_silu_per_frame_nhwc_mlx(&h, n1)?)?;
                        let sc = match short {
                            Some(s) => causal_conv_nhwc_mlx(s, &h, (0, 0, 0, 0), 1, 1)?,
                            None => h.clone(),
                        };
                        let out = conv_same_nhwc_mlx(c2, &group_norm_silu_per_frame_nhwc_mlx(&y, n2)?)?;
                        out.add(&sc)?
                    }
                    EncResBlockMlx::Shortcut(Some(s)) => {
                        causal_conv_nhwc_mlx(s, &h, (0, 0, 0, 0), 1, 1)?
                    }
                    EncResBlockMlx::Shortcut(None) => h,
                };
                h.eval()?;
            }
            if let Some((d, ts)) = ds {
                h = causal_conv_nhwc_mlx(d, &h, (0, 1, 0, 1), *ts, 2)?;
                h.eval()?;
            }
        }
        let h = conv_same_nhwc_mlx(&self.conv_out, &group_norm_silu_per_frame_nhwc_mlx(&h, &self.norm_out)?)?;
        let z = causal_conv_nhwc_mlx(&self.quant_conv, &h, (0, 0, 0, 0), 1, 1)?;
        let z_nchw = z
            .transpose_axes(&[3, 0, 1, 2])?
            .expand_dims(0)?
            .contiguous()?; // [1, Co, To, Ho, Wo]
        z_nchw.eval()?;
        apple::tensor(&z_nchw, dev, DType::F32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels;
    use crate::vae_video::{run_dec_blocks_candle, DecBlock};

    fn cos_and_rel(a: &[f32], b: &[f32]) -> (f64, f64) {
        let (mut dot, mut na, mut nb, mut diff2, mut ref2) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b.iter()) {
            let (xf, yf) = (x as f64, y as f64);
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
            let d = xf - yf;
            diff2 += d * d;
            ref2 += yf * yf;
        }
        let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
        let rel = (diff2 / ref2.max(1e-12)).sqrt();
        (cos, rel)
    }

    fn rand_qlinear(
        name: &str,
        out_f: usize,
        in_f: usize,
        seed: u64,
        with_bias: bool,
        dt: DType,
        dev: &Device,
    ) -> Result<QLinear> {
        let mut s = seed ^ 0x517c_c1b7_2722_0a95;
        let inv = 1.0 / (in_f as f32).sqrt();
        let data: Vec<f32> = (0..out_f * in_f)
            .map(|_| {
                s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let mut z = s;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                z ^= z >> 31;
                let u = ((z >> 40) as f32) / 16777216.0;
                (u * 2.0 - 1.0) * inv
            })
            .collect();
        let w = Tensor::from_vec(data, (out_f, in_f), dev)?.to_dtype(dt)?;
        let bias = if with_bias {
            let b: Vec<f32> = (0..out_f).map(|i| ((i as f32 * 0.19).sin()) * 0.05).collect();
            Some(Tensor::from_vec(b, out_f, dev)?.to_dtype(DType::F32)?)
        } else {
            None
        };
        Ok(QLinear {
            name: name.into(),
            fmt: QFormat::Dense,
            weight: Held::from_tensor(w),
            scale: None,
            block_scale: None,
            pre_quant_scale: None,
            bias,
            out_features: out_f,
            in_features: in_f,
            loras: vec![],
            interleaved: false,
            scale_cpu: None,
            nvfp4_global_scale: None,
        })
    }

    #[test]
    fn mlx_vae_blocks_match_candle_reference() -> Result<()> {
        let dev = crate::backend::new_device(0)?;
        let (b, s, heads, hd, rot) = (2usize, 16usize, 4usize, 64usize, 48usize);
        let dim = heads * hd; // 256
        let ff_hidden = 384usize;

        for dt in [DType::F16, DType::BF16] {
            let vec_t = |seed: u64, val: f32| -> Result<Tensor> {
                let v: Vec<f32> = (0..dim)
                    .map(|i| val + (((i + seed as usize) % 7) as f32) * 0.03)
                    .collect();
                Ok(Tensor::from_vec(v, dim, &dev)?.to_dtype(dt)?)
            };
            let blocks = vec![
                DecBlock {
                    norm1: vec_t(1, 0.9)?,
                    norm2: vec_t(2, 0.95)?,
                    scale1: vec_t(3, 0.5)?,
                    scale2: vec_t(4, 0.5)?,
                    qkv: rand_qlinear("b0.qkv", dim * 3, dim, 100, true, dt, &dev)?,
                    out: rand_qlinear("b0.out", dim, dim, 101, true, dt, &dev)?,
                    w1: rand_qlinear("b0.w1", ff_hidden * 2, dim, 102, true, dt, &dev)?,
                    w2: rand_qlinear("b0.w2", dim, ff_hidden, 103, true, dt, &dev)?,
                    mlx: None,
                    mlx_small: None,
                },
                DecBlock {
                    norm1: vec_t(11, 0.92)?,
                    norm2: vec_t(12, 0.88)?,
                    scale1: vec_t(13, 0.45)?,
                    scale2: vec_t(14, 0.55)?,
                    qkv: rand_qlinear("b1.qkv", dim * 3, dim, 200, false, dt, &dev)?,
                    out: rand_qlinear("b1.out", dim, dim, 201, false, dt, &dev)?,
                    w1: rand_qlinear("b1.w1", ff_hidden * 2, dim, 202, false, dt, &dev)?,
                    w2: rand_qlinear("b1.w2", dim, ff_hidden, 203, false, dt, &dev)?,
                    mlx: None,
                    mlx_small: None,
                },
            ];

            let x_data: Vec<f32> = (0..b * s * dim)
                .map(|i| ((i as f32 * 0.11).sin()) * 0.6)
                .collect();
            let x0 = Tensor::from_vec(x_data, (b, s, dim), &dev)?.to_dtype(dt)?;
            let ang: Vec<f32> = (0..s * (rot / 2))
                .map(|i| (i as f32) * 0.04)
                .collect();
            let rope = kernels::rope_table(&Tensor::from_vec(ang, (s, rot / 2), &dev)?)?
                .to_dtype(dt)?
                .to_dtype(DType::F32)?;
            let tab = rope.repeat((1, b, 1))?;

            let mut xs_ref = vec![x0.clone()];
            run_dec_blocks_candle(&blocks, &mut xs_ref, &[tab.clone()], s, dim, heads, hd, rot, &dev, dt)?;

            let mut xs_mlx = vec![x0];
            run_dec_blocks_mlx(&mut xs_mlx, &[tab], &blocks, s, dim, heads, hd, rot, &dev)?;

            let got = xs_mlx[0].to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            let reference = xs_ref[0].to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            let (cos, rel) = cos_and_rel(&got, &reference);
            assert!(
                cos >= 0.9999 && rel < 8e-3,
                "mlx_vae {:?} cos={cos}, rel={rel}",
                dt
            );
        }
        Ok(())
    }

    #[test]
    fn mlx_vae_precached_safetensors_blocks_match_candle_reference() -> Result<()> {
        let dev = crate::backend::new_device(0)?;
        let (b, s, heads, hd, rot) = (2usize, 12usize, 4usize, 64usize, 48usize);
        let dim = heads * hd;
        let ff_hidden = 384usize;
        let dt = DType::F16;

        let vec_cpu = |seed: u64, val: f32| -> Result<Tensor> {
            let v: Vec<f32> = (0..dim)
                .map(|i| val + (((i + seed as usize) % 7) as f32) * 0.03)
                .collect();
            Ok(Tensor::from_vec(v, dim, &Device::Cpu)?.to_dtype(dt)?)
        };

        let mut map = std::collections::HashMap::new();
        let ref_blocks = vec![
            DecBlock {
                norm1: vec_cpu(1, 0.9)?,
                norm2: vec_cpu(2, 0.95)?,
                scale1: vec_cpu(3, 0.5)?,
                scale2: vec_cpu(4, 0.5)?,
                qkv: rand_qlinear("b0.qkv", dim * 3, dim, 100, true, dt, &Device::Cpu)?,
                out: rand_qlinear("b0.out", dim, dim, 101, true, dt, &Device::Cpu)?,
                w1: rand_qlinear("b0.w1", ff_hidden * 2, dim, 102, true, dt, &Device::Cpu)?,
                w2: rand_qlinear("b0.w2", dim, ff_hidden, 103, true, dt, &Device::Cpu)?,
                mlx: None,
                mlx_small: None,
            },
            DecBlock {
                norm1: vec_cpu(11, 0.92)?,
                norm2: vec_cpu(12, 0.88)?,
                scale1: vec_cpu(13, 0.45)?,
                scale2: vec_cpu(14, 0.55)?,
                qkv: rand_qlinear("b1.qkv", dim * 3, dim, 200, false, dt, &Device::Cpu)?,
                out: rand_qlinear("b1.out", dim, dim, 201, false, dt, &Device::Cpu)?,
                w1: rand_qlinear("b1.w1", ff_hidden * 2, dim, 202, false, dt, &Device::Cpu)?,
                w2: rand_qlinear("b1.w2", dim, ff_hidden, 203, false, dt, &Device::Cpu)?,
                mlx: None,
                mlx_small: None,
            },
        ];

        for (i, blk) in ref_blocks.iter().enumerate() {
            let p = format!("decoder.transformer_blocks.{i}");
            map.insert(format!("{p}.norm1.weight"), blk.norm1.clone());
            map.insert(format!("{p}.norm2.weight"), blk.norm2.clone());
            map.insert(format!("{p}.scale1"), blk.scale1.clone());
            map.insert(format!("{p}.scale2"), blk.scale2.clone());
            for (suffix, lin) in [
                ("attn.to_qkv", &blk.qkv),
                ("attn.to_out", &blk.out),
                ("ff.w1", &blk.w1),
                ("ff.w2", &blk.w2),
            ] {
                map.insert(
                    format!("{p}.{suffix}.weight"),
                    lin.dequant(&Device::Cpu, dt)?,
                );
                if let Some(bias) = &lin.bias {
                    map.insert(format!("{p}.{suffix}.bias"), bias.clone());
                }
            }
        }

        let dir = std::env::temp_dir().join(format!("h3_vae_mlx_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;
        let st_path = dir.join("vae_blocks.safetensors");
        candle_core::safetensors::save(&map, &st_path)?;

        let sf = SafeFile::open(&st_path)?;
        let mut precached = Vec::new();
        let mut ref_dev_blocks = Vec::new();
        for i in 0..2usize {
            let p = format!("decoder.transformer_blocks.{i}");
            precached.push(DecBlock {
                norm1: sf.load_as(&format!("{p}.norm1.weight"), &Device::Cpu, dt)?,
                norm2: sf.load_as(&format!("{p}.norm2.weight"), &Device::Cpu, dt)?,
                scale1: sf.load_as(&format!("{p}.scale1"), &Device::Cpu, dt)?,
                scale2: sf.load_as(&format!("{p}.scale2"), &Device::Cpu, dt)?,
                qkv: QLinear::load(&sf, &format!("{p}.attn.to_qkv"), crate::weights::Placement::Disk, &Device::Cpu, dt)?,
                out: QLinear::load(&sf, &format!("{p}.attn.to_out"), crate::weights::Placement::Disk, &Device::Cpu, dt)?,
                w1: QLinear::load(&sf, &format!("{p}.ff.w1"), crate::weights::Placement::Disk, &Device::Cpu, dt)?,
                w2: QLinear::load(&sf, &format!("{p}.ff.w2"), crate::weights::Placement::Disk, &Device::Cpu, dt)?,
                mlx: Some(load_dec_block_mlx(&sf, &p, mlx_dtype(dt))?),
                mlx_small: None,
            });
            assert!(matches!(precached[i].qkv.weight, Held::File { .. }));
            ref_dev_blocks.push(DecBlock {
                norm1: sf.load_as(&format!("{p}.norm1.weight"), &dev, dt)?,
                norm2: sf.load_as(&format!("{p}.norm2.weight"), &dev, dt)?,
                scale1: sf.load_as(&format!("{p}.scale1"), &dev, dt)?,
                scale2: sf.load_as(&format!("{p}.scale2"), &dev, dt)?,
                qkv: QLinear::load(&sf, &format!("{p}.attn.to_qkv"), crate::weights::Placement::Gpu, &dev, dt)?,
                out: QLinear::load(&sf, &format!("{p}.attn.to_out"), crate::weights::Placement::Gpu, &dev, dt)?,
                w1: QLinear::load(&sf, &format!("{p}.ff.w1"), crate::weights::Placement::Gpu, &dev, dt)?,
                w2: QLinear::load(&sf, &format!("{p}.ff.w2"), crate::weights::Placement::Gpu, &dev, dt)?,
                mlx: None,
                mlx_small: None,
            });
        }

        let x_data: Vec<f32> = (0..b * s * dim)
            .map(|i| ((i as f32 * 0.11).sin()) * 0.6)
            .collect();
        let x0 = Tensor::from_vec(x_data, (b, s, dim), &dev)?.to_dtype(dt)?;
        let ang: Vec<f32> = (0..s * (rot / 2)).map(|i| (i as f32) * 0.04).collect();
        let rope = kernels::rope_table(&Tensor::from_vec(ang, (s, rot / 2), &dev)?)?
            .to_dtype(dt)?
            .to_dtype(DType::F32)?;
        let tab = rope.repeat((1, b, 1))?;

        let mut xs_ref = vec![x0.clone()];
        run_dec_blocks_candle(&ref_dev_blocks, &mut xs_ref, &[tab.clone()], s, dim, heads, hd, rot, &dev, dt)?;

        let mut xs_mlx = vec![x0];
        run_dec_blocks_mlx(&mut xs_mlx, &[tab], &precached, s, dim, heads, hd, rot, &dev)?;

        let got = xs_mlx[0].to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let reference = xs_ref[0].to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let (cos, rel) = cos_and_rel(&got, &reference);
        let _ = std::fs::remove_dir_all(&dir);
        assert!(
            cos >= 0.9999 && rel < 8e-3,
            "precached mlx_vae cos={cos}, rel={rel}"
        );
        Ok(())
    }

    #[test]
    fn mlx_vae_full_decode_tiles_matches_candle_reference() -> Result<()> {
        let dev = crate::backend::new_device(0)?;
        let (n, c_lat, t_lat, h_lat, w_lat) = (3usize, 24usize, 2usize, 2usize, 2usize);
        let p = t_lat * h_lat * w_lat; // 8
        let s = p + 5; // 13
        let (heads, hd, rot) = (4usize, 64usize, 48usize);
        let dim = heads * hd; // 256
        let ff_hidden = 384usize;
        let out_patch = 3 * 4 * 16 * 16; // 3072
        let dt = DType::F16;

        let mut map = std::collections::HashMap::new();
        let insert_lin = |map: &mut std::collections::HashMap<String, Tensor>,
                          prefix: &str,
                          out_f: usize,
                          in_f: usize,
                          seed: u64,
                          w_dt: DType,
                          with_bias: bool|
         -> Result<QLinear> {
            let ql = rand_qlinear(prefix, out_f, in_f, seed, with_bias, w_dt, &Device::Cpu)?;
            map.insert(format!("{prefix}.weight"), ql.dequant(&Device::Cpu, w_dt)?);
            if let Some(bias) = &ql.bias {
                map.insert(format!("{prefix}.bias"), bias.clone());
            }
            Ok(ql)
        };

        let mut pq = insert_lin(&mut map, "post_quant_conv", c_lat, c_lat, 11, DType::F32, true)?;
        let pq_w = map["post_quant_conv.weight"].reshape((c_lat, c_lat, 1, 1, 1))?;
        map.insert("post_quant_conv.weight".to_string(), pq_w);
        pq.weight = Held::from_tensor(map["post_quant_conv.weight"].reshape((c_lat, c_lat))?.to_device(&dev)?);
        pq.bias = pq.bias.as_ref().map(|b| b.to_device(&dev).unwrap());

        let x_embedder = insert_lin(&mut map, "decoder.x_embedder", dim, c_lat, 12, dt, true)?;
        let proj_out = insert_lin(&mut map, "decoder.proj_out", out_patch, dim, 13, dt, true)?;
        let reg_v: Vec<f32> = (0..4 * dim).map(|i| ((i as f32) * 0.07).sin() * 0.2).collect();
        let reg_cpu = Tensor::from_vec(reg_v, (1, 4, dim), &Device::Cpu)?.to_dtype(dt)?;
        map.insert("decoder.register_tokens".to_string(), reg_cpu.clone());
        let no_w = Tensor::from_vec((0..dim).map(|i| 0.9 + (i % 5) as f32 * 0.03).collect::<Vec<_>>(), dim, &Device::Cpu)?.to_dtype(dt)?;
        let no_b = Tensor::from_vec((0..dim).map(|i| ((i as f32) * 0.13).cos() * 0.04).collect::<Vec<_>>(), dim, &Device::Cpu)?.to_dtype(dt)?;
        map.insert("decoder.norm_out.weight".to_string(), no_w.clone());
        map.insert("decoder.norm_out.bias".to_string(), no_b.clone());

        let vec_cpu = |seed: u64, val: f32| -> Result<Tensor> {
            let v: Vec<f32> = (0..dim)
                .map(|i| val + (((i + seed as usize) % 7) as f32) * 0.03)
                .collect();
            Ok(Tensor::from_vec(v, dim, &Device::Cpu)?.to_dtype(dt)?)
        };
        for i in 0..2usize {
            let p_blk = format!("decoder.transformer_blocks.{i}");
            map.insert(format!("{p_blk}.norm1.weight"), vec_cpu(1 + i as u64 * 10, 0.9)?);
            map.insert(format!("{p_blk}.norm2.weight"), vec_cpu(2 + i as u64 * 10, 0.95)?);
            map.insert(format!("{p_blk}.scale1"), vec_cpu(3 + i as u64 * 10, 0.5)?);
            map.insert(format!("{p_blk}.scale2"), vec_cpu(4 + i as u64 * 10, 0.5)?);
            insert_lin(&mut map, &format!("{p_blk}.attn.to_qkv"), dim * 3, dim, 100 + i as u64 * 20, dt, true)?;
            insert_lin(&mut map, &format!("{p_blk}.attn.to_out"), dim, dim, 101 + i as u64 * 20, dt, true)?;
            insert_lin(&mut map, &format!("{p_blk}.ff.w1"), ff_hidden * 2, dim, 102 + i as u64 * 20, dt, true)?;
            insert_lin(&mut map, &format!("{p_blk}.ff.w2"), dim, ff_hidden, 103 + i as u64 * 20, dt, false)?;
        }

        let dir = std::env::temp_dir().join(format!("h3_vae_full_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;
        let st_path = dir.join("vae_full.safetensors");
        candle_core::safetensors::save(&map, &st_path)?;

        let sf = SafeFile::open(&st_path)?;
        let head = load_decoder_head_mlx(&sf, mlx_dtype(dt))?;
        let mut precached = Vec::new();
        let mut candle_blocks = Vec::new();
        for i in 0..2usize {
            let p_blk = format!("decoder.transformer_blocks.{i}");
            precached.push(DecBlock {
                norm1: sf.load_as(&format!("{p_blk}.norm1.weight"), &Device::Cpu, dt)?,
                norm2: sf.load_as(&format!("{p_blk}.norm2.weight"), &Device::Cpu, dt)?,
                scale1: sf.load_as(&format!("{p_blk}.scale1"), &Device::Cpu, dt)?,
                scale2: sf.load_as(&format!("{p_blk}.scale2"), &Device::Cpu, dt)?,
                qkv: QLinear::load(&sf, &format!("{p_blk}.attn.to_qkv"), crate::weights::Placement::Disk, &Device::Cpu, dt)?,
                out: QLinear::load(&sf, &format!("{p_blk}.attn.to_out"), crate::weights::Placement::Disk, &Device::Cpu, dt)?,
                w1: QLinear::load(&sf, &format!("{p_blk}.ff.w1"), crate::weights::Placement::Disk, &Device::Cpu, dt)?,
                w2: QLinear::load(&sf, &format!("{p_blk}.ff.w2"), crate::weights::Placement::Disk, &Device::Cpu, dt)?,
                mlx: Some(load_dec_block_mlx(&sf, &p_blk, mlx_dtype(dt))?),
                mlx_small: None,
            });
            candle_blocks.push(DecBlock {
                norm1: sf.load_as(&format!("{p_blk}.norm1.weight"), &dev, dt)?,
                norm2: sf.load_as(&format!("{p_blk}.norm2.weight"), &dev, dt)?,
                scale1: sf.load_as(&format!("{p_blk}.scale1"), &dev, dt)?,
                scale2: sf.load_as(&format!("{p_blk}.scale2"), &dev, dt)?,
                qkv: QLinear::load(&sf, &format!("{p_blk}.attn.to_qkv"), crate::weights::Placement::Gpu, &dev, dt)?,
                out: QLinear::load(&sf, &format!("{p_blk}.attn.to_out"), crate::weights::Placement::Gpu, &dev, dt)?,
                w1: QLinear::load(&sf, &format!("{p_blk}.ff.w1"), crate::weights::Placement::Gpu, &dev, dt)?,
                w2: QLinear::load(&sf, &format!("{p_blk}.ff.w2"), crate::weights::Placement::Gpu, &dev, dt)?,
                mlx: None,
                mlx_small: None,
            });
        }

        let z_data: Vec<f32> = (0..n * c_lat * p).map(|i| ((i as f32) * 0.09).sin() * 0.5).collect();
        let z = Tensor::from_vec(z_data, (n, c_lat, t_lat, h_lat, w_lat), &dev)?;
        let ang: Vec<f32> = (0..s * (rot / 2)).map(|i| (i as f32) * 0.04).collect();
        let rope = kernels::rope_table(&Tensor::from_vec(ang, (s, rot / 2), &dev)?)?
            .to_dtype(dt)?
            .to_dtype(DType::F32)?;

        // Candle reference path
        let tokens = z.reshape((n, c_lat, p))?.transpose(1, 2)?.contiguous()?;
        let tokens = pq.forward(&tokens)?.to_dtype(dt)?;
        let x_emb = QLinear::load(&sf, "decoder.x_embedder", crate::weights::Placement::Gpu, &dev, dt)?;
        let proj_dev = QLinear::load(&sf, "decoder.proj_out", crate::weights::Placement::Gpu, &dev, dt)?;
        let x = x_emb.forward(&tokens)?;
        let reg = reg_cpu.to_device(&dev)?.expand((n, 4, dim))?;
        let zero = Tensor::zeros((n, 1, dim), dt, &dev)?;
        let x = Tensor::cat(&[&x, &reg, &zero], 1)?;
        let sb = 2usize;
        let mut xs_ref: Vec<Tensor> = (0..n.div_ceil(sb))
            .map(|k| x.narrow(0, k * sb, sb.min(n - k * sb)))
            .collect::<candle_core::Result<_>>()?;
        let tabs_ref: Vec<Tensor> = xs_ref
            .iter()
            .map(|xb| rope.repeat((1, xb.dim(0).unwrap(), 1)))
            .collect::<candle_core::Result<_>>()?;
        run_dec_blocks_candle(&candle_blocks, &mut xs_ref, &tabs_ref, s, dim, heads, hd, rot, &dev, dt)?;
        let no_w_dev = no_w.to_device(&dev)?;
        let no_b_dev = no_b.to_device(&dev)?;
        let mut ref_tiles = Vec::new();
        for xb in xs_ref {
            let b = xb.dim(0)?;
            let y = crate::ops::layer_norm(&xb, Some(&no_w_dev), Some(&no_b_dev), 1e-5)?;
            let y = proj_dev.forward(&y.narrow(1, 0, p)?.contiguous()?)?;
            let y = y
                .reshape(&[b, t_lat, h_lat, w_lat, 3, 4, 16, 16][..])?
                .permute(vec![0, 4, 1, 5, 2, 6, 3, 7])?
                .contiguous()?
                .reshape((b, 3, t_lat * 4, h_lat * 16, w_lat * 16))?
                .to_dtype(DType::F32)?
                .to_device(&Device::Cpu)?;
            for i in 0..b {
                ref_tiles.push(y.get(i)?.flatten_all()?.to_vec1::<f32>()?);
            }
        }
        let _ = (x_embedder, proj_out);

        let mlx_tiles = decode_tiles_mlx_with_heads(&z, &head, &precached, &rope, sb, dt, &dev, heads, hd, rot)?;
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(mlx_tiles.len(), ref_tiles.len());
        for (i, (mt, rt)) in mlx_tiles.iter().zip(&ref_tiles).enumerate() {
            let (cos, rel) = cos_and_rel(&mt.d, rt);
            assert!(cos >= 0.9999 && rel < 8e-3, "tile {i} cos={cos} rel={rel}");
        }
        Ok(())
    }

    #[test]
    fn mlx_vae_encoder_loads_precached_safetensors_and_matches_candle() -> Result<()> {
        let dev = crate::backend::new_device(0)?;
        let mut map = std::collections::HashMap::new();
        let pseudo = |i: usize, sd: u64| -> f32 {
            let mut x = (i as u64)
                .wrapping_mul(6364136223846793005)
                .wrapping_add(sd.wrapping_mul(1442695040888963407) ^ 0x9e3779b97f4a7c15);
            x ^= x >> 30;
            x = x.wrapping_mul(0xbf58476d1ce4e5b9);
            x ^= x >> 31;
            ((x >> 40) as f32 / (1u64 << 23) as f32) - 1.0
        };
        let insert_conv3 = |map: &mut std::collections::HashMap<String, Tensor>,
                            p: &str,
                            co: usize,
                            ci: usize,
                            kt: usize,
                            k: usize,
                            sd: u64|
         -> Result<()> {
            let inv = 0.2 / ((ci * kt * k * k) as f32).sqrt();
            let w = Tensor::from_vec(
                (0..co * ci * kt * k * k).map(|i| pseudo(i, sd) * inv).collect::<Vec<_>>(),
                (co, ci, kt, k, k),
                &Device::Cpu,
            )?;
            let b = Tensor::from_vec(
                (0..co).map(|i| pseudo(i, sd + 99) * 0.02).collect::<Vec<_>>(),
                co,
                &Device::Cpu,
            )?;
            map.insert(format!("{p}.weight"), w);
            map.insert(format!("{p}.bias"), b);
            Ok(())
        };
        let insert_gn = |map: &mut std::collections::HashMap<String, Tensor>,
                         p: &str,
                         c: usize,
                         sd: u64|
         -> Result<()> {
            map.insert(
                format!("{p}.weight"),
                Tensor::from_vec((0..c).map(|i| 0.9 + (i % 5) as f32 * 0.04).collect::<Vec<_>>(), c, &Device::Cpu)?,
            );
            map.insert(
                format!("{p}.bias"),
                Tensor::from_vec((0..c).map(|i| pseudo(i, sd) * 0.03).collect::<Vec<_>>(), c, &Device::Cpu)?,
            );
            Ok(())
        };

        insert_conv3(&mut map, "encoder.conv_in", 32, 3, 3, 3, 1)?;
        // level 0: ResBlock Full (32 -> 64 with nin_shortcut) + Shortcut(None) + downsample (tstride=1, s=2)
        insert_gn(&mut map, "encoder.down.0.block.0.norm1", 32, 2)?;
        insert_conv3(&mut map, "encoder.down.0.block.0.conv1", 64, 32, 3, 3, 3)?;
        insert_gn(&mut map, "encoder.down.0.block.0.norm2", 64, 4)?;
        insert_conv3(&mut map, "encoder.down.0.block.0.conv2", 64, 64, 3, 3, 5)?;
        insert_conv3(&mut map, "encoder.down.0.block.0.nin_shortcut", 64, 32, 1, 1, 6)?;
        insert_conv3(&mut map, "encoder.down.0.downsample.conv", 64, 64, 3, 3, 7)?;
        // level 1: ResBlock Full (64 -> 64, no shortcut) + downsample (tstride=2, s=2)
        insert_gn(&mut map, "encoder.down.1.block.0.norm1", 64, 8)?;
        insert_conv3(&mut map, "encoder.down.1.block.0.conv1", 64, 64, 3, 3, 9)?;
        insert_gn(&mut map, "encoder.down.1.block.0.norm2", 64, 10)?;
        insert_conv3(&mut map, "encoder.down.1.block.0.conv2", 64, 64, 3, 3, 11)?;
        insert_conv3(&mut map, "encoder.down.1.downsample.conv", 64, 64, 3, 3, 12)?;
        insert_gn(&mut map, "encoder.norm_out", 64, 13)?;
        insert_conv3(&mut map, "encoder.conv_out", 48, 64, 3, 3, 14)?;
        insert_conv3(&mut map, "quant_conv", 48, 48, 1, 1, 15)?;

        let dir = std::env::temp_dir().join(format!("h3_vae_enc_mlx_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;
        let st_path = dir.join("vae_enc.safetensors");
        candle_core::safetensors::save(&map, &st_path)?;

        let sf = SafeFile::open(&st_path)?;
        let enc_mlx = EncoderMlx::load(&sf)?;
        let enc_ref = crate::vae_video::load_encoder(&sf, &dev)?;

        for t in [1usize, 5usize] {
            let x_data: Vec<f32> = (0..3 * t * 16 * 16).map(|i| pseudo(i, 777) * 0.6).collect();
            let x = Tensor::from_vec(x_data, (1, 3, t, 16, 16), &dev)?;
            let y_ref = crate::vae_video::encode_tile(&enc_ref, &x)?
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let y_mlx = enc_mlx
                .encode_tile(&x, &dev)?
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            assert_eq!(y_ref.len(), y_mlx.len());
            let (cos, rel) = cos_and_rel(&y_mlx, &y_ref);
            let max_abs = y_mlx
                .iter()
                .zip(&y_ref)
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                cos >= 0.9999 && max_abs < 1e-3,
                "vae encoder t={t}: cos={cos} rel={rel} max_abs={max_abs}"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn mlx_vae_encoder_lazy_load_and_decode_u8_bit_exact() -> Result<()> {
        let dev = crate::backend::new_device(0)?;
        let dt = DType::F16;
        let (dim, heads, ff_hidden, c_lat) = (2048usize, 32usize, 256usize, 24usize);
        let pseudo = |i: usize, sd: u64| -> f32 {
            let mut x = (i as u64)
                .wrapping_mul(6364136223846793005)
                .wrapping_add(sd.wrapping_mul(1442695040888963407) ^ 0x9e3779b97f4a7c15);
            x ^= x >> 30;
            x = x.wrapping_mul(0xbf58476d1ce4e5b9);
            x ^= x >> 31;
            ((x >> 40) as f32 / (1u64 << 23) as f32) - 1.0
        };
        let mut map = std::collections::HashMap::new();
        let insert_lin = |map: &mut std::collections::HashMap<String, Tensor>,
                          p: &str,
                          out_f: usize,
                          in_f: usize,
                          sd: u64,
                          dt_w: DType,
                          with_bias: bool|
         -> Result<()> {
            let inv = 0.15 / (in_f as f32).sqrt();
            let w = Tensor::from_vec(
                (0..out_f * in_f).map(|i| pseudo(i, sd) * inv).collect::<Vec<_>>(),
                (out_f, in_f),
                &Device::Cpu,
            )?
            .to_dtype(dt_w)?;
            map.insert(format!("{p}.weight"), w);
            if with_bias {
                let b = Tensor::from_vec(
                    (0..out_f).map(|i| pseudo(i, sd + 1) * 0.02).collect::<Vec<_>>(),
                    out_f,
                    &Device::Cpu,
                )?
                .to_dtype(dt_w)?;
                map.insert(format!("{p}.bias"), b);
            }
            Ok(())
        };
        let insert_conv3 = |map: &mut std::collections::HashMap<String, Tensor>,
                            p: &str,
                            co: usize,
                            ci: usize,
                            kt: usize,
                            k: usize,
                            sd: u64|
         -> Result<()> {
            let inv = 0.2 / ((ci * kt * k * k) as f32).sqrt();
            let w = Tensor::from_vec(
                (0..co * ci * kt * k * k).map(|i| pseudo(i, sd) * inv).collect::<Vec<_>>(),
                (co, ci, kt, k, k),
                &Device::Cpu,
            )?;
            let b = Tensor::from_vec((0..co).map(|i| pseudo(i, sd + 9) * 0.02).collect::<Vec<_>>(), co, &Device::Cpu)?;
            map.insert(format!("{p}.weight"), w);
            map.insert(format!("{p}.bias"), b);
            Ok(())
        };
        let insert_gn = |map: &mut std::collections::HashMap<String, Tensor>, p: &str, c: usize| -> Result<()> {
            map.insert(format!("{p}.weight"), Tensor::ones(c, DType::F32, &Device::Cpu)?);
            map.insert(format!("{p}.bias"), Tensor::zeros(c, DType::F32, &Device::Cpu)?);
            Ok(())
        };

        // Decoder weights (1 transformer block)
        let pq_w = Tensor::from_vec(
            (0..c_lat * c_lat).map(|i| pseudo(i, 1) * 0.1).collect::<Vec<_>>(),
            (c_lat, c_lat, 1, 1, 1),
            &Device::Cpu,
        )?;
        map.insert("post_quant_conv.weight".to_string(), pq_w);
        map.insert("post_quant_conv.bias".to_string(), Tensor::zeros(c_lat, DType::F32, &Device::Cpu)?);
        insert_lin(&mut map, "decoder.x_embedder", dim, c_lat, 2, dt, true)?;
        insert_lin(&mut map, "decoder.proj_out", 3 * 4 * 16 * 16, dim, 3, dt, true)?;
        map.insert("decoder.register_tokens".to_string(), Tensor::zeros((1, 4, dim), dt, &Device::Cpu)?);
        map.insert("decoder.norm_out.weight".to_string(), Tensor::ones(dim, dt, &Device::Cpu)?);
        map.insert("decoder.norm_out.bias".to_string(), Tensor::zeros(dim, dt, &Device::Cpu)?);
        map.insert("decoder.transformer_blocks.0.norm1.weight".to_string(), Tensor::ones(dim, dt, &Device::Cpu)?);
        map.insert("decoder.transformer_blocks.0.norm2.weight".to_string(), Tensor::ones(dim, dt, &Device::Cpu)?);
        map.insert("decoder.transformer_blocks.0.scale1".to_string(), Tensor::ones(dim, dt, &Device::Cpu)?);
        map.insert("decoder.transformer_blocks.0.scale2".to_string(), Tensor::ones(dim, dt, &Device::Cpu)?);
        insert_lin(&mut map, "decoder.transformer_blocks.0.attn.to_qkv", dim * 3, dim, 10, dt, true)?;
        insert_lin(&mut map, "decoder.transformer_blocks.0.attn.to_out", dim, dim, 11, dt, true)?;
        insert_lin(&mut map, "decoder.transformer_blocks.0.ff.w1", ff_hidden * 2, dim, 12, dt, true)?;
        insert_lin(&mut map, "decoder.transformer_blocks.0.ff.w2", dim, ff_hidden, 13, dt, false)?;
        let _ = heads;

        // Minimal 4-stage encoder matching 16x spatial downsample + stats
        insert_conv3(&mut map, "encoder.conv_in", 32, 3, 3, 3, 20)?;
        insert_gn(&mut map, "encoder.down.0.block.0.norm1", 32)?;
        insert_conv3(&mut map, "encoder.down.0.block.0.conv1", 32, 32, 3, 3, 21)?;
        insert_gn(&mut map, "encoder.down.0.block.0.norm2", 32)?;
        insert_conv3(&mut map, "encoder.down.0.block.0.conv2", 32, 32, 3, 3, 22)?;
        insert_conv3(&mut map, "encoder.down.0.downsample.conv", 32, 32, 3, 3, 23)?;
        for l in 1..=3 {
            insert_gn(&mut map, &format!("encoder.down.{l}.block.0.norm1"), 32)?;
            insert_conv3(&mut map, &format!("encoder.down.{l}.block.0.conv1"), 32, 32, 3, 3, 30 + l as u64)?;
            insert_gn(&mut map, &format!("encoder.down.{l}.block.0.norm2"), 32)?;
            insert_conv3(&mut map, &format!("encoder.down.{l}.block.0.conv2"), 32, 32, 3, 3, 40 + l as u64)?;
            insert_conv3(&mut map, &format!("encoder.down.{l}.downsample.conv"), 32, 32, 3, 3, 50 + l as u64)?;
        }
        insert_gn(&mut map, "encoder.norm_out", 32)?;
        insert_conv3(&mut map, "encoder.conv_out", 48, 32, 3, 3, 60)?;
        insert_conv3(&mut map, "quant_conv", 48, 48, 1, 1, 61)?;
        map.insert("latents_mean".to_string(), Tensor::zeros(c_lat, DType::F32, &Device::Cpu)?);
        map.insert("latents_std".to_string(), Tensor::ones(c_lat, DType::F32, &Device::Cpu)?);

        let dir = std::env::temp_dir().join(format!("h3_vae_lowram_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;
        let ckpt = dir.join("vvae.safetensors");
        candle_core::safetensors::save(&map, &ckpt)?;

        let mem = crate::config::Preset::LowRam.config();
        let vae = crate::vae_video::VideoVae::load(ckpt.to_str().unwrap(), &dev, &mem)?;
        // Must NOT eagerly load EncoderMlx
        assert!(vae.enc_mlx.borrow().is_none());

        // Single-frame image encode lazily loads EncoderMlx and auto-drops since !vae_resident
        let img = Tensor::from_vec(vec![0.5f32; 32 * 32 * 3], (32, 32, 3), &Device::Cpu)?;
        let z1 = vae.encode_image(&img)?;
        assert_eq!(z1.dims(), &[1, c_lat, 1, 2, 2]);
        assert!(vae.enc_mlx.borrow().is_none());

        // decode_u8 must match decode() -> media RGB24 formula bit-for-bit for both t==1 and t>1
        for lt in [1usize, 6usize] {
            let z = Tensor::from_vec(
                (0..c_lat * lt * 2 * 2).map(|i| pseudo(i, 99 + lt as u64) * 0.5).collect::<Vec<_>>(),
                (1, c_lat, lt, 2, 2),
                &dev,
            )?;
            let f32_frames = vae.decode(&z)?; // [3, F, H, W]
            let u8_frames = vae.decode_u8(&z, None)?;
            let (_, nf, h, w) = f32_frames.dims4()?;
            assert_eq!((u8_frames.frames, u8_frames.h, u8_frames.w), (nf, h, w));
            let expected: Vec<u8> = f32_frames
                .permute((1, 2, 3, 0))?
                .contiguous()?
                .flatten_all()?
                .to_vec1::<f32>()?
                .into_iter()
                .map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
                .collect();
            assert_eq!(u8_frames.data, expected, "decode_u8 mismatch at latent_t={lt}");
        }

        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn mlx_vae_streamed_async_prefetch_matches_sync() -> Result<()> {
        let dev = crate::backend::new_device(0)?;
        let (n, c_lat, t_lat, h_lat, w_lat) = (5usize, 24usize, 2usize, 2usize, 2usize);
        let p = t_lat * h_lat * w_lat;
        let s = p + 5;
        let (heads, hd, rot) = (4usize, 64usize, 48usize);
        let dim = heads * hd;
        let ff_hidden = 384usize;
        let out_patch = 3 * 4 * 16 * 16;
        let dt = DType::F16;

        let mut map = std::collections::HashMap::new();
        let insert_lin = |map: &mut std::collections::HashMap<String, Tensor>,
                          prefix: &str,
                          out_f: usize,
                          in_f: usize,
                          seed: u64,
                          w_dt: DType,
                          with_bias: bool|
         -> Result<()> {
            let ql = rand_qlinear(prefix, out_f, in_f, seed, with_bias, w_dt, &Device::Cpu)?;
            map.insert(format!("{prefix}.weight"), ql.dequant(&Device::Cpu, w_dt)?);
            if let Some(bias) = &ql.bias {
                map.insert(format!("{prefix}.bias"), bias.clone());
            }
            Ok(())
        };

        insert_lin(&mut map, "post_quant_conv", c_lat, c_lat, 11, DType::F32, true)?;
        let pq_w = map["post_quant_conv.weight"].reshape((c_lat, c_lat, 1, 1, 1))?;
        map.insert("post_quant_conv.weight".to_string(), pq_w);
        insert_lin(&mut map, "decoder.x_embedder", dim, c_lat, 12, dt, true)?;
        insert_lin(&mut map, "decoder.proj_out", out_patch, dim, 13, dt, true)?;
        let reg_v: Vec<f32> = (0..4 * dim).map(|i| ((i as f32) * 0.07).sin() * 0.2).collect();
        map.insert(
            "decoder.register_tokens".to_string(),
            Tensor::from_vec(reg_v, (1, 4, dim), &Device::Cpu)?.to_dtype(dt)?,
        );
        map.insert(
            "decoder.norm_out.weight".to_string(),
            Tensor::from_vec((0..dim).map(|i| 0.9 + (i % 5) as f32 * 0.03).collect::<Vec<_>>(), dim, &Device::Cpu)?.to_dtype(dt)?,
        );
        map.insert(
            "decoder.norm_out.bias".to_string(),
            Tensor::from_vec((0..dim).map(|i| ((i as f32) * 0.13).cos() * 0.04).collect::<Vec<_>>(), dim, &Device::Cpu)?.to_dtype(dt)?,
        );

        let vec_cpu = |seed: u64, val: f32| -> Result<Tensor> {
            let v: Vec<f32> = (0..dim)
                .map(|i| val + (((i + seed as usize) % 7) as f32) * 0.03)
                .collect();
            Ok(Tensor::from_vec(v, dim, &Device::Cpu)?.to_dtype(dt)?)
        };
        for i in 0..2usize {
            let p_blk = format!("decoder.transformer_blocks.{i}");
            map.insert(format!("{p_blk}.norm1.weight"), vec_cpu(1 + i as u64 * 10, 0.9)?);
            map.insert(format!("{p_blk}.norm2.weight"), vec_cpu(2 + i as u64 * 10, 0.95)?);
            map.insert(format!("{p_blk}.scale1"), vec_cpu(3 + i as u64 * 10, 0.5)?);
            map.insert(format!("{p_blk}.scale2"), vec_cpu(4 + i as u64 * 10, 0.5)?);
            insert_lin(&mut map, &format!("{p_blk}.attn.to_qkv"), dim * 3, dim, 100 + i as u64 * 20, dt, true)?;
            insert_lin(&mut map, &format!("{p_blk}.attn.to_out"), dim, dim, 101 + i as u64 * 20, dt, true)?;
            insert_lin(&mut map, &format!("{p_blk}.ff.w1"), ff_hidden * 2, dim, 102 + i as u64 * 20, dt, true)?;
            insert_lin(&mut map, &format!("{p_blk}.ff.w2"), dim, ff_hidden, 103 + i as u64 * 20, dt, false)?;
        }

        let dir = std::env::temp_dir().join(format!("h3_vae_stream_async_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;
        let st_path = dir.join("vae_async.safetensors");
        candle_core::safetensors::save(&map, &st_path)?;

        let sf = SafeFile::open(&st_path)?;
        let head = load_decoder_head_mlx(&sf, mlx_dtype(dt))?;
        let mut streamed_blocks = Vec::new();
        let mut resident_blocks = Vec::new();
        for i in 0..2usize {
            let p_blk = format!("decoder.transformer_blocks.{i}");
            streamed_blocks.push(DecBlock {
                norm1: sf.load_as(&format!("{p_blk}.norm1.weight"), &Device::Cpu, dt)?,
                norm2: sf.load_as(&format!("{p_blk}.norm2.weight"), &Device::Cpu, dt)?,
                scale1: sf.load_as(&format!("{p_blk}.scale1"), &Device::Cpu, dt)?,
                scale2: sf.load_as(&format!("{p_blk}.scale2"), &Device::Cpu, dt)?,
                qkv: QLinear::load(&sf, &format!("{p_blk}.attn.to_qkv"), crate::weights::Placement::Disk, &Device::Cpu, dt)?,
                out: QLinear::load(&sf, &format!("{p_blk}.attn.to_out"), crate::weights::Placement::Disk, &Device::Cpu, dt)?,
                w1: QLinear::load(&sf, &format!("{p_blk}.ff.w1"), crate::weights::Placement::Disk, &Device::Cpu, dt)?,
                w2: QLinear::load(&sf, &format!("{p_blk}.ff.w2"), crate::weights::Placement::Disk, &Device::Cpu, dt)?,
                mlx: None,
                mlx_small: Some(load_dec_block_small_mlx(&sf, &p_blk, mlx_dtype(dt))?),
            });
            resident_blocks.push(DecBlock {
                norm1: sf.load_as(&format!("{p_blk}.norm1.weight"), &Device::Cpu, dt)?,
                norm2: sf.load_as(&format!("{p_blk}.norm2.weight"), &Device::Cpu, dt)?,
                scale1: sf.load_as(&format!("{p_blk}.scale1"), &Device::Cpu, dt)?,
                scale2: sf.load_as(&format!("{p_blk}.scale2"), &Device::Cpu, dt)?,
                qkv: QLinear::load(&sf, &format!("{p_blk}.attn.to_qkv"), crate::weights::Placement::Disk, &Device::Cpu, dt)?,
                out: QLinear::load(&sf, &format!("{p_blk}.attn.to_out"), crate::weights::Placement::Disk, &Device::Cpu, dt)?,
                w1: QLinear::load(&sf, &format!("{p_blk}.ff.w1"), crate::weights::Placement::Disk, &Device::Cpu, dt)?,
                w2: QLinear::load(&sf, &format!("{p_blk}.ff.w2"), crate::weights::Placement::Disk, &Device::Cpu, dt)?,
                mlx: Some(load_dec_block_mlx(&sf, &p_blk, mlx_dtype(dt))?),
                mlx_small: None,
            });
        }

        let z_data: Vec<f32> = (0..n * c_lat * p).map(|i| ((i as f32) * 0.09).sin() * 0.5).collect();
        let z = Tensor::from_vec(z_data, (n, c_lat, t_lat, h_lat, w_lat), &dev)?;
        let ang: Vec<f32> = (0..s * (rot / 2)).map(|i| (i as f32) * 0.04).collect();
        let rope = kernels::rope_table(&Tensor::from_vec(ang, (s, rot / 2), &dev)?)?
            .to_dtype(dt)?
            .to_dtype(DType::F32)?;

        let streamed = decode_tiles_mlx_with_heads(&z, &head, &streamed_blocks, &rope, 4, dt, &dev, heads, hd, rot)?;
        let resident = decode_tiles_mlx_with_heads(&z, &head, &resident_blocks, &rope, 4, dt, &dev, heads, hd, rot)?;
        assert_eq!(streamed.len(), resident.len());
        for (a, b) in streamed.iter().zip(resident.iter()) {
            let (cos, rel) = cos_and_rel(&a.d, &b.d);
            assert!(cos >= 0.999999 && rel < 1e-3, "streamed async vs resident: cos={cos} rel={rel}");
        }

        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn mlx_vae_compiled_qk_norm_rope_matches_uncompiled() -> Result<()> {
        let dev = crate::backend::new_device(0)?;
        let (h, d, rot, eps) = (32usize, 64usize, 48usize, 1e-5f32);
        for (step, &rows) in [32usize, 128usize, 256usize].iter().enumerate() {
            let t = Tensor::from_vec(
                (0..rows * h * d)
                    .map(|i| ((i + step * 19) as f32 * 0.027).sin() * 0.7)
                    .collect::<Vec<_>>(),
                (rows, h, d),
                &dev,
            )?;
            let angles = Tensor::from_vec(
                (0..rows * (rot / 2))
                    .map(|i| ((i + step * 11) as f32) * 0.017)
                    .collect::<Vec<_>>(),
                (rows, rot / 2),
                &dev,
            )?;
            let rope = kernels::rope_table(&angles)?;
            let (cos_tab, sin_tab) = crate::mlx_dit::rope_cos_sin(&rope)?;
            for &(out_dt, candle_dt) in &[
                (Dtype::Float16, DType::F16),
                (Dtype::Bfloat16, DType::BF16),
            ] {
                let t_m = apple::array(&t.to_dtype(candle_dt)?)?;
                let got_c = qk_norm_rope_no_weight_mlx_with(
                    &t_m, eps, &cos_tab, &sin_tab, rot, out_dt, true,
                )?;
                let got_u = qk_norm_rope_no_weight_mlx_with(
                    &t_m, eps, &cos_tab, &sin_tab, rot, out_dt, false,
                )?;
                let got_v = apple::tensor(&got_c, &dev, candle_dt)?
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                let want_v = apple::tensor(&got_u, &dev, candle_dt)?
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                let (cos, rel) = cos_and_rel(&got_v, &want_v);
                assert!(
                    cos >= 0.999999 && rel < 1e-5,
                    "rows={rows} dt={out_dt:?}: cos={cos} rel={rel}"
                );
            }
        }
        Ok(())
    }
}
