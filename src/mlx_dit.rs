//! Pure MLX DiT transformer block execution on Apple Silicon.
//!
//! Keeps DiT block activations inside MLX's Metal allocator across all 50 blocks,
//! converting Candle <-> MLX only once at block 0 entry and block 49 exit, with
//! per-sub-block `eval()` checkpoints so lazy graphs never accumulate.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use anyhow::{bail, Context, Result};
use candle_core::{DType, Device, Tensor};
use mlx_rs::ops::indexing::IndexOp;
use mlx_rs::{Array, Dtype};

use crate::apple;
use crate::config::MemoryConfig;
use crate::dit::{prof, Block, DitConfig, RefinerBlock};
use crate::weights::{dummy_u8_tensor, DiskLinearSpec, PackedLinearCpu, QFormat, QLinear, Raw};

/// Pure MLX DiT forward path is enabled by default on Metal unless `H3_MLX_DIT=0`.
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("H3_MLX_DIT").map(|v| v != "0").unwrap_or(true))
}

/// Async SSD double-buffered prefetching is enabled by default when disk blocks exist unless `H3_ASYNC_STREAM=0`.
pub(crate) fn async_stream_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("H3_ASYNC_STREAM").map(|v| v != "0").unwrap_or(true))
}

/// MLX kernel fusion via `mlx_rs::transforms::compile` is enabled by default unless `H3_MLX_COMPILE=0`.
pub(crate) fn compile_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("H3_MLX_COMPILE").map(|v| v != "0").unwrap_or(true))
}

fn candle_dtype(dt: Dtype) -> DType {
    match dt {
        Dtype::Float16 => DType::F16,
        Dtype::Bfloat16 => DType::BF16,
        _ => DType::F32,
    }
}

fn prof_eval(name: &'static str, dev: &Device, f: impl FnOnce() -> Result<Array>) -> Result<Array> {
    if !prof::on() {
        return f();
    }
    prof::time(name, dev, || {
        let a = f()?;
        a.eval()?;
        Ok(a)
    })
}

/// Pre-transposed resident dense linear weight + optional bias in MLX.
pub(crate) struct DenseLinMlx {
    pub(crate) wt: Array,
    pub(crate) b: Option<Array>,
}

impl DenseLinMlx {
    pub(crate) fn from_qlinear(lin: &QLinear, dev: &Device, target_dt: Dtype) -> Result<Self> {
        if matches!(lin.fmt, QFormat::Dense) && lin.loras.is_empty() {
            if let crate::weights::Held::File { file, .. } = &lin.weight {
                return Self::from_safetensors(file, &lin.name, target_dt);
            }
        }
        let mut w = lin.dequant(dev, DType::F32)?;
        for l in &lin.loras {
            let delta = l.b.to_dtype(DType::F32)?.matmul(&l.a.to_dtype(DType::F32)?)?;
            w = (w + delta * l.scale)?;
        }
        let wt = apple::array(&w)?
            .as_dtype(target_dt)?
            .transpose_axes(&[1, 0])?
            .contiguous()?;
        let b = match &lin.bias {
            Some(tb) => {
                let arr = apple::array(tb)?.as_dtype(target_dt)?;
                arr.eval()?;
                Some(arr)
            }
            None => None,
        };
        wt.eval()?;
        Ok(Self { wt, b })
    }

    pub(crate) fn from_safetensors(
        f: &crate::weights::SafeFile,
        prefix: &str,
        target_dt: Dtype,
    ) -> Result<Self> {
        let wname = format!("{prefix}.weight");
        let w_info = f.info(&wname)?;
        let w_raw = apple::array_from_safetensors_bytes(
            f.bytes(&wname)?,
            &w_info.dtype,
            &w_info.shape,
        )?;
        f.evict(&wname);
        let w = if w_raw.dtype() != target_dt {
            w_raw.as_dtype(target_dt)?
        } else {
            w_raw
        };
        let wt = w.transpose_axes(&[1, 0])?.contiguous()?;
        let bname = format!("{prefix}.bias");
        let b = if f.has(&bname) {
            let b_info = f.info(&bname)?;
            let b_raw = apple::array_from_safetensors_bytes(
                f.bytes(&bname)?,
                &b_info.dtype,
                &b_info.shape,
            )?;
            f.evict(&bname);
            let ba = if b_raw.dtype() != target_dt {
                b_raw.as_dtype(target_dt)?
            } else {
                b_raw
            };
            ba.eval()?;
            Some(ba)
        } else {
            None
        };
        wt.eval()?;
        Ok(Self { wt, b })
    }

    pub(crate) fn forward(&self, x: &Array) -> Result<Array> {
        let y = x.matmul(&self.wt)?;
        match &self.b {
            Some(b) => Ok(y.add(b)?),
            None => Ok(y),
        }
    }

    pub(crate) fn forward_pdd(
        &self,
        h: &Array,
        n: usize,
        start: usize,
        stop: usize,
        flow_shift: f64,
    ) -> Result<Array> {
        let w = self.wt.transpose_axes(&[1, 0])?; // [n * out_per, k]
        let sh = w.shape().to_vec();
        let (out_total, k) = (sh[0] as usize, sh[1]);
        let out_per = (out_total / n) as i32;
        let rows = w.reshape(&[n as i32, out_per, k])?;
        let bias = self
            .b
            .as_ref()
            .context("PDD head missing bias")?
            .reshape(&[n as i32, out_per])?;

        let grid: Vec<f64> = (0..=n).map(|i| 1.0 - i as f64 / n as f64).collect();
        let f: Vec<f64> = grid
            .iter()
            .map(|g| 1.0 - flow_shift * g / (1.0 + (flow_shift - 1.0) * g))
            .collect();
        let dt: Vec<f64> = (start..stop).map(|i| f[i + 1] - f[i]).collect();
        let tot: f64 = dt.iter().sum();
        let first = start.max(1);
        let mut wm = rows.index((0, .., ..));
        let mut bm = bias.index((0, ..));
        for (j, i) in (first..stop).enumerate() {
            let wt = (dt[first - start + j] / tot) as f32;
            let wt_a = Array::from(wt);
            wm = wm.add(&rows.index((i as i32, .., ..)).multiply(&wt_a)?)?;
            bm = bm.add(&bias.index((i as i32, ..)).multiply(&wt_a)?)?;
        }
        Ok(h.matmul(&wm.transpose_axes(&[1, 0])?)?.add(&bm)?)
    }
}

/// Pre-transposed resident MLX weights for DiT stem projections and output heads.
pub(crate) struct DitHeadMlx {
    pub(crate) video_patch_proj: DenseLinMlx,
    pub(crate) audio_patch_proj: DenseLinMlx,
    pub(crate) final_norm: Array,
    pub(crate) final_adaln: DenseLinMlx,
    pub(crate) video_out: DenseLinMlx,
    pub(crate) audio_out: DenseLinMlx,
}

impl DitHeadMlx {
    pub(crate) fn from_dit(
        video_patch_proj: &QLinear,
        audio_patch_proj: &QLinear,
        final_norm: &Tensor,
        final_adaln: &QLinear,
        video_out: &QLinear,
        audio_out: &QLinear,
        dev: &Device,
    ) -> Result<Self> {
        let fn_arr = apple::array(final_norm)?.as_dtype(Dtype::Float32)?;
        fn_arr.eval()?;
        Ok(Self {
            video_patch_proj: DenseLinMlx::from_qlinear(video_patch_proj, dev, Dtype::Float32)?,
            audio_patch_proj: DenseLinMlx::from_qlinear(audio_patch_proj, dev, Dtype::Float32)?,
            final_norm: fn_arr,
            final_adaln: DenseLinMlx::from_qlinear(final_adaln, dev, Dtype::Float32)?,
            video_out: DenseLinMlx::from_qlinear(video_out, dev, Dtype::Float32)?,
            audio_out: DenseLinMlx::from_qlinear(audio_out, dev, Dtype::Float32)?,
        })
    }
}

/// Pure MLX `condition_proj` + `token_refiner` blocks + final norm, returning Candle stages.
pub(crate) fn refine_text_stages_mlx(
    condition_proj: &QLinear,
    refiner: &[RefinerBlock],
    refiner_norm: &Tensor,
    text: &Tensor,
    cfg: &DitConfig,
    dev: &Device,
    out_dt: DType,
) -> Result<Vec<Tensor>> {
    let mut stages = Vec::with_capacity(2 + refiner.len() * 2);
    let mut x = apple::array(&text.to_dtype(out_dt)?)?;
    let dt = x.dtype();
    let seq = x.shape()[0];
    if x.shape()[1] == cfg.hidden as i32 {
        return Ok(vec![text.to_dtype(out_dt)?.to_device(dev)?]);
    }
    let cp_raw = condition_proj.fetch(dev)?;
    x = linear_mlx(condition_proj, &cp_raw, &x, usize::MAX, dev, None)?;
    x.eval()?;
    stages.push(apple::tensor(&x, dev, out_dt)?);

    let (hi, di) = (cfg.heads as i32, cfg.head_dim as i32);
    let attn_scale = 1.0 / (cfg.head_dim as f32).sqrt();
    for b in refiner {
        crate::progress::check()?;
        let n1_w = apple::array(&b.norm1)?.as_dtype(dt)?;
        let n1 = mlx_rs::fast::rms_norm(&x, Some(&n1_w), cfg.eps)?;
        let r_qkv = b.qkv.fetch(dev)?;
        let qkv = linear_mlx(&b.qkv, &r_qkv, &n1, usize::MAX, dev, None)?;
        let parts = qkv.split_equal(3, 1)?;
        let qn_w = apple::array(&b.q_norm)?.as_dtype(Dtype::Float32)?;
        let kn_w = apple::array(&b.k_norm)?.as_dtype(Dtype::Float32)?;
        let q = mlx_rs::fast::rms_norm(&parts[0].reshape(&[seq, hi, di])?.as_dtype(Dtype::Float32)?, Some(&qn_w), cfg.eps)?
            .as_dtype(dt)?;
        let k = mlx_rs::fast::rms_norm(&parts[1].reshape(&[seq, hi, di])?.as_dtype(Dtype::Float32)?, Some(&kn_w), cfg.eps)?
            .as_dtype(dt)?;
        let v = parts[2].reshape(&[seq, hi, di])?;
        let qa = q.transpose_axes(&[1, 0, 2])?.expand_dims(0)?;
        let ka = k.transpose_axes(&[1, 0, 2])?.expand_dims(0)?;
        let va = v.transpose_axes(&[1, 0, 2])?.expand_dims(0)?;
        let a = mlx_rs::fast::scaled_dot_product_attention(&qa, &ka, &va, attn_scale, None, None)?
            .squeeze_axes(&[0])?
            .transpose_axes(&[1, 0, 2])?
            .reshape(&[seq, hi * di])?;
        let r_out = b.out.fetch(dev)?;
        x = x.add(&linear_mlx(&b.out, &r_out, &a, usize::MAX, dev, None)?)?;
        x.eval()?;
        stages.push(apple::tensor(&x, dev, out_dt)?);

        let n2_w = apple::array(&b.norm2)?.as_dtype(dt)?;
        let n2 = mlx_rs::fast::rms_norm(&x, Some(&n2_w), cfg.eps)?;
        let r_fc1 = b.fc1.fetch(dev)?;
        let hdn = linear_mlx(&b.fc1, &r_fc1, &n2, usize::MAX, dev, None)?;
        let sw = swiglu_mlx(&hdn)?;
        let r_fc2 = b.fc2.fetch(dev)?;
        x = x.add(&linear_mlx(&b.fc2, &r_fc2, &sw, usize::MAX, dev, None)?)?;
        x.eval()?;
        stages.push(apple::tensor(&x, dev, out_dt)?);
    }

    let rn_w = apple::array(refiner_norm)?.as_dtype(dt)?;
    let x_final = mlx_rs::fast::rms_norm(&x, Some(&rn_w), cfg.eps)?;
    x_final.eval()?;
    stages.push(apple::tensor(&x_final, dev, out_dt)?);
    Ok(stages)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn teacache_probe_mlx(
    head: &DitHeadMlx,
    b0: &Block,
    t_emb: &Tensor,
    curve: bool,
    rows: &Tensor,
    eps: f32,
    hidden: usize,
    dev: &Device,
    out_dt: DType,
) -> Result<Tensor> {
    let te_arr = apple::array(t_emb)?.as_dtype(Dtype::Float32)?;
    let mlx_dt = match out_dt {
        DType::F16 => Dtype::Float16,
        DType::BF16 => Dtype::Bfloat16,
        _ => Dtype::Float32,
    };
    let te = if curve {
        te_arr
    } else {
        mlx_rs::nn::silu(&te_arr)?.as_dtype(mlx_dt)?
    };
    let m = if let Some(bm) = &b0.mlx {
        if let Some((wt, b_opt)) = &bm.adaln_dense {
            let y = te.matmul(wt)?;
            match b_opt {
                Some(b) => y.add(b)?,
                None => y,
            }
        } else if let Some(y) = dense_file_forward_f32(&b0.adaln, &te, bm.adaln_bias.as_ref())? {
            y
        } else {
            let r_ad = b0.adaln.fetch(dev)?;
            linear_mlx(&b0.adaln, &r_ad, &te, usize::MAX, dev, bm.adaln_bias.as_ref())?
                .as_dtype(Dtype::Float32)?
        }
    } else if let Some(y) = dense_file_forward_f32(&b0.adaln, &te, None)? {
        y
    } else {
        let r_ad = b0.adaln.fetch(dev)?;
        linear_mlx(&b0.adaln, &r_ad, &te, usize::MAX, dev, None)?
            .as_dtype(Dtype::Float32)?
    };
    let m = m.reshape(&[3, 6 * hidden as i32])?;
    let shift_msa = m.index((0..1, 0..(hidden as i32)));
    let scale_msa = m.index((0..1, (hidden as i32)..(2 * hidden as i32)));

    let rows_arr = apple::array(rows)?.as_dtype(Dtype::Float32)?;
    let ve = head.video_patch_proj.forward(&rows_arr)?.as_dtype(mlx_dt)?;
    let norm1 = match &b0.mlx {
        Some(bm) => bm.norm1.as_dtype(Dtype::Float32)?,
        None => apple::array(&b0.norm1)?.as_dtype(Dtype::Float32)?,
    };
    let n = mlx_rs::fast::rms_norm(&ve.as_dtype(Dtype::Float32)?, Some(&norm1), eps)?;
    let probe = n
        .multiply(&scale_msa.add(Array::from(1.0f32))?)?
        .add(&shift_msa)?;
    probe.eval()?;
    apple::tensor(&probe, dev, DType::F32)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn pack_stem_mlx(
    head: &DitHeadMlx,
    all_v: &Tensor,
    all_a: &Tensor,
    run_text: &Tensor,
    layout: &crate::dit::PackedLayout,
    target_dt: DType,
) -> Result<Array> {
    let mlx_dt = match target_dt {
        DType::F16 => Dtype::Float16,
        DType::BF16 => Dtype::Bfloat16,
        _ => Dtype::Float32,
    };
    let ve = head
        .video_patch_proj
        .forward(&apple::array(all_v)?.as_dtype(Dtype::Float32)?)?
        .as_dtype(mlx_dt)?;
    let ae = head
        .audio_patch_proj
        .forward(&apple::array(all_a)?.as_dtype(Dtype::Float32)?)?
        .as_dtype(mlx_dt)?;
    let text_arr = apple::array(run_text)?.as_dtype(mlx_dt)?;

    let mut parts: Vec<Array> = Vec::with_capacity(layout.segments.len());
    let (mut vo, mut ao) = (0i32, 0i32);
    for &(a, b, k) in &layout.segments {
        let n = (b - a) as i32;
        match k {
            crate::dit::Seg::Text => parts.push(text_arr.clone()),
            k if k.is_video() => {
                parts.push(ve.index((vo..(vo + n), ..)));
                vo += n;
            }
            _ => {
                parts.push(ae.index((ao..(ao + n), ..)));
                ao += n;
            }
        }
    }
    let refs: Vec<&Array> = parts.iter().collect();
    let x = mlx_rs::ops::concatenate(&refs, 0)?;
    x.eval()?;
    Ok(x)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn final_head_mlx(
    head: &DitHeadMlx,
    x_mlx: &Array,
    t_emb: &Tensor,
    layout: &crate::dit::PackedLayout,
    v_rows_idx: Option<&[u32]>,
    a_rows_idx: Option<&[u32]>,
    v_row_scalar: u32,
    a_row_scalar: u32,
    eps: f32,
    hidden: usize,
    pdd_heads: usize,
    sample_sigmas: &[f64],
    sigma_v: f64,
    shift_video: f64,
    shift_audio: f64,
    dev: &Device,
) -> Result<(Tensor, Tensor)> {
    let te = apple::array(t_emb)?.as_dtype(Dtype::Float32)?;
    let fm = head.final_adaln.forward(&te)?; // [U, 2 * hidden]
    let hi = hidden as i32;
    let shift = fm.index((.., 0..hi));
    let fscale = fm.index((.., hi..(2 * hi)));

    let modulate_seg = |a: usize, b: usize, rows_idx: Option<&[u32]>, scalar_row: u32| -> Result<Array> {
        let seg = x_mlx.index(((a as i32)..(b as i32), ..)).as_dtype(Dtype::Float32)?;
        let n = mlx_rs::fast::rms_norm(&seg, Some(&head.final_norm), eps)?;
        match rows_idx {
            Some(r) => {
                let ids: Vec<i32> = r.iter().map(|&v| v as i32).collect();
                let ids_a = Array::from_slice(&ids, &[ids.len() as i32]);
                let sc = mlx_rs::ops::indexing::take_axis(&fscale, &ids_a, 0)?;
                let sh = mlx_rs::ops::indexing::take_axis(&shift, &ids_a, 0)?;
                Ok(n.multiply(&sc.add(Array::from(1.0f32))?)?.add(&sh)?)
            }
            None => {
                let r = scalar_row as i32;
                let sc = fscale.index((r..(r + 1), ..));
                let sh = shift.index((r..(r + 1), ..));
                Ok(n.multiply(&sc.add(Array::from(1.0f32))?)?.add(&sh)?)
            }
        }
    };

    let (va, vb) = layout.find(crate::dit::Seg::Video);
    let (aa, ab) = layout.find(crate::dit::Seg::Audio);
    let hv = modulate_seg(va, vb, v_rows_idx, v_row_scalar)?;
    let ha = modulate_seg(aa, ab, a_rows_idx, a_row_scalar)?;

    let (v_arr, a_arr) = if pdd_heads == 1 {
        (head.video_out.forward(&hv)?, head.audio_out.forward(&ha)?)
    } else {
        let n = pdd_heads;
        let i = sample_sigmas
            .iter()
            .enumerate()
            .min_by(|x, y| (x.1 - sigma_v).abs().total_cmp(&(y.1 - sigma_v).abs()))
            .map(|x| x.0)
            .unwrap_or(0);
        let sigma_next = sample_sigmas[(i + 1).min(sample_sigmas.len() - 1)];
        let to_idx = |s: f64| {
            ((1.0 - crate::dit::time_shift_sigma(s, shift_video, 1.0)) * n as f64).round() as usize
        };
        let start = to_idx(sigma_v).min(n - 1);
        let stop = to_idx(sigma_next).max(start + 1);
        (
            head.video_out.forward_pdd(&hv, n, start, stop, shift_video)?,
            head.audio_out.forward_pdd(&ha, n, start, stop, shift_audio)?,
        )
    };
    mlx_rs::transforms::eval([&v_arr, &a_arr])?;
    Ok((
        apple::tensor(&v_arr, dev, DType::F32)?,
        apple::tensor(&a_arr, dev, DType::F32)?,
    ))
}
/// Pre-converted per-block small vectors, biases, and dense AdaLN weights resident in MLX.
pub(crate) struct BlockMlx {
    pub norm1: Array,
    pub norm2: Array,
    pub q_norm: Array,
    pub k_norm: Array,
    pub qkv_bias: Option<Array>,
    pub out_bias: Option<Array>,
    pub fc1_bias: Option<Array>,
    pub fc2_bias: Option<Array>,
    pub adaln_bias: Option<Array>,
    /// Pre-transposed `[t_dim, 18*hidden]` weight + optional bias (`Float32`) for curve-form dense adaln.
    pub adaln_dense: Option<(Array, Option<Array>)>,
}

fn cache_bias(lin: &QLinear) -> Result<Option<Array>> {
    let Some(b) = &lin.bias else {
        return Ok(None);
    };
    let dt = if matches!(lin.fmt, QFormat::Int8 { .. } | QFormat::SvdQ4 { .. }) {
        Dtype::Float32
    } else {
        Dtype::Bfloat16
    };
    let arr = apple::array(b)?.as_dtype(dt)?;
    arr.eval()?;
    Ok(Some(arr))
}

impl BlockMlx {
    pub fn from_norms(norm1: &Tensor, norm2: &Tensor, q_norm: &Tensor, k_norm: &Tensor) -> Result<Self> {
        let norm1 = apple::array(norm1)?;
        let norm2 = apple::array(norm2)?;
        let q_norm = apple::array(q_norm)?.as_dtype(Dtype::Float32)?;
        let k_norm = apple::array(k_norm)?.as_dtype(Dtype::Float32)?;
        mlx_rs::transforms::eval([&norm1, &norm2, &q_norm, &k_norm])?;
        Ok(Self {
            norm1,
            norm2,
            q_norm,
            k_norm,
            qkv_bias: None,
            out_bias: None,
            fc1_bias: None,
            fc2_bias: None,
            adaln_bias: None,
            adaln_dense: None,
        })
    }

    pub fn from_block(b: &Block, dev: &Device) -> Result<Self> {
        Self::from_block_with_adaln(b, dev, true)
    }

    pub fn from_block_with_adaln(b: &Block, dev: &Device, keep_adaln_dense: bool) -> Result<Self> {
        let mut m = Self::from_norms(&b.norm1, &b.norm2, &b.q_norm, &b.k_norm)?;
        m.qkv_bias = cache_bias(&b.qkv)?;
        m.out_bias = cache_bias(&b.out)?;
        m.fc1_bias = cache_bias(&b.fc1)?;
        m.fc2_bias = cache_bias(&b.fc2)?;
        m.adaln_bias = if matches!(b.adaln.fmt, QFormat::Dense) {
            match &b.adaln.bias {
                Some(tb) => {
                    let arr = apple::array(tb)?.as_dtype(Dtype::Float32)?;
                    arr.eval()?;
                    Some(arr)
                }
                None => None,
            }
        } else {
            cache_bias(&b.adaln)?
        };
        if keep_adaln_dense || !matches!(b.adaln.weight, crate::weights::Held::File { .. }) {
            m.adaln_dense = load_adaln_dense(&b.adaln, dev)?;
        }
        Ok(m)
    }
}

pub(crate) fn load_adaln_dense(
    lin: &QLinear,
    dev: &Device,
) -> Result<Option<(Array, Option<Array>)>> {
    if !matches!(lin.fmt, QFormat::Dense) || !lin.loras.is_empty() {
        return Ok(None);
    }
    if let crate::weights::Held::File { file, .. } = &lin.weight {
        let dl = DenseLinMlx::from_safetensors(file, &lin.name, Dtype::Float32)?;
        return Ok(Some((dl.wt, dl.b)));
    }
    let w = lin.weight.get(dev)?.to_dtype(DType::F32)?;
    let wt = apple::array(&w)?.transpose_axes(&[1, 0])?.contiguous()?;
    let bias = match &lin.bias {
        Some(tb) => {
            let arr = apple::array(tb)?.as_dtype(Dtype::Float32)?;
            arr.eval()?;
            Some(arr)
        }
        None => None,
    };
    wt.eval()?;
    Ok(Some((wt, bias)))
}

/// Stream a disk-resident dense linear in Float32 directly from safetensors mmap, evicting pages
/// and evaluating immediately so no weight copy lingers in RAM or GPU cache.
fn dense_file_forward_f32(
    lin: &QLinear,
    x: &Array,
    cached_bias: Option<&Array>,
) -> Result<Option<Array>> {
    if !matches!(lin.fmt, QFormat::Dense) || !lin.loras.is_empty() {
        return Ok(None);
    }
    let crate::weights::Held::File { file, name } = &lin.weight else {
        return Ok(None);
    };
    let w_info = file.info(name)?;
    let w_raw = apple::array_from_safetensors_bytes(
        file.bytes(name)?,
        &w_info.dtype,
        &w_info.shape,
    )?;
    file.evict(name);
    let w = if w_raw.dtype() != Dtype::Float32 {
        w_raw.as_dtype(Dtype::Float32)?
    } else {
        w_raw
    };
    let x_f32 = if x.dtype() != Dtype::Float32 {
        x.as_dtype(Dtype::Float32)?
    } else {
        x.clone()
    };
    let mut out = x_f32.matmul(&w.transpose_axes(&[1, 0])?)?;
    if let Some(b) = cached_bias {
        let b_f32 = if b.dtype() != Dtype::Float32 {
            b.as_dtype(Dtype::Float32)?
        } else {
            b.clone()
        };
        out = out.add(&b_f32)?;
    } else if let Some(tb) = &lin.bias {
        let b_f32 = apple::array(tb)?.as_dtype(Dtype::Float32)?;
        out = out.add(&b_f32)?;
    }
    out.eval()?;
    Ok(Some(out))
}

/// Strictly `Send + Sync` disk-weight descriptors for a single block (background SSD prefetcher).
pub(crate) struct DiskBlockSpec {
    pub qkv: Option<DiskLinearSpec>,
    pub out: Option<DiskLinearSpec>,
    pub fc1: Option<DiskLinearSpec>,
    pub fc2: Option<DiskLinearSpec>,
    pub adaln: Option<DiskLinearSpec>,
}

impl DiskBlockSpec {
    pub fn from_block(b: &Block) -> Self {
        Self {
            qkv: b.qkv.disk_spec(),
            out: b.out.disk_spec(),
            fc1: b.fc1.disk_spec(),
            fc2: b.fc2.disk_spec(),
            adaln: b.adaln.disk_spec(),
        }
    }

    pub fn prefetch(&self) {
        for s in [&self.qkv, &self.out, &self.fc1, &self.fc2, &self.adaln]
            .into_iter()
            .flatten()
        {
            s.prefetch();
        }
    }

    pub fn pack_cpu(&self) -> Result<PrefetchedBlock> {
        Ok(PrefetchedBlock {
            qkv: self.qkv.as_ref().map(|s| s.pack_cpu()).transpose()?,
            out: self.out.as_ref().map(|s| s.pack_cpu()).transpose()?,
            fc1: self.fc1.as_ref().map(|s| s.pack_cpu()).transpose()?,
            fc2: self.fc2.as_ref().map(|s| s.pack_cpu()).transpose()?,
            adaln: self.adaln.as_ref().map(|s| s.pack_cpu()).transpose()?,
        })
    }
}

pub(crate) struct PrefetchedBlock {
    pub qkv: Option<PackedLinearCpu>,
    pub out: Option<PackedLinearCpu>,
    pub fc1: Option<PackedLinearCpu>,
    pub fc2: Option<PackedLinearCpu>,
    pub adaln: Option<PackedLinearCpu>,
}

pub(crate) enum BlockPrefetch<'a> {
    None,
    Block(Box<PrefetchedBlock>),
    LinearStream(&'a std::sync::mpsc::Receiver<Result<Option<PackedLinearCpu>>>),
}

fn pull_linear(prefetch: &mut BlockPrefetch<'_>, slot: usize) -> Result<Option<PackedLinearCpu>> {
    match prefetch {
        BlockPrefetch::None => Ok(None),
        BlockPrefetch::Block(pb) => Ok(match slot {
            0 => pb.qkv.take(),
            1 => pb.out.take(),
            2 => pb.fc1.take(),
            3 => pb.fc2.take(),
            _ => pb.adaln.take(),
        }),
        BlockPrefetch::LinearStream(rx) => match slot {
            0..=3 => rx
                .recv()
                .context("SSD linear prefetcher channel closed")?,
            _ => Ok(None),
        },
    }
}

/// Precomputed per-run RoPE cosine/sine tables `[S, 1, half]` in `Float32`.
pub(crate) fn rope_cos_sin(rope: &Tensor) -> Result<(Array, Array)> {
    let arr = apple::array(rope)?.as_dtype(Dtype::Float32)?;
    let cos = arr.index(0).expand_dims(1)?;
    let sin = arr.index(1).expand_dims(1)?;
    mlx_rs::transforms::eval([&cos, &sin])?;
    Ok((cos, sin))
}

pub(crate) struct StepCtxMlx<'a> {
    pub t_emb_candle: &'a Tensor,
    pub t_emb_mlx: Array,
    pub idx: Array,
    pub rope_cos: &'a Array,
    pub rope_sin: &'a Array,
    pub rot: usize,
    pub u: usize,
    pub prefix_tokens: usize,
    pub spark_topk: usize,
}

impl<'a> StepCtxMlx<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        t_emb_candle: &'a Tensor,
        curve: bool,
        idx_slice: &[u32],
        rope_cos: &'a Array,
        rope_sin: &'a Array,
        rot: usize,
        u: usize,
        prefix_tokens: usize,
        spark_topk: usize,
    ) -> Result<Self> {
        let t_emb_raw = apple::array(t_emb_candle)?;
        let t_emb_mlx = if curve {
            t_emb_raw.as_dtype(Dtype::Float32)?
        } else {
            mlx_rs::nn::silu(&t_emb_raw)?.as_dtype(Dtype::Bfloat16)?
        };
        let idx = Array::from_slice(idx_slice, &[idx_slice.len() as i32]);
        mlx_rs::transforms::eval([&t_emb_mlx, &idx])?;
        Ok(Self {
            t_emb_candle,
            t_emb_mlx,
            idx,
            rope_cos,
            rope_sin,
            rot,
            u,
            prefix_tokens,
            spark_topk,
        })
    }
}

thread_local! {
    static HADAMARD_MLX: RefCell<HashMap<(usize, i32), Array>> = Default::default();
}

fn hadamard_mlx(size: usize, dt: Dtype) -> Result<Array> {
    let key = (size, dt as i32);
    if let Some(h) = HADAMARD_MLX.with(|c| c.borrow().get(&key).cloned()) {
        return Ok(h);
    }
    let h4: [f32; 16] = [
        1., 1., 1., -1., 1., 1., -1., 1., 1., -1., 1., 1., -1., 1., 1., 1.,
    ];
    let mut h = h4.to_vec();
    let mut n = 4;
    while n < size {
        let mut out = vec![0f32; n * 4 * n * 4];
        for i in 0..n {
            for j in 0..n {
                for a in 0..4 {
                    for b in 0..4 {
                        out[(i * 4 + a) * (n * 4) + j * 4 + b] = h[i * n + j] * h4[a * 4 + b];
                    }
                }
            }
        }
        h = out;
        n *= 4;
    }
    if n != size {
        bail!("ConvRot group size {size} is not a power of 4");
    }
    let norm = (size as f32).sqrt();
    let h: Vec<f32> = h.into_iter().map(|v| v / norm).collect();
    let arr = Array::from_slice(&h, &[size as i32, size as i32]).as_dtype(dt)?;
    arr.eval()?;
    HADAMARD_MLX.with(|c| c.borrow_mut().insert(key, arr.clone()));
    Ok(arr)
}

/// Rotate the last dim of `x` group-wise by the normalized regular ConvRot Hadamard.
pub(crate) fn rotate_activation_mlx(x: &Array, group: usize) -> Result<Array> {
    let shape = x.shape().to_vec();
    let last = *shape.last().context("empty tensor shape")? as usize;
    if last % group != 0 {
        bail!("ConvRot group {group} does not divide {:?}", shape);
    }
    let h = hadamard_mlx(group, x.dtype())?;
    let total: usize = shape.iter().map(|&d| d as usize).product();
    let rows = (total / group) as i32;
    let y = x.reshape(&[rows, group as i32])?.matmul(&h)?;
    Ok(y.reshape(&shape)?)
}

type CompiledSliceFn =
    Box<dyn FnMut(&[Array]) -> std::result::Result<Vec<Array>, mlx_rs::error::Exception>>;

thread_local! {
    static COMPILED_SILU_MUL: RefCell<Option<CompiledSliceFn>> = RefCell::new(None);
    static COMPILED_RMS_MODULATE: RefCell<HashMap<u32, CompiledSliceFn>> = RefCell::new(HashMap::new());
    static COMPILED_GATE_ADD: RefCell<Option<CompiledSliceFn>> = RefCell::new(None);
    static COMPILED_DIT_QK_NORM_ROPE: RefCell<HashMap<(u32, usize, usize, i32), CompiledSliceFn>> =
        RefCell::new(HashMap::new());
}

fn rms_modulate_mlx_uncompiled(
    x: &Array,
    w: &Array,
    eps: f32,
    scale: &Array,
    shift: &Array,
    idx: &Array,
) -> std::result::Result<Array, mlx_rs::error::Exception> {
    let dt = x.dtype();
    let n = mlx_rs::fast::rms_norm(x, Some(w), eps)?;
    let one = Array::from(1.0f32).as_dtype(dt)?;
    let sc1 = scale.as_dtype(dt)?.add(&one)?;
    let sh = shift.as_dtype(dt)?;
    let sc_tok = mlx_rs::ops::indexing::take_axis(&sc1, idx, 0)?;
    let sh_tok = mlx_rs::ops::indexing::take_axis(&sh, idx, 0)?;
    n.multiply(&sc_tok)?.add(&sh_tok)
}

fn rms_modulate_mlx_compiled(
    x: &Array,
    w: &Array,
    eps: f32,
    scale: &Array,
    shift: &Array,
    idx: &Array,
) -> Result<Array> {
    let out = COMPILED_RMS_MODULATE.with(|cell| {
        let mut map = cell.borrow_mut();
        let f = map.entry(eps.to_bits()).or_insert_with(|| {
            Box::new(mlx_rs::transforms::compile::compile(
                move |args: &[Array]| -> std::result::Result<Vec<Array>, mlx_rs::error::Exception> {
                    Ok(vec![rms_modulate_mlx_uncompiled(
                        &args[0], &args[1], eps, &args[2], &args[3], &args[4],
                    )?])
                },
                true,
            ))
        });
        f(&[x.clone(), w.clone(), scale.clone(), shift.clone(), idx.clone()])
    })?;
    Ok(out.into_iter().next().unwrap())
}

pub(crate) fn rms_modulate_mlx(
    x: &Array,
    w: &Array,
    eps: f32,
    scale: &Array,
    shift: &Array,
    idx: &Array,
) -> Result<Array> {
    if compile_enabled() {
        rms_modulate_mlx_compiled(x, w, eps, scale, shift, idx)
    } else {
        Ok(rms_modulate_mlx_uncompiled(x, w, eps, scale, shift, idx)?)
    }
}

fn gate_add_mlx_uncompiled(
    x: &Array,
    y: &Array,
    gate: &Array,
    idx: &Array,
) -> std::result::Result<Array, mlx_rs::error::Exception> {
    let g = mlx_rs::ops::indexing::take_axis(&gate.as_dtype(x.dtype())?, idx, 0)?;
    x.add(&y.multiply(&g)?)
}

fn gate_add_mlx_compiled(
    x: &Array,
    y: &Array,
    gate: &Array,
    idx: &Array,
) -> Result<Array> {
    let out = COMPILED_GATE_ADD.with(|cell| {
        let mut opt = cell.borrow_mut();
        let f = opt.get_or_insert_with(|| {
            Box::new(mlx_rs::transforms::compile::compile(
                |args: &[Array]| -> std::result::Result<Vec<Array>, mlx_rs::error::Exception> {
                    Ok(vec![gate_add_mlx_uncompiled(&args[0], &args[1], &args[2], &args[3])?])
                },
                true,
            ))
        });
        f(&[x.clone(), y.clone(), gate.clone(), idx.clone()])
    })?;
    Ok(out.into_iter().next().unwrap())
}

pub(crate) fn gate_add_mlx(
    x: &Array,
    y: &Array,
    gate: &Array,
    idx: &Array,
) -> Result<Array> {
    if compile_enabled() {
        gate_add_mlx_compiled(x, y, gate, idx)
    } else {
        Ok(gate_add_mlx_uncompiled(x, y, gate, idx)?)
    }
}

fn rope_rotate_mlx_uncompiled(
    a: &Array,
    b: &Array,
    cos: &Array,
    sin: &Array,
) -> std::result::Result<(Array, Array), mlx_rs::error::Exception> {
    let left = a.multiply(cos)?.subtract(&b.multiply(sin)?)?;
    let right = a.multiply(sin)?.add(&b.multiply(cos)?)?;
    Ok((left, right))
}

fn qk_norm_rope_mlx_uncompiled(
    t: &Array,
    w_f32: &Array,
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
    let mut y = mlx_rs::fast::rms_norm(&t_f32, Some(w_f32), eps)?;
    let half = rot / 2;
    if half > 0 {
        let half_i = half as i32;
        let rot_i = rot as i32;
        let a = y.index((.., .., 0..half_i));
        let b = y.index((.., .., half_i..rot_i));
        let (left, right) = rope_rotate_mlx_uncompiled(&a, &b, cos, sin)?;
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

#[allow(clippy::too_many_arguments)]
fn qk_norm_rope_mlx_with(
    t: &Array,
    w_f32: &Array,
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
        let out = COMPILED_DIT_QK_NORM_ROPE.with(|cell| {
            let mut map = cell.borrow_mut();
            let f = map.entry(key).or_insert_with(|| {
                Box::new(mlx_rs::transforms::compile::compile(
                    move |args: &[Array]| -> std::result::Result<Vec<Array>, mlx_rs::error::Exception> {
                        Ok(vec![qk_norm_rope_mlx_uncompiled(
                            &args[0], &args[1], eps, &args[2], &args[3], rot, d, out_dt,
                        )?])
                    },
                    false,
                ))
            });
            f(&[t.clone(), w_f32.clone(), cos.clone(), sin.clone()])
        })?;
        Ok(out.into_iter().next().unwrap())
    } else {
        Ok(qk_norm_rope_mlx_uncompiled(t, w_f32, eps, cos, sin, rot, d, out_dt)?)
    }
}

pub(crate) fn qk_norm_rope_mlx(
    t: &Array,
    w_f32: &Array,
    eps: f32,
    cos: &Array,
    sin: &Array,
    rot: usize,
    out_dt: Dtype,
) -> Result<Array> {
    qk_norm_rope_mlx_with(t, w_f32, eps, cos, sin, rot, out_dt, compile_enabled())
}

fn spark_attn_config(req_topk: usize) -> Option<(usize, usize)> {
    let topk = if req_topk > 0 {
        req_topk
    } else {
        std::env::var("H3_SPARK_TOPK")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&k| k > 0)?
    };
    let block_size = std::env::var("H3_SPARK_BLOCK_SIZE")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(64)
        .max(16);
    Some((block_size, topk))
}

/// Block-sparse Spark-H3 attention over `[1, H, S, D]` tensors.
/// Keeps ALL prefix blocks (`0..prefix_tokens`, i.e., text/cond/refs/audio in `PackedLayout`),
/// the local neighbor window `[qb-1..=qb+1]`, and the top-K highest-scoring global blocks.
pub(crate) fn attend_spark_mlx(
    qa: &Array,
    ka: &Array,
    va: &Array,
    d: usize,
    block_size: usize,
    topk: usize,
    prefix_tokens: usize,
) -> Result<Array> {
    let h = qa.shape()[1];
    let s = qa.shape()[2] as usize;
    let scale = 1.0 / (d as f32).sqrt();
    let n_blocks = s.div_ceil(block_size);
    let prefix_blocks = prefix_tokens.div_ceil(block_size).min(n_blocks);
    if s <= block_size * (prefix_blocks + topk + 2) {
        return Ok(mlx_rs::fast::scaled_dot_product_attention(qa, ka, va, scale, None, None)?);
    }

    let padded = n_blocks * block_size;
    let pool_rows = |arr: &Array| -> Result<Array> {
        let a32 = if arr.dtype() != Dtype::Float32 {
            arr.as_dtype(Dtype::Float32)?
        } else {
            arr.clone()
        };
        let a_pad = if padded > s {
            let z = mlx_rs::ops::zeros::<f32>(&[1, h, (padded - s) as i32, d as i32])?;
            mlx_rs::ops::concatenate(&[&a32, &z], 2)?
        } else {
            a32
        };
        Ok(a_pad
            .reshape(&[1, h, n_blocks as i32, block_size as i32, d as i32])?
            .mean_axis(3, false)?)
    };

    let q_pool = pool_rows(qa)?;
    let k_pool = pool_rows(ka)?;
    let scores = q_pool
        .matmul(&k_pool.transpose_axes(&[0, 1, 3, 2])?)?
        .mean_axis(1, false)?
        .squeeze_axes(&[0])?
        .contiguous()?;
    let q_group_blocks = if n_blocks > 32 { n_blocks.div_ceil(24) } else { 1 };
    let n_groups = n_blocks.div_ceil(q_group_blocks);
    let grp_scores = if n_blocks <= q_group_blocks {
        scores.mean_axis(0, true)?
    } else {
        let padded_r = n_groups * q_group_blocks;
        let s_pad = if padded_r > n_blocks {
            let z = mlx_rs::ops::zeros::<f32>(&[(padded_r - n_blocks) as i32, n_blocks as i32])?;
            mlx_rs::ops::concatenate(&[&scores, &z], 0)?
        } else {
            scores
        };
        s_pad
            .reshape(&[n_groups as i32, q_group_blocks as i32, n_blocks as i32])?
            .mean_axis(1, false)?
    };
    let n_keep = (prefix_blocks + q_group_blocks + 2 + topk).min(n_blocks);
    let mut boost_vec = vec![0.0f32; n_groups * n_blocks];
    for g in 0..n_groups {
        let qb0 = g * q_group_blocks;
        let qb1 = (qb0 + q_group_blocks).min(n_blocks);
        for pb in 0..prefix_blocks {
            boost_vec[g * n_blocks + pb] = 1e9;
        }
        let local0 = qb0.saturating_sub(1);
        let local1 = qb1.min(n_blocks - 1);
        for lb in local0..=local1 {
            boost_vec[g * n_blocks + lb] = 1e9;
        }
    }
    let boost = Array::from_slice(&boost_vec, &[n_groups as i32, n_blocks as i32]);
    let combined = grp_scores.add(&boost)?;
    let sorted = mlx_rs::ops::argsort_axis(&combined.negative()?, -1)?;
    let top_idx = sorted.index((.., 0..(n_keep as i32))).as_dtype(Dtype::Int32)?;

    // Use custom tiled simdgroup_matrix Block-Sparse FlashAttention v2 only when explicitly requested via H3_SPARK_KERNEL=metal;
    // by default MLX Steel SDPA over GPU-selected K/V blocks is faster (3.08x-3.38x vs dense on M4 Max).
    let use_metal_fa = std::env::var("H3_SPARK_KERNEL").ok().as_deref() == Some("metal");
    if use_metal_fa
        && crate::metal_kernels::custom_metal_enabled()
        && d == 128
        && matches!(qa.dtype(), Dtype::Float16 | Dtype::Bfloat16)
    {
        return crate::metal_kernels::fused_block_sparse_flash_attn(
            qa,
            ka,
            va,
            &top_idx,
            n_keep,
            scale,
            block_size,
            q_group_blocks,
        );
    }

    // Fast batched GPU gather + MLX Steel simdgroup_matrix SDPA (eliminates CPU sort/dedup loop).
    // Expand block indices [n_groups, n_keep] -> token indices [n_groups, n_keep * block_size]
    // cleanly without blocking on `scores.eval()` during pooling.
    top_idx.eval()?;
    let idx_slice = top_idx.try_as_slice::<i32>()?;
    let mut out_blocks = Vec::with_capacity(n_groups);
    for g in 0..n_groups {
        let qb0 = g * q_group_blocks;
        let qb1 = (qb0 + q_group_blocks).min(n_blocks);
        let mut selected: Vec<usize> = idx_slice[g * n_keep..(g + 1) * n_keep]
            .iter()
            .map(|&v| v as usize)
            .collect();
        selected.sort_unstable();
        selected.dedup();

        let (k_sel, v_sel) = if selected.len() == n_blocks {
            (ka.clone(), va.clone())
        } else {
            let mut idx_vec = Vec::with_capacity(selected.len() * block_size);
            for kb in selected {
                let b0 = kb * block_size;
                let b1 = (b0 + block_size).min(s);
                for pos in b0..b1 {
                    idx_vec.push(pos as i32);
                }
            }
            let kv_idx = Array::from_slice(&idx_vec, &[idx_vec.len() as i32]);
            (
                mlx_rs::ops::indexing::take_axis(ka, &kv_idx, 2)?,
                mlx_rs::ops::indexing::take_axis(va, &kv_idx, 2)?,
            )
        };
        let q0 = (qb0 * block_size) as i32;
        let q1 = (qb1 * block_size).min(s) as i32;
        let q_blk = qa.index((.., .., q0..q1, ..));
        let ob = mlx_rs::fast::scaled_dot_product_attention(&q_blk, &k_sel, &v_sel, scale, None, None)?;
        out_blocks.push(ob);
    }

    Ok(mlx_rs::ops::concatenate(&out_blocks, 2)?)
}

fn sdpa_maybe_spark(
    qa: &Array,
    ka: &Array,
    va: &Array,
    d: usize,
    prefix_tokens: usize,
    spark_topk: usize,
) -> Result<Array> {
    if let Some((block_size, topk)) = spark_attn_config(spark_topk) {
        attend_spark_mlx(qa, ka, va, d, block_size, topk, prefix_tokens)
    } else {
        Ok(mlx_rs::fast::scaled_dot_product_attention(
            qa,
            ka,
            va,
            1.0 / (d as f32).sqrt(),
            None,
            None,
        )?)
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn attend_mlx(
    qkv: &Array,
    q_norm: &Array,
    k_norm: &Array,
    eps: f32,
    cos: &Array,
    sin: &Array,
    rot: usize,
    h: usize,
    d: usize,
    prefix_tokens: usize,
    spark_topk: usize,
) -> Result<Array> {
    let s = qkv.shape()[0];
    let out_dt = qkv.dtype();
    let (hi, di) = (h as i32, d as i32);
    let (qa, ka, va) = if crate::metal_kernels::custom_metal_enabled()
        && matches!(out_dt, Dtype::Float16 | Dtype::Bfloat16)
        && d <= 128
        && rot.is_multiple_of(2)
    {
        crate::metal_kernels::fused_qkv_qk_norm_rope_dit(
            qkv,
            q_norm,
            k_norm,
            cos,
            sin,
            s as usize,
            h,
            d,
            rot,
            eps,
        )?
    } else {
        let parts = qkv.split_equal(3, 1)?;
        let q = qk_norm_rope_mlx(&parts[0].reshape(&[s, hi, di])?, q_norm, eps, cos, sin, rot, out_dt)?;
        let k = qk_norm_rope_mlx(&parts[1].reshape(&[s, hi, di])?, k_norm, eps, cos, sin, rot, out_dt)?;
        let v = parts[2].reshape(&[s, hi, di])?;
        let qa = q.transpose_axes(&[1, 0, 2])?.expand_dims(0)?;
        let ka = k.transpose_axes(&[1, 0, 2])?.expand_dims(0)?;
        let va = v.transpose_axes(&[1, 0, 2])?.expand_dims(0)?;
        (qa, ka, va)
    };
    let o = sdpa_maybe_spark(&qa, &ka, &va, d, prefix_tokens, spark_topk)?;
    Ok(o.squeeze_axes(&[0])?
        .transpose_axes(&[1, 0, 2])?
        .reshape(&[s, hi * di])?)
}

fn silu_mul_mlx_uncompiled(
    g: &Array,
    u: &Array,
) -> std::result::Result<Array, mlx_rs::error::Exception> {
    let dt = g.dtype();
    let gf = g.as_dtype(Dtype::Float32)?;
    let uf = u.as_dtype(Dtype::Float32)?;
    mlx_rs::nn::silu(&gf)?.multiply(&uf)?.as_dtype(dt)
}

fn silu_mul_mlx_compiled(g: &Array, u: &Array) -> Result<Array> {
    let out = COMPILED_SILU_MUL.with(|cell| {
        let mut opt = cell.borrow_mut();
        let f = opt.get_or_insert_with(|| {
            Box::new(mlx_rs::transforms::compile::compile(
                |args: &[Array]| -> std::result::Result<Vec<Array>, mlx_rs::error::Exception> {
                    Ok(vec![silu_mul_mlx_uncompiled(&args[0], &args[1])?])
                },
                true,
            ))
        });
        f(&[g.clone(), u.clone()])
    })?;
    Ok(out.into_iter().next().unwrap())
}

fn swiglu_mlx_with(x: &Array, compiled: bool) -> Result<Array> {
    let parts = x.split_equal(2, -1)?;
    if compiled {
        silu_mul_mlx_compiled(&parts[0], &parts[1])
    } else {
        Ok(silu_mul_mlx_uncompiled(&parts[0], &parts[1])?)
    }
}

pub(crate) fn swiglu_mlx(x: &Array) -> Result<Array> {
    if crate::metal_kernels::custom_metal_enabled()
        && matches!(x.dtype(), Dtype::Float16 | Dtype::Bfloat16)
    {
        return crate::metal_kernels::fused_swiglu(x);
    }
    swiglu_mlx_with(x, compile_enabled())
}

fn swiglu_interleaved_mlx_with(x: &Array, compiled: bool) -> Result<Array> {
    let shape = x.shape().to_vec();
    let last = *shape.last().context("empty shape")? as usize;
    let f = last / 2;
    let total: usize = shape.iter().map(|&d| d as usize).product();
    let rows = (total / last) as i32;
    let xr = x.reshape(&[rows, f as i32, 2])?;
    let g = xr.index((.., .., 0));
    let u = xr.index((.., .., 1));
    let y = if compiled {
        silu_mul_mlx_compiled(&g, &u)?
    } else {
        silu_mul_mlx_uncompiled(&g, &u)?
    };
    let mut out_shape = shape;
    *out_shape.last_mut().unwrap() = f as i32;
    if y.shape() == out_shape.as_slice() {
        Ok(y)
    } else {
        Ok(y.reshape(&out_shape)?)
    }
}

pub(crate) fn swiglu_interleaved_mlx(x: &Array) -> Result<Array> {
    swiglu_interleaved_mlx_with(x, compile_enabled())
}

pub(crate) fn linear_mlx(
    lin: &QLinear,
    raw: &Raw,
    x: &Array,
    chunk: usize,
    dev: &Device,
    cached_bias: Option<&Array>,
) -> Result<Array> {
    linear_mlx_inner(lin, raw, x, chunk, dev, cached_bias, false)
}

fn int8_gemm_dequant_enabled(rows: usize, x_dt: Dtype) -> bool {
    if !matches!(x_dt, Dtype::Bfloat16 | Dtype::Float16) {
        return false;
    }
    static OVERRIDE: OnceLock<Option<bool>> = OnceLock::new();
    if let Some(force) = *OVERRIDE.get_or_init(|| match std::env::var("H3_INT8_GEMM").ok().as_deref() {
        Some("dequant") => Some(true),
        Some("qmm") => Some(false),
        _ => None,
    }) {
        return force;
    }
    rows >= 1024
}

enum Int8Ref<'a> {
    Borrowed(&'a apple::Int8Weight),
    Owned(apple::Int8Weight),
}

impl Int8Ref<'_> {
    fn as_ref(&self) -> &apple::Int8Weight {
        match self {
            Self::Borrowed(w) => w,
            Self::Owned(w) => w,
        }
    }
}

enum BiasRef<'a> {
    Borrowed(&'a Array),
    Owned(Array),
}

impl BiasRef<'_> {
    fn as_ref(&self) -> &Array {
        match self {
            Self::Borrowed(b) => b,
            Self::Owned(b) => b,
        }
    }
}

struct PreparedLinearMlx<'a> {
    lin: &'a QLinear,
    x_dt: Dtype,
    pre_quant_scale: Option<Array>,
    svdq4_w: Option<&'a apple::SvdQ4Weight>,
    svdq4_svd_branch: Option<&'a apple::SvdQ4Weight>,
    int8_w: Option<Int8Ref<'a>>,
    use_metal_gemm: bool,
    wt_dense: Option<Array>,
    weight_rotated: bool,
    bias_arr: Option<BiasRef<'a>>,
    lora_arrs: Vec<(Array, Array, Array)>,
}

impl<'a> PreparedLinearMlx<'a> {
    #[allow(clippy::too_many_arguments)]
    fn prepare(
        lin: &'a QLinear,
        raw: &'a Raw,
        total_rows: usize,
        eager_eval: bool,
        x_dt: Dtype,
        dev: &Device,
        cached_bias: Option<&'a Array>,
        pre_rotated: bool,
    ) -> Result<Self> {
        let candle_dt = candle_dtype(x_dt);
        let k = lin.in_features;
        let pre_quant_scale = match &lin.pre_quant_scale {
            Some(s) => Some(apple::array(s)?.as_dtype(x_dt)?),
            None => None,
        };

        let mut svdq4_w: Option<&apple::SvdQ4Weight> = raw.mlx_q4.as_deref();
        let mut int8_w: Option<Int8Ref<'a>> = if svdq4_w.is_some() {
            None
        } else if let Some(w) = raw.mlx.as_deref() {
            Some(Int8Ref::Borrowed(w))
        } else if matches!(lin.fmt, QFormat::Int8 { .. }) && k % 64 == 0 {
            let scale = lin.scale.as_ref().context("int8 scale missing")?.get(dev)?;
            Some(Int8Ref::Owned(apple::Int8Weight::new(&raw.w, &scale)?))
        } else if let QFormat::W6A8 { group_size, .. } = lin.fmt {
            if k % 64 == 0 {
                let bs = raw.bs.as_ref().context("W6A8 group scales missing")?;
                let q_bytes = raw.w.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<u8>()?;
                let bs_bytes = bs.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<u8>()?;
                let packed_k = k * 3 / 4;
                let i8_bytes = crate::kernels::dequant_w6_slices_i8(
                    &q_bytes,
                    &bs_bytes,
                    lin.out_features,
                    packed_k,
                    group_size,
                )?;
                let ch_scales = lin.scales_vec(dev)?;
                Some(Int8Ref::Owned(apple::Int8Weight::from_raw_bytes(
                    &i8_bytes,
                    lin.out_features,
                    k,
                    &ch_scales,
                )?))
            } else {
                None
            }
        } else {
            None
        };

        let gemm_mode = crate::metal_kernels::metal_gemm_mode();
        let can_metal = crate::metal_kernels::custom_metal_enabled()
            && matches!(x_dt, Dtype::Float16 | Dtype::Bfloat16)
            && k.is_multiple_of(32);
        let use_metal_gemm = can_metal
            && match gemm_mode {
                crate::metal_kernels::MetalGemmMode::Metal => true,
                // Auto-enable Splash-inspired FP16 0x6400 W4A16/W8A16 GEMM on M1/M2 (no native BF16 hardware);
                // keep M3/M4 on MLX Steel BF16 (measured 10.6-11.8 TFLOPS on M4 Max).
                crate::metal_kernels::MetalGemmMode::Auto => crate::apple::is_older_apple_silicon(),
                _ => false,
            }
            && (svdq4_w.is_some_and(|q4| k.is_multiple_of(q4.group_size))
                || int8_w.as_ref().is_some_and(|w| k.is_multiple_of(w.as_ref().group_size)));
        let use_dequant_mm = !use_metal_gemm
            && (int8_w.is_some() || svdq4_w.is_some())
            && match gemm_mode {
                crate::metal_kernels::MetalGemmMode::Dequant => true,
                crate::metal_kernels::MetalGemmMode::Qmm => false,
                _ => int8_gemm_dequant_enabled(total_rows, x_dt),
            };
        let mut weight_rotated = false;
        let mut svdq4_svd_branch: Option<&'a apple::SvdQ4Weight> = None;
        let wt_dense = if svdq4_w.is_none() && int8_w.is_none() {
            let w = lin.dequant_raw(raw, dev, candle_dt)?;
            let mut arr = apple::array(&w)?.as_dtype(x_dt)?;
            if !pre_rotated {
                if let Some(g) = lin.fmt.convrot() {
                    if total_rows > lin.out_features {
                        arr = rotate_activation_mlx(&arr, g)?;
                        weight_rotated = true;
                    }
                }
            }
            let arr = arr.transpose_axes(&[1, 0])?;
            if eager_eval {
                arr.eval()?;
            }
            Some(arr)
        } else if use_dequant_mm {
            let mut arr = if let Some(q4) = svdq4_w {
                // Measured on M4 Max: folding rank-32 up @ down into [N, K] beats adding [M, N]
                // when M > N (e.g. 197.9 ms vs 207.8 ms at [14430, 14336, 5376]). Keep the branch
                // separate when M <= N to avoid allocating a dense [N, K] SVD product.
                if total_rows > lin.out_features {
                    q4.dequant_array(x_dt)?
                } else {
                    svdq4_svd_branch = Some(q4);
                    q4.dequant_q4_only(x_dt)?
                }
            } else {
                int8_w.as_ref().unwrap().as_ref().dequant_array(x_dt)?
            };
            if svdq4_svd_branch.is_none() && !pre_rotated {
                if let Some(g) = lin.fmt.convrot() {
                    if total_rows > lin.out_features {
                        arr = rotate_activation_mlx(&arr, g)?;
                        weight_rotated = true;
                    }
                }
            }
            let arr = arr.transpose_axes(&[1, 0])?;
            if eager_eval {
                arr.eval()?;
            }
            Some(arr)
        } else {
            None
        };
        if use_dequant_mm {
            int8_w = None;
            svdq4_w = None;
        }

        let bias_arr: Option<BiasRef<'a>> = match cached_bias {
            Some(b) => Some(BiasRef::Borrowed(b)),
            None => match &lin.bias {
                Some(b) => {
                    let dt = if int8_w.is_some() || svdq4_w.is_some() {
                        Dtype::Float32
                    } else {
                        x_dt
                    };
                    Some(BiasRef::Owned(apple::array(b)?.as_dtype(dt)?))
                }
                None => None,
            },
        };

        let lora_arrs: Vec<(Array, Array, Array)> = lin
            .loras
            .iter()
            .map(|l| -> Result<_> {
                if let Some((dt, at, bt, sc)) = l.mlx_cache.borrow().as_ref() {
                    if *dt == x_dt {
                        return Ok((at.clone(), bt.clone(), sc.clone()));
                    }
                }
                let at = apple::array(&l.a)?.as_dtype(x_dt)?.transpose_axes(&[1, 0])?;
                let bt = apple::array(&l.b)?.as_dtype(x_dt)?.transpose_axes(&[1, 0])?;
                let sc = Array::from(l.scale as f32).as_dtype(x_dt)?;
                mlx_rs::transforms::eval([&at, &bt, &sc])?;
                *l.mlx_cache.borrow_mut() = Some((x_dt, at.clone(), bt.clone(), sc.clone()));
                Ok((at, bt, sc))
            })
            .collect::<Result<Vec<_>>>()?;

        Ok(Self {
            lin,
            x_dt,
            pre_quant_scale,
            svdq4_w,
            svdq4_svd_branch,
            int8_w,
            use_metal_gemm,
            wt_dense,
            weight_rotated,
            bias_arr,
            lora_arrs,
        })
    }

    fn forward_2d(&self, xc: &Array, pre_rotated: bool) -> Result<Array> {
        let xc = match &self.pre_quant_scale {
            Some(s) => xc.multiply(s)?,
            None => xc.clone(),
        };
        let xr = if pre_rotated || self.weight_rotated {
            xc.clone()
        } else {
            match self.lin.fmt.convrot() {
                Some(g) => rotate_activation_mlx(&xc, g)?,
                None => xc.clone(),
            }
        };
        let bias = self.bias_arr.as_ref().map(|b| b.as_ref());
        let mut y = if let Some(w) = self.svdq4_w {
            let mut y_raw = if self.use_metal_gemm {
                w.forward_metal_fused(&xr)?
            } else {
                w.forward_array_raw(&xr)?
            };
            if let Some(b) = bias {
                let b_dt = if b.dtype() != y_raw.dtype() {
                    b.as_dtype(y_raw.dtype())?
                } else {
                    b.clone()
                };
                y_raw = y_raw.add(&b_dt)?;
            }
            if y_raw.dtype() != self.x_dt {
                y_raw.as_dtype(self.x_dt)?
            } else {
                y_raw
            }
        } else if let Some(w) = self.int8_w.as_ref() {
            let mut y_raw = if self.use_metal_gemm {
                w.as_ref().forward_metal_fused(&xr)?
            } else {
                w.as_ref().forward_array_raw(&xr)?
            };
            if let Some(b) = bias {
                let b_dt = if b.dtype() != y_raw.dtype() {
                    b.as_dtype(y_raw.dtype())?
                } else {
                    b.clone()
                };
                y_raw = y_raw.add(&b_dt)?;
            }
            if y_raw.dtype() != self.x_dt {
                y_raw.as_dtype(self.x_dt)?
            } else {
                y_raw
            }
        } else {
            let mut y = xr.matmul(self.wt_dense.as_ref().unwrap())?;
            if let Some(q4) = self.svdq4_svd_branch {
                if let Some(r) = q4.forward_svd_branch(&xr, y.dtype())? {
                    y = y.add(&r)?;
                }
            }
            if let Some(b) = bias {
                let b_dt = if b.dtype() != y.dtype() {
                    b.as_dtype(y.dtype())?
                } else {
                    b.clone()
                };
                y = y.add(&b_dt)?;
            }
            y
        };
        for (at, bt, sc) in &self.lora_arrs {
            let d = xc.matmul(at)?.matmul(bt)?.multiply(sc)?;
            y = y.add(&d)?;
        }
        Ok(y)
    }
}

fn linear_mlx_inner(
    lin: &QLinear,
    raw: &Raw,
    x: &Array,
    chunk: usize,
    dev: &Device,
    cached_bias: Option<&Array>,
    pre_rotated: bool,
) -> Result<Array> {
    let x_dt = x.dtype();
    let shape = x.shape().to_vec();
    let k = lin.in_features;
    let total: usize = shape.iter().map(|&d| d as usize).product();
    let rows = total / k;
    let x2 = if shape.len() == 2 && shape[1] == k as i32 {
        x.clone()
    } else {
        x.reshape(&[rows as i32, k as i32])?
    };

    let chunk = chunk.max(1);
    let eff_chunk = if rows <= chunk.saturating_add(chunk / 4) {
        rows.max(1)
    } else {
        let n_chunks = rows.div_ceil(chunk);
        rows.div_ceil(n_chunks)
    };
    let prepared = PreparedLinearMlx::prepare(
        lin,
        raw,
        rows,
        rows > eff_chunk,
        x_dt,
        dev,
        cached_bias,
        pre_rotated,
    )?;

    let mut outs = Vec::new();
    let mut start = 0;
    while start < rows {
        let n = eff_chunk.min(rows - start);
        let xc = if n == rows {
            x2.clone()
        } else {
            x2.index((start as i32..(start + n) as i32, ..))
        };
        let y = prepared.forward_2d(&xc, pre_rotated)?;
        if rows > eff_chunk {
            y.eval()?;
        }
        outs.push(y);
        start += n;
    }

    let y = if outs.len() == 1 {
        outs.pop().unwrap()
    } else {
        mlx_rs::ops::concatenate(&outs, 0)?
    };
    let mut out_shape = shape;
    *out_shape.last_mut().unwrap() = lin.out_features as i32;
    if y.shape() == out_shape.as_slice() {
        Ok(y)
    } else {
        Ok(y.reshape(&out_shape)?)
    }
}

const ATTN_QKV_BUDGET_MLX: usize = 1_500_000_000;
const ATTN_QKV_BUDGET_LOW_RAM_MLX: usize = 256_000_000;

fn mlx_attn_groups(
    tokens: usize,
    cfg: &DitConfig,
    lin: &QLinear,
    raw: &Raw,
    low_ram: bool,
) -> usize {
    let ok = lin.loras.is_empty()
        && !lin.interleaved
        && lin.block_scale.is_none()
        && lin.pre_quant_scale.is_none()
        && (raw.mlx.is_some() || raw.mlx_q4.is_some() || matches!(lin.fmt, QFormat::Dense));
    if !ok {
        return 1;
    }
    if let Some(g) = std::env::var("H3_ATTN_GROUPS").ok().and_then(|v| v.parse::<usize>().ok()) {
        return if g >= 1 && cfg.heads % g == 0 { g } else { 1 };
    }
    let budget = if low_ram {
        ATTN_QKV_BUDGET_LOW_RAM_MLX
    } else {
        ATTN_QKV_BUDGET_MLX
    };
    let qkv_bytes = 3 * tokens * cfg.hidden * 2;
    if qkv_bytes <= budget {
        return 1;
    }
    let want = qkv_bytes.div_ceil(budget);
    (want..=cfg.heads).find(|g| cfg.heads % g == 0).unwrap_or(cfg.heads)
}

#[allow(clippy::too_many_arguments)]
fn attend_grouped_mlx(
    n1: &Array,
    lin: &QLinear,
    raw: &Raw,
    cached_bias: Option<&Array>,
    norms: &BlockMlx,
    cfg: &DitConfig,
    cx: &StepCtxMlx,
    groups: usize,
    chunk: usize,
    dev: &Device,
) -> Result<Array> {
    let (h, d) = (cfg.heads, cfg.head_dim);
    let inner = h * d;
    let (hg, w) = (h / groups, h / groups * d);
    let s = n1.shape()[0];
    let out_dt = n1.dtype();
    let proj_chunk = chunk.max((64 * 1024 * 1024) / (w * 4).max(1));
    let n1_rot: Option<Array> = if let Some(g_rot) = lin.fmt.convrot() {
        let s_usize = s as usize;
        let rot_chunk = chunk.max(8192);
        let rotated = if s_usize <= rot_chunk {
            let r = rotate_activation_mlx(n1, g_rot)?;
            r.eval()?;
            r
        } else {
            let mut parts = Vec::with_capacity(s_usize.div_ceil(rot_chunk));
            let mut st = 0usize;
            while st < s_usize {
                let n = rot_chunk.min(s_usize - st);
                let part = rotate_activation_mlx(&n1.index((st as i32..(st + n) as i32, ..)), g_rot)?;
                part.eval()?;
                parts.push(part);
                st += n;
            }
            let r = mlx_rs::ops::concatenate(&parts, 0)?;
            r.eval()?;
            r
        };
        Some(rotated)
    } else {
        None
    };
    let n1_in = n1_rot.as_ref().unwrap_or(n1);
    let pre_rotated = n1_rot.is_some();
    let proj = |base: usize, g: usize| -> Result<Array> {
        let r0 = base + g * w;
        let sub_lin = lin.rows(r0, w, dev)?;
        let sub_raw = if let Some(mw) = raw.mlx.as_deref() {
            Raw {
                w: dummy_u8_tensor()?,
                bs: None,
                mlx: Some(Arc::new(mw.slice_rows(r0, w)?)),
                mlx_q4: None,
            }
        } else if let Some(q4) = raw.mlx_q4.as_deref() {
            Raw {
                w: dummy_u8_tensor()?,
                bs: None,
                mlx: None,
                mlx_q4: Some(Arc::new(q4.slice_rows(r0, w)?)),
            }
        } else {
            raw.rows(r0, w)?
        };
        let sub_bias = cached_bias.map(|b| b.index((r0 as i32)..((r0 + w) as i32)));
        linear_mlx_inner(&sub_lin, &sub_raw, n1_in, proj_chunk, dev, sub_bias.as_ref(), pre_rotated)
    };
    let mut outs = Vec::with_capacity(groups);
    for g in 0..groups {
        let qt = prof_eval("qkv linear", dev, || proj(0, g))?;
        let q = qk_norm_rope_mlx(
            &qt.reshape(&[s, hg as i32, d as i32])?,
            &norms.q_norm,
            cfg.eps,
            cx.rope_cos,
            cx.rope_sin,
            cx.rot,
            out_dt,
        )?;
        drop(qt);
        let kt = prof_eval("qkv linear", dev, || proj(inner, g))?;
        let k = qk_norm_rope_mlx(
            &kt.reshape(&[s, hg as i32, d as i32])?,
            &norms.k_norm,
            cfg.eps,
            cx.rope_cos,
            cx.rope_sin,
            cx.rot,
            out_dt,
        )?;
        drop(kt);
        let vt = prof_eval("qkv linear", dev, || proj(2 * inner, g))?;
        let v = vt.reshape(&[s, hg as i32, d as i32])?;
        drop(vt);
        let qa = q.transpose_axes(&[1, 0, 2])?.expand_dims(0)?;
        let ka = k.transpose_axes(&[1, 0, 2])?.expand_dims(0)?;
        let va = v.transpose_axes(&[1, 0, 2])?.expand_dims(0)?;
        let og = prof_eval("attention", dev, || {
            let o = sdpa_maybe_spark(&qa, &ka, &va, d, cx.prefix_tokens, cx.spark_topk)?;
            Ok(o.squeeze_axes(&[0])?
                .transpose_axes(&[1, 0, 2])?
                .reshape(&[s, w as i32])?)
        })?;
        og.eval()?;
        outs.push(og);
    }
    if outs.len() == 1 {
        Ok(outs.pop().unwrap())
    } else {
        Ok(mlx_rs::ops::concatenate(&outs, 1)?)
    }
}

fn fetch_with_prefetch(
    lin: &QLinear,
    pre: Option<PackedLinearCpu>,
    dev: &Device,
) -> Result<Raw> {
    if let Some(p) = pre {
        return match p {
            PackedLinearCpu::Int8(pi) => Ok(Raw {
                w: dummy_u8_tensor()?,
                bs: None,
                mlx: Some(Arc::new(apple::Int8Weight::from_packed_cpu(pi)?)),
                mlx_q4: None,
            }),
            PackedLinearCpu::SvdQ4(pq) => Ok(Raw {
                w: dummy_u8_tensor()?,
                bs: None,
                mlx: None,
                mlx_q4: Some(Arc::new(apple::SvdQ4Weight::from_packed_cpu(pq)?)),
            }),
        };
    }
    lin.fetch(dev)
}

/// Run one transformer block completely inside MLX, evaluating after attention and after MLP.
pub(crate) fn run_block(
    b: &Block,
    cfg: &DitConfig,
    mem: &MemoryConfig,
    dev: &Device,
    x: Array,
    cx: &StepCtxMlx,
) -> Result<Array> {
    run_block_ex(b, cfg, mem, dev, x, cx, BlockPrefetch::None)
}

pub(crate) fn run_block_ex(
    b: &Block,
    cfg: &DitConfig,
    mem: &MemoryConfig,
    dev: &Device,
    x: Array,
    cx: &StepCtxMlx,
    mut pre: BlockPrefetch<'_>,
) -> Result<Array> {
    let norms = b
        .mlx
        .as_ref()
        .context("BlockMlx norms missing on Metal device")?;
    let hidden = cfg.hidden;
    let chunk = mem.token_chunk;
    let pre_adaln = pull_linear(&mut pre, 4)?;

    // 1. AdaLN modulation ([3U, hidden] x 6)
    let m = if let Some((wt, bias)) = &norms.adaln_dense {
        let mut out = cx.t_emb_mlx.matmul(wt)?;
        if let Some(ab) = bias {
            out = out.add(ab)?;
        }
        out
    } else if let Some(out) = dense_file_forward_f32(&b.adaln, &cx.t_emb_mlx, norms.adaln_bias.as_ref())? {
        out
    } else if matches!(b.adaln.fmt, QFormat::SvdQ4 { .. })
        || (matches!(b.adaln.fmt, QFormat::Int8 { .. }) && b.adaln.in_features % 64 == 0)
    {
        let r_ad = fetch_with_prefetch(&b.adaln, pre_adaln, dev)?;
        let out = linear_mlx(
            &b.adaln,
            &r_ad,
            &cx.t_emb_mlx,
            usize::MAX,
            dev,
            norms.adaln_bias.as_ref(),
        )?;
        drop(r_ad);
        if out.dtype() != Dtype::Float32 {
            out.as_dtype(Dtype::Float32)?
        } else {
            out
        }
    } else {
        let m_t = b.adaln.forward(cx.t_emb_candle)?.to_dtype(DType::F32)?;
        apple::array(&m_t)?
    };
    let m = m.reshape(&[(cx.u * 3) as i32, (6 * hidden) as i32])?;
    let mods = m.split_equal(6, 1)?;
    let (shift_msa, scale_msa, gate_msa) = (&mods[0], &mods[1], &mods[2]);
    let (shift_mlp, scale_mlp, gate_mlp) = (&mods[3], &mods[4], &mods[5]);

    // 2. Attention sub-block (single-linear streaming: drop qkv before fetching out)
    let low_ram = mem.is_low_ram();
    let r_qkv = fetch_with_prefetch(&b.qkv, pull_linear(&mut pre, 0)?, dev)?;
    let n1 = prof_eval("norm/mod", dev, || {
        rms_modulate_mlx(&x, &norms.norm1, cfg.eps, scale_msa, shift_msa, &cx.idx)
    })?;
    let tokens = n1.shape()[0] as usize;
    let groups = mlx_attn_groups(tokens, cfg, &b.qkv, &r_qkv, low_ram);
    let att = if groups > 1 {
        let att = attend_grouped_mlx(
            &n1,
            &b.qkv,
            &r_qkv,
            norms.qkv_bias.as_ref(),
            norms,
            cfg,
            cx,
            groups,
            chunk,
            dev,
        )?;
        drop(n1);
        drop(r_qkv);
        att
    } else {
        let qkv = prof_eval("qkv linear", dev, || {
            linear_mlx(&b.qkv, &r_qkv, &n1, chunk, dev, norms.qkv_bias.as_ref())
        })?;
        drop(n1);
        drop(r_qkv);
        let att = prof_eval("attention", dev, || {
            attend_mlx(
                &qkv,
                &norms.q_norm,
                &norms.k_norm,
                cfg.eps,
                cx.rope_cos,
                cx.rope_sin,
                cx.rot,
                cfg.heads,
                cfg.head_dim,
                cx.prefix_tokens,
                cx.spark_topk,
            )
        })?;
        drop(qkv);
        att
    };
    let r_out = fetch_with_prefetch(&b.out, pull_linear(&mut pre, 1)?, dev)?;
    let o = prof_eval("out linear", dev, || {
        linear_mlx(&b.out, &r_out, &att, chunk, dev, norms.out_bias.as_ref())
    })?;
    drop(att);
    drop(r_out);
    let x = prof_eval("norm/mod", dev, || {
        gate_add_mlx(&x, &o, gate_msa, &cx.idx)
    })?;
    drop(o);
    x.eval()?;

    // 3. MLP sub-block
    let n2 = prof_eval("norm/mod", dev, || {
        rms_modulate_mlx(&x, &norms.norm2, cfg.eps, scale_mlp, shift_mlp, &cx.idx)
    })?;
    let s = n2.shape()[0] as usize;
    let mc = mem.mlp_chunk.max(1);
    let eff_mc = if s <= mc {
        s.max(1)
    } else {
        let n_chunks = s.div_ceil(mc);
        s.div_ceil(n_chunks)
    };
    let single_linear_mlp =
        low_ram && s.saturating_mul(b.fc2.in_features).saturating_mul(2) <= (96 << 20);
    let n2_dt = n2.dtype();
    let run_mlp = || -> Result<Vec<Array>> {
        if single_linear_mlp {
            let r_fc1 = fetch_with_prefetch(&b.fc1, pull_linear(&mut pre, 2)?, dev)?;
            let p_fc1 = PreparedLinearMlx::prepare(
                &b.fc1,
                &r_fc1,
                s,
                s > eff_mc,
                n2_dt,
                dev,
                norms.fc1_bias.as_ref(),
                false,
            )?;
            let mut hc_parts = Vec::new();
            let mut st = 0;
            while st < s {
                let n = eff_mc.min(s - st);
                let n2_c = if s <= eff_mc {
                    n2.clone()
                } else {
                    n2.index((st as i32..(st + n) as i32, ..))
                };
                let fc1_out = p_fc1.forward_2d(&n2_c, false)?;
                drop(n2_c);
                let hc_c = if b.fc1.interleaved {
                    swiglu_interleaved_mlx(&fc1_out)?
                } else {
                    swiglu_mlx(&fc1_out)?
                };
                drop(fc1_out);
                hc_c.eval()?;
                hc_parts.push(hc_c);
                st += n;
            }
            drop(n2);
            drop(p_fc1);
            drop(r_fc1);
            let hc = if hc_parts.len() == 1 {
                hc_parts.pop().unwrap()
            } else {
                mlx_rs::ops::concatenate(&hc_parts, 0)?
            };
            drop(hc_parts);

            let r_fc2 = fetch_with_prefetch(&b.fc2, pull_linear(&mut pre, 3)?, dev)?;
            let p_fc2 = PreparedLinearMlx::prepare(
                &b.fc2,
                &r_fc2,
                s,
                s > eff_mc,
                hc.dtype(),
                dev,
                norms.fc2_bias.as_ref(),
                false,
            )?;
            let mut mo_parts = Vec::new();
            let mut st = 0;
            while st < s {
                let n = eff_mc.min(s - st);
                let hc_c = if s <= eff_mc {
                    hc.clone()
                } else {
                    hc.index((st as i32..(st + n) as i32, ..))
                };
                let mo_c = p_fc2.forward_2d(&hc_c, false)?;
                drop(hc_c);
                mo_c.eval()?;
                mo_parts.push(mo_c);
                st += n;
            }
            drop(hc);
            drop(p_fc2);
            drop(r_fc2);
            return Ok(mo_parts);
        }

        let r_fc1 = fetch_with_prefetch(&b.fc1, pull_linear(&mut pre, 2)?, dev)?;
        let p_fc1 = PreparedLinearMlx::prepare(
            &b.fc1,
            &r_fc1,
            s,
            false,
            n2_dt,
            dev,
            norms.fc1_bias.as_ref(),
            false,
        )?;
        let r_fc2 = fetch_with_prefetch(&b.fc2, pull_linear(&mut pre, 3)?, dev)?;
        let p_fc2 = PreparedLinearMlx::prepare(
            &b.fc2,
            &r_fc2,
            s,
            false,
            n2_dt,
            dev,
            norms.fc2_bias.as_ref(),
            false,
        )?;
        if s > eff_mc {
            let mut evals: Vec<&Array> = Vec::with_capacity(2);
            if let Some(w) = &p_fc1.wt_dense {
                evals.push(w);
            }
            if let Some(w) = &p_fc2.wt_dense {
                evals.push(w);
            }
            if !evals.is_empty() {
                mlx_rs::transforms::eval(evals)?;
            }
        }
        let mut outs = Vec::new();
        let mut st = 0;
        while st < s {
            let n = eff_mc.min(s - st);
            let n2_c = if s <= eff_mc {
                n2.clone()
            } else {
                n2.index((st as i32..(st + n) as i32, ..))
            };
            let fc1_out = p_fc1.forward_2d(&n2_c, false)?;
            drop(n2_c);
            let hc = if b.fc1.interleaved {
                swiglu_interleaved_mlx(&fc1_out)?
            } else {
                swiglu_mlx(&fc1_out)?
            };
            drop(fc1_out);
            let mo_c = p_fc2.forward_2d(&hc, false)?;
            drop(hc);
            if s > eff_mc {
                mo_c.eval()?;
            }
            outs.push(mo_c);
            st += n;
        }
        drop(n2);
        drop((p_fc1, p_fc2));
        drop((r_fc1, r_fc2));
        Ok(outs)
    };
    let mut outs = if prof::on() {
        prof::time("mlp", dev, || -> Result<Vec<Array>> {
            let outs = run_mlp()?;
            for o in &outs {
                o.eval()?;
            }
            Ok(outs)
        })?
    } else {
        run_mlp()?
    };
    let mo = if outs.len() == 1 {
        outs.pop().unwrap()
    } else {
        mlx_rs::ops::concatenate(&outs, 0)?
    };
    drop(outs);
    let x = gate_add_mlx(&x, &mo, gate_mlp, &cx.idx)?;
    drop(mo);
    x.eval()?;
    Ok(x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels;
    use crate::ops;
    use crate::weights::{interleave_rows, rotate_activation};

    fn cosine_and_rel(got: &Tensor, want: &Tensor) -> Result<(f64, f64)> {
        let g = got
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let w = want
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let (mut dot, mut ng, mut nw, mut diff_sum, mut ref_sum) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for (&a, &b) in g.iter().zip(w.iter()) {
            let (af, bf) = (a as f64, b as f64);
            dot += af * bf;
            ng += af * af;
            nw += bf * bf;
            diff_sum += (af - bf).abs();
            ref_sum += bf.abs();
        }
        let cos = dot / (ng.sqrt() * nw.sqrt()).max(1e-12);
        let rel = diff_sum / ref_sum.max(1e-12);
        Ok((cos, rel))
    }

    #[test]
    fn mlx_rms_modulate_and_gate_add_match_candle() -> Result<()> {
        let dev = crate::backend::new_device(0)?;
        let (s, c, rows) = (16usize, 64usize, 6usize);
        let x = Tensor::from_vec(
            (0..s * c).map(|i| (i as f32 * 0.07).sin()).collect::<Vec<_>>(),
            (s, c),
            &dev,
        )?
        .to_dtype(DType::BF16)?;
        let y = Tensor::from_vec(
            (0..s * c).map(|i| (i as f32 * 0.05).cos() * 0.3).collect::<Vec<_>>(),
            (s, c),
            &dev,
        )?
        .to_dtype(DType::BF16)?;
        let w = Tensor::from_vec(
            (0..c).map(|i| 0.9 + (i as f32 * 0.01).sin() * 0.2).collect::<Vec<_>>(),
            c,
            &dev,
        )?
        .to_dtype(DType::BF16)?;
        let scale = Tensor::from_vec(
            (0..rows * c).map(|i| (i as f32 * 0.03).sin() * 0.2).collect::<Vec<_>>(),
            (rows, c),
            &dev,
        )?;
        let shift = Tensor::from_vec(
            (0..rows * c).map(|i| (i as f32 * 0.04).cos() * 0.1).collect::<Vec<_>>(),
            (rows, c),
            &dev,
        )?;
        let gate = Tensor::from_vec(
            (0..rows * c).map(|i| (i as f32 * 0.06).sin() * 0.4).collect::<Vec<_>>(),
            (rows, c),
            &dev,
        )?;
        let idx_vec: Vec<u32> = (0..s).map(|i| (i % rows) as u32).collect();
        let idx_t = Tensor::from_vec(idx_vec.clone(), s, &dev)?;

        let ref_mod = kernels::rms_modulate(&x, &w, 1e-5, &scale, &shift, &idx_t)?;
        let ref_gate = kernels::gate_add(&x, &y, &gate, &idx_t)?;

        let idx_m = Array::from_slice(&idx_vec, &[s as i32]);
        let got_mod = rms_modulate_mlx(
            &apple::array(&x)?,
            &apple::array(&w)?,
            1e-5,
            &apple::array(&scale)?,
            &apple::array(&shift)?,
            &idx_m,
        )?;
        assert_eq!(got_mod.dtype(), Dtype::Bfloat16);
        let (cos_m, rel_m) = cosine_and_rel(&apple::tensor(&got_mod, &dev, DType::BF16)?, &ref_mod)?;
        // BF16 has 7 mantissa bits (1 ULP = 2^-7 ~ 7.8e-3), so 1-ULP rounding yields rel ~ 1e-3..3e-3.
        assert!(cos_m >= 0.99999 && rel_m < 4e-3, "rms_modulate cos={cos_m} rel={rel_m}");

        let got_gate = gate_add_mlx(
            &apple::array(&x)?,
            &apple::array(&y)?,
            &apple::array(&gate)?,
            &idx_m,
        )?;
        assert_eq!(got_gate.dtype(), Dtype::Bfloat16);
        let (cos_g, rel_g) = cosine_and_rel(&apple::tensor(&got_gate, &dev, DType::BF16)?, &ref_gate)?;
        assert!(cos_g >= 0.99999 && rel_g < 4e-3, "gate_add cos={cos_g} rel={rel_g}");
        Ok(())
    }

    #[test]
    fn mlx_convrot_hadamard_matches_candle() -> Result<()> {
        let dev = crate::backend::new_device(0)?;
        for group in [16usize, 64, 256] {
            let x = Tensor::from_vec(
                (0..4 * group).map(|i| (i as f32 * 0.09).sin()).collect::<Vec<_>>(),
                (4, group),
                &dev,
            )?
            .to_dtype(DType::BF16)?;
            let want = rotate_activation(&x, group)?;
            let got_arr = rotate_activation_mlx(&apple::array(&x)?, group)?;
            assert_eq!(got_arr.dtype(), Dtype::Bfloat16);
            let got = apple::tensor(&got_arr, &dev, DType::BF16)?;
            let (cos, rel) = cosine_and_rel(&got, &want)?;
            assert!(cos >= 0.99999 && rel < 1e-3, "group {group}: cos={cos} rel={rel}");
        }
        Ok(())
    }

    #[test]
    fn mlx_attend_with_partial_rope_matches_candle() -> Result<()> {
        let dev = crate::backend::new_device(0)?;
        let (s, h, d, rot) = (12usize, 2usize, 128usize, 96usize);
        let inner = h * d;
        let qkv = Tensor::from_vec(
            (0..s * 3 * inner)
                .map(|i| (i as f32 * 0.031).sin() * 0.7)
                .collect::<Vec<_>>(),
            (s, 3 * inner),
            &dev,
        )?
        .to_dtype(DType::BF16)?;
        let q_norm = Tensor::from_vec(
            (0..d).map(|i| 0.8 + (i as f32 * 0.05).cos() * 0.3).collect::<Vec<_>>(),
            d,
            &dev,
        )?
        .to_dtype(DType::BF16)?;
        let k_norm = Tensor::from_vec(
            (0..d).map(|i| 0.9 + (i as f32 * 0.04).sin() * 0.3).collect::<Vec<_>>(),
            d,
            &dev,
        )?
        .to_dtype(DType::BF16)?;
        let angles = Tensor::from_vec(
            (0..s * (rot / 2))
                .map(|i| (i as f32) * 0.02)
                .collect::<Vec<_>>(),
            (s, rot / 2),
            &dev,
        )?;
        let rope = kernels::rope_table(&angles)?.to_dtype(DType::BF16)?.to_dtype(DType::F32)?;

        let q_ref = kernels::qk_norm_rope(&qkv, 0, h, d, Some((Some(&q_norm), 1e-5)), Some(&rope), rot, DType::BF16)?;
        let k_ref = kernels::qk_norm_rope(&qkv, inner, h, d, Some((Some(&k_norm), 1e-5)), Some(&rope), rot, DType::BF16)?;
        let v_ref = qkv.narrow(1, 2 * inner, inner)?.contiguous()?.reshape((s, h, d))?;
        let att_ref = ops::attention(&q_ref.unsqueeze(0)?, &k_ref.unsqueeze(0)?, &v_ref.unsqueeze(0)?, false)?
            .reshape((s, inner))?;

        let (cos_tab, sin_tab) = rope_cos_sin(&rope)?;
        let att_mlx = attend_mlx(
            &apple::array(&qkv)?,
            &apple::array(&q_norm)?.as_dtype(Dtype::Float32)?,
            &apple::array(&k_norm)?.as_dtype(Dtype::Float32)?,
            1e-5,
            &cos_tab,
            &sin_tab,
            rot,
            h,
            d,
            0,
            0,
        )?;
        assert_eq!(att_mlx.dtype(), Dtype::Bfloat16);
        let got = apple::tensor(&att_mlx, &dev, DType::BF16)?;
        let (cos, rel) = cosine_and_rel(&got, &att_ref)?;
        assert!(cos >= 0.9999 && rel < 1e-3, "attend partial rope cos={cos} rel={rel}");
        Ok(())
    }

    #[test]
    fn mlx_swiglu_standard_and_interleaved_match_candle() -> Result<()> {
        let dev = crate::backend::new_device(0)?;
        let (s, f) = (8usize, 64usize);
        let x = Tensor::from_vec(
            (0..s * 2 * f).map(|i| (i as f32 * 0.03).sin()).collect::<Vec<_>>(),
            (s, 2 * f),
            &dev,
        )?
        .to_dtype(DType::BF16)?;

        let ref_std = ops::swiglu(&x)?;
        let got_std = apple::tensor(&swiglu_mlx(&apple::array(&x)?)?, &dev, DType::BF16)?;
        let (cos_s, rel_s) = cosine_and_rel(&got_std, &ref_std)?;
        assert!(cos_s >= 0.99999 && rel_s < 4e-3, "swiglu std cos={cos_s} rel={rel_s}");

        let x_inter = interleave_rows(&x.t()?)?.t()?.contiguous()?;
        let ref_int = crate::weights::swiglu_interleaved(&x_inter)?;
        let got_int = apple::tensor(&swiglu_interleaved_mlx(&apple::array(&x_inter)?)?, &dev, DType::BF16)?;
        let (cos_i, rel_i) = cosine_and_rel(&got_int, &ref_int)?;
        assert!(cos_i >= 0.99999 && rel_i < 4e-3, "swiglu interleaved cos={cos_i} rel={rel_i}");
        Ok(())
    }

    fn pseudo_rand(idx: usize, seed: usize) -> f32 {
        let mut x = (idx as u64)
            .wrapping_mul(6364136223846793005)
            .wrapping_add((seed as u64).wrapping_mul(1442695040888963407) ^ 0x9e3779b97f4a7c15);
        x ^= x >> 30;
        x = x.wrapping_mul(0xbf58476d1ce4e5b9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94d049bb133111eb);
        x ^= x >> 31;
        // Uniform in [-1, 1]
        ((x >> 40) as f32 / (1u64 << 23) as f32) - 1.0
    }

    fn insert_i8_linear(
        map: &mut HashMap<String, Tensor>,
        prefix: &str,
        out: usize,
        in_f: usize,
        seed: usize,
        convrot: Option<usize>,
        with_bias: bool,
    ) -> Result<()> {
        let w: Vec<u8> = (0..out * in_f)
            .map(|i| (pseudo_rand(i, seed) * 110.0).round() as i8 as u8)
            .collect();
        let sc: Vec<f32> = (0..out)
            .map(|r| (1.0 / (in_f as f32).sqrt()) / 110.0 * (0.8 + 0.4 * pseudo_rand(r, seed + 1).abs()))
            .collect();
        map.insert(format!("{prefix}.weight"), Tensor::from_vec(w, (out, in_f), &Device::Cpu)?);
        map.insert(format!("{prefix}.weight_scale"), Tensor::from_vec(sc, (out, 1), &Device::Cpu)?);
        let mut quant = serde_json::json!({ "format": "int8_tensorwise" });
        if let Some(g) = convrot {
            quant["convrot"] = serde_json::json!(true);
            quant["convrot_groupsize"] = serde_json::json!(g);
        }
        let jb = quant.to_string().into_bytes();
        let jl = jb.len();
        map.insert(format!("{prefix}.comfy_quant"), Tensor::from_vec(jb, jl, &Device::Cpu)?);
        if with_bias {
            let b: Vec<f32> = (0..out).map(|r| pseudo_rand(r, seed + 2) * 0.05).collect();
            map.insert(format!("{prefix}.bias"), Tensor::from_vec(b, out, &Device::Cpu)?);
        }
        Ok(())
    }

    fn insert_dense_linear(
        map: &mut HashMap<String, Tensor>,
        prefix: &str,
        out: usize,
        in_f: usize,
        seed: usize,
        with_bias: bool,
    ) -> Result<()> {
        let scale = 1.0 / (in_f as f32).sqrt();
        let w: Vec<f32> = (0..out * in_f)
            .map(|i| pseudo_rand(i, seed) * scale)
            .collect();
        map.insert(
            format!("{prefix}.weight"),
            Tensor::from_vec(w, (out, in_f), &Device::Cpu)?.to_dtype(DType::BF16)?,
        );
        if with_bias {
            let b: Vec<f32> = (0..out).map(|r| pseudo_rand(r, seed + 2) * 0.02).collect();
            map.insert(
                format!("{prefix}.bias"),
                Tensor::from_vec(b, out, &Device::Cpu)?.to_dtype(DType::BF16)?,
            );
        }
        Ok(())
    }

    fn build_synthetic_dit_checkpoint(
        path: &std::path::Path,
        layers: usize,
        curve: bool,
    ) -> Result<()> {
        let (hidden, heads, head_dim, ffn) = (256usize, 2usize, 128usize, 384usize);
        let (lat_dim, aud_dim, text_dim, t_dim) = (24usize, 32usize, 64usize, 64usize);
        let mut map = HashMap::new();

        insert_dense_linear(&mut map, "video_patch_proj", hidden, lat_dim * 4, 1, true)?;
        insert_dense_linear(&mut map, "audio_patch_proj", hidden, aud_dim, 2, true)?;
        insert_i8_linear(&mut map, "condition_proj", hidden, text_dim, 3, None, true)?;

        if curve {
            let grid = 16usize;
            let tbl: Vec<f32> = (0..grid * t_dim)
                .map(|i| (i as f32 * 0.03).sin() * 0.25)
                .collect();
            map.insert("adaln_t_table".to_string(), Tensor::from_vec(tbl, (grid, t_dim), &Device::Cpu)?);
        } else {
            insert_dense_linear(&mut map, "time_embedder.proj_in", t_dim, 64, 4, true)?;
            insert_dense_linear(&mut map, "time_embedder.proj_out", t_dim, t_dim, 5, true)?;
        }

        let inv_freq: Vec<f32> = (0..16)
            .map(|i| 1.0 / 10000f32.powf(i as f32 / 16.0))
            .collect();
        map.insert("rope.inv_freq".to_string(), Tensor::from_vec(inv_freq, 16, &Device::Cpu)?);

        // 1 refiner block
        let rp = "token_refiner.blocks.0";
        let ones_h = Tensor::ones(hidden, DType::BF16, &Device::Cpu)?;
        let ones_d = Tensor::ones(head_dim, DType::BF16, &Device::Cpu)?;
        map.insert(format!("{rp}.norm1.weight"), ones_h.clone());
        map.insert(format!("{rp}.norm2.weight"), ones_h.clone());
        map.insert(format!("{rp}.attn.q_norm.weight"), ones_d.clone());
        map.insert(format!("{rp}.attn.k_norm.weight"), ones_d.clone());
        insert_i8_linear(&mut map, &format!("{rp}.attn.qkv_proj"), 3 * hidden, hidden, 10, Some(64), true)?;
        insert_i8_linear(&mut map, &format!("{rp}.attn.out_proj"), hidden, hidden, 11, Some(64), true)?;
        insert_i8_linear(&mut map, &format!("{rp}.mlp.fc1"), 2 * ffn, hidden, 12, Some(64), false)?;
        insert_i8_linear(&mut map, &format!("{rp}.mlp.fc2"), hidden, ffn, 13, Some(64), false)?;
        map.insert("token_refiner.final_norm.weight".to_string(), ones_h.clone());

        for i in 0..layers {
            let p = format!("blocks.{i}");
            let nw1: Vec<f32> = (0..hidden).map(|c| 0.9 + ((c + i) as f32 * 0.03).sin() * 0.1).collect();
            let nw2: Vec<f32> = (0..hidden).map(|c| 0.9 + ((c + i) as f32 * 0.05).cos() * 0.1).collect();
            map.insert(format!("{p}.norm1.weight"), Tensor::from_vec(nw1, hidden, &Device::Cpu)?.to_dtype(DType::BF16)?);
            map.insert(format!("{p}.norm2.weight"), Tensor::from_vec(nw2, hidden, &Device::Cpu)?.to_dtype(DType::BF16)?);
            map.insert(format!("{p}.attn.q_norm.weight"), ones_d.clone());
            map.insert(format!("{p}.attn.k_norm.weight"), ones_d.clone());
            insert_i8_linear(&mut map, &format!("{p}.attn.qkv_proj"), 3 * hidden, hidden, 20 + i * 10, Some(64), true)?;
            insert_i8_linear(&mut map, &format!("{p}.attn.out_proj"), hidden, hidden, 21 + i * 10, Some(64), true)?;
            insert_i8_linear(&mut map, &format!("{p}.mlp.fc1"), 2 * ffn, hidden, 22 + i * 10, Some(64), false)?;
            insert_i8_linear(&mut map, &format!("{p}.mlp.fc2"), hidden, ffn, 23 + i * 10, Some(64), false)?;
            if curve {
                insert_dense_linear(&mut map, &format!("{p}.adaln_proj.linear"), 18 * hidden, t_dim, 24 + i * 10, true)?;
            } else {
                insert_i8_linear(&mut map, &format!("{p}.adaln_proj.linear"), 18 * hidden, t_dim, 24 + i * 10, None, true)?;
            }
        }
        let _ = heads;

        map.insert("final_layer.norm.weight".to_string(), ones_h);
        insert_dense_linear(&mut map, "final_layer.adaln_proj.linear", 2 * hidden, t_dim, 90, true)?;
        insert_dense_linear(&mut map, "final_layer.video_out", lat_dim * 4, hidden, 91, true)?;
        insert_dense_linear(&mut map, "final_layer.audio_out", aud_dim, hidden, 92, true)?;

        candle_core::safetensors::save(&map, path)?;
        Ok(())
    }

    #[test]
    fn mlx_dit_curve_and_time_embedder_end_to_end_parity_and_memory() -> Result<()> {
        use crate::dit::{Dit, DitCond, TokenMasks, AUDIO_COND_TIMESTEP, VISUAL_COND_TIMESTEP};
        use crate::weights::Placement;

        let dir = std::env::temp_dir().join(format!("h3_mlx_dit_e2e_{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let dev = crate::backend::new_device(0)?;

        // Case 1: Curve-form AdaLN, mixed resident/disk blocks, multi-chunk MLP, capture_blocks, TokenMasks.
        let ckpt_curve = dir.join("dit_curve.safetensors");
        build_synthetic_dit_checkpoint(&ckpt_curve, 3, true)?;
        let mut mem = MemoryConfig::default();
        mem.dit_gpu_blocks = 2; // blocks 0, 1 resident (Held::Mlx), block 2 disk-streamed (Held::File)
        mem.offload = Placement::Disk;
        mem.mlp_chunk = 5; // forces multi-chunk MLP loop

        let mut dit = Dit::load(ckpt_curve.to_str().unwrap(), &dev, &mem, &[])?;
        dit.capture_blocks = vec![0, 1, 2];

        let text = Tensor::from_vec(
            (0..6 * 64).map(|i| (i as f32 * 0.05).sin() * 0.5).collect::<Vec<_>>(),
            (6, 64),
            &dev,
        )?
        .to_dtype(DType::BF16)?;
        let v = Tensor::from_vec(
            (0..24 * 1 * 4 * 4).map(|i| (i as f32 * 0.04).cos() * 0.5).collect::<Vec<_>>(),
            (1, 24, 1, 4, 4),
            &dev,
        )?;
        let a = Tensor::from_vec(
            (0..32 * 2 * 3).map(|i| (i as f32 * 0.06).sin() * 0.5).collect::<Vec<_>>(),
            (1, 32, 2, 3),
            &dev,
        )?;
        let cond = DitCond {
            text,
            tags: None,
            keyframes: vec![],
            refs: vec![],
            seed: 42,
            visual_cond_noise_aug: VISUAL_COND_TIMESTEP,
            audio_cond_noise_aug: AUDIO_COND_TIMESTEP,
            denoise: Some(TokenMasks {
                video: Some((0..16).map(|i| (i as f32 + 1.0) / 16.0).collect()),
                audio: Some(vec![0.25, 0.75, 1.0]),
            }),
            control: None,
        };
        let run = dit.prepare(&cond, v.dims(), a.dim(3)?, vec![])?;

        // Run pure MLX path (uses run_blocks_mlx)
        let (ov_mlx, oa_mlx) = dit.forward(&run, &v, &a, 0.7)?;
        let cap_mlx = dit.captured.borrow().clone();
        dit.captured.borrow_mut().clear();

        // Compare against Candle reference path
        let (ov_ref, oa_ref, cap_ref) = dit.forward_candle_ref(&run, &v, &a, 0.7)?;

        assert_eq!(cap_mlx.len(), cap_ref.len());
        for ((bi_m, tm), (bi_r, tr)) in cap_mlx.iter().zip(cap_ref.iter()) {
            assert_eq!(bi_m, bi_r);
            let (cos, rel) = cosine_and_rel(tm, tr)?;
            assert!(cos >= 0.99999 && rel < 1e-3, "block {bi_m}: cos={cos} rel={rel}");
        }
        let (cos_v, rel_v) = cosine_and_rel(&ov_mlx, &ov_ref)?;
        let (cos_a, rel_a) = cosine_and_rel(&oa_mlx, &oa_ref)?;
        assert!(cos_v >= 0.9999 && rel_v < 4e-3, "out_video cos={cos_v} rel={rel_v}");
        assert!(cos_a >= 0.9999 && rel_a < 4e-3, "out_audio cos={cos_a} rel={rel_a}");

        // Memory lifecycle check: demoting resident blocks reduces MLX active_memory, and re-promoting restores exact output.
        {
            let _mem_guard = crate::apple::test_mem_lock();
            let mut dropped = false;
            for _ in 0..3 {
                let mem_before = mlx_rs::memory::active_memory()?;
                dit.set_resident(0)?;
                assert!(dit.blocks.iter().all(|b| {
                    matches!(b.qkv.weight, crate::weights::Held::File { .. })
                        && matches!(b.fc1.weight, crate::weights::Held::File { .. })
                }));
                let mem_after = mlx_rs::memory::active_memory()?;
                if mem_after < mem_before {
                    dropped = true;
                    break;
                }
                dit.set_resident(2)?;
            }
            assert!(
                dropped,
                "expected MLX active_memory to drop after set_resident(0)"
            );
            dit.set_resident(2)?;
        }
        dit.captured.borrow_mut().clear();
        let (ov_rt, oa_rt) = dit.forward(&run, &v, &a, 0.7)?;
        let (cos_vrt, _) = cosine_and_rel(&ov_rt, &ov_mlx)?;
        let (cos_art, _) = cosine_and_rel(&oa_rt, &oa_mlx)?;
        assert!(cos_vrt >= 0.999999 && cos_art >= 0.999999);

        // Case 2: Non-curve (time_embedder) AdaLN + Int8 adaln + unmasked forward.
        let ckpt_te = dir.join("dit_te.safetensors");
        build_synthetic_dit_checkpoint(&ckpt_te, 2, false)?;
        let mut mem2 = mem.clone();
        mem2.dit_gpu_blocks = 2;
        let mut dit2 = Dit::load(ckpt_te.to_str().unwrap(), &dev, &mem2, &[])?;
        let cond2 = DitCond { denoise: None, ..cond };
        let run2 = dit2.prepare(&cond2, v.dims(), a.dim(3)?, vec![])?;
        let (ov2_mlx, oa2_mlx) = dit2.forward(&run2, &v, &a, 0.5)?;
        let (ov2_ref, oa2_ref, _) = dit2.forward_candle_ref(&run2, &v, &a, 0.5)?;
        let (cos_v2, rel_v2) = cosine_and_rel(&ov2_mlx, &ov2_ref)?;
        let (cos_a2, rel_a2) = cosine_and_rel(&oa2_mlx, &oa2_ref)?;
        assert!(cos_v2 >= 0.9999 && rel_v2 < 4e-3, "te out_video cos={cos_v2} rel={rel_v2}");
        assert!(cos_a2 >= 0.9999 && rel_a2 < 4e-3, "te out_audio cos={cos_a2} rel={rel_a2}");

        let _ = dit2.set_resident(0);
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn mlx_dit_grouped_attention_matches_standard() -> Result<()> {
        use crate::weights::{Placement, SafeFile};

        let dir = std::env::temp_dir().join(format!("h3_mlx_grp_attn_{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let path = dir.join("qkv.safetensors");
        let (s, h, d, rot) = (10usize, 2usize, 128usize, 96usize);
        let hidden = h * d;
        let mut map = HashMap::new();
        insert_i8_linear(&mut map, "qkv_proj", 3 * hidden, hidden, 77, Some(64), true)?;
        let ones_d = Tensor::ones(d, DType::BF16, &Device::Cpu)?;
        map.insert("q_norm".to_string(), ones_d.clone());
        map.insert("k_norm".to_string(), ones_d);
        candle_core::safetensors::save(&map, &path)?;

        let dev = crate::backend::new_device(0)?;
        let sf = SafeFile::open(&path)?;
        let qkv_lin = QLinear::load(&sf, "qkv_proj", Placement::Gpu, &dev, DType::BF16)?;
        let r_qkv = qkv_lin.fetch(&dev)?;
        let n1 = Tensor::from_vec(
            (0..s * hidden)
                .map(|i| pseudo_rand(i, 9) * 0.5)
                .collect::<Vec<_>>(),
            (s, hidden),
            &dev,
        )?
        .to_dtype(DType::BF16)?;
        let n1_arr = apple::array(&n1)?;
        let qn = sf.load_as("q_norm", &dev, DType::BF16)?;
        let kn = sf.load_as("k_norm", &dev, DType::BF16)?;
        let mut norms = BlockMlx::from_norms(&qn, &qn, &qn, &kn)?;
        norms.qkv_bias = cache_bias(&qkv_lin)?;

        let angles = Tensor::from_vec(
            (0..s * (rot / 2)).map(|i| (i as f32) * 0.03).collect::<Vec<_>>(),
            (s, rot / 2),
            &dev,
        )?;
        let rope = kernels::rope_table(&angles)?.to_dtype(DType::BF16)?.to_dtype(DType::F32)?;
        let (rcos, rsin) = rope_cos_sin(&rope)?;
        let t_emb = Tensor::zeros((1, 64), DType::F32, &dev)?;
        let idx_v = vec![0u32; s];
        let cx = StepCtxMlx::new(&t_emb, true, &idx_v, &rcos, &rsin, rot, 1, 0, 0)?;
        let cfg = DitConfig {
            hidden,
            layers: 1,
            refiner_layers: 0,
            heads: h,
            head_dim: d,
            ffn: 384,
            latents_dim: 24,
            pdd_heads: 1,
            audio_dim: 32,
            text_dim: 64,
            time_embed_dim: 64,
            curve_grid: Some(16),
            timestep_input_dim: 256,
            eps: 1e-5,
            shift_video: 12.0,
            shift_audio: 3.0,
        };

        let qkv_full = linear_mlx(&qkv_lin, &r_qkv, &n1_arr, 8192, &dev, norms.qkv_bias.as_ref())?;
        let std_att = attend_mlx(
            &qkv_full,
            &norms.q_norm,
            &norms.k_norm,
            cfg.eps,
            cx.rope_cos,
            cx.rope_sin,
            cx.rot,
            cfg.heads,
            cfg.head_dim,
            cx.prefix_tokens,
            cx.spark_topk,
        )?;
        let grp_att = attend_grouped_mlx(
            &n1_arr,
            &qkv_lin,
            &r_qkv,
            norms.qkv_bias.as_ref(),
            &norms,
            &cfg,
            &cx,
            2,
            8192,
            &dev,
        )?;

        let (cos, rel) = cosine_and_rel(
            &apple::tensor(&grp_att, &dev, DType::BF16)?,
            &apple::tensor(&std_att, &dev, DType::BF16)?,
        )?;
        assert!(cos >= 0.99999 && rel < 1e-3, "grouped attn cos={cos} rel={rel}");
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn mlx_dit_async_ssd_streaming_parity_and_bounded_memory() -> Result<()> {
        use crate::dit::{Dit, DitCond, AUDIO_COND_TIMESTEP, VISUAL_COND_TIMESTEP};
        use crate::weights::Placement;

        let dir = std::env::temp_dir().join(format!("h3_mlx_async_stream_{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let ckpt = dir.join("dit_stream.safetensors");
        build_synthetic_dit_checkpoint(&ckpt, 3, true)?;
        let dev = crate::backend::new_device(0)?;

        let mut mem_res = MemoryConfig::default();
        mem_res.dit_gpu_blocks = 3;
        mem_res.offload = Placement::Disk;
        let dit_res = Dit::load(ckpt.to_str().unwrap(), &dev, &mem_res, &[])?;

        let mut mem_stream = MemoryConfig::default();
        mem_stream.dit_gpu_blocks = 0; // 100% streamed via async SSD prefetcher thread
        mem_stream.offload = Placement::Disk;
        let dit_stream = Dit::load(ckpt.to_str().unwrap(), &dev, &mem_stream, &[])?;
        assert_eq!(dit_stream.resident_blocks(), 0);

        let text = Tensor::from_vec(
            (0..6 * 64).map(|i| pseudo_rand(i, 11) * 0.5).collect::<Vec<_>>(),
            (6, 64),
            &dev,
        )?
        .to_dtype(DType::BF16)?;
        let v = Tensor::from_vec(
            (0..24 * 1 * 4 * 4).map(|i| pseudo_rand(i, 12) * 0.5).collect::<Vec<_>>(),
            (1, 24, 1, 4, 4),
            &dev,
        )?;
        let a = Tensor::from_vec(
            (0..32 * 2 * 3).map(|i| pseudo_rand(i, 13) * 0.5).collect::<Vec<_>>(),
            (1, 32, 2, 3),
            &dev,
        )?;
        let cond = DitCond {
            text,
            tags: None,
            keyframes: vec![],
            refs: vec![],
            seed: 7,
            visual_cond_noise_aug: VISUAL_COND_TIMESTEP,
            audio_cond_noise_aug: AUDIO_COND_TIMESTEP,
            denoise: None,
            control: None,
        };
        let run_res = dit_res.prepare(&cond, v.dims(), a.dim(3)?, vec![])?;
        let run_stream = dit_stream.prepare(&cond, v.dims(), a.dim(3)?, vec![])?;

        let (ov_res, oa_res) = dit_res.forward(&run_res, &v, &a, 0.6)?;
        let (ov_stream, oa_stream) = dit_stream.forward(&run_stream, &v, &a, 0.6)?;
        let (ov_ref, oa_ref, _) = dit_stream.forward_candle_ref(&run_stream, &v, &a, 0.6)?;

        let (cos_v_mlx, rel_v_mlx) = cosine_and_rel(&ov_stream, &ov_res)?;
        let (cos_a_mlx, rel_a_mlx) = cosine_and_rel(&oa_stream, &oa_res)?;
        assert!(
            cos_v_mlx >= 0.999999 && rel_v_mlx < 1e-5,
            "stream vs resident video cos={cos_v_mlx} rel={rel_v_mlx}"
        );
        assert!(
            cos_a_mlx >= 0.999999 && rel_a_mlx < 1e-5,
            "stream vs resident audio cos={cos_a_mlx} rel={rel_a_mlx}"
        );

        let (cos_v_ref, rel_v_ref) = cosine_and_rel(&ov_stream, &ov_ref)?;
        let (cos_a_ref, rel_a_ref) = cosine_and_rel(&oa_stream, &oa_ref)?;
        assert!(cos_v_ref >= 0.9999 && rel_v_ref < 4e-3, "stream vs ref v cos={cos_v_ref} rel={rel_v_ref}");
        assert!(cos_a_ref >= 0.9999 && rel_a_ref < 4e-3, "stream vs ref a cos={cos_a_ref} rel={rel_a_ref}");

        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    fn insert_svdq4_linear(
        map: &mut HashMap<String, Tensor>,
        prefix: &str,
        out: usize,
        in_f: usize,
        rank: usize,
        seed: usize,
        convrot: Option<usize>,
        with_bias: bool,
    ) -> Result<()> {
        let gs = 64usize;
        let w_f32: Vec<f32> = (0..out * in_f)
            .map(|i| pseudo_rand(i, seed) / (in_f as f32).sqrt())
            .collect();
        let w_arr = Array::from_slice(&w_f32, &[out as i32, in_f as i32]);
        let (q_arr, s_arr, b_arr) = mlx_rs::ops::quantize(&w_arr, gs as i32, 4)?;
        mlx_rs::transforms::eval([&q_arr, &s_arr, &b_arr])?;

        let q_u32 = q_arr.try_as_slice::<u32>()?.to_vec();
        let s_f32 = s_arr.as_dtype(Dtype::Float32)?.try_as_slice::<f32>()?.to_vec();
        let b_f32 = b_arr.as_dtype(Dtype::Float32)?.try_as_slice::<f32>()?.to_vec();
        map.insert(format!("{prefix}.weight"), Tensor::from_vec(q_u32, (out, in_f / 8), &Device::Cpu)?);
        map.insert(format!("{prefix}.scales"), Tensor::from_vec(s_f32, (out, in_f / gs), &Device::Cpu)?);
        map.insert(format!("{prefix}.biases"), Tensor::from_vec(b_f32, (out, in_f / gs), &Device::Cpu)?);

        let down_f: Vec<f32> = (0..rank * in_f)
            .map(|i| pseudo_rand(i, seed + 1) * 0.05)
            .collect();
        let up_f: Vec<f32> = (0..out * rank)
            .map(|i| pseudo_rand(i, seed + 2) * 0.05)
            .collect();
        map.insert(
            format!("{prefix}.lora_down"),
            Tensor::from_vec(down_f, (rank, in_f), &Device::Cpu)?.to_dtype(DType::BF16)?,
        );
        map.insert(
            format!("{prefix}.lora_up"),
            Tensor::from_vec(up_f, (out, rank), &Device::Cpu)?.to_dtype(DType::BF16)?,
        );

        let mut quant = serde_json::json!({ "format": "svdquant_int4", "group_size": gs });
        if let Some(g) = convrot {
            quant["convrot"] = serde_json::json!(true);
            quant["convrot_groupsize"] = serde_json::json!(g);
        }
        let jb = quant.to_string().into_bytes();
        let jl = jb.len();
        map.insert(format!("{prefix}.comfy_quant"), Tensor::from_vec(jb, jl, &Device::Cpu)?);
        if with_bias {
            let b: Vec<f32> = (0..out).map(|r| pseudo_rand(r, seed + 3) * 0.02).collect();
            map.insert(format!("{prefix}.bias"), Tensor::from_vec(b, out, &Device::Cpu)?);
        }
        Ok(())
    }

    #[test]
    fn mlx_dit_mixed_precision_svdq4_end_to_end() -> Result<()> {
        use crate::dit::{Dit, DitCond, AUDIO_COND_TIMESTEP, VISUAL_COND_TIMESTEP};
        use crate::weights::{Held, Placement};

        let dir = std::env::temp_dir().join(format!("h3_mlx_svdq4_e2e_{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let ckpt = dir.join("dit_mixed_svdq4.safetensors");

        let (hidden, head_dim, ffn) = (256usize, 128usize, 384usize);
        let (lat_dim, aud_dim, text_dim, t_dim) = (24usize, 32usize, 64usize, 64usize);
        let mut map = HashMap::new();

        insert_dense_linear(&mut map, "video_patch_proj", hidden, lat_dim * 4, 1, true)?;
        insert_dense_linear(&mut map, "audio_patch_proj", hidden, aud_dim, 2, true)?;
        insert_i8_linear(&mut map, "condition_proj", hidden, text_dim, 3, None, true)?;
        let tbl: Vec<f32> = (0..16 * t_dim).map(|i| (i as f32 * 0.03).sin() * 0.25).collect();
        map.insert("adaln_t_table".to_string(), Tensor::from_vec(tbl, (16, t_dim), &Device::Cpu)?);
        let inv_freq: Vec<f32> = (0..16).map(|i| 1.0 / 10000f32.powf(i as f32 / 16.0)).collect();
        map.insert("rope.inv_freq".to_string(), Tensor::from_vec(inv_freq, 16, &Device::Cpu)?);
        let ones_h = Tensor::ones(hidden, DType::BF16, &Device::Cpu)?;
        let ones_d = Tensor::ones(head_dim, DType::BF16, &Device::Cpu)?;
        map.insert("token_refiner.final_norm.weight".to_string(), ones_h.clone());

        // Block 0 (INT8, protected), Block 1 (SvdQ4 + rank-16 BF16 SVD + ConvRot), Block 2 (INT8, protected)
        for i in 0..3usize {
            let p = format!("blocks.{i}");
            map.insert(format!("{p}.norm1.weight"), ones_h.clone());
            map.insert(format!("{p}.norm2.weight"), ones_h.clone());
            map.insert(format!("{p}.attn.q_norm.weight"), ones_d.clone());
            map.insert(format!("{p}.attn.k_norm.weight"), ones_d.clone());
            if i == 1 {
                insert_svdq4_linear(&mut map, &format!("{p}.attn.qkv_proj"), 3 * hidden, hidden, 16, 20 + i * 10, Some(64), true)?;
                insert_svdq4_linear(&mut map, &format!("{p}.attn.out_proj"), hidden, hidden, 16, 21 + i * 10, Some(64), true)?;
                insert_svdq4_linear(&mut map, &format!("{p}.mlp.fc1"), 2 * ffn, hidden, 16, 22 + i * 10, Some(64), false)?;
                insert_svdq4_linear(&mut map, &format!("{p}.mlp.fc2"), hidden, ffn, 16, 23 + i * 10, Some(64), false)?;
            } else {
                insert_i8_linear(&mut map, &format!("{p}.attn.qkv_proj"), 3 * hidden, hidden, 20 + i * 10, Some(64), true)?;
                insert_i8_linear(&mut map, &format!("{p}.attn.out_proj"), hidden, hidden, 21 + i * 10, Some(64), true)?;
                insert_i8_linear(&mut map, &format!("{p}.mlp.fc1"), 2 * ffn, hidden, 22 + i * 10, Some(64), false)?;
                insert_i8_linear(&mut map, &format!("{p}.mlp.fc2"), hidden, ffn, 23 + i * 10, Some(64), false)?;
            }
            insert_dense_linear(&mut map, &format!("{p}.adaln_proj.linear"), 18 * hidden, t_dim, 24 + i * 10, true)?;
        }
        map.insert("final_layer.norm.weight".to_string(), ones_h);
        insert_dense_linear(&mut map, "final_layer.adaln_proj.linear", 2 * hidden, t_dim, 90, true)?;
        insert_dense_linear(&mut map, "final_layer.video_out", lat_dim * 4, hidden, 91, true)?;
        insert_dense_linear(&mut map, "final_layer.audio_out", aud_dim, hidden, 92, true)?;
        candle_core::safetensors::save(&map, &ckpt)?;

        let dev = crate::backend::new_device(0)?;
        let mut mem = MemoryConfig::default();
        mem.dit_gpu_blocks = 3;
        mem.offload = Placement::Disk;
        mem.mixed_precision.strict = true; // must pass since blocks 0 & 2 and adaln/heads are INT8/dense!

        let mut dit = Dit::load(ckpt.to_str().unwrap(), &dev, &mem, &[])?;
        assert!(matches!(dit.blocks[1].qkv.weight, Held::MlxQ4 { .. }));

        let text = Tensor::from_vec(
            (0..6 * 64).map(|i| pseudo_rand(i, 31) * 0.5).collect::<Vec<_>>(),
            (6, 64),
            &dev,
        )?
        .to_dtype(DType::BF16)?;
        let v = Tensor::from_vec(
            (0..24 * 1 * 4 * 4).map(|i| pseudo_rand(i, 32) * 0.5).collect::<Vec<_>>(),
            (1, 24, 1, 4, 4),
            &dev,
        )?;
        let a = Tensor::from_vec(
            (0..32 * 2 * 3).map(|i| pseudo_rand(i, 33) * 0.5).collect::<Vec<_>>(),
            (1, 32, 2, 3),
            &dev,
        )?;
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
        let run = dit.prepare(&cond, v.dims(), a.dim(3)?, vec![])?;
        let (ov_mlx, oa_mlx) = dit.forward(&run, &v, &a, 0.5)?;
        let (ov_ref, oa_ref, _) = dit.forward_candle_ref(&run, &v, &a, 0.5)?;

        let (cos_v, rel_v) = cosine_and_rel(&ov_mlx, &ov_ref)?;
        let (cos_a, rel_a) = cosine_and_rel(&oa_mlx, &oa_ref)?;
        assert!(cos_v >= 0.9999 && rel_v < 8e-3, "svdq4 video cos={cos_v} rel={rel_v}");
        assert!(cos_a >= 0.9999 && rel_a < 8e-3, "svdq4 audio cos={cos_a} rel={rel_a}");

        // Demoting resident blocks moves block 1 SvdQ4 back to Held::File; test async SSD streaming at 0 resident,
        // then re-promoting restores Held::MlxQ4.
        dit.set_resident(0)?;
        assert!(matches!(dit.blocks[1].qkv.weight, Held::File { .. }));
        let (ov_stream, oa_stream) = dit.forward(&run, &v, &a, 0.5)?;
        let (cos_vs, _) = cosine_and_rel(&ov_stream, &ov_mlx)?;
        let (cos_as, _) = cosine_and_rel(&oa_stream, &oa_mlx)?;
        assert!(cos_vs >= 0.999999 && cos_as >= 0.999999, "svdq4 async disk streaming cos=({cos_vs}, {cos_as})");

        dit.set_resident(3)?;
        assert!(matches!(dit.blocks[1].qkv.weight, Held::MlxQ4 { .. }));
        let (ov_rt, oa_rt) = dit.forward(&run, &v, &a, 0.5)?;
        let (cos_vrt, _) = cosine_and_rel(&ov_rt, &ov_mlx)?;
        let (cos_art, _) = cosine_and_rel(&oa_rt, &oa_mlx)?;
        assert!(cos_vrt >= 0.999999 && cos_art >= 0.999999);

        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn spark_attention_exact_when_full_topk() -> Result<()> {
        apple::init()?;
        let (h, s, d) = (4usize, 512usize, 64usize);
        let qv: Vec<f32> = (0..h * s * d).map(|i| pseudo_rand(i, 101)).collect();
        let kv: Vec<f32> = (0..h * s * d).map(|i| pseudo_rand(i, 102)).collect();
        let vv: Vec<f32> = (0..h * s * d).map(|i| pseudo_rand(i, 103)).collect();
        let q = Array::from_slice(&qv, &[1, h as i32, s as i32, d as i32]).as_dtype(Dtype::Bfloat16)?;
        let k = Array::from_slice(&kv, &[1, h as i32, s as i32, d as i32]).as_dtype(Dtype::Bfloat16)?;
        let v = Array::from_slice(&vv, &[1, h as i32, s as i32, d as i32]).as_dtype(Dtype::Bfloat16)?;

        let dense = mlx_rs::fast::scaled_dot_product_attention(&q, &k, &v, 1.0 / (d as f32).sqrt(), None, None)?;
        let spark_full = attend_spark_mlx(&q, &k, &v, d, 64, 8, 64)?;
        let df = dense.as_dtype(Dtype::Float32)?.contiguous()?.reshape(&[-1])?;
        let sf = spark_full.as_dtype(Dtype::Float32)?.contiguous()?.reshape(&[-1])?;
        mlx_rs::transforms::eval([&df, &sf])?;
        let ds = df.try_as_slice::<f32>()?;
        let ss = sf.try_as_slice::<f32>()?;
        let (mut dot, mut na, mut nb, mut max_diff) = (0.0f64, 0.0f64, 0.0f64, 0.0f32);
        for (&a, &b) in ss.iter().zip(ds.iter()) {
            let (af, bf) = (a as f64, b as f64);
            dot += af * bf;
            na += af * af;
            nb += bf * bf;
            max_diff = max_diff.max((a - b).abs());
        }
        let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
        assert!(cos >= 0.999999 && max_diff < 1e-4, "spark_full cos={cos} max_diff={max_diff}");
        Ok(())
    }

    #[test]
    fn spark_attention_sparse_preserves_dominant_blocks() -> Result<()> {
        apple::init()?;
        let (h, s, d, block_size) = (2usize, 512usize, 32usize, 64usize);
        let n_blocks = s / block_size; // 8 blocks
        let mut qv = vec![0f32; h * s * d];
        let mut kv = vec![0f32; h * s * d];
        let mut vv = vec![0f32; h * s * d];
        for hi in 0..h {
            for t in 0..s {
                let blk = t / block_size;
                // Assign block-orthogonal dominant signature + tiny jitter so each block strongly attends to partner block
                let partner = (blk + 3) % n_blocks;
                for c in 0..d {
                    let base = (hi * s + t) * d + c;
                    let sig_k = if c == blk { 4.0 } else { pseudo_rand(base, 201) * 0.05 };
                    let sig_q = if c == partner { 4.0 } else { pseudo_rand(base, 202) * 0.05 };
                    kv[base] = sig_k;
                    qv[base] = sig_q;
                    vv[base] = pseudo_rand(base, 203);
                }
            }
        }
        let q = Array::from_slice(&qv, &[1, h as i32, s as i32, d as i32]).as_dtype(Dtype::Bfloat16)?;
        let k = Array::from_slice(&kv, &[1, h as i32, s as i32, d as i32]).as_dtype(Dtype::Bfloat16)?;
        let v = Array::from_slice(&vv, &[1, h as i32, s as i32, d as i32]).as_dtype(Dtype::Bfloat16)?;

        let dense = mlx_rs::fast::scaled_dot_product_attention(&q, &k, &v, 1.0 / (d as f32).sqrt(), None, None)?;
        let spark = attend_spark_mlx(&q, &k, &v, d, block_size, 2, 0)?;
        let df = dense.as_dtype(Dtype::Float32)?.contiguous()?.reshape(&[-1])?;
        let sf = spark.as_dtype(Dtype::Float32)?.contiguous()?.reshape(&[-1])?;
        mlx_rs::transforms::eval([&df, &sf])?;
        let ds = df.try_as_slice::<f32>()?;
        let ss = sf.try_as_slice::<f32>()?;
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&a, &b) in ss.iter().zip(ds.iter()) {
            let (af, bf) = (a as f64, b as f64);
            dot += af * bf;
            na += af * af;
            nb += bf * bf;
        }
        let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
        assert!(cos >= 0.99, "spark sparse cos={cos}");
        Ok(())
    }

    #[test]
    fn spark_attention_preserves_prefix_tokens() -> Result<()> {
        apple::init()?;
        let (h, s, d, block_size, prefix_tokens) = (2usize, 512usize, 32usize, 64usize, 128usize);
        let mut qv = vec![0f32; h * s * d];
        let mut kv = vec![0f32; h * s * d];
        let mut vv = vec![0f32; h * s * d];
        for hi in 0..h {
            for t in 0..s {
                for c in 0..d {
                    let base = (hi * s + t) * d + c;
                    if t < prefix_tokens {
                        // Zero-mean +/-3 keys so coarse block mean cancels to ~0, yet individual
                        // even tokens align strongly with queries and carry strong prefix values.
                        let sign = if t % 2 == 0 { 1.0 } else { -1.0 };
                        kv[base] = if c == 0 { 5.0 * sign } else { 0.05 * pseudo_rand(base, 301) };
                        qv[base] = if c == 0 { 4.0 } else { 0.05 * pseudo_rand(base, 305) };
                        vv[base] = 5.0 * pseudo_rand(c, 302);
                    } else {
                        kv[base] = 0.5 * pseudo_rand(base, 303);
                        qv[base] = if c == 0 { 4.0 } else { 0.05 * pseudo_rand(base, 305) };
                        vv[base] = 0.5 * pseudo_rand(base, 304);
                    }
                }
            }
        }
        let q = Array::from_slice(&qv, &[1, h as i32, s as i32, d as i32]).as_dtype(Dtype::Bfloat16)?;
        let k = Array::from_slice(&kv, &[1, h as i32, s as i32, d as i32]).as_dtype(Dtype::Bfloat16)?;
        let v = Array::from_slice(&vv, &[1, h as i32, s as i32, d as i32]).as_dtype(Dtype::Bfloat16)?;

        let dense = mlx_rs::fast::scaled_dot_product_attention(&q, &k, &v, 1.0 / (d as f32).sqrt(), None, None)?;
        let spark_with_prefix = attend_spark_mlx(&q, &k, &v, d, block_size, 1, prefix_tokens)?;
        let df = dense.as_dtype(Dtype::Float32)?.contiguous()?.reshape(&[-1])?;
        let sf = spark_with_prefix.as_dtype(Dtype::Float32)?.contiguous()?.reshape(&[-1])?;
        mlx_rs::transforms::eval([&df, &sf])?;
        let ds = df.try_as_slice::<f32>()?;
        let ss = sf.try_as_slice::<f32>()?;
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&a, &b) in ss.iter().zip(ds.iter()) {
            let (af, bf) = (a as f64, b as f64);
            dot += af * bf;
            na += af * af;
            nb += bf * bf;
        }
        let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
        assert!(cos >= 0.995, "spark prefix retention cos={cos}");
        Ok(())
    }

    #[test]
    fn teacache_block0_probe_and_sampler_integration() -> Result<()> {
        use crate::dit::{Dit, DitCond, AUDIO_COND_TIMESTEP, VISUAL_COND_TIMESTEP};
        let dir = std::env::temp_dir().join(format!("h3_tc_probe_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;
        let ckpt = dir.join("tiny_tc.safetensors");

        let hidden = 128usize;
        let head_dim = 128usize;
        let ffn = 256usize;
        let t_dim = 64usize;
        let lat_dim = 24usize;
        let aud_dim = 32usize;
        let mut map = HashMap::new();
        map.insert("adaln_t_table".to_string(), Tensor::zeros((16, t_dim), DType::F32, &Device::Cpu)?);
        insert_dense_linear(&mut map, "video_patch_proj", hidden, lat_dim * 4, 1, false)?;
        insert_dense_linear(&mut map, "audio_patch_proj", hidden, aud_dim, 2, false)?;
        insert_dense_linear(&mut map, "condition_proj", hidden, 64, 3, false)?;
        let inv_freq: Vec<f32> = (0..16).map(|i| 1.0 / 10000f32.powf(i as f32 / 16.0)).collect();
        map.insert("rope.inv_freq".to_string(), Tensor::from_vec(inv_freq, 16, &Device::Cpu)?);
        let ones_h = Tensor::ones(hidden, DType::BF16, &Device::Cpu)?;
        let ones_d = Tensor::ones(head_dim, DType::BF16, &Device::Cpu)?;
        map.insert("token_refiner.final_norm.weight".to_string(), ones_h.clone());
        let p = "blocks.0";
        map.insert(format!("{p}.norm1.weight"), ones_h.clone());
        map.insert(format!("{p}.norm2.weight"), ones_h.clone());
        map.insert(format!("{p}.attn.q_norm.weight"), ones_d.clone());
        map.insert(format!("{p}.attn.k_norm.weight"), ones_d);
        insert_i8_linear(&mut map, &format!("{p}.attn.qkv_proj"), 3 * hidden, hidden, 20, Some(64), true)?;
        insert_i8_linear(&mut map, &format!("{p}.attn.out_proj"), hidden, hidden, 21, Some(64), true)?;
        insert_i8_linear(&mut map, &format!("{p}.mlp.fc1"), 2 * ffn, hidden, 22, Some(64), false)?;
        insert_i8_linear(&mut map, &format!("{p}.mlp.fc2"), hidden, ffn, 23, Some(64), false)?;
        insert_dense_linear(&mut map, &format!("{p}.adaln_proj.linear"), 18 * hidden, t_dim, 24, true)?;
        map.insert("final_layer.norm.weight".to_string(), ones_h);
        insert_dense_linear(&mut map, "final_layer.adaln_proj.linear", 2 * hidden, t_dim, 90, true)?;
        insert_dense_linear(&mut map, "final_layer.video_out", lat_dim * 4, hidden, 91, true)?;
        insert_dense_linear(&mut map, "final_layer.audio_out", aud_dim, hidden, 92, true)?;
        candle_core::safetensors::save(&map, &ckpt)?;

        let dev = crate::backend::new_device(0)?;
        let mut mem = MemoryConfig::default();
        mem.dit_gpu_blocks = 1;
        let dit = Dit::load(ckpt.to_str().unwrap(), &dev, &mem, &[])?;
        let text = Tensor::from_vec((0..6 * 64).map(|i| pseudo_rand(i, 31) * 0.5).collect::<Vec<_>>(), (6, 64), &dev)?.to_dtype(DType::BF16)?;
        let xv = Tensor::from_vec((0..24 * 1 * 4 * 4).map(|i| pseudo_rand(i, 32) * 0.5).collect::<Vec<_>>(), (1, 24, 1, 4, 4), &dev)?;
        let xa = Tensor::from_vec((0..32 * 2 * 3).map(|i| pseudo_rand(i, 33) * 0.5).collect::<Vec<_>>(), (1, 32, 2, 3), &dev)?;
        let cond = DitCond {
            text,
            tags: None,
            keyframes: vec![],
            refs: vec![],
            seed: 5,
            visual_cond_noise_aug: VISUAL_COND_TIMESTEP,
            audio_cond_noise_aug: AUDIO_COND_TIMESTEP,
            denoise: None,
            control: None,
        };
        let run = dit.prepare(&cond, xv.dims(), xa.dim(3)?, vec![])?;
        let probe = dit.teacache_probe(&run, &xv, &xa, 0.5)?;
        assert_eq!(probe.dims(), &[4, hidden]);

        let sigmas = crate::sampling::simple_sigmas(12.0, 6);
        let ref_out = crate::sampling::sample_denoised(&dit, &run, xv.clone(), xa.clone(), &sigmas, crate::sampling::Sampler::Euler, None, |_, _| Ok(()))?;
        let zero_tc = crate::sampling::sample_denoised_with_teacache(&dit, &run, xv.clone(), xa.clone(), &sigmas, crate::sampling::Sampler::Euler, None, 0.0, |_, _| Ok(()))?;
        let (cv, _) = cosine_and_rel(&zero_tc.xv, &ref_out.xv)?;
        let (ca, _) = cosine_and_rel(&zero_tc.xa, &ref_out.xa)?;
        assert!(cv >= 0.999999 && ca >= 0.999999);

        let high_tc = crate::sampling::sample_denoised_with_teacache(&dit, &run, xv, xa, &sigmas, crate::sampling::Sampler::Euler, None, 10.0, |_, _| Ok(()))?;
        assert_eq!(high_tc.xv.dims(), ref_out.xv.dims());

        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn spark_attention_coarse_groups_exact_and_fast() -> Result<()> {
        apple::init()?;
        let (h, s, d, block_size) = (2usize, 4096usize, 32usize, 64usize);
        let n_blocks = s / block_size; // 64 blocks > 32 -> triggers coarse query groups
        let mut qv = vec![0f32; h * s * d];
        let mut kv = vec![0f32; h * s * d];
        let mut vv = vec![0f32; h * s * d];
        for hi in 0..h {
            for t in 0..s {
                let blk = t / block_size;
                let partner = (blk + 17) % n_blocks;
                for c in 0..d {
                    let base = (hi * s + t) * d + c;
                    let kc = c % 16;
                    let sig_k = if kc == (blk % 16) { 3.5 } else { pseudo_rand(base, 501) * 0.05 };
                    let sig_q = if kc == (partner % 16) { 3.5 } else { pseudo_rand(base, 502) * 0.05 };
                    kv[base] = sig_k;
                    qv[base] = sig_q;
                    vv[base] = pseudo_rand(base, 503);
                }
            }
        }
        let q = Array::from_slice(&qv, &[1, h as i32, s as i32, d as i32]).as_dtype(Dtype::Bfloat16)?;
        let k = Array::from_slice(&kv, &[1, h as i32, s as i32, d as i32]).as_dtype(Dtype::Bfloat16)?;
        let v = Array::from_slice(&vv, &[1, h as i32, s as i32, d as i32]).as_dtype(Dtype::Bfloat16)?;
        mlx_rs::transforms::eval([&q, &k, &v])?;

        let dense = mlx_rs::fast::scaled_dot_product_attention(&q, &k, &v, 1.0 / (d as f32).sqrt(), None, None)?;
        let spark_full = attend_spark_mlx(&q, &k, &v, d, block_size, n_blocks, 64)?;
        let spark_sparse = attend_spark_mlx(&q, &k, &v, d, block_size, 16, 64)?;
        let df = dense.as_dtype(Dtype::Float32)?.contiguous()?.reshape(&[-1])?;
        let sff = spark_full.as_dtype(Dtype::Float32)?.contiguous()?.reshape(&[-1])?;
        let ssf = spark_sparse.as_dtype(Dtype::Float32)?.contiguous()?.reshape(&[-1])?;
        mlx_rs::transforms::eval([&df, &sff, &ssf])?;

        let cos_slices = |a: &[f32], b: &[f32]| -> f64 {
            let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
            for (&x, &y) in a.iter().zip(b.iter()) {
                let (xf, yf) = (x as f64, y as f64);
                dot += xf * yf;
                na += xf * xf;
                nb += yf * yf;
            }
            dot / (na.sqrt() * nb.sqrt()).max(1e-12)
        };
        let cos_full = cos_slices(sff.try_as_slice::<f32>()?, df.try_as_slice::<f32>()?);
        let cos_sparse = cos_slices(ssf.try_as_slice::<f32>()?, df.try_as_slice::<f32>()?);
        assert!(cos_full >= 0.999999, "coarse spark full cos={cos_full}");
        assert!(cos_sparse >= 0.99, "coarse spark sparse cos={cos_sparse}");
        Ok(())
    }

    #[test]
    fn mlx_w6a8_matches_candle_dequant() -> Result<()> {
        let dev = crate::backend::new_device(0)?;
        let (n, k, group_size) = (128usize, 128usize, 16usize);
        let packed_k = k * 3 / 4; // 96
        let groups = k / group_size; // 8
        let q_bytes: Vec<u8> = (0..n * packed_k)
            .map(|i| ((i * 37 + 11) & 0xff) as u8)
            .collect();
        let rel_bytes: Vec<u8> = (0..n * groups)
            .map(|i| [0x24, 0x28, 0x2c, 0x30, 0x34][i % 5])
            .collect();
        let ch_scales: Vec<f32> = (0..n).map(|r| 0.02 * (1.0 + (r % 5) as f32 * 0.25)).collect();

        let dir = std::env::temp_dir().join(format!("h3_w6a8_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;
        let ckpt = dir.join("w6.safetensors");
        let mut map = HashMap::new();
        map.insert("lin.weight".to_string(), Tensor::from_vec(q_bytes, (n, packed_k), &Device::Cpu)?);
        map.insert("lin.weight_s_rel".to_string(), Tensor::from_vec(rel_bytes, (n, groups), &Device::Cpu)?);
        map.insert("lin.weight_s_channel".to_string(), Tensor::from_vec(ch_scales, (n, 1), &Device::Cpu)?);
        let jb = serde_json::json!({ "format": "w6a8_int8", "group_size": group_size, "convrot": false }).to_string().into_bytes();
        let jl = jb.len();
        map.insert("lin.comfy_quant".to_string(), Tensor::from_vec(jb, jl, &Device::Cpu)?);
        candle_core::safetensors::save(&map, &ckpt)?;

        let sf = crate::weights::SafeFile::open(ckpt.to_str().unwrap())?;
        let lin = QLinear::load(&sf, "lin", crate::weights::Placement::Disk, &dev, DType::BF16)?;
        let x = Tensor::from_vec(
            (0..8 * k).map(|i| pseudo_rand(i, 401) * 0.7).collect::<Vec<_>>(),
            (8, k),
            &dev,
        )?
        .to_dtype(DType::BF16)?;

        let y_ref = lin.forward(&x)?;
        let raw = lin.fetch(&dev)?;
        let y_mlx = apple::tensor(&linear_mlx(&lin, &raw, &apple::array(&x)?, usize::MAX, &dev, None)?, &dev, DType::BF16)?;
        let (cos, rel) = cosine_and_rel(&y_mlx, &y_ref)?;
        let _ = std::fs::remove_dir_all(&dir);
        assert!(cos >= 0.99999 && rel < 4e-3, "w6a8 cos={cos} rel={rel}");
        Ok(())
    }

    #[test]
    fn mlx_dit_token_refiner_matches_candle_reference() -> Result<()> {
        use crate::dit::RefinerBlock;
        use crate::weights::{Placement, SafeFile};

        let dev = crate::backend::new_device(0)?;
        let (seq, text_dim, heads, hd, ffn) = (6usize, 64usize, 2usize, 64usize, 192usize);
        let hidden = heads * hd;
        let dt = DType::BF16;

        let mut map = HashMap::new();
        insert_dense_linear(&mut map, "condition_proj", hidden, text_dim, 1, true)?;
        let vec_cpu = |len: usize, seed: usize| -> Result<Tensor> {
            Ok(Tensor::from_vec(
                (0..len).map(|i| 0.9 + pseudo_rand(i, seed) * 0.15).collect::<Vec<_>>(),
                len,
                &Device::Cpu,
            )?
            .to_dtype(dt)?)
        };
        for i in 0..2usize {
            let p = format!("token_refiner.blocks.{i}");
            map.insert(format!("{p}.norm1.weight"), vec_cpu(hidden, 10 + i * 10)?);
            map.insert(format!("{p}.norm2.weight"), vec_cpu(hidden, 11 + i * 10)?);
            map.insert(format!("{p}.attn.q_norm.weight"), vec_cpu(hd, 12 + i * 10)?);
            map.insert(format!("{p}.attn.k_norm.weight"), vec_cpu(hd, 13 + i * 10)?);
            insert_i8_linear(&mut map, &format!("{p}.attn.qkv_proj"), 3 * hidden, hidden, 20 + i * 10, Some(64), true)?;
            insert_i8_linear(&mut map, &format!("{p}.attn.out_proj"), hidden, hidden, 21 + i * 10, Some(64), true)?;
            insert_i8_linear(&mut map, &format!("{p}.mlp.fc1"), 2 * ffn, hidden, 22 + i * 10, Some(64), false)?;
            insert_i8_linear(&mut map, &format!("{p}.mlp.fc2"), hidden, ffn, 23 + i * 10, Some(64), false)?;
        }
        map.insert("token_refiner.final_norm.weight".to_string(), vec_cpu(hidden, 99)?);

        let dir = std::env::temp_dir().join(format!("h3_refiner_mlx_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;
        let ckpt = dir.join("refiner.safetensors");
        candle_core::safetensors::save(&map, &ckpt)?;

        let sf = SafeFile::open(&ckpt)?;
        let cond_proj = QLinear::load(&sf, "condition_proj", Placement::Gpu, &dev, dt)?;
        let mut blocks = Vec::new();
        for i in 0..2usize {
            let p = format!("token_refiner.blocks.{i}");
            blocks.push(RefinerBlock {
                norm1: sf.load_as(&format!("{p}.norm1.weight"), &dev, dt)?,
                norm2: sf.load_as(&format!("{p}.norm2.weight"), &dev, dt)?,
                q_norm: sf.load_as(&format!("{p}.attn.q_norm.weight"), &dev, dt)?,
                k_norm: sf.load_as(&format!("{p}.attn.k_norm.weight"), &dev, dt)?,
                qkv: QLinear::load(&sf, &format!("{p}.attn.qkv_proj"), Placement::Disk, &dev, dt)?,
                out: QLinear::load(&sf, &format!("{p}.attn.out_proj"), Placement::Disk, &dev, dt)?,
                fc1: QLinear::load(&sf, &format!("{p}.mlp.fc1"), Placement::Disk, &dev, dt)?,
                fc2: QLinear::load(&sf, &format!("{p}.mlp.fc2"), Placement::Disk, &dev, dt)?,
            });
        }
        let refiner_norm = sf.load_as("token_refiner.final_norm.weight", &dev, dt)?;

        let cfg = DitConfig {
            hidden,
            layers: 2,
            refiner_layers: 2,
            heads,
            head_dim: hd,
            ffn,
            latents_dim: 24,
            pdd_heads: 1,
            audio_dim: 32,
            text_dim,
            time_embed_dim: 64,
            curve_grid: Some(16),
            timestep_input_dim: 64,
            eps: 1e-6,
            shift_video: 1.0,
            shift_audio: 1.0,
        };
        let text = Tensor::from_vec(
            (0..seq * text_dim).map(|i| pseudo_rand(i, 300) * 0.5).collect::<Vec<_>>(),
            (seq, text_dim),
            &dev,
        )?
        .to_dtype(dt)?;

        // Candle reference refiner stages
        let mut x_ref = cond_proj.forward(&text)?;
        let mut ref_stages = vec![x_ref.clone()];
        let inner = heads * hd;
        for b in &blocks {
            let n1 = ops::rms_norm(&x_ref, Some(&b.norm1), cfg.eps)?;
            let qkv = b.qkv.forward(&n1)?;
            let q = kernels::qk_norm_rope(&qkv, 0, heads, hd, Some((Some(&b.q_norm), cfg.eps)), None, 0, dt)?;
            let k = kernels::qk_norm_rope(&qkv, inner, heads, hd, Some((Some(&b.k_norm), cfg.eps)), None, 0, dt)?;
            let v = qkv.narrow(1, 2 * inner, inner)?.contiguous()?.reshape((seq, heads, hd))?;
            let a = ops::attention(&q.unsqueeze(0)?, &k.unsqueeze(0)?, &v.unsqueeze(0)?, false)?.reshape((seq, inner))?;
            x_ref = (b.out.forward(&a)? + &x_ref)?;
            ref_stages.push(x_ref.clone());
            let n2 = ops::rms_norm(&x_ref, Some(&b.norm2), cfg.eps)?;
            x_ref = (b.fc2.forward(&ops::swiglu(&b.fc1.forward(&n2)?)?)? + &x_ref)?;
            ref_stages.push(x_ref.clone());
        }
        ref_stages.push(ops::rms_norm(&x_ref, Some(&refiner_norm), cfg.eps)?);

        let mlx_stages = refine_text_stages_mlx(&cond_proj, &blocks, &refiner_norm, &text, &cfg, &dev, dt)?;
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(mlx_stages.len(), ref_stages.len());
        for (i, (gm, gr)) in mlx_stages.iter().zip(&ref_stages).enumerate() {
            let (cos, rel) = cosine_and_rel(gm, gr)?;
            assert!(cos >= 0.9999 && rel < 1.2e-2, "refiner stage {i}: cos={cos} rel={rel}");
        }
        Ok(())
    }

    #[test]
    fn mlx_dit_low_ram_disk_adaln_matches_candle_reference() -> Result<()> {
        use crate::dit::{Dit, DitCond, AUDIO_COND_TIMESTEP, VISUAL_COND_TIMESTEP};
        use crate::weights::Held;
        let dir = std::env::temp_dir().join(format!("h3_lowram_dit_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;
        let ckpt = dir.join("tiny_lowram.safetensors");

        let hidden = 128usize;
        let head_dim = 128usize;
        let ffn = 256usize;
        let t_dim = 64usize;
        let lat_dim = 24usize;
        let aud_dim = 32usize;
        let mut map = HashMap::new();
        let t_table: Vec<f32> = (0..16 * t_dim).map(|i| pseudo_rand(i, 7) * 0.25).collect();
        map.insert("adaln_t_table".to_string(), Tensor::from_vec(t_table, (16, t_dim), &Device::Cpu)?);
        insert_dense_linear(&mut map, "video_patch_proj", hidden, lat_dim * 4, 1, false)?;
        insert_dense_linear(&mut map, "audio_patch_proj", hidden, aud_dim, 2, false)?;
        insert_dense_linear(&mut map, "condition_proj", hidden, 64, 3, false)?;
        let inv_freq: Vec<f32> = (0..16).map(|i| 1.0 / 10000f32.powf(i as f32 / 16.0)).collect();
        map.insert("rope.inv_freq".to_string(), Tensor::from_vec(inv_freq, 16, &Device::Cpu)?);
        let ones_h = Tensor::ones(hidden, DType::BF16, &Device::Cpu)?;
        let ones_d = Tensor::ones(head_dim, DType::BF16, &Device::Cpu)?;
        map.insert("token_refiner.final_norm.weight".to_string(), ones_h.clone());
        for bi in 0..2 {
            let p = format!("blocks.{bi}");
            let base = 20 + bi * 10;
            map.insert(format!("{p}.norm1.weight"), ones_h.clone());
            map.insert(format!("{p}.norm2.weight"), ones_h.clone());
            map.insert(format!("{p}.attn.q_norm.weight"), ones_d.clone());
            map.insert(format!("{p}.attn.k_norm.weight"), ones_d.clone());
            insert_i8_linear(&mut map, &format!("{p}.attn.qkv_proj"), 3 * hidden, hidden, base, Some(64), true)?;
            insert_i8_linear(&mut map, &format!("{p}.attn.out_proj"), hidden, hidden, base + 1, Some(64), true)?;
            insert_i8_linear(&mut map, &format!("{p}.mlp.fc1"), 2 * ffn, hidden, base + 2, Some(64), false)?;
            insert_i8_linear(&mut map, &format!("{p}.mlp.fc2"), hidden, ffn, base + 3, Some(64), false)?;
            insert_dense_linear(&mut map, &format!("{p}.adaln_proj.linear"), 18 * hidden, t_dim, base + 4, true)?;
        }
        map.insert("final_layer.norm.weight".to_string(), ones_h);
        insert_dense_linear(&mut map, "final_layer.adaln_proj.linear", 2 * hidden, t_dim, 90, true)?;
        insert_dense_linear(&mut map, "final_layer.video_out", lat_dim * 4, hidden, 91, true)?;
        insert_dense_linear(&mut map, "final_layer.audio_out", aud_dim, hidden, 92, true)?;
        candle_core::safetensors::save(&map, &ckpt)?;

        let dev = crate::backend::new_device(0)?;
        let mem = crate::config::Preset::LowRam.config();
        let dit = Dit::load(ckpt.to_str().unwrap(), &dev, &mem, &[])?;
        assert_eq!(dit.resident_blocks(), 0);
        for b in &dit.blocks {
            assert!(matches!(b.adaln.weight, Held::File { .. }), "adaln Candle weight must stay disk-held");
            assert!(
                b.mlx.as_ref().unwrap().adaln_dense.is_none(),
                "low-ram disk block must not keep resident adaln_dense"
            );
        }

        let text = Tensor::from_vec((0..6 * 64).map(|i| pseudo_rand(i, 31) * 0.5).collect::<Vec<_>>(), (6, 64), &dev)?.to_dtype(DType::BF16)?;
        let xv = Tensor::from_vec((0..24 * 1 * 4 * 4).map(|i| pseudo_rand(i, 32) * 0.5).collect::<Vec<_>>(), (1, 24, 1, 4, 4), &dev)?;
        let xa = Tensor::from_vec((0..32 * 2 * 3).map(|i| pseudo_rand(i, 33) * 0.5).collect::<Vec<_>>(), (1, 32, 2, 3), &dev)?;
        let cond = DitCond {
            text,
            tags: None,
            keyframes: vec![],
            refs: vec![],
            seed: 5,
            visual_cond_noise_aug: VISUAL_COND_TIMESTEP,
            audio_cond_noise_aug: AUDIO_COND_TIMESTEP,
            denoise: None,
            control: None,
        };
        let run = dit.prepare(&cond, xv.dims(), xa.dim(3)?, vec![])?;
        let (v_mlx, a_mlx) = dit.forward(&run, &xv, &xa, 0.5)?;
        let (v_ref, a_ref, _) = dit.forward_candle_ref(&run, &xv, &xa, 0.5)?;

        let mut mem_res = mem.clone();
        mem_res.dit_gpu_blocks = 2;
        mem_res.vae_resident = true;
        let dit_res = Dit::load(ckpt.to_str().unwrap(), &dev, &mem_res, &[])?;
        let (v_res, a_res) = dit_res.forward(&run, &xv, &xa, 0.5)?;
        let _ = std::fs::remove_dir_all(&dir);

        let (cv_res, rv_res) = cosine_and_rel(&v_mlx, &v_res)?;
        let (ca_res, ra_res) = cosine_and_rel(&a_mlx, &a_res)?;
        assert!(cv_res >= 0.999999 && rv_res < 1e-4, "low-ram vs resident video cos={cv_res} rel={rv_res}");
        assert!(ca_res >= 0.999999 && ra_res < 1e-4, "low-ram vs resident audio cos={ca_res} rel={ra_res}");

        let (cv, rv) = cosine_and_rel(&v_mlx, &v_ref)?;
        let (ca, ra) = cosine_and_rel(&a_mlx, &a_ref)?;
        assert!(cv >= 0.9999 && rv < 8e-3, "low-ram video cos={cv} rel={rv}");
        assert!(ca >= 0.9999 && ra < 8e-3, "low-ram audio cos={ca} rel={ra}");
        Ok(())
    }

    #[test]
    fn mlx_attn_groups_low_ram_engages_earlier() -> Result<()> {
        let cfg = DitConfig {
            hidden: 3072,
            layers: 1,
            refiner_layers: 0,
            heads: 24,
            head_dim: 128,
            ffn: 8192,
            latents_dim: 24,
            pdd_heads: 1,
            audio_dim: 32,
            text_dim: 64,
            time_embed_dim: 64,
            curve_grid: Some(16),
            timestep_input_dim: 64,
            eps: 1e-6,
            shift_video: 1.0,
            shift_audio: 1.0,
        };
        let lin = QLinear {
            name: "blocks.0.attn.qkv_proj".to_string(),
            fmt: QFormat::Dense,
            weight: crate::weights::Held::Dev(Tensor::zeros((1, 1), DType::BF16, &Device::Cpu)?),
            scale: None,
            block_scale: None,
            pre_quant_scale: None,
            bias: None,
            out_features: 3 * cfg.hidden,
            in_features: cfg.hidden,
            loras: vec![],
            interleaved: false,
            scale_cpu: None,
            nvfp4_global_scale: None,
        };
        let raw = Raw {
            w: dummy_u8_tensor()?,
            bs: None,
            mlx: None,
            mlx_q4: None,
        };
        // 3 * 15_000 * 3072 * 2 = 276.48 MB: fits in 1.5 GB (groups = 1), exceeds 256 MB low-RAM (groups > 1).
        let tokens = 15_000;
        assert_eq!(mlx_attn_groups(tokens, &cfg, &lin, &raw, false), 1);
        let low_groups = mlx_attn_groups(tokens, &cfg, &lin, &raw, true);
        assert!(low_groups > 1 && cfg.heads % low_groups == 0, "got {low_groups}");
        Ok(())
    }

    #[test]
    fn mlx_dit_zero_dup_stem_and_heads_stay_disk_held_and_match_candle() -> Result<()> {
        use crate::dit::{Dit, DitCond, AUDIO_COND_TIMESTEP, VISUAL_COND_TIMESTEP};
        use crate::weights::Held;

        let dir = std::env::temp_dir().join(format!("h3_zero_dup_head_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;
        let ckpt = dir.join("tiny_zero_dup.safetensors");
        build_synthetic_dit_checkpoint(&ckpt, 2, true)?;

        let dev = crate::backend::new_device(0)?;
        let mut mem = MemoryConfig::default();
        mem.dit_gpu_blocks = 2;
        let dit = Dit::load(ckpt.to_str().unwrap(), &dev, &mem, &[])?;

        assert!(matches!(dit.video_patch_proj.weight, Held::File { .. }));
        assert!(matches!(dit.audio_patch_proj.weight, Held::File { .. }));
        assert!(matches!(dit.final_adaln.weight, Held::File { .. }));
        assert!(matches!(dit.video_out.weight, Held::File { .. }));
        assert!(matches!(dit.audio_out.weight, Held::File { .. }));

        let text = Tensor::from_vec(
            (0..6 * 64).map(|i| pseudo_rand(i, 41) * 0.5).collect::<Vec<_>>(),
            (6, 64),
            &dev,
        )?
        .to_dtype(DType::BF16)?;
        let xv = Tensor::from_vec(
            (0..24 * 1 * 4 * 4).map(|i| pseudo_rand(i, 42) * 0.5).collect::<Vec<_>>(),
            (1, 24, 1, 4, 4),
            &dev,
        )?;
        let xa = Tensor::from_vec(
            (0..32 * 2 * 3).map(|i| pseudo_rand(i, 43) * 0.5).collect::<Vec<_>>(),
            (1, 32, 2, 3),
            &dev,
        )?;
        let cond = DitCond {
            text,
            tags: None,
            keyframes: vec![],
            refs: vec![],
            seed: 7,
            visual_cond_noise_aug: VISUAL_COND_TIMESTEP,
            audio_cond_noise_aug: AUDIO_COND_TIMESTEP,
            denoise: None,
            control: None,
        };
        let run = dit.prepare(&cond, xv.dims(), xa.dim(3)?, vec![])?;
        let (v_mlx, a_mlx) = dit.forward(&run, &xv, &xa, 0.7)?;
        let (v_ref, a_ref, _) = dit.forward_candle_ref(&run, &xv, &xa, 0.7)?;
        let _ = std::fs::remove_dir_all(&dir);

        let (cv, rv) = cosine_and_rel(&v_mlx, &v_ref)?;
        let (ca, ra) = cosine_and_rel(&a_mlx, &a_ref)?;
        assert!(cv >= 0.9999 && rv < 8e-3, "zero-dup video cos={cv} rel={rv}");
        assert!(ca >= 0.9999 && ra < 8e-3, "zero-dup audio cos={ca} rel={ra}");
        Ok(())
    }

    #[test]
    fn mlx_compiled_helpers_match_uncompiled_across_dynamic_shapes() -> Result<()> {
        let dev = crate::backend::new_device(0)?;
        let (c, rows, eps) = (128usize, 6usize, 1e-5f32);
        let w = Tensor::from_vec(
            (0..c).map(|i| 0.85 + (i as f32 * 0.02).sin() * 0.2).collect::<Vec<_>>(),
            c,
            &dev,
        )?
        .to_dtype(DType::BF16)?;
        let scale = Tensor::from_vec(
            (0..rows * c).map(|i| (i as f32 * 0.03).sin() * 0.2).collect::<Vec<_>>(),
            (rows, c),
            &dev,
        )?;
        let shift = Tensor::from_vec(
            (0..rows * c).map(|i| (i as f32 * 0.04).cos() * 0.1).collect::<Vec<_>>(),
            (rows, c),
            &dev,
        )?;
        let gate = Tensor::from_vec(
            (0..rows * c).map(|i| (i as f32 * 0.05).sin() * 0.4).collect::<Vec<_>>(),
            (rows, c),
            &dev,
        )?;
        let w_m = apple::array(&w)?;
        let sc_m = apple::array(&scale)?;
        let sh_m = apple::array(&shift)?;
        let gt_m = apple::array(&gate)?;

        for (step, s) in [8usize, 17usize].into_iter().enumerate() {
            let x = Tensor::from_vec(
                (0..s * c)
                    .map(|i| ((i + step * 31) as f32 * 0.07).sin())
                    .collect::<Vec<_>>(),
                (s, c),
                &dev,
            )?
            .to_dtype(DType::BF16)?;
            let y = Tensor::from_vec(
                (0..s * c)
                    .map(|i| ((i + step * 19) as f32 * 0.05).cos() * 0.3)
                    .collect::<Vec<_>>(),
                (s, c),
                &dev,
            )?
            .to_dtype(DType::BF16)?;
            let idx_vec: Vec<u32> = (0..s).map(|i| ((i + step) % rows) as u32).collect();
            let x_m = apple::array(&x)?;
            let y_m = apple::array(&y)?;
            let idx_m = Array::from_slice(&idx_vec, &[s as i32]);

            let sw_c = swiglu_mlx_with(&x_m, true)?;
            let sw_u = swiglu_mlx_with(&x_m, false)?;
            let (cos_sw, _) = cosine_and_rel(
                &apple::tensor(&sw_c, &dev, DType::BF16)?,
                &apple::tensor(&sw_u, &dev, DType::BF16)?,
            )?;
            assert!(cos_sw >= 0.999999, "s={s} swiglu cos={cos_sw}");

            let swi_c = swiglu_interleaved_mlx_with(&x_m, true)?;
            let swi_u = swiglu_interleaved_mlx_with(&x_m, false)?;
            let (cos_swi, _) = cosine_and_rel(
                &apple::tensor(&swi_c, &dev, DType::BF16)?,
                &apple::tensor(&swi_u, &dev, DType::BF16)?,
            )?;
            assert!(cos_swi >= 0.999999, "s={s} swiglu_interleaved cos={cos_swi}");

            let rm_c = rms_modulate_mlx_compiled(&x_m, &w_m, eps, &sc_m, &sh_m, &idx_m)?;
            let rm_u = rms_modulate_mlx_uncompiled(&x_m, &w_m, eps, &sc_m, &sh_m, &idx_m)?;
            let (cos_rm, _) = cosine_and_rel(
                &apple::tensor(&rm_c, &dev, DType::BF16)?,
                &apple::tensor(&rm_u, &dev, DType::BF16)?,
            )?;
            assert!(cos_rm >= 0.999999, "s={s} rms_modulate cos={cos_rm}");

            let ga_c = gate_add_mlx_compiled(&x_m, &y_m, &gt_m, &idx_m)?;
            let ga_u = gate_add_mlx_uncompiled(&x_m, &y_m, &gt_m, &idx_m)?;
            let (cos_ga, _) = cosine_and_rel(
                &apple::tensor(&ga_c, &dev, DType::BF16)?,
                &apple::tensor(&ga_u, &dev, DType::BF16)?,
            )?;
            assert!(cos_ga >= 0.999999, "s={s} gate_add cos={cos_ga}");
        }
        Ok(())
    }

    #[test]
    fn mlx_compiled_qk_norm_rope_matches_uncompiled_across_dynamic_shapes() -> Result<()> {
        let dev = crate::backend::new_device(0)?;
        let eps = 1e-5f32;
        for &(d, rot) in &[(128usize, 96usize), (64usize, 64usize)] {
            let w = Tensor::from_vec(
                (0..d)
                    .map(|i| 0.8 + (i as f32 * 0.04).sin() * 0.25)
                    .collect::<Vec<_>>(),
                d,
                &dev,
            )?;
            let w_m = apple::array(&w)?;
            for (step, &(s, h)) in [(11usize, 2usize), (29usize, 4usize)].iter().enumerate() {
                let t = Tensor::from_vec(
                    (0..s * h * d)
                        .map(|i| ((i + step * 37) as f32 * 0.031).sin() * 0.8)
                        .collect::<Vec<_>>(),
                    (s, h, d),
                    &dev,
                )?
                .to_dtype(DType::BF16)?;
                let angles = Tensor::from_vec(
                    (0..s * (rot / 2))
                        .map(|i| ((i + step * 13) as f32) * 0.021)
                        .collect::<Vec<_>>(),
                    (s, rot / 2),
                    &dev,
                )?;
                let rope = kernels::rope_table(&angles)?
                    .to_dtype(DType::BF16)?
                    .to_dtype(DType::F32)?;
                let (cos_tab, sin_tab) = rope_cos_sin(&rope)?;
                let t_m = apple::array(&t)?;

                for &(out_dt, candle_dt) in &[
                    (Dtype::Bfloat16, DType::BF16),
                    (Dtype::Float32, DType::F32),
                ] {
                    let got_c = qk_norm_rope_mlx_with(
                        &t_m, &w_m, eps, &cos_tab, &sin_tab, rot, out_dt, true,
                    )?;
                    let got_u = qk_norm_rope_mlx_with(
                        &t_m, &w_m, eps, &cos_tab, &sin_tab, rot, out_dt, false,
                    )?;
                    let (cos_v, rel_v) = cosine_and_rel(
                        &apple::tensor(&got_c, &dev, candle_dt)?,
                        &apple::tensor(&got_u, &dev, candle_dt)?,
                    )?;
                    assert!(
                        cos_v >= 0.999999 && rel_v < 1e-5,
                        "d={d} rot={rot} s={s} h={h} dt={out_dt:?}: cos={cos_v} rel={rel_v}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn mlx_weight_side_convrot_matches_activation_side() -> Result<()> {
        let dev = crate::backend::new_device(0)?;
        let (rows, out_f, in_f) = (1024usize, 512usize, 512usize);
        let q_bytes: Vec<u8> = (0..out_f * in_f)
            .map(|i| (((i * 29 + 7) % 241) as i16 - 120) as i8 as u8)
            .collect();
        let scales: Vec<f32> = (0..out_f)
            .map(|i| 0.012 + ((i % 17) as f32) * 0.0015)
            .collect();
        let packed = apple::Int8Weight::from_raw_bytes(&q_bytes, out_f, in_f, &scales)?;
        let bias = Tensor::from_vec(
            (0..out_f).map(|i| ((i % 23) as f32 - 11.0) * 0.02).collect::<Vec<_>>(),
            out_f,
            &dev,
        )?;
        let scale_t = Tensor::from_vec(scales.clone(), (out_f, 1), &dev)?;
        let q_t = Tensor::from_vec(q_bytes, (out_f, in_f), &dev)?;
        let lin = QLinear {
            name: "test.convrot_w".into(),
            fmt: QFormat::Int8 { convrot: Some(256) },
            weight: crate::weights::Held::Mlx {
                weight: Arc::new(packed),
                shape: vec![out_f, in_f],
                origin: None,
            },
            scale: Some(crate::weights::Held::Dev(scale_t)),
            block_scale: None,
            pre_quant_scale: None,
            bias: Some(bias),
            out_features: out_f,
            in_features: in_f,
            loras: vec![],
            interleaved: false,
            scale_cpu: Some(Arc::new(scales)),
            nvfp4_global_scale: None,
        };

        let x = Tensor::from_vec(
            (0..rows * in_f)
                .map(|i| ((i % 89) as f32 - 44.0) * 0.025)
                .collect::<Vec<_>>(),
            (rows, in_f),
            &dev,
        )?
        .to_dtype(DType::BF16)?;

        // Candle reference rotates activation before matmul.
        let want = lin.apply(&x, &lin.dequant_raw(&Raw {
            w: q_t.clone(),
            bs: None,
            mlx: None,
            mlx_q4: None,
        }, &dev, DType::BF16)?, usize::MAX)?;

        // Force activation-side and weight-side via Raw + PreparedLinearMlx.
        let raw = lin.fetch(&dev)?;
        let x_m = apple::array(&x)?;
        let got_weight_rot = linear_mlx(&lin, &raw, &x_m, usize::MAX, &dev, None)?;
        let got_t = apple::tensor(&got_weight_rot, &dev, DType::BF16)?;
        let (cos, rel) = cosine_and_rel(&got_t, &want)?;
        assert!(cos >= 0.9999 && rel < 1e-2, "weight-side ConvRot: cos={cos} rel={rel}");

        // On M3/M4 (dequant BF16 path), PreparedLinearMlx pre-rotates the weight side when rows > out_f.
        // On M1/M2 (auto-selected fused Metal W8A16/W4A16 path), weights stay quantized and activations rotate.
        let prep = PreparedLinearMlx::prepare(&lin, &raw, rows, false, Dtype::Bfloat16, &dev, None, false)?;
        if prep.wt_dense.is_some() {
            assert!(prep.weight_rotated, "dequant path must pre-rotate weight when rows > out_f");
        } else {
            assert!(prep.use_metal_gemm && !prep.weight_rotated, "quantized Metal path keeps activation-side ConvRot");
        }
        Ok(())
    }

    #[test]
    fn mlx_svdq4_dequant_gemm_matches_qmm() -> Result<()> {
        let dev = crate::backend::new_device(0)?;
        let (rows, out_f, in_f, rank) = (1024usize, 512usize, 512usize, 16usize);
        let w_res = Array::from_slice(
            &(0..out_f * in_f)
                .map(|i| pseudo_rand(i, 41) * 0.15)
                .collect::<Vec<_>>(),
            &[out_f as i32, in_f as i32],
        );
        let svd_down = Array::from_slice(
            &(0..rank * in_f)
                .map(|i| pseudo_rand(i, 42) * 0.25)
                .collect::<Vec<_>>(),
            &[rank as i32, in_f as i32],
        );
        let svd_up = Array::from_slice(
            &(0..out_f * rank)
                .map(|i| pseudo_rand(i, 43) * 0.25)
                .collect::<Vec<_>>(),
            &[out_f as i32, rank as i32],
        );
        let svdq = apple::SvdQ4Weight::quantize_dense_with_svd(
            &w_res,
            128,
            Some(svd_down),
            Some(svd_up),
        )?;
        let svdq_arc = Arc::new(svdq);
        let lin = QLinear {
            name: "test.svdq4".into(),
            fmt: QFormat::SvdQ4 {
                group_size: 128,
                convrot: Some(256),
            },
            weight: crate::weights::Held::MlxQ4 {
                weight: svdq_arc.clone(),
                shape: vec![out_f, in_f / 8],
                origin: None,
            },
            scale: None,
            block_scale: None,
            pre_quant_scale: None,
            bias: None,
            out_features: out_f,
            in_features: in_f,
            loras: vec![],
            interleaved: false,
            scale_cpu: None,
            nvfp4_global_scale: None,
        };
        let x = Tensor::from_vec(
            (0..rows * in_f)
                .map(|i| pseudo_rand(i, 44) * 0.5)
                .collect::<Vec<_>>(),
            (rows, in_f),
            &dev,
        )?
        .to_dtype(DType::BF16)?;
        let x_m = apple::array(&x)?;
        let raw = lin.fetch(&dev)?;
        let got = linear_mlx(&lin, &raw, &x_m, usize::MAX, &dev, None)?;
        let xr = rotate_activation_mlx(&x_m, 256)?;
        let want = svdq_arc.forward_array_raw(&xr)?;
        let got_t = apple::tensor(&got, &dev, DType::BF16)?;
        let want_t = apple::tensor(&want, &dev, DType::BF16)?;
        let (cos, rel) = cosine_and_rel(&got_t, &want_t)?;
        assert!(cos >= 0.9995 && rel < 0.03, "SvdQ4 dequant GEMM mismatch: cos={cos} rel={rel}");
        Ok(())
    }
}
