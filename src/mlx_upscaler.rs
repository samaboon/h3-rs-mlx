//! Pure MLX 3D Latent Upscaler on Apple Silicon.
//!
//! Pre-caches transposed 3D conv taps, GroupNorm weights, Linear conditioning weights, and
//! temporal depthwise/pointwise conv weights directly from safetensors into MLX Metal arrays
//! (zero Candle Metal duplication or per-chunk re-transpose).

use std::path::Path;
use std::sync::OnceLock;

use anyhow::{bail, Result};
use candle_core::{DType, Device, Tensor};
use mlx_rs::ops::indexing::IndexOp;
use mlx_rs::{Array, Dtype};

use crate::apple;
use crate::upscaler::{Block, Conv3, Lin, Mod, Norm, UpscalerCandle, CHANNELS, EPS, GROUPS};
use crate::weights::SafeFile;

/// Pure MLX 3D Latent Upscaler is enabled by default on Metal unless `H3_MLX_UPSCALER=0`.
pub(crate) fn use_mlx_upscaler() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("H3_MLX_UPSCALER").map(|v| v != "0").unwrap_or(true))
}

fn mlx_dtype(dt: DType) -> Dtype {
    match dt {
        DType::F16 => Dtype::Float16,
        DType::BF16 => Dtype::Bfloat16,
        _ => Dtype::Float32,
    }
}

struct Conv3Mlx {
    taps: Vec<Array>, // [Co, k, k, Ci]
    bias: Array,      // [1, 1, 1, Co]
    pad: i32,
}

struct NormMlx {
    w: Array, // [1, 1, 1, C] F32
    b: Array, // [1, 1, 1, C] F32
}

struct LinMlx {
    w_t: Array, // [in, out] F32
    b: Array,   // [out] F32
}

enum BlockMlx {
    Res {
        n1: NormMlx,
        c1: Conv3Mlx,
        emb: LinMlx,
        n2: NormMlx,
        c2: Conv3Mlx,
    },
    Temporal {
        norm: NormMlx,
        dw_taps: Vec<Array>, // K arrays of [1, 1, 1, C] F32
        dw_b: Array,        // [1, 1, 1, C] F32
        pw_w_t: Array,      // [C, C] model_dt
        pw_b: Array,        // [1, 1, 1, C] model_dt
    },
}

pub(crate) struct ModMlx {
    gamma: Array, // [1, 1, 1, C] F32
    beta: Array,  // [1, 1, 1, C] F32
}

pub(crate) struct UpscalerMlx {
    conv_in: Conv3Mlx,
    embed: (LinMlx, LinMlx),
    in_blocks: Vec<BlockMlx>,
    out_blocks: Vec<BlockMlx>,
    norm_out: NormMlx,
    conv_out: Conv3Mlx,
    dtype: Dtype,
    pub(crate) temporal_kernel: usize,
}

fn load_arr_mlx(f: &SafeFile, name: &str, target_dt: Dtype) -> Result<Array> {
    let info = f.info(name)?;
    let arr = apple::array_from_safetensors_bytes(f.bytes(name)?, &info.dtype, &info.shape)?;
    f.evict(name);
    let arr = if arr.dtype() != target_dt {
        arr.as_dtype(target_dt)?
    } else {
        arr
    };
    arr.eval()?;
    Ok(arr)
}

impl Conv3Mlx {
    fn load(f: &SafeFile, p: &str, dt: Dtype) -> Result<Self> {
        let w = load_arr_mlx(f, &format!("{p}.weight"), dt)?;
        let sh = w.shape().to_vec();
        anyhow::ensure!(sh.len() == 5, "{p}: expected 5D conv weight, got {sh:?}");
        let (co, kt, k, k2) = (sh[0], sh[2] as usize, sh[3] as usize, sh[4] as usize);
        if k != k2 || !(kt == 1 || kt == 3) || k % 2 == 0 {
            bail!("{p}: unsupported kernel {kt}x{k}x{k2}");
        }
        let mut taps = Vec::with_capacity(kt);
        for i in 0..kt {
            let tap = w
                .index((.., .., i as i32, .., ..))
                .transpose_axes(&[0, 2, 3, 1])?
                .contiguous()?;
            tap.eval()?;
            taps.push(tap);
        }
        let bias = load_arr_mlx(f, &format!("{p}.bias"), dt)?.reshape(&[1, 1, 1, co])?;
        bias.eval()?;
        Ok(Self {
            taps,
            bias,
            pad: (k / 2) as i32,
        })
    }

    fn from_candle(c: &Conv3, dt: Dtype) -> Result<Self> {
        let mut taps = Vec::with_capacity(c.taps.len());
        for tap in &c.taps {
            let t = apple::array(tap)?
                .as_dtype(dt)?
                .transpose_axes(&[0, 2, 3, 1])?
                .contiguous()?;
            t.eval()?;
            taps.push(t);
        }
        let co = c.bias.dim(1)? as i32;
        let bias = apple::array(&c.bias)?.as_dtype(dt)?.reshape(&[1, 1, 1, co])?;
        bias.eval()?;
        Ok(Self {
            taps,
            bias,
            pad: c.pad as i32,
        })
    }

    fn forward_nhwc(&self, x_nhwc: &Array) -> Result<Array> {
        let t = x_nhwc.shape()[0];
        let kt = self.taps.len();
        let mid = kt / 2;
        let mut out = mlx_rs::ops::conv2d(
            x_nhwc,
            &self.taps[mid],
            (1, 1),
            (self.pad, self.pad),
            (1, 1),
            1,
        )?;
        for (dt_idx, tap) in self.taps.iter().enumerate() {
            if dt_idx == mid || t == 1 {
                continue;
            }
            if dt_idx < mid {
                let y = mlx_rs::ops::conv2d(
                    x_nhwc.index((0..(t - 1), .., .., ..)),
                    tap,
                    (1, 1),
                    (self.pad, self.pad),
                    (1, 1),
                    1,
                )?;
                let head = out.index((0..1, .., .., ..));
                let tail = out.index((1..t, .., .., ..)).add(&y)?;
                out = mlx_rs::ops::concatenate(&[&head, &tail], 0)?;
            } else {
                let y = mlx_rs::ops::conv2d(
                    x_nhwc.index((1..t, .., .., ..)),
                    tap,
                    (1, 1),
                    (self.pad, self.pad),
                    (1, 1),
                    1,
                )?;
                let head = out.index((0..(t - 1), .., .., ..)).add(&y)?;
                let tail = out.index(((t - 1)..t, .., .., ..));
                out = mlx_rs::ops::concatenate(&[&head, &tail], 0)?;
            }
        }
        Ok(out.add(&self.bias)?)
    }
}

impl NormMlx {
    fn load(f: &SafeFile, p: &str) -> Result<Self> {
        let w = load_arr_mlx(f, &format!("{p}.weight"), Dtype::Float32)?;
        let c = w.shape()[0];
        let b = load_arr_mlx(f, &format!("{p}.bias"), Dtype::Float32)?;
        let w = w.reshape(&[1, 1, 1, c])?;
        let b = b.reshape(&[1, 1, 1, c])?;
        mlx_rs::transforms::eval([&w, &b])?;
        Ok(Self { w, b })
    }

    fn from_candle(n: &Norm) -> Result<Self> {
        let c = n.w.dim(0)? as i32;
        let w = apple::array(&n.w)?
            .as_dtype(Dtype::Float32)?
            .reshape(&[1, 1, 1, c])?;
        let b = apple::array(&n.b)?
            .as_dtype(Dtype::Float32)?
            .reshape(&[1, 1, 1, c])?;
        mlx_rs::transforms::eval([&w, &b])?;
        Ok(Self { w, b })
    }
}

impl LinMlx {
    fn load(f: &SafeFile, p: &str) -> Result<Self> {
        let w_t = load_arr_mlx(f, &format!("{p}.weight"), Dtype::Float32)?
            .transpose_axes(&[1, 0])?
            .contiguous()?;
        let b = load_arr_mlx(f, &format!("{p}.bias"), Dtype::Float32)?;
        mlx_rs::transforms::eval([&w_t, &b])?;
        Ok(Self { w_t, b })
    }

    fn from_candle(l: &Lin) -> Result<Self> {
        let w_t = apple::array(&l.w)?
            .as_dtype(Dtype::Float32)?
            .transpose_axes(&[1, 0])?
            .contiguous()?;
        let b = apple::array(&l.b)?.as_dtype(Dtype::Float32)?;
        mlx_rs::transforms::eval([&w_t, &b])?;
        Ok(Self { w_t, b })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        Ok(x.matmul(&self.w_t)?.add(&self.b)?)
    }
}

fn slice_dw_taps(dw_w: &Array, c: i32, k: i32) -> Result<Vec<Array>> {
    let mut taps = Vec::with_capacity(k as usize);
    for i in 0..k {
        let wt = dw_w.index((.., i)).reshape(&[1, 1, 1, c])?.contiguous()?;
        wt.eval()?;
        taps.push(wt);
    }
    Ok(taps)
}

fn load_blocks_mlx(f: &SafeFile, prefix: &str, dt: Dtype) -> Result<Vec<BlockMlx>> {
    let mut blocks = vec![];
    for i in 0.. {
        let p = format!("{prefix}.{i}");
        if f.has(&format!("{p}.in_layers.0.weight")) {
            blocks.push(BlockMlx::Res {
                n1: NormMlx::load(f, &format!("{p}.in_layers.0"))?,
                c1: Conv3Mlx::load(f, &format!("{p}.in_layers.2"), dt)?,
                emb: LinMlx::load(f, &format!("{p}.emb_layers.1"))?,
                n2: NormMlx::load(f, &format!("{p}.out_norm"))?,
                c2: Conv3Mlx::load(f, &format!("{p}.out_layers.2"), dt)?,
            });
        } else if f.has(&format!("{p}.dwconv.weight")) {
            let dw = load_arr_mlx(f, &format!("{p}.dwconv.weight"), Dtype::Float32)?; // [C, 1, K, 1, 1]
            let sh = dw.shape().to_vec();
            let (c, k) = (sh[0], sh[2]);
            let dw_w = dw.reshape(&[c, k])?;
            let dw_taps = slice_dw_taps(&dw_w, c, k)?;
            let dw_b = load_arr_mlx(f, &format!("{p}.dwconv.bias"), Dtype::Float32)?
                .reshape(&[1, 1, 1, c])?;
            let pw_w_t = load_arr_mlx(f, &format!("{p}.pwconv.weight"), dt)?
                .reshape(&[c, c])?
                .transpose_axes(&[1, 0])?
                .contiguous()?;
            let pw_b = load_arr_mlx(f, &format!("{p}.pwconv.bias"), dt)?.reshape(&[1, 1, 1, c])?;
            mlx_rs::transforms::eval([&dw_b, &pw_w_t, &pw_b])?;
            blocks.push(BlockMlx::Temporal {
                norm: NormMlx::load(f, &format!("{p}.norm"))?,
                dw_taps,
                dw_b,
                pw_w_t,
                pw_b,
            });
        } else {
            break;
        }
    }
    if blocks.is_empty() {
        bail!("{prefix}: no blocks found");
    }
    Ok(blocks)
}

fn group_norm_silu_nhwc_mlx(
    x_nhwc: &Array,
    gamma: &Array,
    beta: &Array,
    groups: usize,
    eps: f32,
) -> Result<Array> {
    let dt = x_nhwc.dtype();
    let sh = x_nhwc.shape().to_vec();
    let (t, h, w, c) = (sh[0], sh[1], sh[2], sh[3]);
    let g = groups as i32;
    let cpg = c / g;
    let x32 = if dt != Dtype::Float32 {
        x_nhwc.as_dtype(Dtype::Float32)?
    } else {
        x_nhwc.clone()
    };
    let grouped = x32
        .reshape(&[t, h, w, g, cpg])?
        .transpose_axes(&[3, 0, 1, 2, 4])?
        .reshape(&[g, t * h * w * cpg])?;
    let mean = grouped.mean_axis(1, true)?;
    let xc = grouped.subtract(&mean)?;
    let var = xc.square()?.mean_axis(1, true)?;
    let norm = xc
        .divide(&var.add(Array::from(eps))?.sqrt()?)?
        .reshape(&[g, t, h, w, cpg])?
        .transpose_axes(&[1, 2, 3, 0, 4])?
        .reshape(&[t, h, w, c])?;

    let y = norm.multiply(gamma)?.add(beta)?;
    let s = mlx_rs::nn::silu(&y)?;
    if s.dtype() != dt {
        Ok(s.as_dtype(dt)?)
    } else {
        Ok(s)
    }
}

fn dw_time_nhwc_mlx(x_nhwc: &Array, dw_taps: &[Array], dw_b: &Array) -> Result<Array> {
    let dt = x_nhwc.dtype();
    let sh = x_nhwc.shape();
    let (t, h, w, c) = (sh[0], sh[1], sh[2], sh[3]);
    let pad = (dw_taps.len() / 2) as i32;
    let x32 = if dt != Dtype::Float32 {
        x_nhwc.as_dtype(Dtype::Float32)?
    } else {
        x_nhwc.clone()
    };
    let x_pad = if pad > 0 {
        let z = mlx_rs::ops::zeros::<f32>(&[pad, h, w, c])?;
        mlx_rs::ops::concatenate(&[&z, &x32, &z], 0)?
    } else {
        x32
    };
    let mut y = mlx_rs::ops::broadcast_to(dw_b, &[t, h, w, c])?;
    for (i, wt) in dw_taps.iter().enumerate() {
        let start = i as i32;
        let slice = x_pad.index((start..(start + t), .., .., ..));
        y = y.add(&slice.multiply(wt)?)?;
    }
    if y.dtype() != dt {
        Ok(y.as_dtype(dt)?)
    } else {
        Ok(y)
    }
}

fn bilinear_axis(n_in: usize, n_out: usize) -> (Array, Array, Vec<f32>) {
    let scale = n_in as f32 / n_out as f32;
    let mut i0 = Vec::with_capacity(n_out);
    let mut i1 = Vec::with_capacity(n_out);
    let mut frac = Vec::with_capacity(n_out);
    for o in 0..n_out {
        let f = ((o as f32 + 0.5) * scale - 0.5).max(0.0);
        let a = (f as usize).min(n_in - 1);
        let b = (a + 1).min(n_in - 1);
        i0.push(a as i32);
        i1.push(b as i32);
        frac.push(f - a as f32);
    }
    (
        Array::from_slice(&i0, &[n_out as i32]),
        Array::from_slice(&i1, &[n_out as i32]),
        frac,
    )
}

fn bilinear_hw_nhwc_mlx(x_nhwc: &Array, h_out: usize, w_out: usize) -> Result<Array> {
    let dt = x_nhwc.dtype();
    let sh = x_nhwc.shape();
    let (h, w) = (sh[1] as usize, sh[2] as usize);
    let x32 = if dt != Dtype::Float32 {
        x_nhwc.as_dtype(Dtype::Float32)?
    } else {
        x_nhwc.clone()
    };

    let (y0, y1, dy) = bilinear_axis(h, h_out);
    let dy_a = Array::from_slice(&dy, &[1, h_out as i32, 1, 1]);
    let one_m_dy = Array::from(1.0f32).subtract(&dy_a)?;
    let yh0 = mlx_rs::ops::indexing::take_axis(&x32, &y0, 1)?.multiply(&one_m_dy)?;
    let yh1 = mlx_rs::ops::indexing::take_axis(&x32, &y1, 1)?.multiply(&dy_a)?;
    let y_h = yh0.add(&yh1)?;

    let (x0, x1, dx) = bilinear_axis(w, w_out);
    let dx_a = Array::from_slice(&dx, &[1, 1, w_out as i32, 1]);
    let one_m_dx = Array::from(1.0f32).subtract(&dx_a)?;
    let yw0 = mlx_rs::ops::indexing::take_axis(&y_h, &x0, 2)?.multiply(&one_m_dx)?;
    let yw1 = mlx_rs::ops::indexing::take_axis(&y_h, &x1, 2)?.multiply(&dx_a)?;
    let y = yw0.add(&yw1)?;

    if y.dtype() != dt {
        Ok(y.as_dtype(dt)?)
    } else {
        Ok(y)
    }
}

fn run_blocks_nhwc_mlx(blocks: &[BlockMlx], mods: &[ModMlx], mut h: Array) -> Result<Array> {
    let mut mi = 0;
    for b in blocks {
        h = match b {
            BlockMlx::Res { n1, c1, c2, .. } => {
                let a = group_norm_silu_nhwc_mlx(&h, &n1.w, &n1.b, GROUPS, EPS)?;
                let a = c1.forward_nhwc(&a)?;
                let m = &mods[mi];
                mi += 1;
                let a = group_norm_silu_nhwc_mlx(&a, &m.gamma, &m.beta, GROUPS, EPS)?;
                let a = c2.forward_nhwc(&a)?;
                h.add(&a)?
            }
            BlockMlx::Temporal {
                norm,
                dw_taps,
                dw_b,
                pw_w_t,
                pw_b,
            } => {
                let a = group_norm_silu_nhwc_mlx(&h, &norm.w, &norm.b, GROUPS, EPS)?;
                let a = dw_time_nhwc_mlx(&a, dw_taps, dw_b)?;
                let a = a.matmul(pw_w_t)?.add(pw_b)?;
                h.add(&a)?
            }
        };
        h.eval()?;
    }
    Ok(h)
}

impl UpscalerMlx {
    pub(crate) fn load(f: &SafeFile, path: &Path, candle_dt: DType) -> Result<Self> {
        let dt = mlx_dtype(candle_dt);
        let conv_in = Conv3Mlx::load(f, "conv_in", dt)?;
        let ci = conv_in.taps[0].shape()[3] as usize;
        if ci != CHANNELS {
            bail!("{}: expects {} latent channels, got {}", path.display(), CHANNELS, ci);
        }
        let in_blocks = load_blocks_mlx(f, "in_blocks", dt)?;
        let out_blocks = load_blocks_mlx(f, "out_blocks", dt)?;
        let temporal_kernel = in_blocks
            .iter()
            .find_map(|b| match b {
                BlockMlx::Temporal { dw_taps, .. } => Some(dw_taps.len()),
                _ => None,
            })
            .unwrap_or(0);
        Ok(Self {
            conv_in,
            embed: (LinMlx::load(f, "embed.0")?, LinMlx::load(f, "embed.2")?),
            in_blocks,
            out_blocks,
            norm_out: NormMlx::load(f, "norm_out")?,
            conv_out: Conv3Mlx::load(f, "conv_out", dt)?,
            dtype: dt,
            temporal_kernel,
        })
    }

    fn from_candle(c: &UpscalerCandle, candle_dt: DType) -> Result<Self> {
        let dt = mlx_dtype(candle_dt);
        let conv_blocks = |blocks: &[Block]| -> Result<Vec<BlockMlx>> {
            blocks
                .iter()
                .map(|b| match b {
                    Block::Res { n1, c1, emb, n2, c2 } => Ok(BlockMlx::Res {
                        n1: NormMlx::from_candle(n1)?,
                        c1: Conv3Mlx::from_candle(c1, dt)?,
                        emb: LinMlx::from_candle(emb)?,
                        n2: NormMlx::from_candle(n2)?,
                        c2: Conv3Mlx::from_candle(c2, dt)?,
                    }),
                    Block::Temporal {
                        norm,
                        dw_w,
                        dw_b,
                        pw_w,
                        pw_b,
                    } => {
                        let c_dim = dw_b.dim(0)? as i32;
                        let k_dim = (dw_w.elem_count() / c_dim as usize) as i32;
                        let dw_w_a = apple::array(dw_w)?
                            .as_dtype(Dtype::Float32)?
                            .reshape(&[c_dim, k_dim])?;
                        let dw_taps = slice_dw_taps(&dw_w_a, c_dim, k_dim)?;
                        let dw_b_a = apple::array(dw_b)?
                            .as_dtype(Dtype::Float32)?
                            .reshape(&[1, 1, 1, c_dim])?;
                        let pw_w_t = apple::array(pw_w)?
                            .as_dtype(dt)?
                            .squeeze_axes(&[0])?
                            .transpose_axes(&[1, 0])?
                            .contiguous()?;
                        let pw_b_a = apple::array(pw_b)?
                            .as_dtype(dt)?
                            .reshape(&[1, 1, 1, c_dim])?;
                        mlx_rs::transforms::eval([&dw_b_a, &pw_w_t, &pw_b_a])?;
                        Ok(BlockMlx::Temporal {
                            norm: NormMlx::from_candle(norm)?,
                            dw_taps,
                            dw_b: dw_b_a,
                            pw_w_t,
                            pw_b: pw_b_a,
                        })
                    }
                })
                .collect()
        };
        let in_blocks = conv_blocks(&c.in_blocks)?;
        let out_blocks = conv_blocks(&c.out_blocks)?;
        let temporal_kernel = in_blocks
            .iter()
            .find_map(|b| match b {
                BlockMlx::Temporal { dw_taps, .. } => Some(dw_taps.len()),
                _ => None,
            })
            .unwrap_or(0);
        Ok(Self {
            conv_in: Conv3Mlx::from_candle(&c.conv_in, dt)?,
            embed: (LinMlx::from_candle(&c.embed.0)?, LinMlx::from_candle(&c.embed.1)?),
            in_blocks,
            out_blocks,
            norm_out: NormMlx::from_candle(&c.norm_out)?,
            conv_out: Conv3Mlx::from_candle(&c.conv_out, dt)?,
            dtype: dt,
            temporal_kernel,
        })
    }

    pub(crate) fn conditioning(&self, scale: f64) -> Result<(Vec<ModMlx>, Vec<ModMlx>)> {
        let s = Array::from_slice(&[(scale - 1.0) as f32], &[1, 1]);
        let h0 = mlx_rs::nn::silu(&self.embed.0.forward(&s)?)?;
        let emb = mlx_rs::nn::silu(&self.embed.1.forward(&h0)?)?;
        let build = |blocks: &[BlockMlx]| -> Result<Vec<ModMlx>> {
            let mut v = vec![];
            for b in blocks {
                if let BlockMlx::Res { emb: l, n2, .. } = b {
                    let o = l.forward(&emb)?.squeeze_axes(&[0])?; // [2C]
                    let c = n2.w.shape()[3];
                    let sc = o.index(0..c).reshape(&[1, 1, 1, c])?;
                    let sh = o.index(c..(2 * c)).reshape(&[1, 1, 1, c])?;
                    let one_plus = sc.add(Array::from(1.0f32))?;
                    let gamma = n2.w.multiply(&one_plus)?;
                    let beta = n2.b.multiply(&one_plus)?.add(&sh)?;
                    mlx_rs::transforms::eval([&gamma, &beta])?;
                    v.push(ModMlx { gamma, beta });
                }
            }
            Ok(v)
        };
        Ok((build(&self.in_blocks)?, build(&self.out_blocks)?))
    }

    pub(crate) fn forward_seg(
        &self,
        x_candle: &Tensor,
        mods: &(Vec<ModMlx>, Vec<ModMlx>),
        h_out: usize,
        w_out: usize,
        dev: &Device,
    ) -> Result<Tensor> {
        let x_nhwc = apple::array(x_candle)?
            .as_dtype(self.dtype)?
            .transpose_axes(&[0, 2, 3, 1])?
            .contiguous()?;
        let h = self.conv_in.forward_nhwc(&x_nhwc)?;
        h.eval()?;
        let h = run_blocks_nhwc_mlx(&self.in_blocks, &mods.0, h)?;
        let h = bilinear_hw_nhwc_mlx(&h, h_out, w_out)?;
        h.eval()?;
        let h = run_blocks_nhwc_mlx(&self.out_blocks, &mods.1, h)?;
        let h = group_norm_silu_nhwc_mlx(&h, &self.norm_out.w, &self.norm_out.b, GROUPS, EPS)?;
        let y_nhwc = self.conv_out.forward_nhwc(&h)?;
        let y_nchw = y_nhwc.transpose_axes(&[0, 3, 1, 2])?.contiguous()?;
        y_nchw.eval()?;
        apple::tensor(&y_nchw, dev, x_candle.dtype())
    }

    pub(crate) fn stages(
        &self,
        x_candle: &Tensor,
        scale: f64,
        h_out: usize,
        w_out: usize,
        dev: &Device,
    ) -> Result<Vec<(String, Tensor)>> {
        let mods = self.conditioning(scale)?;
        let to_candle_nchw = |a: &Array| -> Result<Tensor> {
            let nchw = a.transpose_axes(&[0, 3, 1, 2])?.contiguous()?;
            nchw.eval()?;
            apple::tensor(&nchw, dev, DType::F32)
        };
        let x_nhwc = apple::array(x_candle)?
            .as_dtype(self.dtype)?
            .transpose_axes(&[0, 2, 3, 1])?
            .contiguous()?;
        let mut v = vec![];
        let mut h = self.conv_in.forward_nhwc(&x_nhwc)?;
        v.push(("conv_in".to_string(), to_candle_nchw(&h)?));
        for i in 0..self.in_blocks.len() {
            let mi = self.in_blocks[..i]
                .iter()
                .filter(|b| matches!(b, BlockMlx::Res { .. }))
                .count();
            h = run_blocks_nhwc_mlx(&self.in_blocks[i..=i], &mods.0[mi..], h)?;
            if i < 3 {
                v.push((format!("in{i}"), to_candle_nchw(&h)?));
            }
        }
        v.push(("in_all".into(), to_candle_nchw(&h)?));
        h = bilinear_hw_nhwc_mlx(&h, h_out, w_out)?;
        v.push(("interp".into(), to_candle_nchw(&h)?));
        h = run_blocks_nhwc_mlx(&self.out_blocks, &mods.1, h)?;
        v.push(("out_all".into(), to_candle_nchw(&h)?));
        Ok(v)
    }
}

pub(crate) fn forward_seg_mlx(
    up: &UpscalerCandle,
    x_candle: &Tensor,
    mods: &(Vec<Mod>, Vec<Mod>),
    h_out: usize,
    w_out: usize,
    dev: &Device,
) -> Result<Tensor> {
    let m = UpscalerMlx::from_candle(up, x_candle.dtype())?;
    let conv_mods = |ms: &[Mod]| -> Result<Vec<ModMlx>> {
        ms.iter()
            .map(|md| {
                let c = md.gamma.dim(0)? as i32;
                let gamma = apple::array(&md.gamma)?
                    .as_dtype(Dtype::Float32)?
                    .reshape(&[1, 1, 1, c])?;
                let beta = apple::array(&md.beta)?
                    .as_dtype(Dtype::Float32)?
                    .reshape(&[1, 1, 1, c])?;
                mlx_rs::transforms::eval([&gamma, &beta])?;
                Ok(ModMlx { gamma, beta })
            })
            .collect()
    };
    let m_mods = (conv_mods(&mods.0)?, conv_mods(&mods.1)?);
    m.forward_seg(x_candle, &m_mods, h_out, w_out, dev)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::upscaler::LatentUpscaler;

    fn pseudo(i: usize, seed: usize) -> f32 {
        let mut x = (i as u64)
            .wrapping_mul(6364136223846793005)
            .wrapping_add((seed as u64).wrapping_mul(1442695040888963407) ^ 0x9e3779b97f4a7c15);
        x ^= x >> 30;
        x = x.wrapping_mul(0xbf58476d1ce4e5b9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94d049bb133111eb);
        x ^= x >> 31;
        ((x >> 40) as f32 / (1u64 << 23) as f32) - 1.0
    }

    fn make_conv3(co: usize, ci: usize, kt: usize, k: usize, seed: usize, dt: DType, dev: &Device) -> Result<Conv3> {
        let taps = (0..kt)
            .map(|t| {
                Tensor::from_vec(
                    (0..co * ci * k * k).map(|i| pseudo(i, seed + t * 17) * 0.15).collect::<Vec<_>>(),
                    (co, ci, k, k),
                    dev,
                )?
                .to_dtype(dt)
                .map_err(anyhow::Error::from)
            })
            .collect::<Result<Vec<_>>>()?;
        let bias = Tensor::from_vec(
            (0..co).map(|i| pseudo(i, seed + 99) * 0.05).collect::<Vec<_>>(),
            (1, co, 1, 1),
            dev,
        )?
        .to_dtype(dt)?;
        Ok(Conv3 { taps, bias, pad: k / 2 })
    }

    fn make_norm(c: usize, seed: usize, dev: &Device) -> Result<Norm> {
        Ok(Norm {
            w: Tensor::from_vec((0..c).map(|i| 0.9 + (i % 5) as f32 * 0.04).collect::<Vec<_>>(), c, dev)?,
            b: Tensor::from_vec((0..c).map(|i| pseudo(i, seed) * 0.03).collect::<Vec<_>>(), c, dev)?,
        })
    }

    fn make_blocks(c: usize, seed: usize, dt: DType, dev: &Device) -> Result<(Vec<Block>, Vec<Mod>)> {
        let dw_w = Tensor::from_vec(
            (0..c * 3).map(|i| pseudo(i, seed + 5) * 0.25).collect::<Vec<_>>(),
            (c, 3),
            dev,
        )?;
        let dw_b = Tensor::from_vec((0..c).map(|i| pseudo(i, seed + 6) * 0.02).collect::<Vec<_>>(), c, dev)?;
        let pw_w = Tensor::from_vec(
            (0..c * c).map(|i| pseudo(i, seed + 7) * 0.15).collect::<Vec<_>>(),
            (1, c, c),
            dev,
        )?
        .to_dtype(dt)?;
        let pw_b = Tensor::from_vec((0..c).map(|i| pseudo(i, seed + 8) * 0.02).collect::<Vec<_>>(), (1, c, 1), dev)?
            .to_dtype(dt)?;
        let blocks = vec![
            Block::Res {
                n1: make_norm(c, seed + 1, dev)?,
                c1: make_conv3(c, c, 3, 3, seed + 2, dt, dev)?,
                emb: Lin { w: Tensor::zeros((2 * c, 4), DType::F32, dev)?, b: Tensor::zeros(2 * c, DType::F32, dev)? },
                n2: make_norm(c, seed + 3, dev)?,
                c2: make_conv3(c, c, 3, 3, seed + 4, dt, dev)?,
            },
            Block::Temporal {
                norm: make_norm(c, seed + 9, dev)?,
                dw_w,
                dw_b,
                pw_w,
                pw_b,
            },
        ];
        let mods = vec![Mod {
            gamma: Tensor::from_vec((0..c).map(|i| 0.95 + (i % 4) as f32 * 0.03).collect::<Vec<_>>(), c, dev)?,
            beta: Tensor::from_vec((0..c).map(|i| pseudo(i, seed + 10) * 0.04).collect::<Vec<_>>(), c, dev)?,
        }];
        Ok((blocks, mods))
    }

    fn cos_and_rel(a: &[f32], b: &[f32]) -> (f64, f64) {
        let (mut dot, mut na, mut nb, mut diff2, mut ref2) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for (&xv, &yv) in a.iter().zip(b.iter()) {
            let (xf, yf) = (xv as f64, yv as f64);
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

    #[test]
    fn mlx_upscaler_seg_matches_candle_reference() -> Result<()> {
        let dev = crate::backend::new_device(0)?;
        let (t, c, h, w) = (4usize, 32usize, 6usize, 8usize);
        let (h_out, w_out) = (9usize, 12usize);

        for dt in [DType::F32, DType::F16] {
            let (in_blocks, in_mods) = make_blocks(c, 100, dt, &dev)?;
            let (out_blocks, out_mods) = make_blocks(c, 200, dt, &dev)?;
            let candle = UpscalerCandle {
                conv_in: make_conv3(c, 24, 3, 3, 10, dt, &dev)?,
                embed: (
                    Lin { w: Tensor::zeros((4, 1), DType::F32, &dev)?, b: Tensor::zeros(4, DType::F32, &dev)? },
                    Lin { w: Tensor::zeros((4, 4), DType::F32, &dev)?, b: Tensor::zeros(4, DType::F32, &dev)? },
                ),
                in_blocks,
                out_blocks,
                norm_out: make_norm(c, 300, &dev)?,
                conv_out: make_conv3(24, c, 3, 3, 310, dt, &dev)?,
            };
            let up = LatentUpscaler {
                candle: Some(candle),
                mlx: None,
                dev: dev.clone(),
                dtype: dt,
                temporal_kernel: 3,
            };
            let x = Tensor::from_vec(
                (0..t * 24 * h * w).map(|i| pseudo(i, 55) * 0.6).collect::<Vec<_>>(),
                (t, 24, h, w),
                &dev,
            )?
            .to_dtype(dt)?;
            let mods = (in_mods, out_mods);
            let y_ref = up.forward_seg_candle(&x, &mods, h_out, w_out)?;
            let y_mlx = forward_seg_mlx(up.candle.as_ref().unwrap(), &x, &mods, h_out, w_out, &dev)?;

            let a = y_mlx.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            let b = y_ref.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            let (cos, rel) = cos_and_rel(&a, &b);
            assert!(cos >= 0.9999 && rel < 8e-3, "upscaler {:?} cos={cos} rel={rel}", dt);
        }
        Ok(())
    }

    #[test]
    fn mlx_upscaler_loads_precached_safetensors_and_matches_candle() -> Result<()> {
        let dev = crate::backend::new_device(0)?;
        let (t, c, h, w) = (4usize, 32usize, 6usize, 8usize);
        let (h_out, w_out) = (9usize, 12usize);
        let dt = DType::F16;

        let mut map = std::collections::HashMap::new();
        let insert_conv3 = |map: &mut std::collections::HashMap<String, Tensor>, p: &str, co: usize, ci: usize, kt: usize, k: usize, seed: usize| -> Result<()> {
            let weight = Tensor::from_vec(
                (0..co * ci * kt * k * k).map(|i| pseudo(i, seed) * 0.12).collect::<Vec<_>>(),
                (co, ci, kt, k, k),
                &Device::Cpu,
            )?.to_dtype(dt)?;
            let bias = Tensor::from_vec(
                (0..co).map(|i| pseudo(i, seed + 99) * 0.04).collect::<Vec<_>>(),
                co,
                &Device::Cpu,
            )?.to_dtype(dt)?;
            map.insert(format!("{p}.weight"), weight);
            map.insert(format!("{p}.bias"), bias);
            Ok(())
        };
        let insert_norm = |map: &mut std::collections::HashMap<String, Tensor>, p: &str, seed: usize| -> Result<()> {
            let wv = Tensor::from_vec((0..c).map(|i| 0.9 + (i % 5) as f32 * 0.04).collect::<Vec<_>>(), c, &Device::Cpu)?;
            let bv = Tensor::from_vec((0..c).map(|i| pseudo(i, seed) * 0.03).collect::<Vec<_>>(), c, &Device::Cpu)?;
            map.insert(format!("{p}.weight"), wv);
            map.insert(format!("{p}.bias"), bv);
            Ok(())
        };
        let insert_lin = |map: &mut std::collections::HashMap<String, Tensor>, p: &str, out_f: usize, in_f: usize, seed: usize| -> Result<()> {
            let wv = Tensor::from_vec((0..out_f * in_f).map(|i| pseudo(i, seed) * 0.1).collect::<Vec<_>>(), (out_f, in_f), &Device::Cpu)?;
            let bv = Tensor::from_vec((0..out_f).map(|i| pseudo(i, seed + 1) * 0.02).collect::<Vec<_>>(), out_f, &Device::Cpu)?;
            map.insert(format!("{p}.weight"), wv);
            map.insert(format!("{p}.bias"), bv);
            Ok(())
        };

        insert_conv3(&mut map, "conv_in", c, 24, 3, 3, 10)?;
        insert_lin(&mut map, "embed.0", 4, 1, 11)?;
        insert_lin(&mut map, "embed.2", 4, 4, 12)?;
        for prefix in ["in_blocks", "out_blocks"] {
            let base_seed = if prefix == "in_blocks" { 100 } else { 200 };
            let r_p = format!("{prefix}.0");
            insert_norm(&mut map, &format!("{r_p}.in_layers.0"), base_seed + 1)?;
            insert_conv3(&mut map, &format!("{r_p}.in_layers.2"), c, c, 3, 3, base_seed + 2)?;
            insert_lin(&mut map, &format!("{r_p}.emb_layers.1"), 2 * c, 4, base_seed + 3)?;
            insert_norm(&mut map, &format!("{r_p}.out_norm"), base_seed + 4)?;
            insert_conv3(&mut map, &format!("{r_p}.out_layers.2"), c, c, 3, 3, base_seed + 5)?;

            let t_p = format!("{prefix}.1");
            insert_norm(&mut map, &format!("{t_p}.norm"), base_seed + 6)?;
            map.insert(
                format!("{t_p}.dwconv.weight"),
                Tensor::from_vec((0..c * 3).map(|i| pseudo(i, base_seed + 7) * 0.2).collect::<Vec<_>>(), (c, 1, 3, 1, 1), &Device::Cpu)?,
            );
            map.insert(
                format!("{t_p}.dwconv.bias"),
                Tensor::from_vec((0..c).map(|i| pseudo(i, base_seed + 8) * 0.02).collect::<Vec<_>>(), c, &Device::Cpu)?,
            );
            map.insert(
                format!("{t_p}.pwconv.weight"),
                Tensor::from_vec((0..c * c).map(|i| pseudo(i, base_seed + 9) * 0.12).collect::<Vec<_>>(), (c, c, 1, 1, 1), &Device::Cpu)?.to_dtype(dt)?,
            );
            map.insert(
                format!("{t_p}.pwconv.bias"),
                Tensor::from_vec((0..c).map(|i| pseudo(i, base_seed + 10) * 0.02).collect::<Vec<_>>(), c, &Device::Cpu)?.to_dtype(dt)?,
            );
        }
        insert_norm(&mut map, "norm_out", 300)?;
        insert_conv3(&mut map, "conv_out", 24, c, 3, 3, 310)?;

        let dir = std::env::temp_dir().join(format!("h3_upscaler_mlx_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;
        let st_path = dir.join("upscaler.safetensors");
        candle_core::safetensors::save(&map, &st_path)?;

        let up_mlx = LatentUpscaler::load_as(&st_path, &dev, dt)?;
        assert!(up_mlx.mlx.is_some() && up_mlx.candle.is_none());

        let up_cpu = LatentUpscaler::load_as(&st_path, &Device::Cpu, DType::F32)?;
        assert!(up_cpu.candle.is_some());

        let z = Tensor::from_vec(
            (0..t * 24 * h * w).map(|i| pseudo(i, 77) * 0.5).collect::<Vec<_>>(),
            (1, 24, t, h, w),
            &Device::Cpu,
        )?;
        let y_ref = up_cpu.upscale(&z, h_out, w_out, Some(1.5))?.flatten_all()?.to_vec1::<f32>()?;
        let y_mlx = up_mlx
            .upscale(&z, h_out, w_out, Some(1.5))?
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let (cos, rel) = cos_and_rel(&y_mlx, &y_ref);
        assert!(cos >= 0.9999 && rel < 8e-3, "precached upscaler cos={cos} rel={rel}");

        let x_stage = Tensor::from_vec(
            (0..t * 24 * h * w).map(|i| pseudo(i, 88) * 0.5).collect::<Vec<_>>(),
            (t, 24, h, w),
            &dev,
        )?;
        let st_mlx = up_mlx.stages(&x_stage, 1.5, h_out, w_out)?;
        let st_ref = up_cpu.stages(&x_stage.to_device(&Device::Cpu)?, 1.5, h_out, w_out)?;
        assert_eq!(st_mlx.len(), st_ref.len());
        let (sa, sb) = (
            st_mlx.last().unwrap().1.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?,
            st_ref.last().unwrap().1.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?,
        );
        let (scos, srel) = cos_and_rel(&sa, &sb);
        let _ = std::fs::remove_dir_all(&dir);
        assert!(scos >= 0.9999 && srel < 8e-3, "upscaler stages cos={scos} rel={srel}");
        Ok(())
    }
}
