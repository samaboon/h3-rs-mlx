//! Pure MLX BigVGAN Audio VAE decoder on Apple Silicon.
//!
//! Pre-caches transposed weights directly from safetensors into MLX Metal arrays (zero Candle
//! duplication) and executes Snake/Activation1d as two `groups=1` conv1d passes over `[N*C, L, 1]`
//! without any CPU index allocations or `take_axis` scatter loops.

use std::sync::OnceLock;

use anyhow::Result;
use candle_core::{DType, Device, Tensor};
use mlx_rs::ops::indexing::IndexOp;
use mlx_rs::{Array, Dtype};

use crate::apple;
use crate::vae_audio::{Act, AmpBlock, AudioVae, AudioVaeCandle, Conv1};
use crate::weights::SafeFile;

/// Pure MLX Audio VAE decoder is enabled by default on Metal unless `H3_MLX_AUDIO=0`.
pub(crate) fn use_mlx_audio() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("H3_MLX_AUDIO").map(|v| v != "0").unwrap_or(true))
}

struct Conv1Mlx {
    w: Array,         // [Co, K, Ci] F32
    b: Option<Array>, // [1, 1, Co] F32
    pad: i32,
    dil: i32,
}

struct UpConvMlx {
    w: Array, // [Co, K, Ci] F32
    b: Array, // [1, 1, Co] F32
    stride: i32,
    pad: i32,
}

struct ActMlx {
    w_up: Array,      // [2, 7, 1] F32
    w_down: Array,    // [1, 12, 1] F32
    alpha_exp: Array, // [1, C, 1] F32
    beta_exp: Array,  // [1, C, 1] F32
}

struct AmpBlockMlx {
    convs1: Vec<Conv1Mlx>,
    convs2: Vec<Conv1Mlx>,
    acts: Vec<ActMlx>,
}

pub(crate) struct AudioVaeMlx {
    mean: Array, // [1, C, 1] F32
    std: Array,  // [1, C, 1] F32
    dec_in: Conv1Mlx,
    conv_pre: Conv1Mlx,
    ups: Vec<UpConvMlx>,
    res: Vec<AmpBlockMlx>,
    act_post: ActMlx,
    conv_post: Conv1Mlx,
}

fn load_f32_mlx(f: &SafeFile, name: &str) -> Result<Array> {
    let info = f.info(name)?;
    let arr = apple::array_from_safetensors_bytes(f.bytes(name)?, &info.dtype, &info.shape)?;
    f.evict(name);
    let arr = if arr.dtype() != Dtype::Float32 {
        arr.as_dtype(Dtype::Float32)?
    } else {
        arr
    };
    arr.eval()?;
    Ok(arr)
}

fn build_act_kernels(up: &[f32], down: &[f32]) -> Result<(Array, Array)> {
    anyhow::ensure!(up.len() == 12 && down.len() == 12, "act1d expects 12-tap filters");
    let w_up_slice: [f32; 14] = [
        2.0 * up[11],
        2.0 * up[9],
        2.0 * up[7],
        2.0 * up[5],
        2.0 * up[3],
        2.0 * up[1],
        0.0,
        0.0,
        2.0 * up[10],
        2.0 * up[8],
        2.0 * up[6],
        2.0 * up[4],
        2.0 * up[2],
        2.0 * up[0],
    ];
    let w_up = Array::from_slice(&w_up_slice, &[2, 7, 1]);
    let w_down = Array::from_slice(down, &[1, 12, 1]);
    mlx_rs::transforms::eval([&w_up, &w_down])?;
    Ok((w_up, w_down))
}

impl Conv1Mlx {
    fn load(f: &SafeFile, p: &str, dil: usize) -> Result<Self> {
        let raw = load_f32_mlx(f, &format!("{p}.weight"))?;
        let k = raw.shape()[2] as usize;
        let w = raw.transpose_axes(&[0, 2, 1])?.contiguous()?;
        let bname = format!("{p}.bias");
        let b = if f.has(&bname) {
            let ba = load_f32_mlx(f, &bname)?;
            let co = ba.shape()[0];
            Some(ba.reshape(&[1, 1, co])?)
        } else {
            None
        };
        w.eval()?;
        if let Some(ba) = &b {
            ba.eval()?;
        }
        Ok(Self {
            w,
            b,
            pad: ((k * dil - dil) / 2) as i32,
            dil: dil as i32,
        })
    }

    fn from_candle(c: &Conv1) -> Result<Self> {
        let w = apple::array(&c.w)?
            .as_dtype(Dtype::Float32)?
            .transpose_axes(&[0, 2, 1])?
            .contiguous()?;
        w.eval()?;
        let b = match &c.b {
            Some(b) => {
                let co = b.dim(0)? as i32;
                let ba = apple::array(b)?.as_dtype(Dtype::Float32)?.reshape(&[1, 1, co])?;
                ba.eval()?;
                Some(ba)
            }
            None => None,
        };
        Ok(Self {
            w,
            b,
            pad: c.pad as i32,
            dil: c.dil as i32,
        })
    }

    fn forward_nlc(&self, x_nlc: &Array) -> Result<Array> {
        let mut y = mlx_rs::ops::conv1d(x_nlc, &self.w, 1, self.pad, self.dil, 1)?;
        if let Some(b) = &self.b {
            y = y.add(b)?;
        }
        Ok(y)
    }
}

impl UpConvMlx {
    fn load(f: &SafeFile, p: &str, stride: usize, k: usize) -> Result<Self> {
        let w = load_f32_mlx(f, &format!("{p}.weight"))?
            .transpose_axes(&[1, 2, 0])?
            .contiguous()?;
        let ba = load_f32_mlx(f, &format!("{p}.bias"))?;
        let co = ba.shape()[0];
        let b = ba.reshape(&[1, 1, co])?;
        mlx_rs::transforms::eval([&w, &b])?;
        Ok(Self {
            w,
            b,
            stride: stride as i32,
            pad: ((k - stride) / 2) as i32,
        })
    }

    fn from_candle(w_candle: &Tensor, b_candle: &Tensor, stride: usize, pad: usize) -> Result<Self> {
        let w = apple::array(w_candle)?
            .as_dtype(Dtype::Float32)?
            .transpose_axes(&[1, 2, 0])?
            .contiguous()?;
        let co = b_candle.dim(0)? as i32;
        let b = apple::array(b_candle)?
            .as_dtype(Dtype::Float32)?
            .reshape(&[1, 1, co])?;
        mlx_rs::transforms::eval([&w, &b])?;
        Ok(Self {
            w,
            b,
            stride: stride as i32,
            pad: pad as i32,
        })
    }

    fn forward_nlc(&self, x_nlc: &Array) -> Result<Array> {
        let y = mlx_rs::ops::conv_transpose1d(x_nlc, &self.w, self.stride, self.pad, 1, 0, 1)?;
        Ok(y.add(&self.b)?)
    }
}

impl ActMlx {
    fn from_arrays(up: &Array, down: &Array, alpha: &Array, beta: &Array) -> Result<Self> {
        up.eval()?;
        down.eval()?;
        let up_v = up.try_as_slice::<f32>()?;
        let down_v = down.try_as_slice::<f32>()?;
        let (w_up, w_down) = build_act_kernels(up_v, down_v)?;
        let c = alpha.size() as i32;
        let alpha_exp = alpha.exp()?.reshape(&[1, c, 1])?;
        let beta_exp = beta.exp()?.add(Array::from(1e-9f32))?.reshape(&[1, c, 1])?;
        mlx_rs::transforms::eval([&alpha_exp, &beta_exp])?;
        Ok(Self {
            w_up,
            w_down,
            alpha_exp,
            beta_exp,
        })
    }

    fn load(f: &SafeFile, p: &str) -> Result<Self> {
        let up = load_f32_mlx(f, &format!("{p}.upsample.filter"))?;
        let down = load_f32_mlx(f, &format!("{p}.downsample.lowpass.filter"))?;
        let alpha = load_f32_mlx(f, &format!("{p}.act.alpha"))?;
        let beta = load_f32_mlx(f, &format!("{p}.act.beta"))?;
        Self::from_arrays(&up, &down, &alpha, &beta)
    }

    fn from_candle(act: &Act) -> Result<Self> {
        let up = apple::array(&act.up)?.as_dtype(Dtype::Float32)?.reshape(&[-1])?;
        let down = apple::array(&act.down)?.as_dtype(Dtype::Float32)?.reshape(&[-1])?;
        let alpha = apple::array(&act.alpha)?.as_dtype(Dtype::Float32)?;
        let beta = apple::array(&act.beta)?.as_dtype(Dtype::Float32)?;
        Self::from_arrays(&up, &down, &alpha, &beta)
    }
}

fn replicate_pad_last_axis(x_ncl: &Array, left: i32, right: i32) -> Result<Array> {
    let sh = x_ncl.shape();
    let (n, c, l) = (sh[0], sh[1], sh[2]);
    let first = mlx_rs::ops::broadcast_to(x_ncl.index((.., .., 0..1)), &[n, c, left])?;
    let last = mlx_rs::ops::broadcast_to(x_ncl.index((.., .., (l - 1)..l)), &[n, c, right])?;
    Ok(mlx_rs::ops::concatenate(&[&first, x_ncl, &last], 2)?)
}

fn act1d_nlc_mlx(x_nlc: &Array, act: &ActMlx) -> Result<Array> {
    let sh = x_nlc.shape();
    let (n, l, c) = (sh[0], sh[1], sh[2]);
    let x_nc = x_nlc.transpose_axes(&[0, 2, 1])?; // [N, C, L]
    let x_pad = replicate_pad_last_axis(&x_nc, 3, 3)?.reshape(&[n * c, l + 6, 1])?;
    let u2 = mlx_rs::ops::conv1d(&x_pad, &act.w_up, 1, 0, 1, 1)?; // [N*C, L, 2]
    let u = u2.reshape(&[n, c, 2 * l])?;

    let sin_sq = u.multiply(&act.alpha_exp)?.sin()?.square()?;
    let a = u.add(&sin_sq.divide(&act.beta_exp)?)?;

    let a_pad = replicate_pad_last_axis(&a, 5, 5)?.reshape(&[n * c, 2 * l + 10, 1])?;
    let y = mlx_rs::ops::conv1d(&a_pad, &act.w_down, 2, 0, 1, 1)?; // [N*C, L, 1]
    Ok(y.reshape(&[n, c, l])?.transpose_axes(&[0, 2, 1])?)
}

impl AudioVaeMlx {
    pub(crate) fn load(f: &SafeFile) -> Result<Self> {
        let rates = [5usize, 5, 2, 2, 2, 2, 2];
        let kernels_ = [9usize, 9, 4, 4, 4, 4, 4];
        Self::load_with_config(f, &rates, &kernels_, 32)
    }

    pub(crate) fn load_with_config(
        f: &SafeFile,
        rates: &[usize],
        kernels_: &[usize],
        latent_ch: i32,
    ) -> Result<Self> {
        let mean = load_f32_mlx(f, "latents_mean")?.reshape(&[1, latent_ch, 1])?;
        let std = load_f32_mlx(f, "latents_std")?.reshape(&[1, latent_ch, 1])?;
        let dec_in = Conv1Mlx::load(f, "dec_in_proj", 1)?;
        let conv_pre = Conv1Mlx::load(f, "decoder.conv_pre", 1)?;
        let mut ups = Vec::with_capacity(rates.len());
        for (i, (&u, &k)) in rates.iter().zip(kernels_).enumerate() {
            ups.push(UpConvMlx::load(f, &format!("decoder.ups.{i}.0"), u, k)?);
        }
        let mut res = Vec::with_capacity(rates.len() * 3);
        for i in 0..rates.len() * 3 {
            let p = format!("decoder.resblocks.{i}");
            let mut convs1 = Vec::with_capacity(3);
            let mut convs2 = Vec::with_capacity(3);
            let mut acts = Vec::with_capacity(6);
            for (j, d) in [1usize, 3, 5].into_iter().enumerate() {
                convs1.push(Conv1Mlx::load(f, &format!("{p}.convs1.{j}"), d)?);
                convs2.push(Conv1Mlx::load(f, &format!("{p}.convs2.{j}"), 1)?);
            }
            for j in 0..6 {
                acts.push(ActMlx::load(f, &format!("{p}.activations.{j}"))?);
            }
            res.push(AmpBlockMlx { convs1, convs2, acts });
        }
        let act_post = ActMlx::load(f, "decoder.activation_post")?;
        let conv_post = Conv1Mlx::load(f, "decoder.conv_post", 1)?;
        Ok(Self {
            mean,
            std,
            dec_in,
            conv_pre,
            ups,
            res,
            act_post,
            conv_post,
        })
    }

    fn from_candle(c: &AudioVaeCandle) -> Result<Self> {
        let convert_block = |blk: &AmpBlock| -> Result<AmpBlockMlx> {
            Ok(AmpBlockMlx {
                convs1: blk.convs1.iter().map(Conv1Mlx::from_candle).collect::<Result<_>>()?,
                convs2: blk.convs2.iter().map(Conv1Mlx::from_candle).collect::<Result<_>>()?,
                acts: blk.acts.iter().map(ActMlx::from_candle).collect::<Result<_>>()?,
            })
        };
        Ok(Self {
            mean: apple::array(&c.mean)?.as_dtype(Dtype::Float32)?,
            std: apple::array(&c.std)?.as_dtype(Dtype::Float32)?,
            dec_in: Conv1Mlx::from_candle(&c.dec_in)?,
            conv_pre: Conv1Mlx::from_candle(&c.conv_pre)?,
            ups: c
                .ups
                .iter()
                .map(|(w, b, stride, pad)| UpConvMlx::from_candle(w, b, *stride, *pad))
                .collect::<Result<_>>()?,
            res: c.res.iter().map(convert_block).collect::<Result<_>>()?,
            act_post: ActMlx::from_candle(&c.act_post)?,
            conv_post: Conv1Mlx::from_candle(&c.conv_post)?,
        })
    }
}

pub(crate) fn decode_audio_cached_mlx(m: &AudioVaeMlx, z_candle: &Tensor) -> Result<Tensor> {
    let (_, c, s, t) = z_candle.dims4()?;
    let z = apple::array(&z_candle.to_dtype(DType::F32)?)?
        .transpose_axes(&[0, 2, 1, 3])?
        .reshape(&[s as i32, c as i32, t as i32])?;
    let z = z.multiply(&m.std)?.add(&m.mean)?; // [s, C, t]
    let z_nlc = z.transpose_axes(&[0, 2, 1])?.contiguous()?; // [s, t, C]

    let mut x = m.conv_pre.forward_nlc(&m.dec_in.forward_nlc(&z_nlc)?)?;
    x.eval()?;

    for (i, up) in m.ups.iter().enumerate() {
        x = up.forward_nlc(&x)?;
        let mut acc: Option<Array> = None;
        for j in 0..3 {
            let blk = &m.res[i * 3 + j];
            let mut h = x.clone();
            for k in 0..3 {
                let xt = act1d_nlc_mlx(&h, &blk.acts[2 * k])?;
                let xt = blk.convs1[k].forward_nlc(&xt)?;
                let xt = act1d_nlc_mlx(&xt, &blk.acts[2 * k + 1])?;
                let xt = blk.convs2[k].forward_nlc(&xt)?;
                h = xt.add(&h)?;
            }
            acc = Some(match acc {
                None => h,
                Some(prev) => prev.add(&h)?,
            });
        }
        x = acc.unwrap().divide(Array::from(3.0f32))?;
        x.eval()?;
    }

    let x = m.conv_post.forward_nlc(&act1d_nlc_mlx(&x, &m.act_post)?)?;
    let x = mlx_rs::ops::clip(&x, (-1.0f32, 1.0f32))?;
    let x = x.transpose_axes(&[0, 2, 1])?; // [s, 1, L]
    let out_len = x.shape()[2];
    let x = x.reshape(&[s as i32, out_len])?;
    x.eval()?;
    apple::tensor(&x, &Device::Cpu, DType::F32)
}

pub(crate) fn decode_audio_mlx(vae: &AudioVae, z_candle: &Tensor) -> Result<Tensor> {
    if let Some(m) = &vae.mlx {
        return decode_audio_cached_mlx(m, z_candle);
    }
    let c_vae = vae
        .candle
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("AudioVae Candle weights missing"))?;
    let m = AudioVaeMlx::from_candle(c_vae)?;
    decode_audio_cached_mlx(&m, z_candle)
}

// ----------------------------------------------------------------------------------------------
// Pre-cached Pure MLX DAC Waveform AudioEncoder

struct StridedConvMlx {
    w: Array, // [Co, K, Ci] F32
    b: Array, // [1, 1, Co] F32
    stride: i32,
    pad: i32,
    dil: i32,
}

impl StridedConvMlx {
    fn load(f: &SafeFile, p: &str, stride: usize, pad: usize, dil: usize) -> Result<Self> {
        let w = load_f32_mlx(f, &format!("{p}.weight"))?
            .transpose_axes(&[0, 2, 1])?
            .contiguous()?;
        let ba = load_f32_mlx(f, &format!("{p}.bias"))?;
        let co = ba.shape()[0];
        let b = ba.reshape(&[1, 1, co])?;
        mlx_rs::transforms::eval([&w, &b])?;
        Ok(Self {
            w,
            b,
            stride: stride as i32,
            pad: pad as i32,
            dil: dil as i32,
        })
    }

    fn forward_nlc(&self, x_nlc: &Array) -> Result<Array> {
        let y = mlx_rs::ops::conv1d(x_nlc, &self.w, self.stride, self.pad, self.dil, 1)?;
        Ok(y.add(&self.b)?)
    }
}

struct EncPreLinMlx {
    wt: Array, // [in, out] F32
    b: Array,  // [out] F32
}

impl EncPreLinMlx {
    fn load(f: &SafeFile, name: &str) -> Result<Self> {
        let wt = load_f32_mlx(f, &format!("pre_block.{name}.weight"))?
            .transpose_axes(&[1, 0])?
            .contiguous()?;
        let b = load_f32_mlx(f, &format!("pre_block.{name}.bias"))?;
        mlx_rs::transforms::eval([&wt, &b])?;
        Ok(Self { wt, b })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        Ok(x.matmul(&self.wt)?.add(&self.b)?)
    }
}

fn load_alpha_nlc(f: &SafeFile, name: &str) -> Result<Array> {
    let raw = load_f32_mlx(f, name)?;
    let c = raw.size() as i32;
    let a = raw.reshape(&[1, 1, c])?;
    a.eval()?;
    Ok(a)
}

fn snake_raw_nlc(x: &Array, alpha: &Array) -> Result<Array> {
    let s = x.multiply(alpha)?.sin()?.square()?;
    Ok(x.add(&s.divide(&alpha.add(Array::from(1e-9f32))?)?)?)
}

fn load_ln_pair(f: &SafeFile, p: &str) -> Result<(Array, Array)> {
    let w = load_f32_mlx(f, &format!("pre_block.{p}.weight"))?;
    let b = load_f32_mlx(f, &format!("pre_block.{p}.bias"))?;
    mlx_rs::transforms::eval([&w, &b])?;
    Ok((w, b))
}

struct EncResUnitMlx {
    a1: Array,
    c1: StridedConvMlx,
    a2: Array,
    c2: StridedConvMlx,
}

pub(crate) struct AudioEncoderMlx {
    conv0: StridedConvMlx,
    blocks: Vec<(Vec<EncResUnitMlx>, Array, StridedConvMlx)>,
    alpha_out: Array,
    conv_out: StridedConvMlx,
    norm1: (Array, Array),
    norm2: (Array, Array),
    norm3: (Array, Array),
    mlp_norm: (Array, Array),
    qkv_wt: Array,
    qkv_bias: Array,
    attn_proj: EncPreLinMlx,
    proj: EncPreLinMlx,
    mlp_w0: EncPreLinMlx,
    mlp_w1: EncPreLinMlx,
    mlp_w2: EncPreLinMlx,
    mean_proj: StridedConvMlx,
    mean_nlc: Array, // [1, 1, 32]
    std_nlc: Array,  // [1, 1, 32]
}

impl AudioEncoderMlx {
    pub(crate) fn load(f: &SafeFile) -> Result<Self> {
        let strides = [2usize, 4, 4, 5, 5];
        let mut blocks = Vec::with_capacity(strides.len());
        for (i, &s) in strides.iter().enumerate() {
            let p = format!("encoder.block.{}", i + 1);
            let mut rus = Vec::with_capacity(3);
            for (j, d) in [1usize, 3, 9].into_iter().enumerate() {
                let rp = format!("{p}.block.{j}.block");
                rus.push(EncResUnitMlx {
                    a1: load_alpha_nlc(f, &format!("{rp}.0.alpha"))?,
                    c1: StridedConvMlx::load(f, &format!("{rp}.1"), 1, 3 * d, d)?,
                    a2: load_alpha_nlc(f, &format!("{rp}.2.alpha"))?,
                    c2: StridedConvMlx::load(f, &format!("{rp}.3"), 1, 0, 1)?,
                });
            }
            blocks.push((
                rus,
                load_alpha_nlc(f, &format!("{p}.block.3.alpha"))?,
                StridedConvMlx::load(f, &format!("{p}.block.4"), s, s.div_ceil(2), 1)?,
            ));
        }

        let qkv_wt = load_f32_mlx(f, "pre_block.attn.qkv.weight")?
            .transpose_axes(&[1, 0])?
            .contiguous()?;
        let qb = load_f32_mlx(f, "pre_block.attn.q_bias")?;
        let kb = load_f32_mlx(f, "pre_block.attn.zero_k_bias")?;
        let vb = load_f32_mlx(f, "pre_block.attn.v_bias")?;
        let qkv_bias = mlx_rs::ops::concatenate(&[&qb, &kb, &vb], 0)?;
        mlx_rs::transforms::eval([&qkv_wt, &qkv_bias])?;

        let mean_nlc = load_f32_mlx(f, "latents_mean")?.reshape(&[1, 1, 32])?;
        let std_nlc = load_f32_mlx(f, "latents_std")?.reshape(&[1, 1, 32])?;
        mlx_rs::transforms::eval([&mean_nlc, &std_nlc])?;

        Ok(Self {
            conv0: StridedConvMlx::load(f, "encoder.block.0", 1, 3, 1)?,
            blocks,
            alpha_out: load_alpha_nlc(f, "encoder.block.6.alpha")?,
            conv_out: StridedConvMlx::load(f, "encoder.block.7", 1, 1, 1)?,
            norm1: load_ln_pair(f, "norm1")?,
            norm2: load_ln_pair(f, "norm2")?,
            norm3: load_ln_pair(f, "norm3")?,
            mlp_norm: load_ln_pair(f, "mlp.norm")?,
            qkv_wt,
            qkv_bias,
            attn_proj: EncPreLinMlx::load(f, "attn.proj")?,
            proj: EncPreLinMlx::load(f, "proj")?,
            mlp_w0: EncPreLinMlx::load(f, "mlp.w0")?,
            mlp_w1: EncPreLinMlx::load(f, "mlp.w1")?,
            mlp_w2: EncPreLinMlx::load(f, "mlp.w2")?,
            mean_proj: StridedConvMlx::load(f, "mean_proj", 1, 0, 1)?,
            mean_nlc,
            std_nlc,
        })
    }

    pub(crate) fn encode(&self, wave_candle: &Tensor, dev: &Device) -> Result<Tensor> {
        let (s, len) = wave_candle.dims2()?;
        let t = len.div_ceil(800);
        let pad_len = t * 800 - len;
        let w_arr = apple::array(&wave_candle.to_dtype(DType::F32)?)?;
        let w_padded = if pad_len > 0 {
            let z = mlx_rs::ops::zeros::<f32>(&[s as i32, pad_len as i32])?;
            mlx_rs::ops::concatenate(&[&w_arr, &z], 1)?
        } else {
            w_arr
        };
        let mut x = w_padded.reshape(&[s as i32, (t * 800) as i32, 1])?; // [s, L_pad, 1]
        x = self.conv0.forward_nlc(&x)?;
        for (rus, alpha, conv) in &self.blocks {
            for ru in rus {
                let h = ru.c1.forward_nlc(&snake_raw_nlc(&x, &ru.a1)?)?;
                let y = ru.c2.forward_nlc(&snake_raw_nlc(&h, &ru.a2)?)?;
                x = y.add(&x)?;
            }
            x = conv.forward_nlc(&snake_raw_nlc(&x, alpha)?)?;
            x.eval()?;
        }
        let x = self.conv_out.forward_nlc(&snake_raw_nlc(&x, &self.alpha_out)?)?; // [s, T, D]
        x.eval()?;

        let (si, ti, di) = (x.shape()[0], x.shape()[1], x.shape()[2]);
        let heads = 8i32;
        let hd = di / heads;
        let ln = |inp: &Array, pair: &(Array, Array)| -> Result<Array> {
            Ok(mlx_rs::fast::layer_norm(inp, Some(&pair.0), Some(&pair.1), 1e-5)?)
        };

        let h = ln(&x, &self.norm1)?;
        let qkv = h.matmul(&self.qkv_wt)?.add(&self.qkv_bias)?; // [s, T, 3*D]
        let qkv5 = qkv.reshape(&[si, ti, 3, heads, hd])?;
        let qa = qkv5.index((.., .., 0, .., ..)).transpose_axes(&[0, 2, 1, 3])?;
        let ka = qkv5.index((.., .., 1, .., ..)).transpose_axes(&[0, 2, 1, 3])?;
        let va = qkv5.index((.., .., 2, .., ..)).transpose_axes(&[0, 2, 1, 3])?;
        let att = mlx_rs::fast::scaled_dot_product_attention(
            &qa,
            &ka,
            &va,
            1.0 / (hd as f32).sqrt(),
            Some(mlx_rs::fast::ScaledDotProductAttentionMask::Causal),
            None,
        )?; // [s, heads, T, hd]
        let a = att.mean_axis(1, false)?; // [s, T, hd]
        let a = a.reshape(&[si, ti, 32, hd / 32])?.mean_axis(3, false)?; // [s, T, 32]
        let a = self.attn_proj.forward(&a)?;
        let x2 = self.proj.forward(&ln(&x, &self.norm3)?)?.add(&a)?;

        let n = ln(&ln(&x2, &self.norm2)?, &self.mlp_norm)?;
        let g0 = mlx_rs::nn::gelu_approximate(&self.mlp_w0.forward(&n)?)?;
        let g1 = self.mlp_w1.forward(&n)?;
        let m = self.mlp_w2.forward(&g0.multiply(&g1)?)?;
        let x_out = x2.add(&m)?; // [s, T, 32]

        let z = self.mean_proj.forward_nlc(&x_out)?; // [s, T, 32]
        let z = z.subtract(&self.mean_nlc)?.divide(&self.std_nlc)?;
        let z = z
            .transpose_axes(&[0, 2, 1])? // [s, 32, T]
            .reshape(&[1, si, 32, ti])?
            .transpose_axes(&[0, 2, 1, 3])? // [1, 32, s, T]
            .contiguous()?;
        z.eval()?;
        apple::tensor(&z, dev, DType::F32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vae_audio::{AmpBlock, AudioEncoder, AudioVaeCandle};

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

    fn make_conv1(co: usize, ci: usize, k: usize, dil: usize, seed: usize, dev: &Device) -> Result<Conv1> {
        let w = Tensor::from_vec(
            (0..co * ci * k).map(|i| pseudo(i, seed) * 0.25).collect::<Vec<_>>(),
            (co, ci, k),
            dev,
        )?;
        let b = Tensor::from_vec(
            (0..co).map(|i| pseudo(i, seed + 1) * 0.05).collect::<Vec<_>>(),
            co,
            dev,
        )?;
        Ok(Conv1 { w, b: Some(b), pad: (k * dil - dil) / 2, dil })
    }

    fn make_act(c: usize, seed: usize, dev: &Device) -> Result<Act> {
        // normalized smooth 12-tap filter summing near 1
        let f_up: Vec<f32> = (0..12).map(|i| (1.0 - ((i as f32 - 5.5).abs() / 6.0)) * 0.15).collect();
        let f_dn: Vec<f32> = (0..12).map(|i| (1.0 - ((i as f32 - 5.5).abs() / 6.0)) * 0.14).collect();
        Ok(Act {
            up: Tensor::from_vec(f_up, 12, dev)?,
            down: Tensor::from_vec(f_dn, 12, dev)?,
            alpha: Tensor::from_vec((0..c).map(|i| pseudo(i, seed) * 0.2).collect::<Vec<_>>(), (1, c, 1), dev)?,
            beta: Tensor::from_vec((0..c).map(|i| pseudo(i, seed + 1) * 0.2).collect::<Vec<_>>(), (1, c, 1), dev)?,
        })
    }

    #[test]
    fn mlx_audio_vae_matches_candle_reference() -> Result<()> {
        let dev = crate::backend::new_device(0)?;
        let ch0 = 16usize;
        let rates = [5usize, 2];
        let ks = [9usize, 4];
        let mut ups = vec![];
        let mut res = vec![];
        let mut cur = ch0;
        for (idx, (&u, &k)) in rates.iter().zip(&ks).enumerate() {
            let next = cur / 2;
            let w = Tensor::from_vec(
                (0..cur * next * k).map(|i| pseudo(i, 10 + idx) * 0.2).collect::<Vec<_>>(),
                (cur, next, k),
                &dev,
            )?;
            let b = Tensor::from_vec(
                (0..next).map(|i| pseudo(i, 20 + idx) * 0.05).collect::<Vec<_>>(),
                next,
                &dev,
            )?;
            ups.push((w, b, u, (k - u) / 2));
            for j in 0..3 {
                let mut convs1 = vec![];
                let mut convs2 = vec![];
                let mut acts = vec![];
                for (ki, d) in [1usize, 3, 5].into_iter().enumerate() {
                    convs1.push(make_conv1(next, next, 3, d, 100 + idx * 30 + j * 10 + ki, &dev)?);
                    convs2.push(make_conv1(next, next, 3, 1, 200 + idx * 30 + j * 10 + ki, &dev)?);
                }
                for a in 0..6 {
                    acts.push(make_act(next, 300 + idx * 30 + j * 10 + a, &dev)?);
                }
                res.push(AmpBlock { convs1, convs2, acts });
            }
            cur = next;
        }
        let vae = AudioVae {
            dev: dev.clone(),
            candle: Some(AudioVaeCandle {
                mean: Tensor::from_vec((0..8).map(|i| pseudo(i, 1) * 0.1).collect::<Vec<_>>(), (1, 8, 1), &dev)?,
                std: Tensor::from_vec((0..8).map(|_| 1.0f32).collect::<Vec<_>>(), (1, 8, 1), &dev)?,
                dec_in: make_conv1(8, 8, 1, 1, 2, &dev)?,
                conv_pre: make_conv1(ch0, 8, 3, 1, 3, &dev)?,
                ups,
                res,
                act_post: make_act(cur, 400, &dev)?,
                conv_post: make_conv1(1, cur, 3, 1, 4, &dev)?,
            }),
            mlx: None,
            sample_rate: 32000,
        };
        let z = Tensor::from_vec(
            (0..8 * 2 * 4).map(|i| pseudo(i, 99) * 0.6).collect::<Vec<_>>(),
            (1, 8, 2, 4),
            &dev,
        )?;
        let y_ref = vae.decode_candle(&z)?.flatten_all()?.to_vec1::<f32>()?;
        let y_mlx = vae.decode(&z)?.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(y_ref.len(), y_mlx.len());

        let (mut dot, mut nm, mut nr, mut max_abs) = (0.0f64, 0.0f64, 0.0f64, 0.0f32);
        for (&a, &b) in y_mlx.iter().zip(y_ref.iter()) {
            let (af, bf) = (a as f64, b as f64);
            dot += af * bf;
            nm += af * af;
            nr += bf * bf;
            max_abs = max_abs.max((a - b).abs());
        }
        let cos = dot / (nm.sqrt() * nr.sqrt()).max(1e-12);
        assert!(cos >= 0.9999 && max_abs < 1e-3, "audio vae cos={cos} max_abs={max_abs}");
        Ok(())
    }

    #[test]
    fn mlx_audio_vae_loads_precached_safetensors_and_matches_candle() -> Result<()> {
        let dev = crate::backend::new_device(0)?;
        let rates = [5usize, 5, 2, 2, 2, 2, 2];
        let ks = [9usize, 9, 4, 4, 4, 4, 4];
        let mut map = std::collections::HashMap::new();
        let insert_conv1 = |map: &mut std::collections::HashMap<String, Tensor>, p: &str, c: &Conv1| -> Result<()> {
            map.insert(format!("{p}.weight"), c.w.clone());
            if let Some(b) = &c.b {
                map.insert(format!("{p}.bias"), b.clone());
            }
            Ok(())
        };
        let insert_act = |map: &mut std::collections::HashMap<String, Tensor>, p: &str, a: &Act| {
            map.insert(format!("{p}.upsample.filter"), a.up.clone());
            map.insert(format!("{p}.downsample.lowpass.filter"), a.down.clone());
            map.insert(format!("{p}.act.alpha"), a.alpha.clone());
            map.insert(format!("{p}.act.beta"), a.beta.clone());
        };

        let mut cur = 8usize;
        let mean = Tensor::from_vec((0..32).map(|i| pseudo(i, 1) * 0.1).collect::<Vec<_>>(), 32, &Device::Cpu)?;
        let std = Tensor::from_vec(vec![1.0f32; 32], 32, &Device::Cpu)?;
        map.insert("latents_mean".to_string(), mean);
        map.insert("latents_std".to_string(), std);
        insert_conv1(&mut map, "dec_in_proj", &make_conv1(32, 32, 1, 1, 2, &Device::Cpu)?)?;
        insert_conv1(&mut map, "decoder.conv_pre", &make_conv1(cur, 32, 3, 1, 3, &Device::Cpu)?)?;

        for (i, (&_u, &k)) in rates.iter().zip(&ks).enumerate() {
            let next = (cur / 2).max(2);
            let w = Tensor::from_vec(
                (0..cur * next * k).map(|idx| pseudo(idx, 10 + i) * 0.15).collect::<Vec<_>>(),
                (cur, next, k),
                &Device::Cpu,
            )?;
            let b = Tensor::from_vec(
                (0..next).map(|idx| pseudo(idx, 20 + i) * 0.04).collect::<Vec<_>>(),
                next,
                &Device::Cpu,
            )?;
            map.insert(format!("decoder.ups.{i}.0.weight"), w);
            map.insert(format!("decoder.ups.{i}.0.bias"), b);
            for j in 0..3 {
                let p = format!("decoder.resblocks.{}", i * 3 + j);
                for (ki, d) in [1usize, 3, 5].into_iter().enumerate() {
                    insert_conv1(&mut map, &format!("{p}.convs1.{ki}"), &make_conv1(next, next, 3, d, 100 + i * 30 + j * 10 + ki, &Device::Cpu)?)?;
                    insert_conv1(&mut map, &format!("{p}.convs2.{ki}"), &make_conv1(next, next, 3, 1, 200 + i * 30 + j * 10 + ki, &Device::Cpu)?)?;
                }
                for a in 0..6 {
                    insert_act(&mut map, &format!("{p}.activations.{a}"), &make_act(next, 300 + i * 30 + j * 10 + a, &Device::Cpu)?);
                }
            }
            cur = next;
        }
        insert_act(&mut map, "decoder.activation_post", &make_act(cur, 900, &Device::Cpu)?);
        insert_conv1(&mut map, "decoder.conv_post", &make_conv1(1, cur, 3, 1, 901, &Device::Cpu)?)?;

        let dir = std::env::temp_dir().join(format!("h3_audio_mlx_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;
        let st_path = dir.join("audio_vae.safetensors");
        candle_core::safetensors::save(&map, &st_path)?;

        let vae_mlx = AudioVae::load(st_path.to_str().unwrap(), &dev)?;
        assert!(vae_mlx.mlx.is_some() && vae_mlx.candle.is_none());

        let sf = SafeFile::open(&st_path)?;
        let vae_ref = AudioVae {
            dev: dev.clone(),
            candle: Some(AudioVaeCandle::load(&sf, &dev)?),
            mlx: None,
            sample_rate: 32000,
        };

        let z = Tensor::from_vec(
            (0..32 * 2 * 2).map(|i| pseudo(i, 77) * 0.5).collect::<Vec<_>>(),
            (1, 32, 2, 2),
            &dev,
        )?;
        let y_ref = vae_ref.decode_candle(&z)?.flatten_all()?.to_vec1::<f32>()?;
        let y_mlx = vae_mlx.decode(&z)?.flatten_all()?.to_vec1::<f32>()?;
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(y_ref.len(), y_mlx.len());

        let (mut dot, mut nm, mut nr, mut max_abs) = (0.0f64, 0.0f64, 0.0f64, 0.0f32);
        for (&a, &b) in y_mlx.iter().zip(y_ref.iter()) {
            let (af, bf) = (a as f64, b as f64);
            dot += af * bf;
            nm += af * af;
            nr += bf * bf;
            max_abs = max_abs.max((a - b).abs());
        }
        let cos = dot / (nm.sqrt() * nr.sqrt()).max(1e-12);
        assert!(cos >= 0.9999 && max_abs < 1e-3, "precached audio vae cos={cos} max_abs={max_abs}");
        Ok(())
    }

    #[test]
    fn mlx_audio_encoder_loads_precached_safetensors_and_matches_candle() -> Result<()> {
        let dev = crate::backend::new_device(0)?;
        let mut map = std::collections::HashMap::new();
        let insert_conv = |map: &mut std::collections::HashMap<String, Tensor>, p: &str, co: usize, ci: usize, k: usize, seed: usize| -> Result<()> {
            let w = Tensor::from_vec(
                (0..co * ci * k).map(|i| pseudo(i, seed) * 0.15).collect::<Vec<_>>(),
                (co, ci, k),
                &Device::Cpu,
            )?;
            let b = Tensor::from_vec(
                (0..co).map(|i| pseudo(i, seed + 1) * 0.03).collect::<Vec<_>>(),
                co,
                &Device::Cpu,
            )?;
            map.insert(format!("{p}.weight"), w);
            map.insert(format!("{p}.bias"), b);
            Ok(())
        };
        let insert_alpha = |map: &mut std::collections::HashMap<String, Tensor>, p: &str, c: usize, seed: usize| -> Result<()> {
            let a = Tensor::from_vec(
                (0..c).map(|i| 0.5 + pseudo(i, seed) * 0.1).collect::<Vec<_>>(),
                (1, c, 1),
                &Device::Cpu,
            )?;
            map.insert(p.to_string(), a);
            Ok(())
        };
        let insert_ln = |map: &mut std::collections::HashMap<String, Tensor>, p: &str, c: usize, seed: usize| -> Result<()> {
            map.insert(
                format!("{p}.weight"),
                Tensor::from_vec((0..c).map(|i| 0.9 + (i % 5) as f32 * 0.03).collect::<Vec<_>>(), c, &Device::Cpu)?,
            );
            map.insert(
                format!("{p}.bias"),
                Tensor::from_vec((0..c).map(|i| pseudo(i, seed) * 0.03).collect::<Vec<_>>(), c, &Device::Cpu)?,
            );
            Ok(())
        };
        let insert_lin = |map: &mut std::collections::HashMap<String, Tensor>, p: &str, out_f: usize, in_f: usize, seed: usize| -> Result<()> {
            map.insert(
                format!("{p}.weight"),
                Tensor::from_vec((0..out_f * in_f).map(|i| pseudo(i, seed) * 0.1).collect::<Vec<_>>(), (out_f, in_f), &Device::Cpu)?,
            );
            map.insert(
                format!("{p}.bias"),
                Tensor::from_vec((0..out_f).map(|i| pseudo(i, seed + 1) * 0.02).collect::<Vec<_>>(), out_f, &Device::Cpu)?,
            );
            Ok(())
        };

        let mut cur = 4usize;
        insert_conv(&mut map, "encoder.block.0", cur, 1, 7, 1)?;
        let strides = [2usize, 4, 4, 5, 5];
        for (i, &s) in strides.iter().enumerate() {
            let p = format!("encoder.block.{}", i + 1);
            for j in 0..3usize {
                let rp = format!("{p}.block.{j}.block");
                insert_alpha(&mut map, &format!("{rp}.0.alpha"), cur, 10 + i * 20 + j * 4)?;
                insert_conv(&mut map, &format!("{rp}.1"), cur, cur, 7, 11 + i * 20 + j * 4)?;
                insert_alpha(&mut map, &format!("{rp}.2.alpha"), cur, 12 + i * 20 + j * 4)?;
                insert_conv(&mut map, &format!("{rp}.3"), cur, cur, 1, 13 + i * 20 + j * 4)?;
            }
            let next = cur * 2;
            insert_alpha(&mut map, &format!("{p}.block.3.alpha"), cur, 19 + i * 20)?;
            insert_conv(&mut map, &format!("{p}.block.4"), next, cur, s * 2, 20 + i * 20)?;
            cur = next;
        }
        let d_enc = 256usize;
        insert_alpha(&mut map, "encoder.block.6.alpha", cur, 200)?;
        insert_conv(&mut map, "encoder.block.7", d_enc, cur, 3, 201)?;

        insert_ln(&mut map, "pre_block.norm1", d_enc, 300)?;
        insert_ln(&mut map, "pre_block.norm2", 32, 301)?;
        insert_ln(&mut map, "pre_block.norm3", d_enc, 302)?;
        insert_ln(&mut map, "pre_block.mlp.norm", 32, 303)?;
        map.insert(
            "pre_block.attn.qkv.weight".to_string(),
            Tensor::from_vec((0..3 * d_enc * d_enc).map(|i| pseudo(i, 304) * 0.08).collect::<Vec<_>>(), (3 * d_enc, d_enc), &Device::Cpu)?,
        );
        map.insert("pre_block.attn.q_bias".to_string(), Tensor::from_vec(vec![0.01f32; d_enc], d_enc, &Device::Cpu)?);
        map.insert("pre_block.attn.zero_k_bias".to_string(), Tensor::zeros(d_enc, DType::F32, &Device::Cpu)?);
        map.insert("pre_block.attn.v_bias".to_string(), Tensor::from_vec(vec![-0.01f32; d_enc], d_enc, &Device::Cpu)?);
        insert_lin(&mut map, "pre_block.attn.proj", 32, 32, 305)?;
        insert_lin(&mut map, "pre_block.proj", 32, d_enc, 306)?;
        insert_lin(&mut map, "pre_block.mlp.w0", 128, 32, 307)?;
        insert_lin(&mut map, "pre_block.mlp.w1", 128, 32, 308)?;
        insert_lin(&mut map, "pre_block.mlp.w2", 32, 128, 309)?;
        insert_conv(&mut map, "mean_proj", 32, 32, 1, 310)?;
        map.insert("latents_mean".to_string(), Tensor::from_vec(vec![0.05f32; 32], 32, &Device::Cpu)?);
        map.insert("latents_std".to_string(), Tensor::from_vec(vec![0.8f32; 32], 32, &Device::Cpu)?);

        let dir = std::env::temp_dir().join(format!("h3_audio_enc_mlx_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;
        let st_path = dir.join("audio_enc.safetensors");
        candle_core::safetensors::save(&map, &st_path)?;

        let enc_mlx = AudioEncoder::load(st_path.to_str().unwrap(), &dev)?;
        assert!(enc_mlx.mlx.is_some() && enc_mlx.candle.is_none());

        let sf = SafeFile::open(&st_path)?;
        let enc_ref = AudioEncoder {
            dev: dev.clone(),
            candle: Some(crate::vae_audio::AudioEncoderCandle::load(&sf, &dev)?),
            mlx: None,
        };

        let wave = Tensor::from_vec(
            (0..2 * 1500).map(|i| pseudo(i, 400) * 0.5).collect::<Vec<_>>(),
            (2, 1500),
            &dev,
        )?;
        let y_ref = enc_ref.encode_candle(&wave)?.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
        let y_mlx = enc_mlx.encode(&wave)?.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(y_ref.len(), y_mlx.len());

        let (mut dot, mut nm, mut nr, mut max_abs) = (0.0f64, 0.0f64, 0.0f64, 0.0f32);
        for (&a, &b) in y_mlx.iter().zip(y_ref.iter()) {
            let (af, bf) = (a as f64, b as f64);
            dot += af * bf;
            nm += af * af;
            nr += bf * bf;
            max_abs = max_abs.max((a - b).abs());
        }
        let cos = dot / (nm.sqrt() * nr.sqrt()).max(1e-12);
        assert!(cos >= 0.9999 && max_abs < 1e-3, "audio encoder cos={cos} max_abs={max_abs}");
        Ok(())
    }
}
