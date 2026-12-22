//! Pure MLX Qwen3-VL LM layer execution on Apple Silicon.
//!
//! Runs all LM transformer layers inside MLX's Metal allocator, decoding NVFP4
//! directly from `mmap` into MLX arrays (`evict()` on read) without creating
//! duplicate Candle Metal tensors, and using native MLX causal GQA attention.

use std::sync::OnceLock;

use anyhow::{Context, Result};
use candle_core::{DType, Device, Tensor};
use mlx_rs::{Array, Dtype};

use crate::apple;
use crate::text::{Layer, Merger, Vision};
use crate::weights::{DiskNvfp4Spec, Held, PrefetchedNvfp4, QFormat, QLinear, SafeFile};
use mlx_rs::ops::indexing::IndexOp;

/// Pure MLX Qwen3-VL LM loop is enabled by default on Metal unless `H3_MLX_TEXT=0`.
pub(crate) fn use_mlx_text() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("H3_MLX_TEXT").map(|v| v != "0").unwrap_or(true))
}

/// Pure MLX Qwen3-VL Vision Tower is enabled by default on Metal unless `H3_MLX_VISION=0`.
pub(crate) fn use_mlx_vision() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("H3_MLX_VISION").map(|v| v != "0").unwrap_or(true))
}

/// Pre-loaded MLX RMSNorm weights for one Qwen3-VL LM layer.
pub(crate) struct LayerNormsMlx {
    pub in_norm: Array,
    pub post_norm: Array,
    pub q_norm: Array,
    pub k_norm: Array,
}

impl LayerNormsMlx {
    pub(crate) fn load(f: &SafeFile, prefix: &str, dt: Dtype) -> Result<Self> {
        let in_norm = load_st_arr_mlx(f, &format!("{prefix}.input_layernorm.weight"), dt)?;
        let post_norm = load_st_arr_mlx(f, &format!("{prefix}.post_attention_layernorm.weight"), dt)?;
        let q_norm = load_st_arr_mlx(f, &format!("{prefix}.self_attn.q_norm.weight"), Dtype::Float32)?;
        let k_norm = load_st_arr_mlx(f, &format!("{prefix}.self_attn.k_norm.weight"), Dtype::Float32)?;
        mlx_rs::transforms::eval([&in_norm, &post_norm, &q_norm, &k_norm])?;
        Ok(Self {
            in_norm,
            post_norm,
            q_norm,
            k_norm,
        })
    }
}

/// Async background CPU NVFP4 decoding for Qwen3-VL is enabled by default unless `H3_ASYNC_TEXT=0`.
pub(crate) fn async_text_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("H3_ASYNC_TEXT").map(|v| v != "0").unwrap_or(true))
}

struct DiskTextLayerSpec {
    q: Option<DiskNvfp4Spec>,
    k: Option<DiskNvfp4Spec>,
    v: Option<DiskNvfp4Spec>,
    o: Option<DiskNvfp4Spec>,
    gate: Option<DiskNvfp4Spec>,
    up: Option<DiskNvfp4Spec>,
    down: Option<DiskNvfp4Spec>,
}

impl DiskTextLayerSpec {
    fn from_layer(l: &Layer) -> Self {
        Self {
            q: l.q.disk_nvfp4_spec(),
            k: l.k.disk_nvfp4_spec(),
            v: l.v.disk_nvfp4_spec(),
            o: l.o.disk_nvfp4_spec(),
            gate: l.gate.disk_nvfp4_spec(),
            up: l.up.disk_nvfp4_spec(),
            down: l.down.disk_nvfp4_spec(),
        }
    }

    fn has_any(&self) -> bool {
        self.q.is_some()
            || self.k.is_some()
            || self.v.is_some()
            || self.o.is_some()
            || self.gate.is_some()
            || self.up.is_some()
            || self.down.is_some()
    }

    fn prefetch(&self) {
        for s in [&self.q, &self.k, &self.v, &self.o, &self.gate, &self.up, &self.down]
            .into_iter()
            .flatten()
        {
            s.prefetch();
        }
    }

    fn decode_cpu(&self) -> Result<PrefetchedTextLayer> {
        let dec = |s: &Option<DiskNvfp4Spec>| s.as_ref().map(|d| d.prefetch_decode_cpu()).transpose();
        Ok(PrefetchedTextLayer {
            q: dec(&self.q)?,
            k: dec(&self.k)?,
            v: dec(&self.v)?,
            o: dec(&self.o)?,
            gate: dec(&self.gate)?,
            up: dec(&self.up)?,
            down: dec(&self.down)?,
        })
    }
}

#[derive(Default)]
struct PrefetchedTextLayer {
    q: Option<PrefetchedNvfp4>,
    k: Option<PrefetchedNvfp4>,
    v: Option<PrefetchedNvfp4>,
    o: Option<PrefetchedNvfp4>,
    gate: Option<PrefetchedNvfp4>,
    up: Option<PrefetchedNvfp4>,
    down: Option<PrefetchedNvfp4>,
}

fn held_u8_bytes<'a>(h: &'a Held, label: &str) -> Result<HeldBytes<'a>> {
    match h {
        Held::File { file, name } => Ok(HeldBytes::Mapped {
            bytes: file.bytes(name)?,
            evict: Some((file.as_ref(), name.as_str())),
        }),
        other => {
            let v = other
                .get(&Device::Cpu)
                .with_context(|| format!("reading {label} bytes"))?
                .flatten_all()?
                .to_vec1::<u8>()?;
            Ok(HeldBytes::Owned(v))
        }
    }
}

enum HeldBytes<'a> {
    Mapped {
        bytes: &'a [u8],
        evict: Option<(&'a crate::weights::SafeFile, &'a str)>,
    },
    Owned(Vec<u8>),
}

impl<'a> HeldBytes<'a> {
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Mapped { bytes, .. } => bytes,
            Self::Owned(v) => v.as_slice(),
        }
    }
}

impl<'a> Drop for HeldBytes<'a> {
    fn drop(&mut self) {
        if let Self::Mapped {
            evict: Some((file, name)),
            ..
        } = self
        {
            file.evict(name);
        }
    }
}

fn linear_nvfp4_mlx(lin: &QLinear, x: &Array, pre: Option<PrefetchedNvfp4>) -> Result<Array> {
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
    let x2 = match &lin.pre_quant_scale {
        Some(s) => x2.multiply(&apple::array(s)?.as_dtype(x_dt)?)?,
        None => x2,
    };

    let w = match pre {
        Some(PrefetchedNvfp4::GpuParts {
            q_bytes,
            scales,
            n,
            kp,
        }) => apple::nvfp4_dequant_to_mlx_from_parts(&q_bytes, &scales, n, kp, x_dt)?,
        Some(PrefetchedNvfp4::CpuBf16(bytes)) => {
            let arr = apple::array_from_safetensors_bytes(&bytes, "BF16", &[lin.out_features, k])?;
            drop(bytes);
            if arr.dtype() != x_dt {
                arr.as_dtype(x_dt)?
            } else {
                arr
            }
        }
        None => {
            let g = lin
                .nvfp4_global_scale
                .or_else(|| {
                    lin.scale
                        .as_ref()?
                        .get(&Device::Cpu)
                        .ok()?
                        .to_dtype(DType::F32)
                        .ok()?
                        .flatten_all()
                        .ok()?
                        .to_vec1::<f32>()
                        .ok()?
                        .first()
                        .copied()
                })
                .context("NVFP4 global scale missing")?;
            let bs_held = lin
                .block_scale
                .as_ref()
                .context("NVFP4 block_scale missing")?;
            let q_bytes = held_u8_bytes(&lin.weight, "NVFP4 weight")?;
            let bs_bytes = held_u8_bytes(bs_held, "NVFP4 block_scale")?;
            apple::nvfp4_dequant_to_mlx(
                q_bytes.as_slice(),
                bs_bytes.as_slice(),
                g,
                lin.out_features,
                k / 2,
                x_dt,
            )?
        }
    };
    let mut y = x2.matmul(&w.transpose_axes(&[1, 0])?)?;
    drop(w);

    if let Some(b) = &lin.bias {
        let ba = apple::array(b)?.as_dtype(x_dt)?;
        y = y.add(&ba)?;
    }
    for l in &lin.loras {
        let at = apple::array(&l.a)?.as_dtype(x_dt)?.transpose_axes(&[1, 0])?;
        let bt = apple::array(&l.b)?.as_dtype(x_dt)?.transpose_axes(&[1, 0])?;
        let sc = Array::from(l.scale as f32).as_dtype(x_dt)?;
        let d = x2.matmul(&at)?.matmul(&bt)?.multiply(&sc)?;
        y = y.add(&d)?;
    }
    let mut out_shape = shape;
    *out_shape.last_mut().unwrap() = lin.out_features as i32;
    if y.shape() == out_shape.as_slice() {
        Ok(y)
    } else {
        Ok(y.reshape(&out_shape)?)
    }
}

pub(crate) fn linear_text_mlx(
    lin: &QLinear,
    x: &Array,
    dev: &Device,
    pre: Option<PrefetchedNvfp4>,
) -> Result<Array> {
    if matches!(lin.fmt, QFormat::Nvfp4) {
        return linear_nvfp4_mlx(lin, x, pre);
    }
    let raw = lin.fetch(dev)?;
    crate::mlx_dit::linear_mlx(lin, &raw, x, usize::MAX, dev, None)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_lm_mlx(
    x_candle: &Tensor,
    rope_candle: &Tensor,
    ds_full: &[Tensor],
    layers: &[Layer],
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    eps: f32,
    dev: &Device,
    low_ram: bool,
) -> Result<Tensor> {
    encode_lm_mlx_inner(
        x_candle,
        rope_candle,
        ds_full,
        layers,
        heads,
        kv_heads,
        head_dim,
        eps,
        dev,
        !low_ram && async_text_enabled(),
        low_ram,
    )
}

#[allow(clippy::too_many_arguments)]
fn encode_lm_mlx_inner(
    x_candle: &Tensor,
    rope_candle: &Tensor,
    ds_full: &[Tensor],
    layers: &[Layer],
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    eps: f32,
    dev: &Device,
    allow_async: bool,
    clear_cache: bool,
) -> Result<Tensor> {
    let seq = x_candle.dim(0)?;
    let (seq_i, h_i, kvh_i, d_i) = (seq as i32, heads as i32, kv_heads as i32, head_dim as i32);
    let mut x = apple::array(x_candle)?;
    let dt = x.dtype();
    let (cos, sin) = crate::mlx_dit::rope_cos_sin(rope_candle)?;
    let ds_mlx: Vec<Array> = ds_full
        .iter()
        .map(|d| apple::array(d)?.as_dtype(dt).map_err(anyhow::Error::from))
        .collect::<Result<Vec<_>>>()?;
    mlx_rs::transforms::eval([&x])?;

    let specs: Vec<DiskTextLayerSpec> = layers.iter().map(DiskTextLayerSpec::from_layer).collect();
    let use_async = allow_async && dt == Dtype::Bfloat16 && specs.iter().any(DiskTextLayerSpec::has_any);
    let attn_scale = 1.0 / (head_dim as f32).sqrt();

    let run_one_layer = |i: usize,
                         l: &Layer,
                         x_in: Array,
                         pre: PrefetchedTextLayer|
     -> Result<Array> {
        crate::progress::check()?;
        let (in_norm, post_norm, q_norm, k_norm) = match &l.mlx_norms {
            Some(m) => {
                let in_n = if m.in_norm.dtype() != dt {
                    m.in_norm.as_dtype(dt)?
                } else {
                    m.in_norm.clone()
                };
                let post_n = if m.post_norm.dtype() != dt {
                    m.post_norm.as_dtype(dt)?
                } else {
                    m.post_norm.clone()
                };
                (in_n, post_n, m.q_norm.clone(), m.k_norm.clone())
            }
            None => (
                apple::array(&l.in_norm)?.as_dtype(dt)?,
                apple::array(&l.post_norm)?.as_dtype(dt)?,
                apple::array(&l.q_norm)?.as_dtype(Dtype::Float32)?,
                apple::array(&l.k_norm)?.as_dtype(Dtype::Float32)?,
            ),
        };
        let n = mlx_rs::fast::rms_norm(&x_in, Some(&in_norm), eps)?;

        let q_proj = linear_text_mlx(&l.q, &n, dev, pre.q)?.reshape(&[seq_i, h_i, d_i])?;
        let k_proj = linear_text_mlx(&l.k, &n, dev, pre.k)?.reshape(&[seq_i, kvh_i, d_i])?;
        let v_proj = linear_text_mlx(&l.v, &n, dev, pre.v)?.reshape(&[seq_i, kvh_i, d_i])?;

        let q = crate::mlx_dit::qk_norm_rope_mlx(&q_proj, &q_norm, eps, &cos, &sin, head_dim, dt)?;
        let k = crate::mlx_dit::qk_norm_rope_mlx(&k_proj, &k_norm, eps, &cos, &sin, head_dim, dt)?;

        let qa = q.transpose_axes(&[1, 0, 2])?.expand_dims(0)?;
        let ka = k.transpose_axes(&[1, 0, 2])?.expand_dims(0)?;
        let va = v_proj.transpose_axes(&[1, 0, 2])?.expand_dims(0)?;
        let a = mlx_rs::fast::scaled_dot_product_attention(
            &qa,
            &ka,
            &va,
            attn_scale,
            Some(mlx_rs::fast::ScaledDotProductAttentionMask::Causal),
            None,
        )?;
        let a_flat = a
            .squeeze_axes(&[0])?
            .transpose_axes(&[1, 0, 2])?
            .reshape(&[seq_i, h_i * d_i])?;
        let x_mid = x_in.add(&linear_text_mlx(&l.o, &a_flat, dev, pre.o)?)?;
        x_mid.eval()?;

        let n = mlx_rs::fast::rms_norm(&x_mid, Some(&post_norm), eps)?;
        let g = linear_text_mlx(&l.gate, &n, dev, pre.gate)?.as_dtype(Dtype::Float32)?;
        let u = linear_text_mlx(&l.up, &n, dev, pre.up)?.as_dtype(Dtype::Float32)?;
        let ff = mlx_rs::nn::silu(&g)?.multiply(&u)?.as_dtype(dt)?;
        let mut x_out = x_mid.add(&linear_text_mlx(&l.down, &ff, dev, pre.down)?)?;
        if i < ds_mlx.len() {
            x_out = x_out.add(&ds_mlx[i])?;
        }
        x_out.eval()?;
        if clear_cache {
            let _ = mlx_rs::memory::clear_cache();
        }
        Ok(x_out)
    };

    let x = if use_async {
        let n_layers = layers.len();
        std::thread::scope(|scope| -> Result<Array> {
            let (tx, rx) = std::sync::mpsc::sync_channel::<Result<(usize, PrefetchedTextLayer)>>(1);
            let specs_ref = &specs;
            scope.spawn(move || {
                for idx in 0..n_layers {
                    if let Some(next_spec) = specs_ref.get(idx + 1) {
                        next_spec.prefetch();
                    }
                    let packed = specs_ref[idx].decode_cpu().map(|p| (idx, p));
                    if tx.send(packed).is_err() {
                        break;
                    }
                }
            });
            for (i, l) in layers.iter().enumerate() {
                let (got_idx, pre) = rx.recv().context("text encoder prefetcher stopped early")??;
                anyhow::ensure!(got_idx == i, "prefetched layer {got_idx} != expected {i}");
                x = run_one_layer(i, l, x, pre)?;
            }
            Ok(x)
        })?
    } else {
        if let Some(s0) = specs.first() {
            s0.prefetch();
        }
        for (i, l) in layers.iter().enumerate() {
            if let Some(next_s) = specs.get(i + 1) {
                next_s.prefetch();
            }
            x = run_one_layer(i, l, x, PrefetchedTextLayer::default())?;
        }
        x
    };

    apple::tensor(&x, dev, x_candle.dtype())
}

fn rope_only_mlx(t: &Array, cos: &Array, sin: &Array, out_dt: Dtype) -> Result<Array> {
    let half = cos.shape()[2];
    let t32 = if t.dtype() != Dtype::Float32 {
        t.as_dtype(Dtype::Float32)?
    } else {
        t.clone()
    };
    let a = t32.index((.., .., 0..half));
    let b = t32.index((.., .., half..(half * 2)));
    let left = a.multiply(cos)?.subtract(&b.multiply(sin)?)?;
    let right = a.multiply(sin)?.add(&b.multiply(cos)?)?;
    let y = mlx_rs::ops::concatenate(&[&left, &right], 2)?;
    if y.dtype() != out_dt {
        Ok(y.as_dtype(out_dt)?)
    } else {
        Ok(y)
    }
}

struct VisionLinMlx {
    wt: Array,
    b: Option<Array>,
}

struct VisionBlockMlx {
    n1: (Array, Array),
    n2: (Array, Array),
    qkv: VisionLinMlx,
    proj: VisionLinMlx,
    fc1: VisionLinMlx,
    fc2: VisionLinMlx,
}

struct MergerMlx {
    norm: (Array, Array),
    fc1: VisionLinMlx,
    fc2: VisionLinMlx,
    post_shuffle: bool,
}

/// Pre-transposed resident MLX weights for Qwen3-VL's Vision Tower (patch, pos_embed, blocks, mergers).
pub(crate) struct VisionMlx {
    patch: VisionLinMlx,
    pos_embed: Array,
    blocks: Vec<VisionBlockMlx>,
    merger: MergerMlx,
    deepstack: Vec<(usize, MergerMlx)>,
}

fn load_st_arr_mlx(f: &SafeFile, name: &str, dt: Dtype) -> Result<Array> {
    let info = f.info(name)?;
    let arr = apple::array_from_safetensors_bytes(f.bytes(name)?, &info.dtype, &info.shape)?;
    f.evict(name);
    if arr.dtype() != dt {
        Ok(arr.as_dtype(dt)?)
    } else {
        Ok(arr)
    }
}

impl VisionLinMlx {
    fn load(f: &SafeFile, prefix: &str, dt: Dtype) -> Result<Self> {
        let wt = load_st_arr_mlx(f, &format!("{prefix}.weight"), dt)?
            .transpose_axes(&[1, 0])?
            .contiguous()?;
        let bname = format!("{prefix}.bias");
        let b = if f.has(&bname) {
            Some(load_st_arr_mlx(f, &bname, dt)?)
        } else {
            None
        };
        wt.eval()?;
        if let Some(ba) = &b {
            ba.eval()?;
        }
        Ok(Self { wt, b })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let y = x.matmul(&self.wt)?;
        match &self.b {
            Some(b) => Ok(y.add(b)?),
            None => Ok(y),
        }
    }
}

impl MergerMlx {
    fn load(f: &SafeFile, prefix: &str, post_shuffle: bool, dt: Dtype) -> Result<Self> {
        let nw = load_st_arr_mlx(f, &format!("{prefix}.norm.weight"), Dtype::Float32)?;
        let nb = load_st_arr_mlx(f, &format!("{prefix}.norm.bias"), Dtype::Float32)?;
        mlx_rs::transforms::eval([&nw, &nb])?;
        Ok(Self {
            norm: (nw, nb),
            fc1: VisionLinMlx::load(f, &format!("{prefix}.linear_fc1"), dt)?,
            fc2: VisionLinMlx::load(f, &format!("{prefix}.linear_fc2"), dt)?,
            post_shuffle,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let dt = x.dtype();
        let n = x.shape()[0];
        let c = x.shape()[1];
        let h = if self.post_shuffle {
            layer_norm_f32_arrays(&x.reshape(&[n / 4, c * 4])?, &self.norm.0, &self.norm.1, 1e-6, dt)?
        } else {
            layer_norm_f32_arrays(x, &self.norm.0, &self.norm.1, 1e-6, dt)?.reshape(&[n / 4, c * 4])?
        };
        let fc1 = self.fc1.forward(&h)?.as_dtype(Dtype::Float32)?;
        let act = mlx_rs::nn::gelu(&fc1)?.as_dtype(dt)?;
        let out = self.fc2.forward(&act)?;
        out.eval()?;
        Ok(out)
    }
}

impl VisionMlx {
    pub(crate) fn load(
        f: &SafeFile,
        depth: usize,
        ds_idx: &[usize],
        dt: Dtype,
    ) -> Result<Self> {
        let pw = load_st_arr_mlx(f, "visual.patch_embed.proj.weight", dt)?;
        let sh0 = pw.shape()[0];
        let total = pw.size() as i32;
        let patch_wt = pw
            .reshape(&[sh0, total / sh0])?
            .transpose_axes(&[1, 0])?
            .contiguous()?;
        let patch_b = if f.has("visual.patch_embed.proj.bias") {
            Some(load_st_arr_mlx(f, "visual.patch_embed.proj.bias", dt)?)
        } else {
            None
        };
        patch_wt.eval()?;
        if let Some(b) = &patch_b {
            b.eval()?;
        }
        let patch = VisionLinMlx { wt: patch_wt, b: patch_b };
        let pos_embed = load_st_arr_mlx(f, "visual.pos_embed.weight", dt)?;
        pos_embed.eval()?;

        let mut blocks = Vec::with_capacity(depth);
        for i in 0..depth {
            let p = format!("visual.blocks.{i}");
            let n1w = load_st_arr_mlx(f, &format!("{p}.norm1.weight"), Dtype::Float32)?;
            let n1b = load_st_arr_mlx(f, &format!("{p}.norm1.bias"), Dtype::Float32)?;
            let n2w = load_st_arr_mlx(f, &format!("{p}.norm2.weight"), Dtype::Float32)?;
            let n2b = load_st_arr_mlx(f, &format!("{p}.norm2.bias"), Dtype::Float32)?;
            mlx_rs::transforms::eval([&n1w, &n1b, &n2w, &n2b])?;
            blocks.push(VisionBlockMlx {
                n1: (n1w, n1b),
                n2: (n2w, n2b),
                qkv: VisionLinMlx::load(f, &format!("{p}.attn.qkv"), dt)?,
                proj: VisionLinMlx::load(f, &format!("{p}.attn.proj"), dt)?,
                fc1: VisionLinMlx::load(f, &format!("{p}.mlp.linear_fc1"), dt)?,
                fc2: VisionLinMlx::load(f, &format!("{p}.mlp.linear_fc2"), dt)?,
            });
        }
        let mut deepstack = Vec::new();
        for (k, &idx) in ds_idx.iter().enumerate() {
            let p = format!("visual.deepstack_merger_list.{k}");
            if f.has(&format!("{p}.norm.weight")) {
                deepstack.push((idx, MergerMlx::load(f, &p, true, dt)?));
            }
        }
        let merger = MergerMlx::load(f, "visual.merger", false, dt)?;
        Ok(Self {
            patch,
            pos_embed,
            blocks,
            merger,
            deepstack,
        })
    }
}

fn vision_pos_embed_mlx(
    table: &Array,
    grid: (usize, usize, usize),
    out_dt: Dtype,
) -> Result<Array> {
    let (gt, h, w) = grid;
    let side = (table.shape()[0] as f64).sqrt().round() as usize;
    let lin = |n: usize| -> Vec<f32> {
        if n == 1 {
            return vec![0.0];
        }
        (0..n).map(|i| i as f32 * (side - 1) as f32 / (n - 1) as f32).collect()
    };
    let (hs, ws) = (lin(h), lin(w));
    let mut idx = [vec![], vec![], vec![], vec![]];
    let mut wts = [vec![], vec![], vec![], vec![]];
    for &hy in &hs {
        for &wx in &ws {
            let (hf, wf) = (hy as usize, wx as usize);
            let (hc, wc) = ((hf + 1).min(side - 1), (wf + 1).min(side - 1));
            let (dh, dw) = (hy - hf as f32, wx - wf as f32);
            let cells = [
                (hf, wf, (1.0 - dh) * (1.0 - dw)),
                (hf, wc, (1.0 - dh) * dw),
                (hc, wf, dh * (1.0 - dw)),
                (hc, wc, dh * dw),
            ];
            for (k, (a, b, wt)) in cells.iter().enumerate() {
                idx[k].push((a * side + b) as i32);
                wts[k].push(*wt);
            }
        }
    }
    let table_dt = table.dtype();
    let mut acc: Option<Array> = None;
    for k in 0..4 {
        let n = idx[k].len() as i32;
        let idx_a = Array::from_slice(&idx[k], &[n]);
        let wt_a = Array::from_slice(&wts[k], &[n, 1]).as_dtype(table_dt)?;
        let rows = mlx_rs::ops::indexing::take_axis(table, &idx_a, 0)?;
        let r = rows.multiply(&wt_a)?;
        acc = Some(match acc {
            None => r,
            Some(prev) => prev.add(&r)?,
        });
    }
    let pe = acc.unwrap();
    let c = pe.shape()[1];
    let pe = pe
        .reshape(&[(h / 2) as i32, 2, (w / 2) as i32, 2, c])?
        .transpose_axes(&[0, 2, 1, 3, 4])?
        .reshape(&[(h * w) as i32, c])?;
    let pe = if gt > 1 {
        mlx_rs::ops::broadcast_to(&pe.expand_dims(0)?, &[gt as i32, (h * w) as i32, c])?
            .reshape(&[(gt * h * w) as i32, c])?
    } else {
        pe
    };
    if pe.dtype() != out_dt {
        Ok(pe.as_dtype(out_dt)?)
    } else {
        Ok(pe)
    }
}

#[allow(clippy::too_many_arguments)]
fn run_vision_mlx_arrays(
    vm: &VisionMlx,
    mut x: Array,
    cos: &Array,
    sin: &Array,
    grid: (usize, usize, usize),
    heads: usize,
    hd: usize,
    dev: &Device,
    out_dtype: DType,
) -> Result<(Tensor, Vec<Tensor>)> {
    let (gt, gh, gw) = grid;
    let n = x.shape()[0];
    let per_frame = gh * gw;
    let dt = x.dtype();
    let (hi, hdi, gti, pfi) = (heads as i32, hd as i32, gt as i32, per_frame as i32);
    let attn_scale = 1.0 / (hd as f32).sqrt();
    let mut ds_out = Vec::new();

    for (li, b) in vm.blocks.iter().enumerate() {
        crate::progress::check()?;
        let hn = layer_norm_f32_arrays(&x, &b.n1.0, &b.n1.1, 1e-6, dt)?;
        let qkv = b.qkv.forward(&hn)?;
        let qkv3 = qkv.reshape(&[n, 3, hi, hdi])?;
        let q_raw = qkv3.index((.., 0, .., ..));
        let k_raw = qkv3.index((.., 1, .., ..));
        let v_raw = qkv3.index((.., 2, .., ..));

        let q = rope_only_mlx(&q_raw, cos, sin, dt)?;
        let k = rope_only_mlx(&k_raw, cos, sin, dt)?;
        let qa = q.reshape(&[gti, pfi, hi, hdi])?.transpose_axes(&[0, 2, 1, 3])?;
        let ka = k.reshape(&[gti, pfi, hi, hdi])?.transpose_axes(&[0, 2, 1, 3])?;
        let va = v_raw.reshape(&[gti, pfi, hi, hdi])?.transpose_axes(&[0, 2, 1, 3])?;

        let att = mlx_rs::fast::scaled_dot_product_attention(&qa, &ka, &va, attn_scale, None, None)?;
        let a_flat = att.transpose_axes(&[0, 2, 1, 3])?.reshape(&[n, hi * hdi])?;
        x = x.add(&b.proj.forward(&a_flat)?)?;
        x.eval()?;

        let hn = layer_norm_f32_arrays(&x, &b.n2.0, &b.n2.1, 1e-6, dt)?;
        let fc1 = b.fc1.forward(&hn)?.as_dtype(Dtype::Float32)?;
        let act = mlx_rs::nn::gelu_approximate(&fc1)?.as_dtype(dt)?;
        x = x.add(&b.fc2.forward(&act)?)?;
        x.eval()?;

        if let Some((_, m)) = vm.deepstack.iter().find(|(i, _)| *i == li) {
            let ds = m.forward(&x)?;
            ds_out.push(apple::tensor(&ds, dev, out_dtype)?);
        }
    }
    let merged = vm.merger.forward(&x)?;
    Ok((apple::tensor(&merged, dev, out_dtype)?, ds_out))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn vision_encode_full_mlx(
    vm: &VisionMlx,
    patches_candle: &Tensor,
    rope_candle: &Tensor,
    grid: (usize, usize, usize),
    heads: usize,
    hd: usize,
    dev: &Device,
    out_dtype: DType,
) -> Result<(Tensor, Vec<Tensor>)> {
    let dt = vm.patch.wt.dtype();
    let patches = apple::array(patches_candle)?.as_dtype(dt)?;
    let x = vm
        .patch
        .forward(&patches)?
        .add(&vision_pos_embed_mlx(&vm.pos_embed, grid, dt)?)?;
    let (cos, sin) = crate::mlx_dit::rope_cos_sin(rope_candle)?;
    x.eval()?;
    run_vision_mlx_arrays(vm, x, &cos, &sin, grid, heads, hd, dev, out_dtype)
}

fn layer_norm_f32_arrays(x: &Array, w32: &Array, b32: &Array, eps: f32, out_dt: Dtype) -> Result<Array> {
    let x32 = if x.dtype() != Dtype::Float32 {
        x.as_dtype(Dtype::Float32)?
    } else {
        x.clone()
    };
    let y = mlx_rs::fast::layer_norm(&x32, Some(w32), Some(b32), eps)?;
    if y.dtype() != out_dt {
        Ok(y.as_dtype(out_dt)?)
    } else {
        Ok(y)
    }
}

fn layer_norm_f32_mlx(x: &Array, w: &Tensor, b: &Tensor, eps: f32, out_dt: Dtype) -> Result<Array> {
    let w32 = apple::array(w)?.as_dtype(Dtype::Float32)?;
    let b32 = apple::array(b)?.as_dtype(Dtype::Float32)?;
    layer_norm_f32_arrays(x, &w32, &b32, eps, out_dt)
}

fn merger_forward_mlx(m: &Merger, x: &Array, dev: &Device) -> Result<Array> {
    let dt = x.dtype();
    let n = x.shape()[0];
    let c = x.shape()[1];
    let h = if m.post_shuffle {
        layer_norm_f32_mlx(&x.reshape(&[n / 4, c * 4])?, &m.norm.0, &m.norm.1, 1e-6, dt)?
    } else {
        layer_norm_f32_mlx(x, &m.norm.0, &m.norm.1, 1e-6, dt)?.reshape(&[n / 4, c * 4])?
    };
    let fc1 = linear_text_mlx(&m.fc1, &h, dev, None)?.as_dtype(Dtype::Float32)?;
    let act = mlx_rs::nn::gelu(&fc1)?.as_dtype(dt)?;
    let out = linear_text_mlx(&m.fc2, &act, dev, None)?;
    out.eval()?;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn vision_forward_mlx(
    v: &Vision,
    x_candle: &Tensor,
    rope_candle: &Tensor,
    grid: (usize, usize, usize),
    heads: usize,
    hd: usize,
    dev: &Device,
    out_dtype: DType,
) -> Result<(Tensor, Vec<Tensor>)> {
    let (gt, gh, gw) = grid;
    let n = x_candle.dim(0)?;
    let per_frame = gh * gw;
    let mut x = apple::array(x_candle)?;
    let dt = x.dtype();
    let (cos, sin) = crate::mlx_dit::rope_cos_sin(rope_candle)?;
    x.eval()?;

    let (ni, hi, hdi, gti, pfi) = (n as i32, heads as i32, hd as i32, gt as i32, per_frame as i32);
    let attn_scale = 1.0 / (hd as f32).sqrt();
    let mut ds_out = Vec::new();

    if let Some(vm) = v.mlx.borrow().as_ref() {
        return run_vision_mlx_arrays(vm, x, &cos, &sin, grid, heads, hd, dev, out_dtype);
    }

    for (li, b) in v.blocks.iter().enumerate() {
        crate::progress::check()?;
        let hn = layer_norm_f32_mlx(&x, &b.n1.0, &b.n1.1, 1e-6, dt)?;
        let qkv = linear_text_mlx(&b.qkv, &hn, dev, None)?;
        let qkv3 = qkv.reshape(&[ni, 3, hi, hdi])?;
        let q_raw = qkv3.index((.., 0, .., ..));
        let k_raw = qkv3.index((.., 1, .., ..));
        let v_raw = qkv3.index((.., 2, .., ..));

        let q = rope_only_mlx(&q_raw, &cos, &sin, dt)?;
        let k = rope_only_mlx(&k_raw, &cos, &sin, dt)?;
        let qa = q.reshape(&[gti, pfi, hi, hdi])?.transpose_axes(&[0, 2, 1, 3])?;
        let ka = k.reshape(&[gti, pfi, hi, hdi])?.transpose_axes(&[0, 2, 1, 3])?;
        let va = v_raw.reshape(&[gti, pfi, hi, hdi])?.transpose_axes(&[0, 2, 1, 3])?;

        let att = mlx_rs::fast::scaled_dot_product_attention(&qa, &ka, &va, attn_scale, None, None)?;
        let a_flat = att
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[ni, hi * hdi])?;
        x = x.add(&linear_text_mlx(&b.proj, &a_flat, dev, None)?)?;
        x.eval()?;

        let hn = layer_norm_f32_mlx(&x, &b.n2.0, &b.n2.1, 1e-6, dt)?;
        let fc1 = linear_text_mlx(&b.fc1, &hn, dev, None)?.as_dtype(Dtype::Float32)?;
        let act = mlx_rs::nn::gelu_approximate(&fc1)?.as_dtype(dt)?;
        x = x.add(&linear_text_mlx(&b.fc2, &act, dev, None)?)?;
        x.eval()?;

        if let Some((_, m)) = v.deepstack.iter().find(|(i, _)| *i == li) {
            let ds = merger_forward_mlx(m, &x, dev)?;
            ds_out.push(apple::tensor(&ds, dev, out_dtype)?);
        }
    }

    let merged = merger_forward_mlx(&v.merger, &x, dev)?;
    Ok((apple::tensor(&merged, dev, out_dtype)?, ds_out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels;
    use crate::ops;
    use crate::weights::QFormat;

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

    fn make_dense_qlinear(
        name: &str,
        out_f: usize,
        in_f: usize,
        seed: u64,
        dev: &Device,
    ) -> Result<QLinear> {
        let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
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
        let w = Tensor::from_vec(data, (out_f, in_f), dev)?.to_dtype(DType::BF16)?;
        Ok(QLinear {
            name: name.into(),
            fmt: QFormat::Dense,
            weight: Held::from_tensor(w),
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
        })
    }

    fn make_nvfp4_disk_qlinear(
        dir: &std::path::Path,
        prefix: &str,
        out_f: usize,
        in_f: usize,
        seed: u64,
        with_pqs: bool,
        dev: &Device,
    ) -> Result<QLinear> {
        let kp = in_f / 2;
        let q_bytes: Vec<u8> = (0..out_f * kp)
            .map(|i| {
                let a = ((i * 7 + seed as usize) & 0x07) as u8;
                let b = ((i * 11 + seed as usize) & 0x07) as u8;
                (a << 4) | b
            })
            .collect();
        let ncb = (in_f / 16).div_ceil(4);
        let tiles_r = out_f.div_ceil(128);
        let bs_len = tiles_r * ncb * 512;
        let bs_bytes: Vec<u8> = (0..bs_len)
            .map(|i| [0x2c, 0x30, 0x34, 0x38, 0x3c][(i + seed as usize) % 5])
            .collect();
        let g = [0.25f32];
        let pqs_data: Vec<f32> = (0..in_f)
            .map(|i| 0.8 + ((i % 7) as f32) * 0.05)
            .collect();

        let sf_path = dir.join(format!("{prefix}.safetensors"));
        let mut map = std::collections::HashMap::new();
        map.insert(
            format!("{prefix}.weight"),
            Tensor::from_vec(q_bytes, (out_f, kp), &Device::Cpu)?,
        );
        map.insert(
            format!("{prefix}.weight_scale"),
            Tensor::from_vec(bs_bytes, bs_len, &Device::Cpu)?,
        );
        map.insert(
            format!("{prefix}.weight_scale_2"),
            Tensor::from_slice(&g, 1, &Device::Cpu)?,
        );
        if with_pqs {
            map.insert(
                format!("{prefix}.pre_quant_scale"),
                Tensor::from_vec(pqs_data, in_f, &Device::Cpu)?.to_dtype(DType::BF16)?,
            );
        }
        let comf_bytes = serde_json::json!({"format": "nvfp4"}).to_string().into_bytes();
        let comf_len = comf_bytes.len();
        map.insert(
            format!("{prefix}.comfy_quant"),
            Tensor::from_vec(comf_bytes, comf_len, &Device::Cpu)?,
        );
        candle_core::safetensors::save(&map, &sf_path)?;
        let sf = SafeFile::open(&sf_path.display().to_string())?;
        QLinear::load(&sf, prefix, crate::weights::Placement::Disk, dev, DType::BF16)
    }

    #[test]
    fn mlx_text_lm_matches_candle_reference() -> Result<()> {
        let dev = crate::backend::new_device(0)?;
        let dt = DType::BF16;
        let (seq, hidden, inter, heads, kv_heads, head_dim) = (16usize, 256usize, 512usize, 4usize, 2usize, 64usize);
        let eps = 1e-6f32;
        let q_out = heads * head_dim;
        let kv_out = kv_heads * head_dim;

        let tmp = std::env::temp_dir().join(format!("h3_mlx_text_{}", std::process::id()));
        std::fs::create_dir_all(&tmp)?;

        let norm = |seed: u64| -> Result<Tensor> {
            let v: Vec<f32> = (0..hidden)
                .map(|i| 0.9 + (((i + seed as usize) % 9) as f32) * 0.025)
                .collect();
            Ok(Tensor::from_vec(v, hidden, &dev)?.to_dtype(dt)?)
        };
        let qknorm = |seed: u64| -> Result<Tensor> {
            let v: Vec<f32> = (0..head_dim)
                .map(|i| 0.9 + (((i + seed as usize) % 7) as f32) * 0.03)
                .collect();
            Ok(Tensor::from_vec(v, head_dim, &dev)?.to_dtype(dt)?)
        };

        let layers = vec![
            // Layer 0: Dense BF16
            Layer {
                in_norm: norm(1)?,
                post_norm: norm(2)?,
                q_norm: qknorm(3)?,
                k_norm: qknorm(4)?,
                mlx_norms: None,
                q: make_dense_qlinear("l0.q", q_out, hidden, 10, &dev)?,
                k: make_dense_qlinear("l0.k", kv_out, hidden, 11, &dev)?,
                v: make_dense_qlinear("l0.v", kv_out, hidden, 12, &dev)?,
                o: make_dense_qlinear("l0.o", hidden, q_out, 13, &dev)?,
                gate: make_dense_qlinear("l0.gate", inter, hidden, 14, &dev)?,
                up: make_dense_qlinear("l0.up", inter, hidden, 15, &dev)?,
                down: make_dense_qlinear("l0.down", hidden, inter, 16, &dev)?,
            },
            // Layer 1: Disk-mapped NVFP4 + AWQ pre_quant_scale
            Layer {
                in_norm: norm(21)?,
                post_norm: norm(22)?,
                q_norm: qknorm(23)?,
                k_norm: qknorm(24)?,
                mlx_norms: None,
                q: make_nvfp4_disk_qlinear(&tmp, "l1.q", q_out, hidden, 20, true, &dev)?,
                k: make_nvfp4_disk_qlinear(&tmp, "l1.k", kv_out, hidden, 21, true, &dev)?,
                v: make_nvfp4_disk_qlinear(&tmp, "l1.v", kv_out, hidden, 22, false, &dev)?,
                o: make_nvfp4_disk_qlinear(&tmp, "l1.o", hidden, q_out, 23, true, &dev)?,
                gate: make_nvfp4_disk_qlinear(&tmp, "l1.gate", inter, hidden, 24, true, &dev)?,
                up: make_nvfp4_disk_qlinear(&tmp, "l1.up", inter, hidden, 25, false, &dev)?,
                down: make_nvfp4_disk_qlinear(&tmp, "l1.down", hidden, inter, 26, true, &dev)?,
            },
        ];

        let x_vec: Vec<f32> = (0..seq * hidden)
            .map(|i| ((i as f32 * 0.13).sin()) * 0.7)
            .collect();
        let x0 = Tensor::from_vec(x_vec, (seq, hidden), &dev)?.to_dtype(dt)?;
        let ang: Vec<f32> = (0..seq * (head_dim / 2))
            .map(|i| (i as f32) * 0.03)
            .collect();
        let rope = kernels::rope_table(&Tensor::from_vec(ang, (seq, head_dim / 2), &dev)?)?;
        let ds_vec: Vec<f32> = (0..seq * hidden)
            .map(|i| ((i as f32 * 0.07).cos()) * 0.1)
            .collect();
        let ds_full = vec![Tensor::from_vec(ds_vec, (seq, hidden), &dev)?.to_dtype(dt)?];

        // Candle reference loop
        let mut x_ref = x0.clone();
        for (i, l) in layers.iter().enumerate() {
            let n = ops::rms_norm(&x_ref, Some(&l.in_norm), eps)?;
            let q = kernels::qk_norm_rope(
                &l.q.forward(&n)?,
                0,
                heads,
                head_dim,
                Some((Some(&l.q_norm), eps)),
                Some(&rope),
                head_dim,
                dt,
            )?;
            let k = kernels::qk_norm_rope(
                &l.k.forward(&n)?,
                0,
                kv_heads,
                head_dim,
                Some((Some(&l.k_norm), eps)),
                Some(&rope),
                head_dim,
                dt,
            )?;
            let v = l.v.forward(&n)?.reshape((seq, kv_heads, head_dim))?;
            let a = ops::attention(&q.unsqueeze(0)?, &k.unsqueeze(0)?, &v.unsqueeze(0)?, true)?
                .reshape((seq, heads * head_dim))?;
            x_ref = (&x_ref + l.o.forward(&a)?)?;
            let n = ops::rms_norm(&x_ref, Some(&l.post_norm), eps)?;
            let g = ops::silu(&l.gate.forward(&n)?)?;
            let u = l.up.forward(&n)?;
            x_ref = (&x_ref + l.down.forward(&(g * u)?)?)?;
            if i < ds_full.len() {
                x_ref = (&x_ref + &ds_full[i])?;
            }
        }

        let x_mlx_async = encode_lm_mlx_inner(&x0, &rope, &ds_full, &layers, heads, kv_heads, head_dim, eps, &dev, true, false)?;
        let x_mlx_sync = encode_lm_mlx_inner(&x0, &rope, &ds_full, &layers, heads, kv_heads, head_dim, eps, &dev, false, true)?;
        assert_eq!(x_mlx_async.dtype(), dt);
        assert_eq!(x_mlx_async.dims(), x_ref.dims());

        let got_async = x_mlx_async.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let got_sync = x_mlx_sync.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let reference = x_ref.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let (cos_a, rel_a) = cos_and_rel(&got_async, &reference);
        let (cos_s, rel_s) = cos_and_rel(&got_sync, &reference);
        let _ = std::fs::remove_dir_all(&tmp);
        assert!(cos_a >= 0.9999 && rel_a < 8e-3, "mlx_text async cos={cos_a}, rel={rel_a}");
        assert!(cos_s >= 0.9999 && rel_s < 8e-3, "mlx_text sync cos={cos_s}, rel={rel_s}");
        assert_eq!(got_async, got_sync);
        Ok(())
    }

    #[test]
    fn mlx_vision_tower_matches_candle_reference() -> Result<()> {
        let dev = crate::backend::new_device(0)?;
        let dt = DType::BF16;
        let (gt, gh, gw) = (2usize, 4usize, 4usize);
        let n = gt * gh * gw; // 32 patches
        let heads = 16usize;
        let hd = 72usize;
        let dim = heads * hd; // 1152
        let ffn = 256usize;
        let out_dim = 256usize;

        let ln_pair = |sz: usize, seed: usize| -> Result<(Tensor, Tensor)> {
            let w: Vec<f32> = (0..sz).map(|i| 0.9 + ((i + seed) % 7) as f32 * 0.03).collect();
            let b: Vec<f32> = (0..sz).map(|i| ((i + seed) as f32 * 0.1).sin() * 0.02).collect();
            Ok((
                Tensor::from_vec(w, sz, &dev)?.to_dtype(dt)?,
                Tensor::from_vec(b, sz, &dev)?.to_dtype(dt)?,
            ))
        };
        let make_block = |seed: u64| -> Result<crate::text::VisionBlock> {
            Ok(crate::text::VisionBlock {
                n1: ln_pair(dim, seed as usize)?,
                n2: ln_pair(dim, seed as usize + 1)?,
                qkv: make_dense_qlinear("qkv", 3 * dim, dim, seed + 2, &dev)?,
                proj: make_dense_qlinear("proj", dim, dim, seed + 3, &dev)?,
                fc1: make_dense_qlinear("fc1", ffn, dim, seed + 4, &dev)?,
                fc2: make_dense_qlinear("fc2", dim, ffn, seed + 5, &dev)?,
            })
        };
        let make_merger = |post_shuffle: bool, seed: u64| -> Result<Merger> {
            let norm_dim = if post_shuffle { dim * 4 } else { dim };
            Ok(Merger {
                norm: ln_pair(norm_dim, seed as usize)?,
                fc1: make_dense_qlinear("m.fc1", ffn, dim * 4, seed + 1, &dev)?,
                fc2: make_dense_qlinear("m.fc2", out_dim, ffn, seed + 2, &dev)?,
                post_shuffle,
            })
        };

        let vision = Vision {
            patch: make_dense_qlinear("patch", dim, dim, 1, &dev)?,
            pos_embed: Tensor::zeros((1, dim), dt, &dev)?,
            blocks: vec![make_block(10)?, make_block(20)?],
            merger: make_merger(false, 30)?,
            deepstack: vec![(0, make_merger(true, 40)?)],
            mlx: std::cell::RefCell::new(None),
        };
        let x0 = Tensor::from_vec(
            (0..n * dim).map(|i| (i as f32 * 0.09).sin() * 0.6).collect::<Vec<_>>(),
            (n, dim),
            &dev,
        )?
        .to_dtype(dt)?;
        let ang: Vec<f32> = (0..n * (hd / 2)).map(|i| (i as f32) * 0.025).collect();
        let rope = kernels::rope_table(&Tensor::from_vec(ang, (n, hd / 2), &dev)?)?;

        let (m_ref, ds_ref) = crate::text::vision_forward_candle(&vision, x0.clone(), &rope, (gt, gh, gw), dt)?;
        let (m_mlx, ds_mlx) = vision_forward_mlx(&vision, &x0, &rope, (gt, gh, gw), heads, hd, &dev, dt)?;

        let (cm, rm) = cos_and_rel(
            &m_mlx.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?,
            &m_ref.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?,
        );
        assert!(cm >= 0.9999 && rm < 8e-3, "vision merger cos={cm} rel={rm}");
        assert_eq!(ds_mlx.len(), ds_ref.len());
        let (cd, rd) = cos_and_rel(
            &ds_mlx[0].to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?,
            &ds_ref[0].to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?,
        );
        assert!(cd >= 0.9999 && rd < 8e-3, "vision deepstack cos={cd} rel={rd}");
        Ok(())
    }

    #[test]
    fn mlx_vision_tower_precached_safetensors_matches_candle_reference() -> Result<()> {
        let dev = crate::backend::new_device(0)?;
        let dt = DType::BF16;
        let (gt, gh, gw) = (1usize, 2usize, 4usize);
        let n = gt * gh * gw;
        let (heads, hd) = (16usize, 72usize);
        let dim = heads * hd; // 1152
        let ffn = 256usize;
        let out_dim = 256usize;

        let mut map = std::collections::HashMap::new();
        let insert_ln = |map: &mut std::collections::HashMap<String, Tensor>, p: &str, sz: usize, seed: usize| -> Result<(Tensor, Tensor)> {
            let w: Vec<f32> = (0..sz).map(|i| 0.9 + ((i + seed) % 7) as f32 * 0.03).collect();
            let b: Vec<f32> = (0..sz).map(|i| ((i + seed) as f32 * 0.1).sin() * 0.02).collect();
            let wt = Tensor::from_vec(w, sz, &Device::Cpu)?.to_dtype(dt)?;
            let bt = Tensor::from_vec(b, sz, &Device::Cpu)?.to_dtype(dt)?;
            map.insert(format!("{p}.weight"), wt.clone());
            map.insert(format!("{p}.bias"), bt.clone());
            Ok((wt.to_device(&dev)?, bt.to_device(&dev)?))
        };
        let insert_lin = |map: &mut std::collections::HashMap<String, Tensor>, p: &str, out_f: usize, in_f: usize, seed: u64| -> Result<QLinear> {
            let ql = make_dense_qlinear(p, out_f, in_f, seed, &Device::Cpu)?;
            map.insert(format!("{p}.weight"), ql.dequant(&Device::Cpu, dt)?);
            if let Some(bias) = &ql.bias {
                map.insert(format!("{p}.bias"), bias.clone());
            }
            make_dense_qlinear(p, out_f, in_f, seed, &dev)
        };

        let patch_in = 64usize;
        let patch_ref = insert_lin(&mut map, "visual.patch_embed.proj", dim, patch_in, 5)?;
        let pos_side = 8usize;
        let pos_ref = Tensor::from_vec(
            (0..pos_side * pos_side * dim)
                .map(|i| ((i as f32) * 0.03).sin() * 0.25)
                .collect::<Vec<_>>(),
            (pos_side * pos_side, dim),
            &Device::Cpu,
        )?
        .to_dtype(dt)?;
        map.insert("visual.pos_embed.weight".to_string(), pos_ref.clone());

        let mut blocks = Vec::new();
        for i in 0..2usize {
            let p = format!("visual.blocks.{i}");
            let seed = 10 + (i as u64) * 10;
            blocks.push(crate::text::VisionBlock {
                n1: insert_ln(&mut map, &format!("{p}.norm1"), dim, seed as usize)?,
                n2: insert_ln(&mut map, &format!("{p}.norm2"), dim, seed as usize + 1)?,
                qkv: insert_lin(&mut map, &format!("{p}.attn.qkv"), 3 * dim, dim, seed + 2)?,
                proj: insert_lin(&mut map, &format!("{p}.attn.proj"), dim, dim, seed + 3)?,
                fc1: insert_lin(&mut map, &format!("{p}.mlp.linear_fc1"), ffn, dim, seed + 4)?,
                fc2: insert_lin(&mut map, &format!("{p}.mlp.linear_fc2"), dim, ffn, seed + 5)?,
            });
        }
        let merger_main = Merger {
            norm: insert_ln(&mut map, "visual.merger.norm", dim, 30)?,
            fc1: insert_lin(&mut map, "visual.merger.linear_fc1", ffn, dim * 4, 31)?,
            fc2: insert_lin(&mut map, "visual.merger.linear_fc2", out_dim, ffn, 32)?,
            post_shuffle: false,
        };
        let ds_merger = Merger {
            norm: insert_ln(&mut map, "visual.deepstack_merger_list.0.norm", dim * 4, 40)?,
            fc1: insert_lin(&mut map, "visual.deepstack_merger_list.0.linear_fc1", ffn, dim * 4, 41)?,
            fc2: insert_lin(&mut map, "visual.deepstack_merger_list.0.linear_fc2", out_dim, ffn, 42)?,
            post_shuffle: true,
        };

        let vision_ref = Vision {
            patch: patch_ref,
            pos_embed: pos_ref.to_device(&dev)?,
            blocks,
            merger: merger_main,
            deepstack: vec![(0, ds_merger)],
            mlx: std::cell::RefCell::new(None),
        };

        let dir = std::env::temp_dir().join(format!("h3_vision_mlx_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;
        let st_path = dir.join("vision.safetensors");
        candle_core::safetensors::save(&map, &st_path)?;

        let sf = SafeFile::open(&st_path)?;
        let vm = VisionMlx::load(&sf, 2, &[0], Dtype::Bfloat16)?;
        let vision_mlx = Vision {
            patch: QLinear::load(&sf, "visual.patch_embed.proj", crate::weights::Placement::Disk, &Device::Cpu, dt)?,
            pos_embed: Tensor::zeros((1, dim), dt, &Device::Cpu)?,
            blocks: vec![],
            merger: Merger {
                norm: (Tensor::zeros(dim, dt, &Device::Cpu)?, Tensor::zeros(dim, dt, &Device::Cpu)?),
                fc1: QLinear::load(&sf, "visual.merger.linear_fc1", crate::weights::Placement::Disk, &Device::Cpu, dt)?,
                fc2: QLinear::load(&sf, "visual.merger.linear_fc2", crate::weights::Placement::Disk, &Device::Cpu, dt)?,
                post_shuffle: false,
            },
            deepstack: vec![],
            mlx: std::cell::RefCell::new(Some(vm)),
        };
        assert!(vision_mlx.blocks.is_empty() && vision_mlx.mlx.borrow().is_some());

        let patches = Tensor::from_vec(
            (0..n * patch_in).map(|i| (i as f32 * 0.09).sin() * 0.6).collect::<Vec<_>>(),
            (n, patch_in),
            &dev,
        )?
        .to_dtype(dt)?;
        let ang: Vec<f32> = (0..n * (hd / 2)).map(|i| (i as f32) * 0.025).collect();
        let rope = kernels::rope_table(&Tensor::from_vec(ang, (n, hd / 2), &dev)?)?;

        let x_ref = (vision_ref.patch.forward(&patches)?
            + crate::text::vision_pos_embed_from_table(&vision_ref.pos_embed, (gt, gh, gw), dt, &dev)?)?;
        let (m_ref, ds_ref) = crate::text::vision_forward_candle(&vision_ref, x_ref, &rope, (gt, gh, gw), dt)?;
        let vm_borrow = vision_mlx.mlx.borrow();
        let (m_mlx, ds_mlx) = vision_encode_full_mlx(
            vm_borrow.as_ref().unwrap(),
            &patches,
            &rope,
            (gt, gh, gw),
            heads,
            hd,
            &dev,
            dt,
        )?;
        let _ = std::fs::remove_dir_all(&dir);

        let (cm, rm) = cos_and_rel(
            &m_mlx.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?,
            &m_ref.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?,
        );
        assert!(cm >= 0.9999 && rm < 8e-3, "precached vision merger cos={cm} rel={rm}");
        assert_eq!(ds_mlx.len(), ds_ref.len());
        let (cd, rd) = cos_and_rel(
            &ds_mlx[0].to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?,
            &ds_ref[0].to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?,
        );
        assert!(cd >= 0.9999 && rd < 8e-3, "precached vision deepstack cos={cd} rel={rd}");
        Ok(())
    }

    #[test]
    fn mlx_text_vision_lazy_load_and_drop() -> Result<()> {
        use crate::text::{Piece, TextEncoder};
        let dev = crate::backend::new_device(0)?;
        let dt = DType::BF16;
        let (vocab, lm_hidden, lm_inter, lm_heads, lm_kv_heads, head_dim) =
            (16usize, 256usize, 512usize, 4usize, 2usize, 64usize);
        let q_out = lm_heads * head_dim;
        let kv_out = lm_kv_heads * head_dim;
        let vis_dim = 1152usize; // 16 * 72
        let vis_ffn = 256usize;
        let patch_in = 3 * 2 * 16 * 16; // 1536

        let mut map = std::collections::HashMap::new();
        let emb_q: Vec<u8> = (0..vocab * lm_hidden).map(|i| ((i * 19 + 3) & 0x3f) as u8).collect();
        let emb_s: Vec<f32> = vec![0.01f32; vocab];
        map.insert("model.embed_tokens.weight".to_string(), Tensor::from_vec(emb_q, (vocab, lm_hidden), &Device::Cpu)?);
        map.insert("model.embed_tokens.weight_scale".to_string(), Tensor::from_vec(emb_s, vocab, &Device::Cpu)?);

        fn put_bf16(
            map: &mut std::collections::HashMap<String, Tensor>,
            name: &str,
            shape: &[usize],
            scale: f32,
            seed: usize,
            dt: DType,
        ) -> Result<()> {
            let n: usize = shape.iter().product();
            let v: Vec<f32> = (0..n)
                .map(|i| (((i + seed * 17) as f32 * 0.07).sin()) * scale)
                .collect();
            map.insert(name.to_string(), Tensor::from_vec(v, shape, &Device::Cpu)?.to_dtype(dt)?);
            Ok(())
        }
        fn put_lin(
            map: &mut std::collections::HashMap<String, Tensor>,
            prefix: &str,
            out_f: usize,
            in_f: usize,
            seed: usize,
            with_bias: bool,
            dt: DType,
        ) -> Result<()> {
            let sc = 0.25 / (in_f as f32).sqrt();
            put_bf16(map, &format!("{prefix}.weight"), &[out_f, in_f], sc, seed, dt)?;
            if with_bias {
                put_bf16(map, &format!("{prefix}.bias"), &[out_f], 0.01, seed + 1, dt)?;
            }
            Ok(())
        }

        map.insert("model.layers.0.input_layernorm.weight".to_string(), Tensor::ones(lm_hidden, dt, &Device::Cpu)?);
        map.insert("model.layers.0.post_attention_layernorm.weight".to_string(), Tensor::ones(lm_hidden, dt, &Device::Cpu)?);
        map.insert("model.layers.0.self_attn.q_norm.weight".to_string(), Tensor::ones(head_dim, dt, &Device::Cpu)?);
        map.insert("model.layers.0.self_attn.k_norm.weight".to_string(), Tensor::ones(head_dim, dt, &Device::Cpu)?);
        put_lin(&mut map, "model.layers.0.self_attn.q_proj", q_out, lm_hidden, 10, false, dt)?;
        put_lin(&mut map, "model.layers.0.self_attn.k_proj", kv_out, lm_hidden, 11, false, dt)?;
        put_lin(&mut map, "model.layers.0.self_attn.v_proj", kv_out, lm_hidden, 12, false, dt)?;
        put_lin(&mut map, "model.layers.0.self_attn.o_proj", lm_hidden, q_out, 13, false, dt)?;
        put_lin(&mut map, "model.layers.0.mlp.gate_proj", lm_inter, lm_hidden, 14, false, dt)?;
        put_lin(&mut map, "model.layers.0.mlp.up_proj", lm_inter, lm_hidden, 15, false, dt)?;
        put_lin(&mut map, "model.layers.0.mlp.down_proj", lm_hidden, lm_inter, 16, false, dt)?;

        put_lin(&mut map, "visual.patch_embed.proj", vis_dim, patch_in, 20, true, dt)?;
        put_bf16(&mut map, "visual.pos_embed.weight", &[16, vis_dim], 0.05, 21, dt)?;
        map.insert("visual.blocks.0.norm1.weight".to_string(), Tensor::ones(vis_dim, dt, &Device::Cpu)?);
        map.insert("visual.blocks.0.norm1.bias".to_string(), Tensor::zeros(vis_dim, dt, &Device::Cpu)?);
        map.insert("visual.blocks.0.norm2.weight".to_string(), Tensor::ones(vis_dim, dt, &Device::Cpu)?);
        map.insert("visual.blocks.0.norm2.bias".to_string(), Tensor::zeros(vis_dim, dt, &Device::Cpu)?);
        put_lin(&mut map, "visual.blocks.0.attn.qkv", 3 * vis_dim, vis_dim, 30, true, dt)?;
        put_lin(&mut map, "visual.blocks.0.attn.proj", vis_dim, vis_dim, 31, true, dt)?;
        put_lin(&mut map, "visual.blocks.0.mlp.linear_fc1", vis_ffn, vis_dim, 32, true, dt)?;
        put_lin(&mut map, "visual.blocks.0.mlp.linear_fc2", vis_dim, vis_ffn, 33, true, dt)?;
        map.insert("visual.merger.norm.weight".to_string(), Tensor::ones(vis_dim, dt, &Device::Cpu)?);
        map.insert("visual.merger.norm.bias".to_string(), Tensor::zeros(vis_dim, dt, &Device::Cpu)?);
        put_lin(&mut map, "visual.merger.linear_fc1", vis_ffn, vis_dim * 4, 40, true, dt)?;
        put_lin(&mut map, "visual.merger.linear_fc2", lm_hidden, vis_ffn, 41, true, dt)?;

        let dir = std::env::temp_dir().join(format!("h3_te_lazy_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;
        let ckpt = dir.join("te.safetensors");
        candle_core::safetensors::save(&map, &ckpt)?;

        let mem = crate::config::Preset::LowRam.config();
        let te = TextEncoder::load(ckpt.to_str().unwrap(), &dev, &mem)?;
        // Must NOT eagerly load VisionMlx
        assert!(te.vision.mlx.borrow().is_none());

        // Text-only prompt: VisionMlx remains None
        let out_txt = te.encode(&[Piece::Token(0), Piece::Token(1), Piece::Token(2)])?;
        assert_eq!(out_txt.hidden.dims(), &[3, lm_hidden]);
        assert!(te.vision.mlx.borrow().is_none());

        // Image prompt: VisionMlx lazily loads, runs vision forward, and auto-drops before LM finishes
        let img = Tensor::zeros((64, 64, 3), DType::F32, &Device::Cpu)?;
        let out_img = te.encode(&[Piece::Token(0), Piece::Image(img), Piece::Token(1)])?;
        assert!(out_img.hidden.dim(0)? > 2);
        assert!(te.vision.mlx.borrow().is_none());

        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn mlx_text_load_precaches_lm_norms_and_async_gpu_nvfp4_matches_sync() -> Result<()> {
        use crate::text::TextEncoder;
        let dev = crate::backend::new_device(0)?;
        let dt = DType::BF16;
        let (vocab, seq, lm_hidden, lm_inter, lm_heads, lm_kv_heads, head_dim) =
            (16usize, 8usize, 256usize, 512usize, 4usize, 2usize, 64usize);
        let q_out = lm_heads * head_dim;
        let kv_out = lm_kv_heads * head_dim;
        let eps = 1e-6f32;
        let vis_dim = 1152usize;
        let vis_ffn = 256usize;
        let patch_in = 3 * 2 * 16 * 16;

        let mut map = std::collections::HashMap::new();
        let emb_q: Vec<u8> = (0..vocab * lm_hidden).map(|i| ((i * 19 + 3) & 0x3f) as u8).collect();
        let emb_s: Vec<f32> = vec![0.01f32; vocab];
        map.insert("model.embed_tokens.weight".to_string(), Tensor::from_vec(emb_q, (vocab, lm_hidden), &Device::Cpu)?);
        map.insert("model.embed_tokens.weight_scale".to_string(), Tensor::from_vec(emb_s, vocab, &Device::Cpu)?);

        let put_norm = |map: &mut std::collections::HashMap<String, Tensor>, name: &str, len: usize, seed: usize| -> Result<Tensor> {
            let v: Vec<f32> = (0..len)
                .map(|i| 0.85 + (((i + seed) % 11) as f32) * 0.03)
                .collect();
            let t = Tensor::from_vec(v, len, &Device::Cpu)?.to_dtype(dt)?;
            map.insert(name.to_string(), t.clone());
            Ok(t)
        };
        let put_nvfp4 = |map: &mut std::collections::HashMap<String, Tensor>,
                         prefix: &str,
                         out_f: usize,
                         in_f: usize,
                         seed: usize,
                         with_pqs: bool|
         -> Result<()> {
            let kp = in_f / 2;
            let q_bytes: Vec<u8> = (0..out_f * kp)
                .map(|i| {
                    let a = ((i * 7 + seed) & 0x07) as u8;
                    let b = ((i * 11 + seed) & 0x07) as u8;
                    (a << 4) | b
                })
                .collect();
            let ncb = (in_f / 16).div_ceil(4);
            let tiles_r = out_f.div_ceil(128);
            let bs_len = tiles_r * ncb * 512;
            let bs_bytes: Vec<u8> = (0..bs_len)
                .map(|i| [0x2c, 0x30, 0x34, 0x38, 0x3c][(i + seed) % 5])
                .collect();
            let pqs_data: Vec<f32> = (0..in_f).map(|i| 0.8 + ((i % 7) as f32) * 0.05).collect();
            map.insert(format!("{prefix}.weight"), Tensor::from_vec(q_bytes, (out_f, kp), &Device::Cpu)?);
            map.insert(format!("{prefix}.weight_scale"), Tensor::from_vec(bs_bytes, bs_len, &Device::Cpu)?);
            map.insert(format!("{prefix}.weight_scale_2"), Tensor::from_slice(&[0.25f32], 1, &Device::Cpu)?);
            if with_pqs {
                map.insert(
                    format!("{prefix}.pre_quant_scale"),
                    Tensor::from_vec(pqs_data, in_f, &Device::Cpu)?.to_dtype(dt)?,
                );
            }
            let comf = serde_json::json!({"format": "nvfp4"}).to_string().into_bytes();
            let comf_len = comf.len();
            map.insert(format!("{prefix}.comfy_quant"), Tensor::from_vec(comf, comf_len, &Device::Cpu)?);
            Ok(())
        };

        let in_norm_cpu = put_norm(&mut map, "model.layers.0.input_layernorm.weight", lm_hidden, 1)?;
        let post_norm_cpu = put_norm(&mut map, "model.layers.0.post_attention_layernorm.weight", lm_hidden, 2)?;
        let q_norm_cpu = put_norm(&mut map, "model.layers.0.self_attn.q_norm.weight", head_dim, 3)?;
        let k_norm_cpu = put_norm(&mut map, "model.layers.0.self_attn.k_norm.weight", head_dim, 4)?;
        put_nvfp4(&mut map, "model.layers.0.self_attn.q_proj", q_out, lm_hidden, 10, true)?;
        put_nvfp4(&mut map, "model.layers.0.self_attn.k_proj", kv_out, lm_hidden, 11, true)?;
        put_nvfp4(&mut map, "model.layers.0.self_attn.v_proj", kv_out, lm_hidden, 12, false)?;
        put_nvfp4(&mut map, "model.layers.0.self_attn.o_proj", lm_hidden, q_out, 13, true)?;
        put_nvfp4(&mut map, "model.layers.0.mlp.gate_proj", lm_inter, lm_hidden, 14, true)?;
        put_nvfp4(&mut map, "model.layers.0.mlp.up_proj", lm_inter, lm_hidden, 15, false)?;
        put_nvfp4(&mut map, "model.layers.0.mlp.down_proj", lm_hidden, lm_inter, 16, true)?;

        // Minimal vision weights required by TextEncoder::load
        map.insert("visual.patch_embed.proj.weight".to_string(), Tensor::zeros((vis_dim, patch_in), dt, &Device::Cpu)?);
        map.insert("visual.pos_embed.weight".to_string(), Tensor::zeros((16, vis_dim), dt, &Device::Cpu)?);
        map.insert("visual.blocks.0.norm1.weight".to_string(), Tensor::ones(vis_dim, dt, &Device::Cpu)?);
        map.insert("visual.blocks.0.norm1.bias".to_string(), Tensor::zeros(vis_dim, dt, &Device::Cpu)?);
        map.insert("visual.blocks.0.norm2.weight".to_string(), Tensor::ones(vis_dim, dt, &Device::Cpu)?);
        map.insert("visual.blocks.0.norm2.bias".to_string(), Tensor::zeros(vis_dim, dt, &Device::Cpu)?);
        map.insert("visual.blocks.0.attn.qkv.weight".to_string(), Tensor::zeros((3 * vis_dim, vis_dim), dt, &Device::Cpu)?);
        map.insert("visual.blocks.0.attn.proj.weight".to_string(), Tensor::zeros((vis_dim, vis_dim), dt, &Device::Cpu)?);
        map.insert("visual.blocks.0.mlp.linear_fc1.weight".to_string(), Tensor::zeros((vis_ffn, vis_dim), dt, &Device::Cpu)?);
        map.insert("visual.blocks.0.mlp.linear_fc2.weight".to_string(), Tensor::zeros((vis_dim, vis_ffn), dt, &Device::Cpu)?);
        map.insert("visual.merger.norm.weight".to_string(), Tensor::ones(vis_dim, dt, &Device::Cpu)?);
        map.insert("visual.merger.norm.bias".to_string(), Tensor::zeros(vis_dim, dt, &Device::Cpu)?);
        map.insert("visual.merger.linear_fc1.weight".to_string(), Tensor::zeros((vis_ffn, vis_dim * 4), dt, &Device::Cpu)?);
        map.insert("visual.merger.linear_fc2.weight".to_string(), Tensor::zeros((lm_hidden, vis_ffn), dt, &Device::Cpu)?);

        let dir = std::env::temp_dir().join(format!("h3_te_norms_nvfp4_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;
        let ckpt = dir.join("te_nvfp4.safetensors");
        candle_core::safetensors::save(&map, &ckpt)?;

        let mem = crate::config::Preset::LowRam.config();
        let te = TextEncoder::load(ckpt.to_str().unwrap(), &dev, &mem)?;
        assert_eq!(te.layers.len(), 1);
        assert!(te.layers[0].mlx_norms.is_some());
        assert!(te.layers[0].in_norm.device().is_cpu());
        assert!(te.layers[0].post_norm.device().is_cpu());
        assert!(te.layers[0].q_norm.device().is_cpu());
        assert!(te.layers[0].k_norm.device().is_cpu());

        // Verify DiskNvfp4Spec::prefetch_decode_cpu emits GpuParts and matches Candle dequant
        let spec = te.layers[0].q.disk_nvfp4_spec().context("expected DiskNvfp4Spec")?;
        let prefetched = spec.prefetch_decode_cpu()?;
        if apple::gpu_nvfp4_enabled() {
            match prefetched {
                crate::weights::PrefetchedNvfp4::GpuParts {
                    q_bytes,
                    scales,
                    n,
                    kp,
                } => {
                    assert_eq!(q_bytes.len(), n * kp);
                    assert_eq!(scales.len(), n * ((2 * kp) / 16));
                    let w_mlx = apple::nvfp4_dequant_to_mlx_from_parts(&q_bytes, &scales, n, kp, Dtype::Bfloat16)?;
                    let w_mlx_candle = apple::tensor(&w_mlx, &dev, dt)?;
                    let w_ref = te.layers[0].q.dequant(&dev, dt)?;
                    let (cw, rw) = cos_and_rel(
                        &w_mlx_candle.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?,
                        &w_ref.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?,
                    );
                    assert!(cw >= 0.9999 && rw < 1e-4, "nvfp4 parts cos={cw} rel={rw}");
                }
                crate::weights::PrefetchedNvfp4::CpuBf16(_) => {
                    anyhow::bail!("expected GpuParts when gpu_nvfp4_enabled() is true");
                }
            }
        }

        let x0 = Tensor::from_vec(
            (0..seq * lm_hidden).map(|i| ((i as f32 * 0.13).sin()) * 0.7).collect::<Vec<_>>(),
            (seq, lm_hidden),
            &dev,
        )?
        .to_dtype(dt)?;
        let ang: Vec<f32> = (0..seq * (head_dim / 2)).map(|i| (i as f32) * 0.03).collect();
        let rope = kernels::rope_table(&Tensor::from_vec(ang, (seq, head_dim / 2), &dev)?)?;

        // Candle reference using norms on `dev`
        let in_n = in_norm_cpu.to_device(&dev)?;
        let post_n = post_norm_cpu.to_device(&dev)?;
        let q_n = q_norm_cpu.to_device(&dev)?;
        let k_n = k_norm_cpu.to_device(&dev)?;
        let l = &te.layers[0];
        let n = ops::rms_norm(&x0, Some(&in_n), eps)?;
        let q = kernels::qk_norm_rope(&l.q.forward(&n)?, 0, lm_heads, head_dim, Some((Some(&q_n), eps)), Some(&rope), head_dim, dt)?;
        let k = kernels::qk_norm_rope(&l.k.forward(&n)?, 0, lm_kv_heads, head_dim, Some((Some(&k_n), eps)), Some(&rope), head_dim, dt)?;
        let v = l.v.forward(&n)?.reshape((seq, lm_kv_heads, head_dim))?;
        let a = ops::attention(&q.unsqueeze(0)?, &k.unsqueeze(0)?, &v.unsqueeze(0)?, true)?.reshape((seq, lm_heads * head_dim))?;
        let x_mid = (&x0 + l.o.forward(&a)?)?;
        let n = ops::rms_norm(&x_mid, Some(&post_n), eps)?;
        let x_ref = (&x_mid + l.down.forward(&(ops::silu(&l.gate.forward(&n)?)? * l.up.forward(&n)?)?)?)?;

        let x_async = encode_lm_mlx_inner(&x0, &rope, &[], &te.layers, lm_heads, lm_kv_heads, head_dim, eps, &dev, true, false)?;
        let x_sync = encode_lm_mlx_inner(&x0, &rope, &[], &te.layers, lm_heads, lm_kv_heads, head_dim, eps, &dev, false, true)?;
        let got_async = x_async.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let got_sync = x_sync.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let reference = x_ref.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let (cos_a, rel_a) = cos_and_rel(&got_async, &reference);
        let _ = std::fs::remove_dir_all(&dir);
        assert!(cos_a >= 0.9999 && rel_a < 8e-3, "async gpu nvfp4 + cached norms cos={cos_a} rel={rel_a}");
        assert_eq!(got_async, got_sync);
        Ok(())
    }
}
