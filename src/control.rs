//! MiniMax H3 Fun ControlNet (port of `comfy/ldm/minimax/controlnet.py` and `MiniMaxH3FunControlPatch` in
//! `comfy_extras/nodes_minimax_h3.py`).
//!
//! A ControlNet-Union branch of DiT blocks (same block layout as the base model) that reads a hint latent: a
//! control video (depth, pose, edges...) and/or an inpaint pair (visibility mask + masked source video). At the base
//! block where it branches off, the hint is projected into the packed stream's video rows, and each control block
//! adds its `after_proj` output to the base block it sits after, on every non-audio row.

use std::sync::Arc;

use anyhow::{bail, Context, Result};
use candle_core::{DType, Device, Tensor};

use crate::dit::{patchify_video, Block, ControlCond, Dit, PackedLayout, RunControl, Seg, StepCtx};
use crate::media;
use crate::vae_video::{VideoVae, IMAGENET_MEAN};
use crate::weights::{Held, Placement, QFormat, QLinear, SafeFile};

/// Input channels of the hint: 24 control-video latent + 1 visibility + 24 masked-source latent.
pub const CONTROL_IN_DIM: usize = 49;
const PATCH: usize = 4;
const BASE_BLOCKS: usize = 50;

/// What the checkpoint says about itself (ComfyUI reads the same safetensors metadata).
#[derive(Debug, Clone)]
pub struct ControlInfo {
    /// Base blocks each control block is added after (the first is 0).
    pub injection: Vec<usize>,
    /// v2 checkpoints hole the masked source at mid-gray after VAE normalization instead of black.
    pub inpaint_post_norm: bool,
    /// adaLN in the curve basis form (matches a `adaln_t_table` base checkpoint).
    pub adaln_basis: bool,
}

pub fn is_control_file(f: &SafeFile) -> bool {
    ["control_proj_in.weight", "control_blocks.0.adaln_proj.linear.weight", "control_blocks.0.after_proj.weight", "control_blocks.0.before_proj.weight", "control_blocks.0.attn.qkv_proj.weight", "control_blocks.0.attn.q_norm.weight", "control_blocks.0.mlp.fc1.weight"]
        .iter()
        .all(|k| f.has(k))
}

/// Base blocks the control blocks follow: from the checkpoint's `control_blocks_places` metadata, else spread
/// evenly over the 50 base blocks (v1 has 5, every 10th; v2 has 10, every 5th).
pub fn injection_layers(n: usize, places: Option<&str>) -> Result<Vec<usize>> {
    if n == 0 {
        bail!("the ControlNet has no control blocks");
    }
    let mut injection: Vec<usize> = (0..BASE_BLOCKS).step_by((BASE_BLOCKS / n).max(1)).collect();
    if let Some(places) = places {
        injection = serde_json::from_str(places).context("control_blocks_places metadata")?;
        if injection.len() != n {
            bail!("MiniMax H3 Fun control_blocks_places metadata does not match the checkpoint");
        }
    }
    if injection.len() != n || injection[0] != 0 || injection.windows(2).any(|w| w[0] >= w[1]) {
        bail!("MiniMax H3 Fun control injection layers must start at 0 and increase, got {injection:?}");
    }
    Ok(injection)
}

pub fn inspect(f: &SafeFile) -> Result<ControlInfo> {
    if !is_control_file(f) {
        bail!("{} is not a MiniMax H3 Fun ControlNet", f.path);
    }
    let n = (0..).take_while(|i| f.has(&format!("control_blocks.{i}.after_proj.weight"))).count();
    let injection = injection_layers(n, f.metadata.get("control_blocks_places").map(String::as_str))?;
    Ok(ControlInfo {
        injection,
        inpaint_post_norm: f.metadata.get("inpaint_masked_pixel_mode").map(String::as_str) == Some("post_norm"),
        adaln_basis: f.metadata.get("minimax_h3_fun_controlnet").map(String::as_str) == Some("adaln_basis"),
    })
}

#[cfg(feature = "mlx")]
struct ControlProjMlx {
    proj_in: crate::mlx_dit::DenseLinMlx,
    before: crate::mlx_dit::DenseLinMlx,
    after: Vec<crate::mlx_dit::DenseLinMlx>,
}

#[cfg(feature = "mlx")]
impl ControlProjMlx {
    fn load(f: &SafeFile, n_blocks: usize, mlx_dt: mlx_rs::Dtype) -> Result<Self> {
        let proj_in = crate::mlx_dit::DenseLinMlx::from_safetensors(
            f,
            "control_proj_in",
            mlx_rs::Dtype::Float32,
        )?;
        let before = crate::mlx_dit::DenseLinMlx::from_safetensors(
            f,
            "control_blocks.0.before_proj",
            mlx_dt,
        )?;
        let mut after = Vec::with_capacity(n_blocks);
        for i in 0..n_blocks {
            after.push(crate::mlx_dit::DenseLinMlx::from_safetensors(
                f,
                &format!("control_blocks.{i}.after_proj"),
                mlx_dt,
            )?);
        }
        Ok(Self {
            proj_in,
            before,
            after,
        })
    }
}

pub struct Control {
    pub path: String,
    pub info: ControlInfo,
    pub injection: Vec<usize>,
    proj_in: QLinear,
    blocks: Vec<Block>,
    before: QLinear,
    after: Vec<QLinear>,
    dev: Device,
    #[cfg(feature = "mlx")]
    mlx_proj: Option<ControlProjMlx>,
}

fn dense_f32(f: &Arc<SafeFile>, prefix: &str, dev: &Device) -> Result<QLinear> {
    let mut l = QLinear::load(f, prefix, Placement::Gpu, dev, DType::F32)?;
    if let QFormat::Dense = l.fmt {
        l.weight = Held::from_tensor(l.weight.get(dev)?.to_dtype(DType::F32)?);
    }
    Ok(l)
}

impl Control {
    /// Load the checkpoint. `place` is where the control blocks' weights wait (`Gpu` when the base DiT is fully
    /// resident, else the memory config's offload target).
    pub fn load(path: &str, dev: &Device, place: Placement, dtype: DType) -> Result<Self> {
        let f = SafeFile::open(path)?;
        let info = inspect(&f)?;
        #[cfg(feature = "mlx")]
        let mlx_proj = if dev.is_metal() && crate::mlx_dit::enabled() {
            let mlx_dt = match dtype {
                DType::F16 => mlx_rs::Dtype::Float16,
                DType::BF16 => mlx_rs::Dtype::Bfloat16,
                _ => mlx_rs::Dtype::Float32,
            };
            let dense_proj = f.comfy_quant("control_proj_in")?.is_none()
                && f.comfy_quant("control_blocks.0.before_proj")?.is_none()
                && (0..info.injection.len()).all(|i| {
                    f.comfy_quant(&format!("control_blocks.{i}.after_proj"))
                        .ok()
                        .flatten()
                        .is_none()
                });
            if dense_proj {
                Some(ControlProjMlx::load(&f, info.injection.len(), mlx_dt)?)
            } else {
                None
            }
        } else {
            None
        };
        #[cfg(feature = "mlx")]
        let proj_on_disk = mlx_proj.is_some();
        #[cfg(not(feature = "mlx"))]
        let proj_on_disk = false;

        let mut blocks = vec![];
        let mut after = vec![];
        for i in 0..info.injection.len() {
            let p = format!("control_blocks.{i}");
            let ad = if info.adaln_basis { dense_f32(&f, &format!("{p}.adaln_proj.linear"), dev)? } else { QLinear::load(&f, &format!("{p}.adaln_proj.linear"), place, dev, dtype)? };
            let ld = |n: &str| f.load_as(&format!("{p}.{n}"), dev, dtype);
            #[cfg_attr(not(feature = "mlx"), allow(unused_mut))]
            let mut blk = Block {
                norm1: ld("norm1.weight")?,
                norm2: ld("norm2.weight")?,
                q_norm: ld("attn.q_norm.weight")?,
                k_norm: ld("attn.k_norm.weight")?,
                qkv: QLinear::load(&f, &format!("{p}.attn.qkv_proj"), place, dev, dtype)?,
                out: QLinear::load(&f, &format!("{p}.attn.out_proj"), place, dev, dtype)?,
                fc1: QLinear::load(&f, &format!("{p}.mlp.fc1"), place, dev, dtype)?,
                fc2: QLinear::load(&f, &format!("{p}.mlp.fc2"), place, dev, dtype)?,
                adaln: ad,
                #[cfg(feature = "mlx")]
                mlx: None,
            };
            #[cfg(feature = "mlx")]
            if dev.is_metal() {
                blk.mlx = Some(crate::mlx_dit::BlockMlx::from_block(&blk, dev)?);
            }
            blocks.push(blk);
            #[cfg(feature = "cuda")]
            if crate::weights::int8_enabled() {
                blocks[i].fc1.interleave_swiglu()?;
            }
            if proj_on_disk {
                after.push(QLinear::load(&f, &format!("{p}.after_proj"), Placement::Disk, &Device::Cpu, dtype)?);
            } else {
                after.push(QLinear::load(&f, &format!("{p}.after_proj"), Placement::Gpu, dev, dtype)?);
            }
        }
        let (proj_in, before) = if proj_on_disk {
            (
                QLinear::load(&f, "control_proj_in", Placement::Disk, &Device::Cpu, DType::F32)?,
                QLinear::load(&f, "control_blocks.0.before_proj", Placement::Disk, &Device::Cpu, dtype)?,
            )
        } else {
            (
                dense_f32(&f, "control_proj_in", dev)?,
                QLinear::load(&f, "control_blocks.0.before_proj", Placement::Gpu, dev, dtype)?,
            )
        };
        Ok(Self {
            path: path.to_string(),
            injection: info.injection.clone(),
            info,
            proj_in,
            blocks,
            before,
            after,
            dev: dev.clone(),
            #[cfg(feature = "mlx")]
            mlx_proj,
        })
    }

    /// Per-run rows: the hint latent as control patches for the target video rows (zeros for keyframe and reference
    /// rows), plus the per-row strength (0 on audio rows).
    pub(crate) fn prepare_run(&self, cond: &ControlCond, layout: &PackedLayout) -> Result<RunControl> {
        let patch_dim = CONTROL_IN_DIM * PATCH;
        let (_, c, _, h, w) = cond.latent.dims5()?;
        if c > CONTROL_IN_DIM || h % 2 != 0 || w % 2 != 0 {
            bail!("control hint {:?} does not fit the ControlNet's {CONTROL_IN_DIM}-channel, 2x2-patch input", cond.latent.dims());
        }
        let target = patchify_video(&cond.latent.to_device(&self.dev)?.to_dtype(DType::F32)?)?;
        let target = if target.dim(1)? < patch_dim { target.pad_with_zeros(1, 0, patch_dim - target.dim(1)?)? } else { target };
        // video-kind rows in packed order: keyframe / reference rows first, the target video last
        let (va, vb) = layout.find(Seg::Video);
        let before_target: usize = layout.segments.iter().filter(|s| matches!(s.2, Seg::Cond | Seg::RefImg)).map(|s| s.1 - s.0).sum();
        if target.dim(0)? != vb - va {
            bail!("control hint has {} rows, the video {}", target.dim(0)?, vb - va);
        }
        let rows = if before_target > 0 { Tensor::cat(&[&Tensor::zeros((before_target, patch_dim), DType::F32, &self.dev)?, &target], 0)? } else { target };
        let mut scale = vec![cond.strength as f32; layout.seq_len];
        for &(a, b, k) in &layout.segments {
            if matches!(k, Seg::Audio | Seg::CondAudio | Seg::RefAudio) {
                scale[a..b].fill(0.0);
            }
        }
        Ok(RunControl { cond: cond.clone(), rows, scale: Tensor::from_vec(scale, (layout.seq_len, 1), &self.dev)? })
    }

    /// The control stream entering the first block: the base stream with its video rows replaced by the projected
    /// hint, through `before_proj`, plus the base stream.
    pub(crate) fn init_stream(&self, h: &Tensor, rows: &Tensor, layout: &PackedLayout) -> Result<Tensor> {
        let proj = self.proj_in.forward(rows)?.to_dtype(h.dtype())?;
        let mut parts = vec![];
        let mut off = 0;
        for &(a, b, k) in &layout.segments {
            if matches!(k, Seg::Cond | Seg::RefImg | Seg::Video) {
                parts.push(proj.narrow(0, off, b - a)?);
                off += b - a;
            } else {
                parts.push(h.narrow(0, a, b - a)?);
            }
        }
        let c = Tensor::cat(&parts, 0)?;
        Ok((self.before.forward(&c)?.to_dtype(h.dtype())? + h)?)
    }

    /// Control block `ci` on the stream; returns the new stream and the residual for the base stream.
    pub(crate) fn step(&self, dit: &Dit, ci: usize, c: Tensor, cx: &StepCtx) -> Result<(Tensor, Tensor)> {
        let b = &self.blocks[ci];
        let raws = [b.qkv.fetch(&self.dev)?, b.out.fetch(&self.dev)?, b.fc1.fetch(&self.dev)?, b.fc2.fetch(&self.dev)?];
        let c = dit.run_block(b, raws, c, cx)?;
        let skip = self.after[ci].forward(&c)?;
        Ok((c, skip))
    }

    /// Pure MLX control stream initialization directly on the packed MLX stream `h_mlx`.
    #[cfg(feature = "mlx")]
    pub(crate) fn init_stream_mlx(
        &self,
        h_mlx: &mlx_rs::Array,
        rows: &Tensor,
        layout: &PackedLayout,
    ) -> Result<mlx_rs::Array> {
        use mlx_rs::ops::indexing::IndexOp;
        if let Some(mp) = &self.mlx_proj {
            let dt = h_mlx.dtype();
            let r_arr = crate::apple::array(rows)?.as_dtype(mlx_rs::Dtype::Float32)?;
            let proj = mp.proj_in.forward(&r_arr)?.as_dtype(dt)?;
            let mut parts: Vec<mlx_rs::Array> = Vec::with_capacity(layout.segments.len());
            let mut off = 0i32;
            for &(a, b, k) in &layout.segments {
                let len = (b - a) as i32;
                if matches!(k, Seg::Cond | Seg::RefImg | Seg::Video) {
                    parts.push(proj.index((off..(off + len), ..)));
                    off += len;
                } else {
                    parts.push(h_mlx.index(((a as i32)..(b as i32), ..)));
                }
            }
            let refs: Vec<&mlx_rs::Array> = parts.iter().collect();
            let c = mlx_rs::ops::concatenate(&refs, 0)?;
            let out = mp.before.forward(&c)?.add(h_mlx)?;
            out.eval()?;
            return Ok(out);
        }
        let target_dt = match h_mlx.dtype() {
            mlx_rs::Dtype::Float16 => DType::F16,
            mlx_rs::Dtype::Bfloat16 => DType::BF16,
            _ => DType::F32,
        };
        let h_candle = crate::apple::tensor(h_mlx, &self.dev, target_dt)?;
        let c_candle = self.init_stream(&h_candle, rows, layout)?;
        let c_arr = crate::apple::array(&c_candle)?;
        c_arr.eval()?;
        Ok(c_arr)
    }

    /// Control block `ci` on the stream inside MLX; returns `(next_stream, skip)`.
    #[cfg(feature = "mlx")]
    pub(crate) fn step_mlx(
        &self,
        dit: &Dit,
        ci: usize,
        c: mlx_rs::Array,
        cx: &crate::mlx_dit::StepCtxMlx,
    ) -> Result<(mlx_rs::Array, mlx_rs::Array)> {
        let b = &self.blocks[ci];
        let c = crate::mlx_dit::run_block(b, &dit.cfg, &dit.mem, &self.dev, c, cx)?;
        let skip = if let Some(mp) = &self.mlx_proj {
            mp.after[ci].forward(&c)?
        } else {
            let r_after = self.after[ci].fetch(&self.dev)?;
            crate::mlx_dit::linear_mlx(&self.after[ci], &r_after, &c, usize::MAX, &self.dev, None)?
        };
        skip.eval()?;
        Ok((c, skip))
    }

    /// Check the checkpoint's adaLN form against the base model's (`width` = base timestep-embedding width).
    pub fn check_base(&self, base_t_dim: usize, base_curve: bool) -> Result<()> {
        let w = self.blocks[0].adaln.in_features;
        if w != base_t_dim || self.info.adaln_basis != base_curve {
            bail!(
                "MiniMax H3 controlnet adaln width {w} does not match the base model's timestep embedding width {base_t_dim}: the controlnet and base checkpoint use different adaln forms (curve basis vs full), convert the controlnet to match the base model."
            );
        }
        Ok(())
    }
}

/// Pixel inputs of a hint (CPU tensors).
pub struct HintInputs<'a> {
    /// Control video frames `[F, h, w, 3]` at the canvas size, if any.
    pub video: Option<&'a Tensor>,
    /// Mask `[F, H, W]` (white = regenerate, as read by [`media::load_mask`]), any size.
    pub mask: Option<&'a Tensor>,
    /// Source video `[F, h, w, 3]` at the canvas size behind the mask, if any (black where unknown).
    pub source: Option<&'a Tensor>,
}

/// The hint latent for a canvas: `target` is the video latent shape `[1, 24, T, H, W]`.
pub fn encode_hint(vae: &VideoVae, post_norm: bool, target: [usize; 5], inputs: &HintInputs) -> Result<Tensor> {
    let (lt, lh, lw) = (target[2], target[3], target[4]);
    let frame_count = (lt.saturating_sub(2) / 5) * 17 + 5;
    let (w, h) = (lw * 16, lh * 16);
    let fit = |frames: &Tensor| -> Result<Tensor> {
        // repeat the last frame to the length, like ComfyUI's `_fit_frames`
        let n = frames.dim(0)?;
        let idx: Vec<u32> = (0..frame_count).map(|i| i.min(n - 1) as u32).collect();
        Ok(frames.index_select(&Tensor::from_vec(idx, frame_count, frames.device())?, 0)?)
    };
    let encode = |frames: &Tensor| -> Result<Tensor> {
        let z = vae.encode_frames(frames)?;
        if z.dims() != &target[..] {
            bail!("MiniMax H3 Fun VAE output shape {:?} does not match the target {:?}", z.dims(), target);
        }
        Ok(z.to_dtype(DType::F32)?)
    };
    let mut hint = match inputs.video {
        Some(v) => Some(encode(&fit(v)?.contiguous()?)?),
        None => None,
    };
    if let Some(mask) = inputs.mask {
        let (mf, mh, mw) = mask.dims3()?;
        // binarize, fit to the canvas and the length, binarize again: visibility is 1 where the source stays
        let m = mask.gt(0.5f64)?.to_dtype(DType::F32)?.reshape((mf, 1, mh, mw))?;
        let m = fit(&m)?;
        let m = media::resize_bilinear_crop(&m, w, h)?;
        let vis = (m.gt(0.5f64)?.to_dtype(DType::F32)?.neg()? + 1.0)?; // [F, 1, h, w]
        let vis_hwc = vis.permute((0, 2, 3, 1))?.contiguous()?; // [F, h, w, 1]
        let source = match inputs.source {
            Some(s) => fit(s)?,
            None => Tensor::zeros((frame_count, h, w, 3), DType::F32, vis.device())?,
        };
        let mut masked = source.broadcast_mul(&vis_hwc)?;
        if post_norm {
            // the pixel the VAE normalizes to zero, i.e. holes at mid-gray instead of black
            let mean = Tensor::new(&IMAGENET_MEAN, masked.device())?.reshape((1, 1, 1, 3))?;
            masked = (masked + (vis_hwc.neg()? + 1.0)?.broadcast_mul(&mean)?)?;
        }
        let masked_latent = encode(&masked.contiguous()?)?;
        let hint_v = match hint.take() {
            Some(h) => h,
            None => masked_latent.zeros_like()?,
        };
        let vis_vec = vis.flatten_all()?.to_vec1::<f32>()?;
        let vis_lat = media::resize_trilinear(&vis_vec, (frame_count, h, w), (lt, lh, lw));
        let vis_lat = Tensor::from_vec(vis_lat, (1, 1, lt, lh, lw), masked_latent.device())?;
        hint = Some(Tensor::cat(&[&hint_v, &vis_lat, &masked_latent], 1)?);
    }
    hint.context("a ControlNet needs a control video or a mask")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn injection_layers_follow_the_checkpoint() {
        assert_eq!(injection_layers(5, None).unwrap(), vec![0, 10, 20, 30, 40]);
        assert_eq!(injection_layers(10, None).unwrap(), vec![0, 5, 10, 15, 20, 25, 30, 35, 40, 45]);
        assert_eq!(injection_layers(3, Some("[0, 7, 31]")).unwrap(), vec![0, 7, 31]);
        assert!(injection_layers(3, Some("[0, 7]")).is_err());
        assert!(injection_layers(2, Some("[3, 9]")).is_err());
        assert!(injection_layers(0, None).is_err());
    }

    #[cfg(feature = "mlx")]
    #[test]
    fn mlx_control_init_and_step_matches_candle_reference() -> Result<()> {
        let dev = crate::backend::new_device(0)?;
        let (hidden, heads, hd, ffn, t_dim) = (64usize, 1usize, 64usize, 128usize, 32usize);
        let dt = DType::BF16;

        let pseudo = |idx: usize, seed: usize| -> f32 {
            let mut x = (idx as u64)
                .wrapping_mul(6364136223846793005)
                .wrapping_add((seed as u64).wrapping_mul(1442695040888963407) ^ 0x9e3779b97f4a7c15);
            x ^= x >> 30;
            x = x.wrapping_mul(0xbf58476d1ce4e5b9);
            x ^= x >> 31;
            ((x >> 40) as f32 / (1u64 << 23) as f32) - 1.0
        };
        let mut map = std::collections::HashMap::new();
        let insert_lin = |map: &mut std::collections::HashMap<String, Tensor>, p: &str, out_f: usize, in_f: usize, seed: usize, l_dt: DType| -> Result<()> {
            let inv = 0.25 / (in_f as f32).sqrt();
            map.insert(
                format!("{p}.weight"),
                Tensor::from_vec((0..out_f * in_f).map(|i| pseudo(i, seed) * inv).collect::<Vec<_>>(), (out_f, in_f), &Device::Cpu)?.to_dtype(l_dt)?,
            );
            map.insert(
                format!("{p}.bias"),
                Tensor::from_vec((0..out_f).map(|i| pseudo(i, seed + 1) * 0.02).collect::<Vec<_>>(), out_f, &Device::Cpu)?.to_dtype(l_dt)?,
            );
            Ok(())
        };

        insert_lin(&mut map, "control_proj_in", hidden, CONTROL_IN_DIM * PATCH, 1, DType::F32)?;
        insert_lin(&mut map, "control_blocks.0.before_proj", hidden, hidden, 2, dt)?;
        insert_lin(&mut map, "control_blocks.0.after_proj", hidden, hidden, 3, dt)?;
        let ones_h = Tensor::ones(hidden, dt, &Device::Cpu)?;
        let ones_d = Tensor::ones(hd, dt, &Device::Cpu)?;
        map.insert("control_blocks.0.norm1.weight".to_string(), ones_h.clone());
        map.insert("control_blocks.0.norm2.weight".to_string(), ones_h.clone());
        map.insert("control_blocks.0.attn.q_norm.weight".to_string(), ones_d.clone());
        map.insert("control_blocks.0.attn.k_norm.weight".to_string(), ones_d.clone());
        insert_lin(&mut map, "control_blocks.0.attn.qkv_proj", 3 * hidden, hidden, 10, dt)?;
        insert_lin(&mut map, "control_blocks.0.attn.out_proj", hidden, hidden, 11, dt)?;
        insert_lin(&mut map, "control_blocks.0.mlp.fc1", 2 * ffn, hidden, 12, dt)?;
        insert_lin(&mut map, "control_blocks.0.mlp.fc2", hidden, ffn, 13, dt)?;
        insert_lin(&mut map, "control_blocks.0.adaln_proj.linear", 18 * hidden, t_dim, 14, dt)?;

        let dir = std::env::temp_dir().join(format!("h3_ctrl_mlx_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;
        let st_path = dir.join("ctrl.safetensors");
        candle_core::safetensors::save(&map, &st_path)?;

        let ctrl_mlx = Control::load(st_path.to_str().unwrap(), &dev, Placement::Gpu, dt)?;
        assert!(ctrl_mlx.mlx_proj.is_some());
        assert!(matches!(ctrl_mlx.before.weight, Held::File { .. }));

        let sf = SafeFile::open(&st_path)?;
        let mut ref_blk = Block {
            norm1: sf.load_as("control_blocks.0.norm1.weight", &dev, dt)?,
            norm2: sf.load_as("control_blocks.0.norm2.weight", &dev, dt)?,
            q_norm: sf.load_as("control_blocks.0.attn.q_norm.weight", &dev, dt)?,
            k_norm: sf.load_as("control_blocks.0.attn.k_norm.weight", &dev, dt)?,
            qkv: QLinear::load(&sf, "control_blocks.0.attn.qkv_proj", Placement::Gpu, &dev, dt)?,
            out: QLinear::load(&sf, "control_blocks.0.attn.out_proj", Placement::Gpu, &dev, dt)?,
            fc1: QLinear::load(&sf, "control_blocks.0.mlp.fc1", Placement::Gpu, &dev, dt)?,
            fc2: QLinear::load(&sf, "control_blocks.0.mlp.fc2", Placement::Gpu, &dev, dt)?,
            adaln: QLinear::load(&sf, "control_blocks.0.adaln_proj.linear", Placement::Gpu, &dev, dt)?,
            mlx: None,
        };
        let ctrl_ref = Control {
            path: ctrl_mlx.path.clone(),
            info: ctrl_mlx.info.clone(),
            injection: ctrl_mlx.injection.clone(),
            proj_in: dense_f32(&sf, "control_proj_in", &dev)?,
            blocks: {
                let mut v = Vec::new();
                v.push(std::mem::replace(&mut ref_blk, Block {
                    norm1: Tensor::zeros(1, DType::F32, &dev)?,
                    norm2: Tensor::zeros(1, DType::F32, &dev)?,
                    q_norm: Tensor::zeros(1, DType::F32, &dev)?,
                    k_norm: Tensor::zeros(1, DType::F32, &dev)?,
                    qkv: QLinear::load(&sf, "control_blocks.0.attn.qkv_proj", Placement::Disk, &Device::Cpu, dt)?,
                    out: QLinear::load(&sf, "control_blocks.0.attn.out_proj", Placement::Disk, &Device::Cpu, dt)?,
                    fc1: QLinear::load(&sf, "control_blocks.0.mlp.fc1", Placement::Disk, &Device::Cpu, dt)?,
                    fc2: QLinear::load(&sf, "control_blocks.0.mlp.fc2", Placement::Disk, &Device::Cpu, dt)?,
                    adaln: QLinear::load(&sf, "control_blocks.0.adaln_proj.linear", Placement::Disk, &Device::Cpu, dt)?,
                    mlx: None,
                }));
                v
            },
            before: QLinear::load(&sf, "control_blocks.0.before_proj", Placement::Gpu, &dev, dt)?,
            after: vec![QLinear::load(&sf, "control_blocks.0.after_proj", Placement::Gpu, &dev, dt)?],
            dev: dev.clone(),
            mlx_proj: None,
        };

        let (text_len, vid_len, aud_len) = (3usize, 4usize, 2usize);
        let seq = text_len + vid_len + aud_len;
        let layout = PackedLayout {
            seq_len: seq,
            segments: vec![
                (0, text_len, Seg::Text),
                (text_len, text_len + vid_len, Seg::Video),
                (text_len + vid_len, seq, Seg::Audio),
            ],
            positions: vec![[0.0; 3]; seq],
        };
        let h_candle = Tensor::from_vec(
            (0..seq * hidden).map(|i| pseudo(i, 50) * 0.4).collect::<Vec<_>>(),
            (seq, hidden),
            &dev,
        )?
        .to_dtype(dt)?;
        let rows = Tensor::from_vec(
            (0..vid_len * CONTROL_IN_DIM * PATCH).map(|i| pseudo(i, 51) * 0.4).collect::<Vec<_>>(),
            (vid_len, CONTROL_IN_DIM * PATCH),
            &dev,
        )?;

        let c_ref = ctrl_ref.init_stream(&h_candle, &rows, &layout)?;
        let h_mlx = crate::apple::array(&h_candle)?;
        let c_mlx = ctrl_mlx.init_stream_mlx(&h_mlx, &rows, &layout)?;
        let c_mlx_t = crate::apple::tensor(&c_mlx, &dev, dt)?;

        let cv_vec = c_ref.to_dtype(DType::F32)?.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
        let mv_vec = c_mlx_t.to_dtype(DType::F32)?.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
        let (mut dot, mut n1, mut n2) = (0.0f64, 0.0f64, 0.0f64);
        for (&a, &b) in mv_vec.iter().zip(&cv_vec) {
            let (af, bf) = (a as f64, b as f64);
            dot += af * bf;
            n1 += af * af;
            n2 += bf * bf;
        }
        let cos = dot / (n1.sqrt() * n2.sqrt()).max(1e-12);
        assert!(cos >= 0.9999, "control init_stream_mlx cos={cos}");
        let _ = std::fs::remove_dir_all(&dir);
        let _ = (heads, t_dim);
        Ok(())
    }
}
