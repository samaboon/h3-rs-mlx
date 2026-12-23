//! MiniMax H3 video VAE (port of `comfy/ldm/minimax/vae.py`): 3D causal CNN encoder (single-frame
//! path, used for image keyframes) and ViT3D decoder with the reference's 256 px spatial tiling and
//! 17-frame temporal chunking. All tiles of a temporal chunk run through the decoder layer by
//! layer, so each decoder block is fetched once per chunk (cheap streaming on small GPUs).

use std::sync::Arc;

use anyhow::{bail, Result};
use candle_core::{DType, Device, Tensor, D};

use crate::config::MemoryConfig;
use crate::dit::log;
use crate::kernels;
use crate::ops;
use crate::weights::{Placement, QLinear, SafeFile};

pub const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];
const RATIO: usize = 16;
const RATIO_T: usize = 4;
const CLIP_LENGTH: usize = 17;
const TOKEN_DROP: usize = 3;
const TILE: usize = 256;
const TILE_OVERLAP_MIN: usize = 64;
const FAST_TILE_OVERLAP_MIN: usize = 32;
const TOKENS_CHUNK: usize = 5; // ceil(17 / 4)
const TOKEN_OVERLAP: usize = 2; // (-3) % 5
const FRAME_PRE_PADDING: usize = 3; // (-17) % 4
const FRAME_OVERLAP: usize = 5; // 2 * 4 - 3

pub(crate) struct DecBlock {
    pub(crate) norm1: Tensor,
    pub(crate) norm2: Tensor,
    pub(crate) scale1: Tensor,
    pub(crate) scale2: Tensor,
    pub(crate) qkv: QLinear,
    pub(crate) out: QLinear,
    pub(crate) w1: QLinear,
    pub(crate) w2: QLinear,
    #[cfg(feature = "mlx")]
    pub(crate) mlx: Option<crate::mlx_vae::DecBlockMlx>,
    #[cfg(feature = "mlx")]
    pub(crate) mlx_small: Option<crate::mlx_vae::DecBlockSmallMlx>,
}

struct Decoder {
    x_embedder: QLinear,
    register_tokens: Tensor,
    blocks: Vec<DecBlock>,
    norm_out: (Tensor, Tensor),
    proj_out: QLinear,
    post_quant: QLinear,
    #[cfg(feature = "mlx")]
    mlx_head: Option<crate::mlx_vae::DecoderHeadMlx>,
}

struct Conv {
    w: Tensor, // [out, in, kt, k, k]
    b: Tensor,
    k: usize,
    kt: usize,
}

enum ResBlock {
    Full { n1: (Tensor, Tensor), c1: Conv, n2: (Tensor, Tensor), c2: Conv, short: Option<Conv> },
    Shortcut(Option<Conv>),
}

pub(crate) struct Encoder {
    conv_in: Conv,
    levels: Vec<(Vec<ResBlock>, Option<(Conv, usize)>)>,
    norm_out: (Tensor, Tensor),
    conv_out: Conv,
    quant_conv: Conv,
}

pub struct VideoVae {
    dev: Device,
    dtype: DType,
    tile_batch: usize,
    #[cfg(feature = "mlx")]
    file: Arc<SafeFile>,
    has_encoder: bool,
    vae_resident: bool,
    fast_vae: bool,
    dec: Option<Decoder>,
    enc: Option<Encoder>,
    #[cfg(feature = "mlx")]
    pub(crate) enc_mlx: std::cell::RefCell<Option<crate::mlx_vae::EncoderMlx>>,
    mean: Tensor,
    std: Tensor,
}

/// Compact `[F, H, W, 3]` RGB24 video frame buffer in `[0, 255]` (4x smaller than f32 `[3, F, H, W]`).
pub struct RgbFramesU8 {
    pub frames: usize,
    pub h: usize,
    pub w: usize,
    pub data: Vec<u8>,
}

impl RgbFramesU8 {
    pub fn zeros(frames: usize, h: usize, w: usize) -> Self {
        Self { frames, h, w, data: vec![0u8; frames * h * w * 3] }
    }

    pub fn frame_bytes(&self, index: usize) -> &[u8] {
        let stride = self.h * self.w * 3;
        &self.data[index * stride..(index + 1) * stride]
    }
}

impl VideoVae {
    pub fn load(path: &str, dev: &Device, mem: &MemoryConfig) -> Result<Self> {
        #[cfg(feature = "mlx")]
        if dev.is_metal() && mem.is_low_ram() {
            let _ = crate::apple::set_cache_limit_mb(64);
        }
        let f = SafeFile::open(path)?;
        let dtype = mem.vae_dtype()?;
        let place = if mem.vae_resident { Placement::Gpu } else { mem.offload };
        #[cfg(feature = "mlx")]
        let use_mlx = dev.is_metal() && crate::mlx_vae::use_mlx_vae();
        #[cfg(not(feature = "mlx"))]
        let use_mlx = false;
        let mlx_resident = use_mlx && mem.vae_resident;
        let n_layers = (0..).take_while(|i| f.has(&format!("decoder.transformer_blocks.{i}.scale1"))).count();
        let dec = if n_layers > 0 {
            let mut blocks = vec![];
            for i in 0..n_layers {
                let p = format!("decoder.transformer_blocks.{i}");
                let (blk_place, blk_dev) = if mlx_resident {
                    (Placement::Disk, &Device::Cpu)
                } else if use_mlx {
                    (place, &Device::Cpu)
                } else {
                    (place, dev)
                };
                let q = |n: &str| QLinear::load(&f, &format!("{p}.{n}"), blk_place, blk_dev, dtype);
                let ldb = |n: &str| f.load_as(n, blk_dev, dtype);
                blocks.push(DecBlock {
                    norm1: ldb(&format!("{p}.norm1.weight"))?,
                    norm2: ldb(&format!("{p}.norm2.weight"))?,
                    scale1: ldb(&format!("{p}.scale1"))?,
                    scale2: ldb(&format!("{p}.scale2"))?,
                    qkv: q("attn.to_qkv")?,
                    out: q("attn.to_out")?,
                    w1: q("ff.w1")?,
                    w2: q("ff.w2")?,
                    #[cfg(feature = "mlx")]
                    mlx: if mlx_resident {
                        Some(crate::mlx_vae::load_dec_block_mlx(&f, &p, crate::mlx_vae::mlx_dtype(dtype))?)
                    } else {
                        None
                    },
                    #[cfg(feature = "mlx")]
                    mlx_small: if use_mlx && !mlx_resident {
                        Some(crate::mlx_vae::load_dec_block_small_mlx(&f, &p, crate::mlx_vae::mlx_dtype(dtype))?)
                    } else {
                        None
                    },
                });
            }
            let (head_place, head_dev) = if use_mlx {
                (Placement::Disk, &Device::Cpu)
            } else {
                (Placement::Gpu, dev)
            };
            let ld_head = |n: &str| f.load_as(n, head_dev, dtype);
            let mut pq = QLinear::load(&f, "post_quant_conv", head_place, head_dev, DType::F32)?;
            if !use_mlx {
                let w = f.load_as("post_quant_conv.weight", dev, DType::F32)?;
                pq.weight = crate::weights::Held::from_tensor(w.reshape((w.dim(0)?, w.dim(1)?))?);
            }
            Some(Decoder {
                x_embedder: QLinear::load(&f, "decoder.x_embedder", head_place, head_dev, dtype)?,
                register_tokens: ld_head("decoder.register_tokens")?,
                blocks,
                norm_out: (ld_head("decoder.norm_out.weight")?, ld_head("decoder.norm_out.bias")?),
                proj_out: QLinear::load(&f, "decoder.proj_out", head_place, head_dev, dtype)?,
                post_quant: pq,
                #[cfg(feature = "mlx")]
                mlx_head: if use_mlx {
                    Some(crate::mlx_vae::load_decoder_head_mlx(&f, crate::mlx_vae::mlx_dtype(dtype))?)
                } else {
                    None
                },
            })
        } else {
            None
        };
        let has_enc = f.has("encoder.conv_in.weight");
        let enc = if has_enc {
            #[cfg(feature = "mlx")]
            {
                if dev.is_metal() && crate::mlx_vae::use_mlx_vae() {
                    // Loaded lazily on first `encode_frames` call so T2V/decode never holds EncoderMlx RAM.
                    None
                } else {
                    Some(load_encoder(&f, dev)?)
                }
            }
            #[cfg(not(feature = "mlx"))]
            {
                Some(load_encoder(&f, dev)?)
            }
        } else {
            None
        };
        let mean = f.load_as("latents_mean", dev, DType::F32)?.reshape((1, 24, 1, 1, 1))?;
        let std = f.load_as("latents_std", dev, DType::F32)?.reshape((1, 24, 1, 1, 1))?;
        let res_mode = if mlx_resident {
            "mlx-resident"
        } else if use_mlx {
            "mlx-streamed"
        } else if mem.vae_resident {
            "resident"
        } else {
            "streamed"
        };
        log::info(&format!(
            "video VAE: decoder {n_layers} layers ({:?}, {res_mode}), encoder {has_enc}",
            dtype,
        ));
        Ok(Self {
            dev: dev.clone(),
            dtype,
            tile_batch: mem.vae_tile_batch.max(1),
            #[cfg(feature = "mlx")]
            file: f,
            has_encoder: has_enc,
            vae_resident: mem.vae_resident,
            fast_vae: mem.fast_vae,
            dec,
            enc,
            #[cfg(feature = "mlx")]
            enc_mlx: std::cell::RefCell::new(None),
            mean,
            std,
        })
    }

    /// Release any lazily loaded MLX encoder weights and trim the Metal buffer pool.
    pub fn drop_encoder(&self) {
        #[cfg(feature = "mlx")]
        if self.enc_mlx.borrow_mut().take().is_some() {
            crate::kernels::trim_pool();
        }
    }

    /// Enable or disable `--fast-vae` (reduced spatial/temporal tile overlap for faster draft decodes).
    pub fn set_fast_vae(&mut self, fast: bool) {
        self.fast_vae = fast;
    }

    // ------------------------------------------------------------------------------------------
    // decode

    /// Normalized latents `[1, 24, T, h, w]` -> pixels `[3, F, H, W]` f32 in [0, 1] on the CPU.
    pub fn decode(&self, z: &Tensor) -> Result<Tensor> {
        self.drop_encoder();
        let dec = self.dec.as_ref().ok_or_else(|| anyhow::anyhow!("this VAE file has no decoder"))?;
        let z = z.to_device(&self.dev)?.to_dtype(DType::F32)?;
        let z = z.broadcast_mul(&self.std)?.broadcast_add(&self.mean)?;
        let (_, _, t, lh, lw) = z.dims5()?;
        let (h, w) = (lh * RATIO, lw * RATIO);
        if t == 1 {
            let zz = z.repeat((1, 1, TOKENS_CHUNK, 1, 1))?;
            let px = self.tiled_decode(dec, &zz)?;
            let px = slice_frames(&px, FRAME_PRE_PADDING, FRAME_PRE_PADDING + 1);
            return finalize(px);
        }
        let (pad_tokens, num_chunks) = decode_temporal_chunks(t);
        let z = if pad_tokens > 0 { Tensor::cat(&[z.clone(), z.narrow(2, t - 1, 1)?.repeat((1, 1, pad_tokens, 1, 1))?], 2)? } else { z };
        let zl = t + pad_tokens;
        let total = decode_temporal_frame_plan(zl, num_chunks, pad_tokens);
        let mut out = CpuVid::zeros(3, total, h, w);
        let mut write_pos = 0usize;
        let mut dec_overlap: Option<CpuVid> = None;
        let chunk_dec = TOKENS_CHUNK * RATIO_T;
        for i in 0..num_chunks {
            let t0 = i * TOKENS_CHUNK;
            let t1 = (t0 + TOKENS_CHUNK + TOKEN_OVERLAP).min(zl);
            let clip = self.tiled_decode(dec, &z.narrow(2, t0, t1 - t0)?)?;
            log::info(&format!("VAE decode chunk {}/{num_chunks}", i + 1));
            crate::progress::count(crate::progress::Stage::Decoding, i + 1, num_chunks);
            crate::progress::check()?;
            for j in 0..2 {
                let f0 = j * chunk_dec;
                let f1 = (f0 + chunk_dec).min(clip.f);
                if f1 <= f0 + FRAME_PRE_PADDING {
                    if j == 1 {
                        dec_overlap = None;
                    }
                    continue;
                }
                let mut part = slice_frames(&clip, f0 + FRAME_PRE_PADDING, f1);
                if j == 0 {
                    if let Some(prev) = dec_overlap.take() {
                        part = blend_frames(&prev, &part, FRAME_OVERLAP);
                    }
                    write_part(&mut out, &mut write_pos, part);
                } else {
                    dec_overlap = Some(part);
                }
            }
            if i == num_chunks - 1 {
                if let Some(prev) = dec_overlap.take() {
                    write_part(&mut out, &mut write_pos, prev);
                }
            }
        }
        out.into_tensor()
    }

    /// Normalized latents `[1, 24, T, h, w]` -> stream `[n, H, W, 3]` RGB24 chunks in `[0, 255]`.
    /// Temporal overlap blending stays in F32 for bit-exact parity with `decode()` -> `u8`.
    /// Returns `(frames_written, h, w)`.
    pub fn decode_u8_stream<F>(&self, z: &Tensor, max_frames: Option<usize>, mut on_chunk: F) -> Result<(usize, usize, usize)>
    where
        F: FnMut(&[u8], usize) -> Result<()>,
    {
        self.drop_encoder();
        let dec = self.dec.as_ref().ok_or_else(|| anyhow::anyhow!("this VAE file has no decoder"))?;
        let z = z.to_device(&self.dev)?.to_dtype(DType::F32)?;
        let z = z.broadcast_mul(&self.std)?.broadcast_add(&self.mean)?;
        let (_, _, t, lh, lw) = z.dims5()?;
        let (h, w) = (lh * RATIO, lw * RATIO);
        let mut buf = Vec::new();
        if t == 1 {
            let nf = max_frames.map(|m| m.min(1)).unwrap_or(1);
            if nf == 0 {
                return Ok((0, h, w));
            }
            let zz = z.repeat((1, 1, TOKENS_CHUNK, 1, 1))?;
            let px = self.tiled_decode(dec, &zz)?;
            let px = slice_frames(&px, FRAME_PRE_PADDING, FRAME_PRE_PADDING + 1);
            part_to_u8(&px, nf, &mut buf);
            on_chunk(&buf, nf)?;
            return Ok((nf, h, w));
        }
        let (pad_tokens, num_chunks) = decode_temporal_chunks(t);
        let z = if pad_tokens > 0 { Tensor::cat(&[z.clone(), z.narrow(2, t - 1, 1)?.repeat((1, 1, pad_tokens, 1, 1))?], 2)? } else { z };
        let zl = t + pad_tokens;
        let total = decode_temporal_frame_plan(zl, num_chunks, pad_tokens);
        let out_frames = max_frames.map(|m| m.min(total)).unwrap_or(total);
        let mut write_pos = 0usize;
        let mut dec_overlap: Option<CpuVid> = None;
        let chunk_dec = TOKENS_CHUNK * RATIO_T;
        let mut emit = |part: &CpuVid, pos: &mut usize| -> Result<()> {
            let n = part.f.min(out_frames.saturating_sub(*pos));
            if n > 0 {
                part_to_u8(part, n, &mut buf);
                on_chunk(&buf, n)?;
                *pos += n;
            }
            Ok(())
        };
        for i in 0..num_chunks {
            if write_pos >= out_frames {
                break;
            }
            let t0 = i * TOKENS_CHUNK;
            let t1 = (t0 + TOKENS_CHUNK + TOKEN_OVERLAP).min(zl);
            let clip = self.tiled_decode(dec, &z.narrow(2, t0, t1 - t0)?)?;
            log::info(&format!("VAE decode chunk {}/{num_chunks}", i + 1));
            crate::progress::count(crate::progress::Stage::Decoding, i + 1, num_chunks);
            crate::progress::check()?;
            for j in 0..2 {
                let f0 = j * chunk_dec;
                let f1 = (f0 + chunk_dec).min(clip.f);
                if f1 <= f0 + FRAME_PRE_PADDING {
                    if j == 1 {
                        dec_overlap = None;
                    }
                    continue;
                }
                let mut part = slice_frames(&clip, f0 + FRAME_PRE_PADDING, f1);
                if j == 0 {
                    if let Some(prev) = dec_overlap.take() {
                        part = blend_frames(&prev, &part, FRAME_OVERLAP);
                    }
                    emit(&part, &mut write_pos)?;
                } else {
                    dec_overlap = Some(part);
                }
            }
            if i == num_chunks - 1 {
                if let Some(prev) = dec_overlap.take() {
                    emit(&prev, &mut write_pos)?;
                }
            }
        }
        Ok((write_pos, h, w))
    }

    /// Normalized latents `[1, 24, T, h, w]` -> compact `[F, H, W, 3]` RGB24 buffer in `[0, 255]`.
    /// Temporal overlap blending stays in F32 for bit-exact parity with `decode()` -> `u8`.
    pub fn decode_u8(&self, z: &Tensor, max_frames: Option<usize>) -> Result<RgbFramesU8> {
        let mut data = Vec::new();
        let (frames, h, w) = self.decode_u8_stream(z, max_frames, |chunk, _| {
            data.extend_from_slice(chunk);
            Ok(())
        })?;
        Ok(RgbFramesU8 { frames, h, w, data })
    }

    /// Spatially tiled decode of one temporal clip: `[1, 24, Tc, lh, lw]` (denormalized) ->
    /// raw decoder pixels `[3, Tc*4, H, W]`.
    fn tiled_decode(&self, dec: &Decoder, z: &Tensor) -> Result<CpuVid> {
        let (_, _, _, lh, lw) = z.dims5()?;
        let (height, width) = (lh * RATIO, lw * RATIO);
        let min_ov = if self.fast_vae { FAST_TILE_OVERLAP_MIN } else { TILE_OVERLAP_MIN };
        let (yi, yl, yo) = split_tiles_with(height, min_ov);
        let (xi, xl, xo) = split_tiles_with(width, min_ov);
        let mut lat = vec![];
        for (&ip, &il) in yi.iter().zip(&yl) {
            for (&jp, &jl) in xi.iter().zip(&xl) {
                lat.push(z.narrow(3, ip / RATIO, il / RATIO)?.narrow(4, jp / RATIO, jl / RATIO)?);
            }
        }
        let z_tiles = Tensor::cat(&lat, 0)?;
        drop(lat);
        let mut paster = TilePaster::new(yi, yl, yo, xi, xl, xo, height, width);
        #[cfg(feature = "mlx")]
        if self.dev.is_metal() && crate::mlx_vae::use_mlx_vae() {
            if let Some(head) = &dec.mlx_head {
                let (_, _, t, h, w) = z_tiles.dims5()?;
                let dt = self.dtype;
                let rope = decoder_rope(t, h, w, &self.dev, dt)?;
                crate::mlx_vae::decode_tiles_mlx_stream(
                    &z_tiles,
                    head,
                    &dec.blocks,
                    &rope,
                    self.tile_batch,
                    dt,
                    &self.dev,
                    |tile| {
                        paster.push(tile);
                        Ok(())
                    },
                )?;
                return Ok(paster.finish());
            }
        }
        let tiles = self.decode_tiles(dec, &z_tiles)?;
        for tile in tiles {
            paster.push(tile);
        }
        Ok(paster.finish())
    }

    /// Run the ViT3D decoder over a batch of same-size latent tiles `[N, 24, T, h, w]`.
    fn decode_tiles(&self, dec: &Decoder, z: &Tensor) -> Result<Vec<CpuVid>> {
        let (n, c, t, h, w) = z.dims5()?;
        let dt = self.dtype;
        let rope = decoder_rope(t, h, w, &self.dev, dt)?; // [2, S, 24]
        #[cfg(feature = "mlx")]
        if self.dev.is_metal() && crate::mlx_vae::use_mlx_vae() {
            if let Some(head) = &dec.mlx_head {
                return crate::mlx_vae::decode_tiles_mlx(z, head, &dec.blocks, &rope, self.tile_batch, dt, &self.dev);
            }
        }
        let tokens = z.reshape((n, c, t * h * w))?.transpose(1, 2)?.contiguous()?; // [N, P, 24]
        let tokens = dec.post_quant.forward(&tokens)?.to_dtype(dt)?;
        let x = dec.x_embedder.forward(&tokens)?; // [N, P, 2048]
        let p = t * h * w;
        let dim = x.dim(2)?;
        let reg = dec.register_tokens.to_dtype(dt)?.expand((n, 4, dim))?;
        let zero = Tensor::zeros((n, 1, dim), dt, &self.dev)?;
        let x = Tensor::cat(&[&x, &reg, &zero], 1)?;
        let s = p + 5;

        // layer-major over the whole tile batch, compute in sub-batches
        let sb = self.tile_batch;
        let mut xs: Vec<Tensor> = (0..n.div_ceil(sb)).map(|k| x.narrow(0, k * sb, sb.min(n - k * sb))).collect::<candle_core::Result<_>>()?;
        let tables: Vec<Tensor> = xs.iter().map(|xb| rope.repeat((1, xb.dim(0).unwrap(), 1))).collect::<candle_core::Result<_>>()?;
        #[cfg(feature = "mlx")]
        if self.dev.is_metal() && crate::mlx_vae::use_mlx_vae() {
            crate::mlx_vae::run_dec_blocks_mlx(&mut xs, &tables, &dec.blocks, s, dim, 32, 64, 48, &self.dev)?;
        } else {
            run_dec_blocks_candle(&dec.blocks, &mut xs, &tables, s, dim, 32, 64, 48, &self.dev, dt)?;
        }
        #[cfg(not(feature = "mlx"))]
        run_dec_blocks_candle(&dec.blocks, &mut xs, &tables, s, dim, 32, 64, 48, &self.dev, dt)?;
        let mut out = vec![];
        for xb in xs {
            let b = xb.dim(0)?;
            let y = ops::layer_norm(&xb, Some(&dec.norm_out.0), Some(&dec.norm_out.1), 1e-5)?;
            let y = dec.proj_out.forward(&y.narrow(1, 0, p)?.contiguous()?)?; // [b, P, 3*4*16*16]
            let y = y.reshape(&[b, t, h, w, 3, RATIO_T, RATIO, RATIO][..])?;
            let y = y.permute(vec![0, 4, 1, 5, 2, 6, 3, 7])?.contiguous()?;
            let y = y.reshape((b, 3, t * RATIO_T, h * RATIO, w * RATIO))?.to_dtype(DType::F32)?.to_device(&Device::Cpu)?;
            for i in 0..b {
                out.push(CpuVid::from_tensor(&y.get(i)?)?);
            }
        }
        Ok(out)
    }

    // ------------------------------------------------------------------------------------------
    // encode

    /// Encode one image `[H, W, 3]` in [0, 1] -> normalized latent `[1, 24, 1, H/16, W/16]`.
    pub fn encode_image(&self, img: &Tensor) -> Result<Tensor> {
        self.encode_frames(&img.unsqueeze(0)?)
    }

    /// Encode frames `[T, H, W, 3]` in [0, 1] (T = 1 or 17k+5) -> normalized latent
    /// `[1, 24, T_lat, H/16, W/16]` (17-frame causal clips, last 3 tokens dropped).
    pub fn encode_frames(&self, frames: &Tensor) -> Result<Tensor> {
        if !self.has_encoder {
            bail!("this VAE file has no encoder");
        }
        #[cfg(feature = "mlx")]
        if self.dev.is_metal() && crate::mlx_vae::use_mlx_vae() && self.enc_mlx.borrow().is_none() {
            let loaded = crate::mlx_vae::EncoderMlx::load(&self.file)?;
            *self.enc_mlx.borrow_mut() = Some(loaded);
        }
        let res = (|| -> Result<Tensor> {
            let x = frames.to_device(&self.dev)?.to_dtype(DType::F32)?.permute((3, 0, 1, 2))?.unsqueeze(0)?; // [1,3,T,H,W]
            let mean = Tensor::new(&IMAGENET_MEAN, &self.dev)?.reshape((1, 3, 1, 1, 1))?;
            let std = Tensor::new(&IMAGENET_STD, &self.dev)?.reshape((1, 3, 1, 1, 1))?;
            let x = x.broadcast_sub(&mean)?.broadcast_div(&std)?;
            let (_, _, t, height, width) = x.dims5()?;
            if height % RATIO != 0 || width % RATIO != 0 {
                bail!("frame size must be a multiple of 16");
            }
            let moments = if t == 1 {
                let m = self.tiled_encode(&x)?;
                let n = m.dim(2)?;
                m.narrow(2, n - 1, 1)?
            } else {
                let mut zs = vec![];
                for i in 0..t.div_ceil(CLIP_LENGTH) {
                    let n = CLIP_LENGTH.min(t - i * CLIP_LENGTH);
                    let mut clip = x.narrow(2, i * CLIP_LENGTH, n)?;
                    if n < CLIP_LENGTH {
                        let last = clip.narrow(2, n - 1, 1)?.repeat((1, 1, CLIP_LENGTH - n, 1, 1))?;
                        clip = Tensor::cat(&[&clip, &last], 2)?;
                    }
                    zs.push(self.tiled_encode(&clip)?);
                    log::info(&format!("VAE encode clip {}/{}", i + 1, t.div_ceil(CLIP_LENGTH)));
                }
                let z = Tensor::cat(&zs, 2)?;
                let n = z.dim(2)?;
                z.narrow(2, 0, n - TOKEN_DROP)?
            };
            let mean_z = moments.narrow(1, 0, 24)?;
            Ok(mean_z.broadcast_sub(&self.mean)?.broadcast_div(&self.std)?)
        })();
        if !self.vae_resident {
            self.drop_encoder();
        }
        res
    }

    fn encode_single_tile(&self, tile: &Tensor) -> Result<Tensor> {
        #[cfg(feature = "mlx")]
        if let Some(em) = self.enc_mlx.borrow().as_ref() {
            return em.encode_tile(tile, &self.dev);
        }
        let enc = self.enc.as_ref().ok_or_else(|| anyhow::anyhow!("this VAE file has no encoder"))?;
        encode_tile(enc, tile)
    }

    fn tiled_encode(&self, x: &Tensor) -> Result<Tensor> {
        let (_, _, _, height, width) = x.dims5()?;
        let (yi, yl, yo) = split_tiles(height);
        let (xi, xl, xo) = split_tiles(width);
        let mut rows: Vec<Vec<Tensor>> = vec![];
        for (&ip, &il) in yi.iter().zip(&yl) {
            let mut row = vec![];
            for (&jp, &jl) in xi.iter().zip(&xl) {
                row.push(self.encode_single_tile(&x.narrow(3, ip, il)?.narrow(4, jp, jl)?)?);
            }
            rows.push(row);
        }
        let ly: Vec<usize> = yo.iter().map(|o| o / RATIO).collect();
        let lx: Vec<usize> = xo.iter().map(|o| o / RATIO).collect();
        let mut out_rows = vec![];
        for (i, row) in rows.iter().enumerate() {
            let mut res = vec![];
            for (j, tile) in row.iter().enumerate() {
                crate::progress::check()?;
                let mut t = tile.clone();
                if i > 0 {
                    t = blend_t(&rows[i - 1][j], &t, ly[i - 1], 3)?;
                }
                if j > 0 {
                    t = blend_t(&row[j - 1], &t, lx[j - 1], 4)?;
                }
                if i < rows.len() - 1 {
                    t = t.narrow(3, 0, t.dim(3)? - ly[i])?;
                }
                if j < row.len() - 1 {
                    t = t.narrow(4, 0, t.dim(4)? - lx[j])?;
                }
                res.push(t);
            }
            out_rows.push(Tensor::cat(&res, 4)?);
        }
        Ok(Tensor::cat(&out_rows, 3)?)
    }
}


fn nan_to_num(x: &Tensor) -> Result<Tensor> {
    let max = match x.dtype() {
        DType::F16 => 65504.0,
        DType::BF16 => 3.38e38,
        _ => 3.4e38,
    };
    let clean = x.eq(x)?.where_cond(x, &x.zeros_like()?)?;
    Ok(clean.clamp(-max, max)?)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_dec_blocks_candle(
    blocks: &[DecBlock],
    xs: &mut [Tensor],
    tables: &[Tensor],
    s: usize,
    dim: usize,
    heads: usize,
    hd: usize,
    rot: usize,
    dev: &Device,
    dt: DType,
) -> Result<()> {
    for blk in blocks {
        let wqkv = blk.qkv.dequant(dev, dt)?;
        let wout = blk.out.dequant(dev, dt)?;
        let w1 = blk.w1.dequant(dev, dt)?;
        let w2 = blk.w2.dequant(dev, dt)?;
        for (xb, tab) in xs.iter_mut().zip(tables) {
            let b = xb.dim(0)?;
            let flat = xb.reshape((b * s, dim))?;
            let qkv = blk.qkv.apply(&ops::rms_norm(&flat, Some(&blk.norm1), 1e-5)?, &wqkv, usize::MAX)?;
            let norm = Some((None, 1e-5f32));
            let q = kernels::qk_norm_rope_strided(&qkv, 0, 3 * hd, heads, hd, norm, Some(tab), rot, dt)?;
            let k = kernels::qk_norm_rope_strided(&qkv, hd, 3 * hd, heads, hd, norm, Some(tab), rot, dt)?;
            let v = qkv.reshape((b * s, heads, 3 * hd))?.narrow(2, 2 * hd, hd)?.contiguous()?;
            let r = |t: Tensor| t.reshape((b, s, heads, hd));
            let o = ops::attention(&r(q)?, &r(k)?, &r(v)?, false)?.reshape((b * s, dim))?;
            let o = nan_to_num(&o)?;
            let o = blk.out.apply(&o, &wout, usize::MAX)?;
            let flat = (flat + o.broadcast_mul(&blk.scale1)?)?;
            let hdn = blk.w1.apply(&ops::rms_norm(&flat, Some(&blk.norm2), 1e-5)?, &w1, usize::MAX)?;
            let ff = blk.w2.apply(&ops::swiglu(&hdn)?, &w2, usize::MAX)?;
            *xb = (flat + ff.broadcast_mul(&blk.scale2)?)?.reshape((b, s, dim))?;
        }
    }
    Ok(())
}

/// ViT3D rope: coords in [-1, 1] per axis, 8 freqs per axis (base 100), angle * 2pi; suffix
/// tokens at 0. Returns `[2, S, 24]` cos/sin rounded to the compute dtype.
fn decoder_rope(t: usize, h: usize, w: usize, dev: &Device, dt: DType) -> Result<Tensor> {
    let inv: Vec<f32> = (0..8).map(|i| 1.0 / 100f32.powf(i as f32 * 0.125)).collect();
    let coord = |i: usize, n: usize| 2.0 * ((i as f32 + 0.5) / n as f32) - 1.0;
    let mut ang = Vec::with_capacity((t * h * w + 5) * 24);
    for a in 0..t {
        for b in 0..h {
            for c in 0..w {
                for (v, _) in [(coord(a, t), 0), (coord(b, h), 1), (coord(c, w), 2)] {
                    let v = half_round(v, dt);
                    ang.extend(inv.iter().map(|f| std::f32::consts::TAU * v * f));
                }
            }
        }
    }
    ang.extend(std::iter::repeat_n(0.0, 5 * 24));
    let tab = kernels::rope_table(&Tensor::from_vec(ang, (t * h * w + 5, 24), dev)?)?;
    Ok(tab.to_dtype(dt)?.to_dtype(DType::F32)?)
}

fn half_round(v: f32, dt: DType) -> f32 {
    match dt {
        DType::F16 => half::f16::from_f32(v).to_f32(),
        DType::BF16 => half::bf16::from_f32(v).to_f32(),
        _ => v,
    }
}

pub fn split_tiles(len: usize) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    split_tiles_with(len, TILE_OVERLAP_MIN)
}

pub fn split_tiles_with(len: usize, min_overlap: usize) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    if TILE >= len {
        return (vec![0], vec![len], vec![]);
    }
    let min_ov = (min_overlap / RATIO * RATIO).min(TILE - RATIO);
    let mut n = len.div_ceil(TILE);
    let (mut overlaps, remaining) = loop {
        let ov = vec![min_ov; n - 1];
        let r = (TILE * n) as i64 - ov.iter().sum::<usize>() as i64 - len as i64;
        if r < 0 {
            n += 1;
        } else {
            break (ov, r as usize);
        }
    };
    for i in 0..remaining / RATIO {
        overlaps[i % (n - 1)] += RATIO;
    }
    let mut idx = vec![0];
    for o in overlaps.iter().take(n - 1) {
        let last = *idx.last().unwrap();
        idx.push(last + TILE - o);
    }
    (idx, vec![TILE; n], overlaps)
}

fn decode_temporal_chunks(z_len: usize) -> (usize, usize) {
    let mut pseudo = z_len + TOKEN_DROP;
    let mut pad = (TOKENS_CHUNK - pseudo % TOKENS_CHUNK) % TOKENS_CHUNK;
    pseudo += pad;
    let mut chunks = pseudo / TOKENS_CHUNK - 1;
    if chunks < 1 {
        pad += TOKENS_CHUNK;
        chunks += 1;
    }
    (pad, chunks)
}

fn decode_temporal_pad_frames(z_len: usize, pad: usize) -> usize {
    if pad == 0 {
        return 0;
    }
    let before = z_len - pad;
    (0..pad).map(|k| if (before + k) % TOKENS_CHUNK == 0 { CLIP_LENGTH % RATIO_T } else { RATIO_T }).sum()
}

fn decode_temporal_frame_plan(z_len: usize, chunks: usize, pad: usize) -> usize {
    let chunk_dec = TOKENS_CHUNK * RATIO_T;
    let (mut total, mut fin) = (0, 0);
    for i in 0..chunks {
        let t0 = i * TOKENS_CHUNK;
        let t1 = t0 + TOKENS_CHUNK + TOKEN_OVERLAP;
        let clip_frames = (t1.min(z_len).saturating_sub(t0.min(z_len))) * RATIO_T;
        for j in 0..2 {
            let f0 = j * chunk_dec;
            let f1 = (f0 + chunk_dec).min(clip_frames);
            let n = f1.saturating_sub(f0).saturating_sub(FRAME_PRE_PADDING);
            if j == 0 {
                total += n;
            } else {
                fin = n;
            }
        }
    }
    total + fin - decode_temporal_pad_frames(z_len, pad)
}

// ----------------------------------------------------------------------------------------------
// encoder: 3D causal CNN (reflect spatial padding, zero front temporal padding). A single-frame
// input keeps only each conv's last temporal tap, like the reference's causal_zero autopad.

fn conv3(f: &Arc<SafeFile>, p: &str, dev: &Device) -> Result<Conv> {
    let w = f.load_as(&format!("{p}.weight"), dev, DType::F32)?;
    let (k, kt) = (w.dim(3)?, w.dim(2)?);
    Ok(Conv { w, b: f.load_as(&format!("{p}.bias"), dev, DType::F32)?, k, kt })
}

pub(crate) fn load_encoder(f: &Arc<SafeFile>, dev: &Device) -> Result<Encoder> {
    let gn = |p: &str| -> Result<(Tensor, Tensor)> { Ok((f.load_as(&format!("{p}.weight"), dev, DType::F32)?, f.load_as(&format!("{p}.bias"), dev, DType::F32)?)) };
    let mut levels = vec![];
    for l in 0.. {
        let p = format!("encoder.down.{l}");
        if !f.tensors.keys().any(|k| k.starts_with(&format!("{p}."))) {
            break;
        }
        let mut blocks = vec![];
        for b in 0..2 {
            let bp = format!("{p}.block.{b}");
            let short = if f.has(&format!("{bp}.nin_shortcut.weight")) { Some(conv3(f, &format!("{bp}.nin_shortcut"), dev)?) } else { None };
            if f.has(&format!("{bp}.conv1.weight")) {
                blocks.push(ResBlock::Full {
                    n1: gn(&format!("{bp}.norm1"))?,
                    c1: conv3(f, &format!("{bp}.conv1"), dev)?,
                    n2: gn(&format!("{bp}.norm2"))?,
                    c2: conv3(f, &format!("{bp}.conv2"), dev)?,
                    short,
                });
            } else {
                blocks.push(ResBlock::Shortcut(short));
            }
        }
        let tstride = if l == 1 || l == 2 { 2 } else { 1 };
        let ds = if f.has(&format!("{p}.downsample.conv.weight")) { Some((conv3(f, &format!("{p}.downsample.conv"), dev)?, tstride)) } else { None };
        levels.push((blocks, ds));
    }
    Ok(Encoder {
        conv_in: conv3(f, "encoder.conv_in", dev)?,
        levels,
        norm_out: gn("encoder.norm_out")?,
        conv_out: conv3(f, "encoder.conv_out", dev)?,
        quant_conv: conv3(f, "quant_conv", dev)?,
    })
}

/// Reflect-pad the last two dims of a 4D or 5D tensor by 1-px steps.
fn reflect_pad(x: &Tensor, l: usize, r: usize, t: usize, b: usize) -> Result<Tensor> {
    let nd = x.rank();
    let (dh, dw) = (nd - 2, nd - 1);
    let mut x = x.clone();
    let w = x.dim(dw)?;
    if l > 0 || r > 0 {
        let mut parts = vec![];
        for i in (1..=l).rev() {
            parts.push(x.narrow(dw, i, 1)?);
        }
        parts.push(x.clone());
        for i in 0..r {
            parts.push(x.narrow(dw, w - 2 - i, 1)?);
        }
        x = Tensor::cat(&parts, dw)?;
    }
    let h = x.dim(dh)?;
    if t > 0 || b > 0 {
        let mut parts = vec![];
        for i in (1..=t).rev() {
            parts.push(x.narrow(dh, i, 1)?);
        }
        parts.push(x.clone());
        for i in 0..b {
            parts.push(x.narrow(dh, h - 2 - i, 1)?);
        }
        x = Tensor::cat(&parts, dh)?;
    }
    Ok(x)
}

/// conv2d over a batch of frames, chunked so im2col stays around 256 MB.
fn conv2d_chunked(x: &Tensor, w: &Tensor, stride: usize) -> Result<Tensor> {
    let (n, c, h, wd) = x.dims4()?;
    let k = w.dim(2)?;
    let per = (c * k * k * h * wd * 4).max(1);
    let chunk = (256usize << 20).div_ceil(per).max(1).min(n);
    if chunk >= n {
        return Ok(x.conv2d(w, 0, stride, 1, 1)?);
    }
    let mut outs = vec![];
    let mut s = 0;
    while s < n {
        let m = chunk.min(n - s);
        outs.push(x.narrow(0, s, m)?.conv2d(w, 0, stride, 1, 1)?);
        s += m;
    }
    Ok(Tensor::cat(&outs, 0)?)
}

/// Causal conv3d on `[B, C, T, H, W]` with explicit spatial padding (l, r, t, b) applied already
/// or not (`pad_spatial`), temporal stride `ts`, spatial stride `ss`.
fn causal_conv(c: &Conv, x: &Tensor, spatial: (usize, usize, usize, usize), ts: usize, ss: usize) -> Result<Tensor> {
    let (b, ci, t, _, _) = x.dims5()?;
    let x = if spatial != (0, 0, 0, 0) { reflect_pad(x, spatial.0, spatial.1, spatial.2, spatial.3)? } else { x.clone() };
    let (h, w) = (x.dim(3)?, x.dim(4)?);
    let co = c.w.dim(0)?;
    let (x, taps, t_out) = if t == 1 || c.kt == 1 {
        (x, vec![c.kt - 1], t)
    } else {
        let front = c.kt - 1;
        let xp = Tensor::cat(&[&Tensor::zeros((b, ci, front, h, w), x.dtype(), x.device())?, &x], 2)?;
        let t_out = (t + front - c.kt) / ts + 1;
        (xp, (0..c.kt).collect(), t_out)
    };
    let mut acc: Option<Tensor> = None;
    for k in taps {
        let idx: Vec<u32> = (0..t_out).map(|o| (o * ts + if t == 1 || c.kt == 1 { 0 } else { k }) as u32).collect();
        let frames = x.contiguous()?.index_select(&Tensor::from_vec(idx, t_out, x.device())?, 2)?; // [B, C, To, H, W]
        let frames = frames.permute((0, 2, 1, 3, 4))?.contiguous()?.reshape((b * t_out, ci, h, w))?;
        let wk = c.w.narrow(2, k, 1)?.squeeze(2)?.contiguous()?;
        let y = conv2d_chunked(&frames, &wk, ss)?;
        acc = Some(match acc {
            None => y,
            Some(a) => (a + y)?,
        });
    }
    let y = acc.unwrap();
    let (_, _, ho, wo) = y.dims4()?;
    let y = y.reshape((b, t_out, co, ho, wo))?.permute((0, 2, 1, 3, 4))?.contiguous()?;
    Ok(y.broadcast_add(&c.b.reshape((1, co, 1, 1, 1))?)?)
}

fn conv_same(c: &Conv, x: &Tensor) -> Result<Tensor> {
    let p = c.k / 2;
    causal_conv(c, x, (p, p, p, p), 1, 1)
}

/// Per-frame GroupNorm(32, eps 1e-6) + SiLU on `[B, C, T, H, W]`.
fn group_norm_silu(x: &Tensor, gn: &(Tensor, Tensor)) -> Result<Tensor> {
    let (b, c, t, h, w) = x.dims5()?;
    let g = 32;
    let xf = x.permute((0, 2, 1, 3, 4))?.contiguous()?.reshape((b * t, g, c / g * h * w))?;
    let mean = xf.mean_keepdim(D::Minus1)?;
    let xc = xf.broadcast_sub(&mean)?;
    let var = xc.sqr()?.mean_keepdim(D::Minus1)?;
    let y = xc.broadcast_div(&(var + 1e-6)?.sqrt()?)?.reshape((b * t, c, h, w))?;
    let y = y.broadcast_mul(&gn.0.reshape((1, c, 1, 1))?)?.broadcast_add(&gn.1.reshape((1, c, 1, 1))?)?;
    let y = ops::silu(&y)?;
    Ok(y.reshape((b, t, c, h, w))?.permute((0, 2, 1, 3, 4))?.contiguous()?)
}

pub(crate) fn encode_tile(e: &Encoder, x: &Tensor) -> Result<Tensor> {
    let mut h = conv_same(&e.conv_in, x)?;
    for (blocks, ds) in &e.levels {
        for b in blocks {
            h = match b {
                ResBlock::Full { n1, c1, n2, c2, short } => {
                    let y = conv_same(c1, &group_norm_silu(&h, n1)?)?;
                    let sc = match short {
                        Some(s) => causal_conv(s, &h, (0, 0, 0, 0), 1, 1)?,
                        None => h.clone(),
                    };
                    (conv_same(c2, &group_norm_silu(&y, n2)?)? + sc)?
                }
                ResBlock::Shortcut(Some(s)) => causal_conv(s, &h, (0, 0, 0, 0), 1, 1)?,
                ResBlock::Shortcut(None) => h,
            };
        }
        if let Some((d, ts)) = ds {
            h = causal_conv(d, &h, (0, 1, 0, 1), *ts, 2)?;
        }
    }
    let h = conv_same(&e.conv_out, &group_norm_silu(&h, &e.norm_out)?)?;
    causal_conv(&e.quant_conv, &h, (0, 0, 0, 0), 1, 1)
}


fn blend_t(a: &Tensor, b: &Tensor, extent: usize, dim: usize) -> Result<Tensor> {
    let e = extent.min(a.dim(dim)?).min(b.dim(dim)?);
    if e == 0 {
        return Ok(b.clone());
    }
    let wb: Vec<f32> = (0..e).map(|p| p as f32 / e as f32).collect();
    let mut shape = vec![1usize; a.rank()];
    shape[dim] = e;
    let wb = Tensor::from_vec(wb, shape, a.device())?;
    let wa = (1.0 - &wb)?;
    let an = a.dim(dim)?;
    let bl = (a.narrow(dim, an - e, e)?.broadcast_mul(&wa)? + b.narrow(dim, 0, e)?.broadcast_mul(&wb)?)?;
    let bn = b.dim(dim)?;
    if e < bn {
        Ok(Tensor::cat(&[&bl, &b.narrow(dim, e, bn - e)?], dim)?)
    } else {
        Ok(bl)
    }
}

// ----------------------------------------------------------------------------------------------
// CPU video buffer [C, F, H, W] for tile / chunk blending

#[derive(Clone)]
pub(crate) struct CpuVid {
    pub(crate) c: usize,
    pub(crate) f: usize,
    pub(crate) h: usize,
    pub(crate) w: usize,
    pub(crate) d: Vec<f32>,
}

impl CpuVid {
    #[cfg(feature = "mlx")]
    pub(crate) fn from_vec(c: usize, f: usize, h: usize, w: usize, d: Vec<f32>) -> Self {
        Self { c, f, h, w, d }
    }
    fn zeros(c: usize, f: usize, h: usize, w: usize) -> Self {
        Self { c, f, h, w, d: vec![0.0; c * f * h * w] }
    }
    fn from_tensor(t: &Tensor) -> Result<Self> {
        let (c, f, h, w) = t.dims4()?;
        Ok(Self { c, f, h, w, d: t.flatten_all()?.to_vec1::<f32>()? })
    }
    fn planes(&self) -> usize {
        self.c * self.f
    }
    fn crop(&self, y0: usize, y1: usize, x0: usize, x1: usize) -> Self {
        let (y1, x1) = (y1.min(self.h), x1.min(self.w));
        let (h, w) = (y1 - y0, x1 - x0);
        let mut d = Vec::with_capacity(self.planes() * h * w);
        for p in 0..self.planes() {
            for y in y0..y1 {
                let o = p * self.h * self.w + y * self.w;
                d.extend_from_slice(&self.d[o + x0..o + x1]);
            }
        }
        Self { c: self.c, f: self.f, h, w, d }
    }
    fn paste(&mut self, t: &Self, y0: usize, x0: usize) {
        for p in 0..self.planes() {
            for y in 0..t.h {
                let o = p * self.h * self.w + (y0 + y) * self.w + x0;
                let s = p * t.h * t.w + y * t.w;
                self.d[o..o + t.w].copy_from_slice(&t.d[s..s + t.w]);
            }
        }
    }
    fn into_tensor(self) -> Result<Tensor> {
        Ok(Tensor::from_vec(self.d, (self.c, self.f, self.h, self.w), &Device::Cpu)?)
    }
}

struct TilePaster {
    yi: Vec<usize>,
    yl: Vec<usize>,
    yo: Vec<usize>,
    xi: Vec<usize>,
    xl: Vec<usize>,
    xo: Vec<usize>,
    height: usize,
    width: usize,
    i: usize,
    j: usize,
    canvas: Option<CpuVid>,
    strip: Option<CpuVid>,
    new_strip: Option<CpuVid>,
    left_tail: Option<CpuVid>,
    out_y: usize,
    out_x: usize,
    tile_h: usize,
}

impl TilePaster {
    fn new(
        yi: Vec<usize>,
        yl: Vec<usize>,
        yo: Vec<usize>,
        xi: Vec<usize>,
        xl: Vec<usize>,
        xo: Vec<usize>,
        height: usize,
        width: usize,
    ) -> Self {
        Self {
            yi,
            yl,
            yo,
            xi,
            xl,
            xo,
            height,
            width,
            i: 0,
            j: 0,
            canvas: None,
            strip: None,
            new_strip: None,
            left_tail: None,
            out_y: 0,
            out_x: 0,
            tile_h: 0,
        }
    }

    fn push(&mut self, mut tile: CpuVid) {
        assert!(self.i < self.yi.len() && self.j < self.xi.len(), "unexpected extra tile");
        assert_eq!(tile.h, self.yl[self.i]);
        assert_eq!(tile.w, self.xl[self.j]);
        let i = self.i;
        let j = self.j;
        if i > 0 {
            let s = self.strip.as_ref().unwrap().crop(0, usize::MAX, self.xi[j], self.xi[j] + self.xl[j]);
            tile = blend_h(&s, &tile, self.yo[i - 1]);
        }
        if j > 0 {
            tile = blend_w(self.left_tail.as_ref().unwrap(), &tile, self.xo[j - 1]);
        }
        let last_x = j == self.xi.len() - 1;
        self.left_tail = if !last_x { Some(tile.crop(0, usize::MAX, tile.w - self.xo[j], tile.w)) } else { None };
        if !last_x {
            tile = tile.crop(0, usize::MAX, 0, tile.w - self.xo[j]);
        }
        let c = self.canvas.get_or_insert_with(|| CpuVid::zeros(tile.c, tile.f, self.height, self.width));
        if i < self.yi.len() - 1 {
            let ns = self.new_strip.get_or_insert_with(|| CpuVid::zeros(tile.c, tile.f, self.yo[i], self.width));
            ns.paste(&tile.crop(tile.h - self.yo[i], tile.h, 0, usize::MAX), 0, self.out_x);
            tile = tile.crop(0, tile.h - self.yo[i], 0, usize::MAX);
        }
        c.paste(&tile, self.out_y, self.out_x);
        self.tile_h = tile.h;
        self.out_x += tile.w;
        self.j += 1;
        if last_x {
            self.strip = self.new_strip.take();
            self.left_tail = None;
            self.out_y += self.tile_h;
            self.out_x = 0;
            self.tile_h = 0;
            self.j = 0;
            self.i += 1;
        }
    }

    fn finish(self) -> CpuVid {
        assert_eq!(self.i, self.yi.len(), "missing tiles in TilePaster");
        self.canvas.unwrap()
    }
}

fn blend_h(a: &CpuVid, b: &CpuVid, extent: usize) -> CpuVid {
    let e = extent.min(a.h).min(b.h);
    let mut out = b.clone();
    for p in 0..b.planes() {
        for y in 0..e {
            let wb = y as f32 / e as f32;
            let ay = a.h - e + y;
            for x in 0..b.w {
                let o = p * b.h * b.w + y * b.w + x;
                out.d[o] = a.d[p * a.h * a.w + ay * a.w + x] * (1.0 - wb) + b.d[o] * wb;
            }
        }
    }
    out
}

fn blend_w(a: &CpuVid, b: &CpuVid, extent: usize) -> CpuVid {
    let e = extent.min(a.w).min(b.w);
    let mut out = b.clone();
    for p in 0..b.planes() {
        for y in 0..b.h {
            for x in 0..e {
                let wb = x as f32 / e as f32;
                let o = p * b.h * b.w + y * b.w + x;
                out.d[o] = a.d[p * a.h * a.w + y * a.w + a.w - e + x] * (1.0 - wb) + b.d[o] * wb;
            }
        }
    }
    out
}

fn slice_frames(v: &CpuVid, f0: usize, f1: usize) -> CpuVid {
    let f1 = f1.min(v.f);
    let n = f1.saturating_sub(f0);
    let fs = v.h * v.w;
    let mut d = Vec::with_capacity(v.c * n * fs);
    for c in 0..v.c {
        d.extend_from_slice(&v.d[(c * v.f + f0) * fs..(c * v.f + f1) * fs]);
    }
    CpuVid { c: v.c, f: n, h: v.h, w: v.w, d }
}

fn blend_frames(a: &CpuVid, b: &CpuVid, extent: usize) -> CpuVid {
    let e = extent.min(a.f).min(b.f);
    let mut out = b.clone();
    let fs = b.h * b.w;
    for c in 0..b.c {
        for k in 0..e {
            let wb = k as f32 / e as f32;
            let ao = (c * a.f + a.f - e + k) * fs;
            let bo = (c * b.f + k) * fs;
            for i in 0..fs {
                out.d[bo + i] = a.d[ao + i] * (1.0 - wb) + b.d[bo + i] * wb;
            }
        }
    }
    out
}

fn finalize_inplace(v: &mut CpuVid) {
    let fs = v.f * v.h * v.w;
    for c in 0..v.c {
        for x in &mut v.d[c * fs..(c + 1) * fs] {
            *x = (*x * IMAGENET_STD[c] + IMAGENET_MEAN[c]).clamp(0.0, 1.0);
        }
    }
}

fn finalize(mut v: CpuVid) -> Result<Tensor> {
    finalize_inplace(&mut v);
    v.into_tensor()
}

fn write_part(out: &mut CpuVid, pos: &mut usize, mut part: CpuVid) {
    finalize_inplace(&mut part);
    let n = part.f.min(out.f.saturating_sub(*pos));
    let fs = out.h * out.w;
    for c in 0..out.c {
        let dst = (c * out.f + *pos) * fs;
        let src = c * part.f * fs;
        out.d[dst..dst + n * fs].copy_from_slice(&part.d[src..src + n * fs]);
    }
    *pos += n;
}

fn part_to_u8(part: &CpuVid, n: usize, dst: &mut Vec<u8>) {
    let fs = part.h * part.w;
    let frame_stride = fs * 3;
    dst.resize(n * frame_stride, 0);
    for fi in 0..n {
        let r_off = fi * fs;
        let g_off = (part.f + fi) * fs;
        let b_off = (2 * part.f + fi) * fs;
        let out_frame = &mut dst[fi * frame_stride..(fi + 1) * frame_stride];
        for p in 0..fs {
            let r = (part.d[r_off + p] * IMAGENET_STD[0] + IMAGENET_MEAN[0]).clamp(0.0, 1.0);
            let g = (part.d[g_off + p] * IMAGENET_STD[1] + IMAGENET_MEAN[1]).clamp(0.0, 1.0);
            let b = (part.d[b_off + p] * IMAGENET_STD[2] + IMAGENET_MEAN[2]).clamp(0.0, 1.0);
            out_frame[p * 3] = (r * 255.0).round() as u8;
            out_frame[p * 3 + 1] = (g * 255.0).round() as u8;
            out_frame[p * 3 + 2] = (b * 255.0).round() as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Preset;
    use crate::weights::Held;

    fn write_synthetic_vae_safetensors(path: &std::path::Path) -> Result<()> {
        let dt = DType::F16;
        let (dim, ff_hidden, c_lat) = (2048usize, 256usize, 24usize);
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
                          with_bias: bool|
         -> Result<()> {
            let inv = 0.15 / (in_f as f32).sqrt();
            let w = Tensor::from_vec(
                (0..out_f * in_f).map(|i| pseudo(i, sd) * inv).collect::<Vec<_>>(),
                (out_f, in_f),
                &Device::Cpu,
            )?
            .to_dtype(dt)?;
            map.insert(format!("{p}.weight"), w);
            if with_bias {
                let b = Tensor::from_vec(
                    (0..out_f).map(|i| pseudo(i, sd + 1) * 0.02).collect::<Vec<_>>(),
                    out_f,
                    &Device::Cpu,
                )?
                .to_dtype(dt)?;
                map.insert(format!("{p}.bias"), b);
            }
            Ok(())
        };

        let pq_w = Tensor::from_vec(
            (0..c_lat * c_lat).map(|i| pseudo(i, 1) * 0.1).collect::<Vec<_>>(),
            (c_lat, c_lat, 1, 1, 1),
            &Device::Cpu,
        )?;
        map.insert("post_quant_conv.weight".to_string(), pq_w);
        map.insert("post_quant_conv.bias".to_string(), Tensor::zeros(c_lat, DType::F32, &Device::Cpu)?);
        insert_lin(&mut map, "decoder.x_embedder", dim, c_lat, 2, true)?;
        insert_lin(&mut map, "decoder.proj_out", 3 * 4 * 16 * 16, dim, 3, true)?;
        map.insert("decoder.register_tokens".to_string(), Tensor::zeros((1, 4, dim), dt, &Device::Cpu)?);
        map.insert("decoder.norm_out.weight".to_string(), Tensor::ones(dim, dt, &Device::Cpu)?);
        map.insert("decoder.norm_out.bias".to_string(), Tensor::zeros(dim, dt, &Device::Cpu)?);
        map.insert("decoder.transformer_blocks.0.norm1.weight".to_string(), Tensor::ones(dim, dt, &Device::Cpu)?);
        map.insert("decoder.transformer_blocks.0.norm2.weight".to_string(), Tensor::ones(dim, dt, &Device::Cpu)?);
        map.insert("decoder.transformer_blocks.0.scale1".to_string(), Tensor::ones(dim, dt, &Device::Cpu)?);
        map.insert("decoder.transformer_blocks.0.scale2".to_string(), Tensor::ones(dim, dt, &Device::Cpu)?);
        insert_lin(&mut map, "decoder.transformer_blocks.0.attn.to_qkv", dim * 3, dim, 10, true)?;
        insert_lin(&mut map, "decoder.transformer_blocks.0.attn.to_out", dim, dim, 11, true)?;
        insert_lin(&mut map, "decoder.transformer_blocks.0.ff.w1", ff_hidden * 2, dim, 12, true)?;
        insert_lin(&mut map, "decoder.transformer_blocks.0.ff.w2", dim, ff_hidden, 13, false)?;
        map.insert("latents_mean".to_string(), Tensor::zeros(c_lat, DType::F32, &Device::Cpu)?);
        map.insert("latents_std".to_string(), Tensor::ones(c_lat, DType::F32, &Device::Cpu)?);
        candle_core::safetensors::save(&map, path)?;
        Ok(())
    }

    #[test]
    fn low_ram_loads_pure_mlx_head_with_streamed_blocks_and_decode_u8_stream_is_bit_exact() -> Result<()> {
        let dev = crate::backend::new_device(0)?;
        let dir = std::env::temp_dir().join(format!("h3_vae_stream_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;
        let ckpt = dir.join("vvae.safetensors");
        write_synthetic_vae_safetensors(&ckpt)?;

        let mem = Preset::LowRam.config();
        let vae = VideoVae::load(ckpt.to_str().unwrap(), &dev, &mem)?;
        let dec = vae.dec.as_ref().expect("decoder loaded");
        #[cfg(feature = "mlx")]
        if dev.is_metal() && crate::mlx_vae::use_mlx_vae() {
            assert!(dec.mlx_head.is_some(), "LowRam must keep mlx_head loaded");
            assert!(dec.blocks[0].mlx.is_none(), "LowRam must stream DecBlock without pre-caching mlx");
            assert!(matches!(dec.x_embedder.weight, Held::File { .. }));
            assert!(matches!(dec.proj_out.weight, Held::File { .. }));
            assert!(matches!(dec.post_quant.weight, Held::File { .. }));
            assert!(dec.register_tokens.device().is_cpu());
            assert!(dec.norm_out.0.device().is_cpu());
            assert!(dec.norm_out.1.device().is_cpu());
        }

        let pseudo = |i: usize, sd: u64| -> f32 {
            let mut x = (i as u64)
                .wrapping_mul(6364136223846793005)
                .wrapping_add(sd.wrapping_mul(1442695040888963407) ^ 0x9e3779b97f4a7c15);
            x ^= x >> 30;
            x = x.wrapping_mul(0xbf58476d1ce4e5b9);
            x ^= x >> 31;
            ((x >> 40) as f32 / (1u64 << 23) as f32) - 1.0
        };

        for (lt, max_f, min_chunks) in [(1usize, None, 1usize), (6usize, None, 2usize), (6usize, Some(10usize), 1usize)] {
            let z = Tensor::from_vec(
                (0..24 * lt * 2 * 2).map(|i| pseudo(i, 77 + lt as u64) * 0.5).collect::<Vec<_>>(),
                (1, 24, lt, 2, 2),
                &dev,
            )?;
            let expected = vae.decode_u8(&z, max_f)?;
            let mut streamed = Vec::new();
            let mut chunk_frames = 0usize;
            let mut chunk_calls = 0usize;
            let (nf, h, w) = vae.decode_u8_stream(&z, max_f, |chunk, n| {
                assert_eq!(chunk.len(), n * expected.h * expected.w * 3);
                streamed.extend_from_slice(chunk);
                chunk_frames += n;
                chunk_calls += 1;
                Ok(())
            })?;
            assert_eq!((nf, h, w), (expected.frames, expected.h, expected.w));
            assert_eq!(chunk_frames, expected.frames);
            assert!(chunk_calls >= min_chunks, "expected >= {min_chunks} chunks, got {chunk_calls}");
            assert_eq!(streamed, expected.data, "decode_u8_stream mismatch at lt={lt}, max_f={max_f:?}");
        }

        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn multi_tile_spatial_stitching_matches_candle_and_decode_u8_stream_is_bit_exact() -> Result<()> {
        #[cfg(feature = "mlx")]
        let _mem_guard = crate::apple::test_mem_lock();
        let (yi, yl, yo) = split_tiles(320);
        let (xi, xl, xo) = split_tiles(320);
        assert_eq!((yi.len(), xi.len()), (2, 2), "320x320 must produce 2x2=4 tiles");
        assert!(!yo.is_empty() && yo[0] > 0 && !xo.is_empty() && xo[0] > 0);
        let _ = (yl, xl);

        let dev = crate::backend::new_device(0)?;
        let dir = std::env::temp_dir().join(format!("h3_vae_tile_stitch_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;
        let ckpt = dir.join("vvae.safetensors");
        write_synthetic_vae_safetensors(&ckpt)?;

        let mut mem_mlx = Preset::LowRam.config();
        mem_mlx.vae_tile_batch = 2; // 4 tiles -> 2 sub-batches of 2 via decode_tiles_mlx_stream
        let vae_mlx = VideoVae::load(ckpt.to_str().unwrap(), &dev, &mem_mlx)?;
        #[cfg(feature = "mlx")]
        if dev.is_metal() && crate::mlx_vae::use_mlx_vae() {
            assert!(vae_mlx.dec.as_ref().unwrap().mlx_head.is_some());
        }

        let mut mem_cpu = Preset::LowRam.config();
        mem_cpu.vae_dtype = "f32".to_string();
        mem_cpu.vae_tile_batch = 2;
        let vae_candle = VideoVae::load(ckpt.to_str().unwrap(), &Device::Cpu, &mem_cpu)?;
        assert!(vae_candle.dec.as_ref().unwrap().mlx_head.is_none());

        let pseudo = |i: usize, sd: u64| -> f32 {
            let mut x = (i as u64)
                .wrapping_mul(6364136223846793005)
                .wrapping_add(sd.wrapping_mul(1442695040888963407) ^ 0x9e3779b97f4a7c15);
            x ^= x >> 30;
            x = x.wrapping_mul(0xbf58476d1ce4e5b9);
            x ^= x >> 31;
            ((x >> 40) as f32 / (1u64 << 23) as f32) - 1.0
        };

        let (lt, lh, lw) = (1usize, 20usize, 20usize); // 20*16 = 320x320
        let z = Tensor::from_vec(
            (0..24 * lt * lh * lw).map(|i| pseudo(i, 320) * 0.5).collect::<Vec<_>>(),
            (1, 24, lt, lh, lw),
            &dev,
        )?;

        let out_mlx = vae_mlx.decode(&z)?.to_device(&Device::Cpu)?;
        let out_candle = vae_candle.decode(&z.to_device(&Device::Cpu)?)?;
        assert_eq!(out_mlx.dims(), &[3, 1, 320, 320]);
        assert_eq!(out_candle.dims(), &[3, 1, 320, 320]);

        let a = out_mlx.flatten_all()?.to_vec1::<f32>()?;
        let b = out_candle.flatten_all()?.to_vec1::<f32>()?;
        let mut dot = 0f64;
        let mut na = 0f64;
        let mut nb = 0f64;
        for (&x, &y) in a.iter().zip(&b) {
            dot += x as f64 * y as f64;
            na += x as f64 * x as f64;
            nb += y as f64 * y as f64;
        }
        let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
        assert!(cos >= 0.9999, "multi-tile MLX vs Candle cosine={cos} < 0.9999");

        // Verify decode_u8_stream matches decode -> u8 bit-for-bit on 320x320
        let mut expected_u8 = Vec::with_capacity(320 * 320 * 3);
        let plane = 320 * 320;
        for p in 0..plane {
            for c in 0..3 {
                expected_u8.push((a[c * plane + p] * 255.0).round() as u8);
            }
        }
        let mut streamed_u8 = Vec::new();
        let (nf, h, w) = vae_mlx.decode_u8_stream(&z, None, |chunk, n| {
            assert_eq!(n, 1);
            streamed_u8.extend_from_slice(chunk);
            Ok(())
        })?;
        assert_eq!((nf, h, w), (1, 320, 320));
        assert_eq!(streamed_u8, expected_u8);

        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn fast_vae_preserves_frame_counts_and_fidelity() -> Result<()> {
        #[cfg(feature = "mlx")]
        let _mem_guard = crate::apple::test_mem_lock();
        assert!(split_tiles_with(480, FAST_TILE_OVERLAP_MIN).0.len() < split_tiles(480).0.len());
        assert!(split_tiles_with(1280, FAST_TILE_OVERLAP_MIN).0.len() < split_tiles(1280).0.len());
        assert!(split_tiles_with(1344, FAST_TILE_OVERLAP_MIN).0.len() < split_tiles(1344).0.len());

        let dev = crate::backend::new_device(0)?;
        let dir = std::env::temp_dir().join(format!("h3_fast_vae_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;
        let ckpt = dir.join("vvae.safetensors");
        write_synthetic_vae_safetensors(&ckpt)?;

        let mem_std = Preset::LowRam.config();
        let mut mem_fast = Preset::LowRam.config();
        mem_fast.fast_vae = true;
        let vae_std = VideoVae::load(ckpt.to_str().unwrap(), &dev, &mem_std)?;
        let vae_fast = VideoVae::load(ckpt.to_str().unwrap(), &dev, &mem_fast)?;

        let pseudo = |i: usize, sd: u64| -> f32 {
            let mut x = (i as u64)
                .wrapping_mul(6364136223846793005)
                .wrapping_add(sd.wrapping_mul(1442695040888963407) ^ 0x9e3779b97f4a7c15);
            x ^= x >> 30;
            x = x.wrapping_mul(0xbf58476d1ce4e5b9);
            x ^= x >> 31;
            ((x >> 40) as f32 / (1u64 << 23) as f32) - 1.0
        };
        let z = Tensor::from_vec(
            (0..24 * 10 * 20 * 20).map(|i| pseudo(i, 99) * 0.4).collect::<Vec<_>>(),
            (1, 24, 10, 20, 20),
            &dev,
        )?;
        let out_std = vae_std.decode(&z)?.to_device(&Device::Cpu)?;
        let out_fast = vae_fast.decode(&z)?.to_device(&Device::Cpu)?;
        assert_eq!(out_std.dims(), &[3, 34, 320, 320]);
        assert_eq!(out_fast.dims(), &[3, 34, 320, 320]);
        assert_eq!(vae_fast.decode_u8(&z, None)?.frames, 34);

        let a = out_std.flatten_all()?.to_vec1::<f32>()?;
        let b = out_fast.flatten_all()?.to_vec1::<f32>()?;
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(&b) {
            dot += x as f64 * y as f64;
            na += x as f64 * x as f64;
            nb += y as f64 * y as f64;
        }
        let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
        assert!(cos >= 0.999, "fast_vae vs std cos={cos} < 0.999");

        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[cfg(feature = "mlx")]
    #[test]
    fn mlx_vae_int8_convrot_and_svdq4_match_reference() -> Result<()> {
        let _mem_guard = crate::apple::test_mem_lock();
        let dev = crate::backend::new_device(0)?;
        if !dev.is_metal() || !crate::mlx_vae::use_mlx_vae() {
            return Ok(());
        }
        let dir = std::env::temp_dir().join(format!("h3_vae_quant_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;
        let fp16_ckpt = dir.join("vvae_fp16.safetensors");
        let q4_ckpt = dir.join("vvae_int4.safetensors");
        write_synthetic_vae_safetensors(&fp16_ckpt)?;

        let mut mp = crate::config::MixedPrecisionConfig::default();
        mp.protect_first_blocks = 0;
        mp.protect_last_blocks = 0;
        let rep = crate::quantize::quantize_checkpoint(&crate::quantize::QuantizeOptions {
            input: fp16_ckpt.clone(),
            output: q4_ckpt.clone(),
            group_size: 128,
            svd_rank: 32,
            mixed_precision: mp,
            progress: None,
        })?;
        assert_eq!(rep.quantized_layers, 4);

        let z = Tensor::from_vec(
            (0..24 * 2 * 2).map(|i| ((i as f32) * 0.031).sin() * 0.5).collect::<Vec<_>>(),
            (1, 24, 1, 2, 2),
            &dev,
        )?;
        let vae_ref = VideoVae::load(fp16_ckpt.to_str().unwrap(), &dev, &Preset::LowRam.config())?;
        let out_ref = vae_ref.decode(&z)?.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;

        for preset in [Preset::Mac36, Preset::LowRam] {
            let vae_q4 = VideoVae::load(q4_ckpt.to_str().unwrap(), &dev, &preset.config())?;
            let out_q4 = vae_q4.decode(&z)?.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
            let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
            for (&a, &b) in out_q4.iter().zip(out_ref.iter()) {
                dot += a as f64 * b as f64;
                na += a as f64 * a as f64;
                nb += b as f64 * b as f64;
            }
            let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
            assert!(cos >= 0.99, "{preset:?} SvdQ4 VideoVAE cos={cos} < 0.99");
        }

        // Verify INT8 + ConvRot-256 on Video VAE block linear in both resident & streamed modes.
        let i8_ckpt = dir.join("vvae_int8_convrot.safetensors");
        let mut raw_map = candle_core::safetensors::load(&fp16_ckpt, &Device::Cpu)?;
        let qkv_w = raw_map.remove("decoder.transformer_blocks.0.attn.to_qkv.weight").unwrap().to_dtype(DType::F32)?;
        let qkv_rot = crate::weights::rotate_activation(&qkv_w, 256)?;
        let qkv_vals = qkv_rot.to_vec2::<f32>()?;
        let mut scales = Vec::with_capacity(qkv_vals.len());
        let mut qbytes = Vec::with_capacity(qkv_vals.len() * 2048);
        for row in &qkv_vals {
            let max_a = row.iter().map(|v| v.abs()).fold(1e-6f32, f32::max);
            let sc = max_a / 127.0;
            scales.push(sc);
            for &v in row {
                qbytes.push(((v / sc).round().clamp(-127.0, 127.0) as i8) as u8);
            }
        }
        raw_map.insert(
            "decoder.transformer_blocks.0.attn.to_qkv.weight".to_string(),
            Tensor::from_vec(qbytes, (6144, 2048), &Device::Cpu)?,
        );
        raw_map.insert(
            "decoder.transformer_blocks.0.attn.to_qkv.weight_scale".to_string(),
            Tensor::from_vec(scales, (6144, 1), &Device::Cpu)?,
        );
        let meta = serde_json::json!({"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256})
            .to_string()
            .into_bytes();
        let meta_len = meta.len();
        raw_map.insert(
            "decoder.transformer_blocks.0.attn.to_qkv.comfy_quant".to_string(),
            Tensor::from_vec(meta, meta_len, &Device::Cpu)?,
        );
        candle_core::safetensors::save(&raw_map, &i8_ckpt)?;

        for preset in [Preset::Mac36, Preset::LowRam] {
            let vae_i8 = VideoVae::load(i8_ckpt.to_str().unwrap(), &dev, &preset.config())?;
            let out_i8 = vae_i8.decode(&z)?.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
            let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
            for (&a, &b) in out_i8.iter().zip(out_ref.iter()) {
                dot += a as f64 * b as f64;
                na += a as f64 * a as f64;
                nb += b as f64 * b as f64;
            }
            let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
            assert!(cos >= 0.999, "{preset:?} INT8+ConvRot VideoVAE cos={cos} < 0.999");
        }

        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }
}
