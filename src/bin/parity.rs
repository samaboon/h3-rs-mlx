//! Parity checks against reference dumps written by `tools/ref_*.py` (ComfyUI), plus `bench`.
//!
//! usage: parity <ref_or_model_path> <check>...
//!   checks: dequant, dit, te, vae, audio, upscaler, upscaler_stages, bench, bench-synth, bench-mem

use std::path::PathBuf;

use anyhow::Result;
use candle_core::{DType, Device, Tensor};
use h3_rs::config::{MemoryConfig, Preset};
use h3_rs::weights::{QLinear, SafeFile};

fn models_dir() -> String {
    if let Ok(d) = std::env::var("H3_MODELS_DIR") {
        if !d.is_empty() {
            return d;
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let p = PathBuf::from(home).join(".cache/h3-rs/models");
        if p.is_dir() {
            return p.display().to_string();
        }
    }
    "/mnt/extra/ai/ComfyUI/models".to_string()
}

fn default_mem() -> MemoryConfig {
    #[cfg(feature = "mlx")]
    {
        Preset::Mac36.config()
    }
    #[cfg(not(feature = "mlx"))]
    {
        Preset::Gb24.config()
    }
}

fn current_rss_bytes() -> Option<usize> {
    let pid = std::process::id().to_string();
    let out = std::process::Command::new("ps")
        .args(["-o", "rss=", "-p", &pid])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let kb: usize = std::str::from_utf8(&out.stdout).ok()?.trim().parse().ok()?;
    Some(kb * 1024)
}

fn report(name: &str, got: &Tensor, want: &Tensor) -> Result<()> {
    let g = got.to_dtype(DType::F32)?.to_device(&Device::Cpu)?.flatten_all()?;
    let w = want.to_dtype(DType::F32)?.to_device(&Device::Cpu)?.flatten_all()?;
    let diff = (&g - &w)?.abs()?;
    let max = diff.max(0)?.to_scalar::<f32>()?;
    let mean = diff.mean_all()?.to_scalar::<f32>()?;
    let scale = w.abs()?.mean_all()?.to_scalar::<f32>()?;
    let dot = (&g * &w)?.sum_all()?.to_scalar::<f32>()?;
    let ng = g.sqr()?.sum_all()?.to_scalar::<f32>()?.sqrt();
    let nw = w.sqr()?.sum_all()?.to_scalar::<f32>()?.sqrt();
    println!(
        "{name:28} max|d| {max:.3e}  mean|d| {mean:.3e}  mean|ref| {scale:.3e}  rel {:.3e}  cos {:.6}",
        mean / scale.max(1e-12),
        dot / (ng * nw).max(1e-12)
    );
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() >= 2 && args[1] == "bench-synth" {
        return run_bench_synth();
    }
    if args.len() >= 2 && args[1] == "bench-mem" {
        return run_bench_mem();
    }
    if args.len() < 3 {
        anyhow::bail!("usage: parity <ref_dir_or_model_path> <check>... (or: parity bench-synth | parity bench-mem)");
    }
    let dir = &args[1];
    let m_dir = models_dir();
    let dev = h3_rs::backend::new_device(0)?;
    h3_rs::kernels::keep_pool_memory(&dev);
    for check in &args[2..] {
        match check.as_str() {
            "dequant" => {
                let r = SafeFile::open(format!("{dir}/dequant.safetensors"))?;
                let f = SafeFile::open(format!("{m_dir}/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors"))?;
                let l = QLinear::load(&f, "blocks.0.attn.qkv_proj", h3_rs::weights::Placement::Gpu, &dev, DType::BF16)?;
                report("dit qkv dequant (plain)", &l.dequant_plain(&dev, DType::F32)?, &r.load("dit_qkv_plain", &dev)?)?;
                let f = SafeFile::open(format!("{m_dir}/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"))?;
                let l = QLinear::load(&f, "model.layers.0.mlp.down_proj", h3_rs::weights::Placement::Gpu, &dev, DType::BF16)?;
                report("te down_proj nvfp4", &l.dequant(&dev, DType::F32)?, &r.load("te_down_plain", &dev)?)?;
            }
            "dit" => {
                let r = SafeFile::open(format!("{dir}/dit_fwd.safetensors"))?;
                let mem = default_mem();
                let mut dit = h3_rs::dit::Dit::load(&format!("{m_dir}/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors"), &dev, &mem, &[])?;
                dit.capture_blocks = vec![0, 1, 49];
                let ctx = r.load("ctx", &dev)?.get(0)?;
                let refined = dit.refine_text(&ctx)?;
                if let Ok(t) = SafeFile::open(format!("{dir}/refiner_stages.safetensors")) {
                    for (i, st) in dit.refine_text_stages(&ctx)?.iter().enumerate() {
                        report(&format!("refiner stage {i}"), st, &t.load(&format!("s{i}"), &dev)?)?;
                    }
                }
                report("refined text", &refined, &r.load("text_refined", &dev)?)?;
                let v = r.load("v", &dev)?;
                let a = r.load("a", &dev)?;
                let cond = h3_rs::dit::DitCond {
                    text: ctx,
                    tags: None,
                    keyframes: vec![],
                    refs: vec![],
                    seed: 0,
                    visual_cond_noise_aug: h3_rs::dit::VISUAL_COND_TIMESTEP,
                    audio_cond_noise_aug: h3_rs::dit::AUDIO_COND_TIMESTEP,
                    denoise: None,
                    control: None,
                };
                let run = dit.prepare(&cond, v.dims(), a.dim(3)?, vec![])?;
                let sigma = r.load("sigma", &Device::Cpu)?.to_vec1::<f32>()?[0] as f64;
                let (ov, oa) = dit.forward(&run, &v, &a, sigma)?;
                report("dit out video", &ov, &r.load("out_v", &dev)?)?;
                report("dit out audio", &oa, &r.load("out_a", &dev)?)?;
                if r.has("mask_v") {
                    // under a denoise mask: per-row timesteps and scaled velocity
                    let flat = |t: Tensor| -> Result<Vec<f32>> { Ok(t.flatten_all()?.to_vec1::<f32>()?) };
                    let mv = flat(r.load("mask_v", &Device::Cpu)?)?;
                    let ma = flat(r.load("mask_a", &Device::Cpu)?.narrow(2, 0, 1)?)?;
                    let masked = h3_rs::dit::DitCond { denoise: Some(h3_rs::dit::TokenMasks { video: Some(mv), audio: Some(ma) }), ..cond.clone() };
                    let run = dit.prepare(&masked, v.dims(), a.dim(3)?, vec![])?;
                    let (ov, oa) = dit.forward(&run, &v, &a, sigma)?;
                    report("dit out video (masked)", &ov, &r.load("out_mv", &dev)?)?;
                    report("dit out audio (masked)", &oa, &r.load("out_ma", &dev)?)?;
                }
                for (i, t) in dit.captured.borrow().iter() {
                    let rf = r.load(&format!("block{i}"), &dev)?;
                    report(&format!("block {i} out"), t, &rf)?;
                    for (nm, a, n) in [("text", 0, 40), ("audio", 40, 16), ("video", 56, t.dim(0)? - 56)] {
                        report(&format!("  block {i} {nm}"), &t.narrow(0, a, n)?, &rf.narrow(0, a, n)?)?;
                    }
                }
            }
            "vae" => {
                let r = SafeFile::open(format!("{dir}/vae_vae_enc.safetensors"))?;
                let mem = default_mem();
                let vae = h3_rs::vae_video::VideoVae::load(&format!("{m_dir}/vae/minimax_h3_video_vae_fp16.safetensors"), &dev, &mem)?;
                let px = vae.decode(&r.load("z", &dev)?)?; // [3, F, H, W]
                let want = r.load("pixels", &Device::Cpu)?.get(0)?.permute((3, 0, 1, 2))?; // [3, F, H, W]
                println!("decoded {:?} vs ref {:?}", px.dims(), want.dims());
                report("vae decode", &px, &want)?;
                let img = r.load("image", &Device::Cpu)?;
                let lat = vae.encode_image(&img)?;
                report("vae encode image", &lat, &r.load("latent", &dev)?)?;
            }
            "audio" => {
                let r = SafeFile::open(format!("{dir}/audio.safetensors"))?;
                let a = h3_rs::vae_audio::AudioVae::load(&format!("{m_dir}/vae/minimax_h3_audio_vae_fp32.safetensors"), &dev)?;
                let w = a.decode(&r.load("z", &dev)?)?;
                report("audio decode", &w, &r.load("wave", &Device::Cpu)?)?;
            }
            "te" => {
                let r = SafeFile::open(format!("{dir}/te.safetensors"))?;
                let mem = default_mem();
                let tok = h3_rs::text::Tokenizer::load_default()?;
                let te = h3_rs::text::TextEncoder::load(&format!("{m_dir}/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"), &dev, &mem)?;
                let prompt = "A red fox trots through fresh snow at dawn, breath steaming, soft wind and crunching footsteps.";
                for name in ["t2v", "i2v"] {
                    let images = if name == "i2v" { vec![r.load(&format!("{name}_image"), &Device::Cpu)?] } else { vec![] };
                    let pieces = tok.presentation(prompt, &images)?;
                    let ids: Vec<i64> = pieces.iter().filter_map(|p| if let h3_rs::text::Piece::Token(t) = p { Some(*t as i64) } else { None }).collect();
                    let want_ids = r.load(&format!("{name}_ids"), &Device::Cpu)?.to_vec1::<i64>()?;
                    println!("{name}: token ids match: {}", ids == want_ids);
                    let enc = te.encode(&pieces)?;
                    let want_tags = r.load(&format!("{name}_tags"), &Device::Cpu)?.to_vec1::<i64>()?;
                    let tags: Vec<i64> = enc.tags.iter().map(|t| *t as i64).collect();
                    println!("{name}: {} tokens, tags match: {}", tags.len(), tags == want_tags);
                    report(&format!("{name} hidden"), &enc.hidden, &r.load(&format!("{name}_hidden"), &dev)?)?;
                }
            }
            "venc" => {
                let r = SafeFile::open(format!("{dir}/venc.safetensors"))?;
                let vae = h3_rs::vae_video::VideoVae::load(&format!("{m_dir}/vae/minimax_h3_video_vae_fp16.safetensors"), &dev, &default_mem())?;
                let lat = vae.encode_frames(&r.load("frames", &Device::Cpu)?)?;
                report("vae encode 22 frames", &lat, &r.load("latent", &dev)?)?;
            }
            "aenc" => {
                let r = SafeFile::open(format!("{dir}/aenc.safetensors"))?;
                let e = h3_rs::vae_audio::AudioEncoder::load(&format!("{m_dir}/vae/minimax_h3_audio_vae_fp32.safetensors"), &dev)?;
                report("audio encode", &e.encode(&r.load("wave", &dev)?)?, &r.load("z", &dev)?)?;
            }
            "upscaler" => {
                let r = SafeFile::open(format!("{dir}/upscaler.safetensors"))?;
                let up = h3_rs::upscaler::LatentUpscaler::load(format!("{m_dir}/latent_upscale_models/minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors"), &dev)?;
                for c in ["a", "b", "c"] {
                    let z = r.load(&format!("{c}_z"), &dev)?;
                    let want = r.load(&format!("{c}_f16"), &dev)?;
                    let (ho, wo) = (want.dim(3)?, want.dim(4)?);
                    let scale = r.load(&format!("{c}_scale"), &Device::Cpu)?.to_vec1::<f32>()?[0] as f64;
                    let t = std::time::Instant::now();
                    let got = up.upscale(&z, ho, wo, Some(scale))?;
                    dev.synchronize()?;
                    println!("case {c}: {:?} -> {:?} in {:.2}s", z.dims(), got.dims(), t.elapsed().as_secs_f64());
                    report(&format!("upscaler {c} vs torch f16"), &got, &want)?;
                    report(&format!("upscaler {c} vs torch f32"), &got, &r.load(&format!("{c}_f32"), &dev)?)?;
                    report(&format!("  (torch f16 vs torch f32)"), &want, &r.load(&format!("{c}_f32"), &dev)?)?;
                }
            }
            "upscaler_stages" => {
                let r = SafeFile::open(format!("{dir}/upscaler_stages.safetensors"))?;
                let dt = if std::env::var("H3_F32").is_ok() { DType::F32 } else { DType::F16 };
                let up = h3_rs::upscaler::LatentUpscaler::load_as(format!("{m_dir}/latent_upscale_models/minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors"), &dev, dt)?;
                let x = r.load("s_x", &dev)?.squeeze(0)?.permute((1, 0, 2, 3))?.contiguous()?;
                let scale = r.load("s_scale", &Device::Cpu)?.to_vec1::<f32>()?[0] as f64;
                for (name, got) in up.stages(&x, scale, 17, 22)? {
                    let want = r.load(&format!("s_{name}"), &dev)?.squeeze(0)?.permute((1, 0, 2, 3))?;
                    report(&format!("stage {name}"), &got, &want)?;
                }
            }
            "bench" => {
                let mem = default_mem();
                let model_path = if std::path::Path::new(dir).is_file() {
                    dir.to_string()
                } else {
                    format!("{m_dir}/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors")
                };
                let t0 = std::time::Instant::now();
                let dit = h3_rs::dit::Dit::load(&model_path, &dev, &mem, &[])?;
                println!("loaded {} in {:.2}s (resident {}/{})", model_path, t0.elapsed().as_secs_f64(), dit.resident_blocks(), dit.cfg.layers);
                let text = Tensor::zeros((40, dit.cfg.text_dim), DType::BF16, &dev)?;
                let v = Tensor::zeros((1, dit.cfg.latents_dim, 3, 16, 16), DType::F32, &dev)?;
                let a = Tensor::zeros((1, dit.cfg.audio_dim, 2, 8), DType::F32, &dev)?;
                let cond = h3_rs::dit::DitCond {
                    text,
                    tags: None,
                    keyframes: vec![],
                    refs: vec![],
                    seed: 0,
                    visual_cond_noise_aug: h3_rs::dit::VISUAL_COND_TIMESTEP,
                    audio_cond_noise_aug: h3_rs::dit::AUDIO_COND_TIMESTEP,
                    denoise: None,
                    control: None,
                };
                let run = dit.prepare(&cond, v.dims(), a.dim(3)?, vec![])?;
                let _ = dit.forward(&run, &v, &a, 0.8)?; // warmup
                dev.synchronize()?;
                let t1 = std::time::Instant::now();
                let _ = dit.forward(&run, &v, &a, 0.5)?;
                dev.synchronize()?;
                println!("step time: {:.3} s/it (tokens={})", t1.elapsed().as_secs_f64(), run.seq_len());
                if let Some(rss) = current_rss_bytes() {
                    println!("RSS: {:.2} GiB", rss as f64 / (1u64 << 30) as f64);
                }
                #[cfg(feature = "mlx")]
                if let Ok(st) = h3_rs::apple::memory_stats() {
                    println!(
                        "MLX memory: active {:.2} GiB, peak {:.2} GiB, cache {:.1} MiB",
                        st.active as f64 / (1u64 << 30) as f64,
                        st.peak as f64 / (1u64 << 30) as f64,
                        st.cache as f64 / (1u64 << 20) as f64,
                    );
                }
            }
            "bench-synth" => run_bench_synth()?,
            "bench-mem" => run_bench_mem()?,
            c => anyhow::bail!("unknown check {c}"),
        }
    }
    Ok(())
}

fn run_bench_synth() -> Result<()> {
    println!("=== h3-rs Apple Silicon Synthetic Benchmark ===");
    #[cfg(feature = "mlx")]
    {
        h3_rs::apple::init()?;
        if let Some(chip) = h3_rs::apple::chip_brand() {
            println!("Hardware: {chip}");
        }
        if let Ok(st) = h3_rs::apple::memory_stats() {
            println!(
                "Unified Memory: {:.2} GiB physical, {:.2} GiB MLX limit",
                st.physical as f64 / (1u64 << 30) as f64,
                st.limit as f64 / (1u64 << 30) as f64,
            );
        }

        // 1. SVD speedup: Exact CPU SVD vs Randomized GPU+QR SVD on [4096, 1024], rank 32
        let (exact_ms, rand_ms, svd_cos) = h3_rs::quantize::benchmark_svd(4096, 1024, 32)?;
        println!(
            "[1] SVD [4096x1024, rank=32]: exact CPU {exact_ms:.1} ms vs randomized Metal {rand_ms:.1} ms ({:.1}x faster, cos={svd_cos:.6})",
            exact_ms / rand_ms.max(0.01)
        );

        // 2. INT8 (group_size=128) vs SvdQ4 (group_size=128, rank=32) on real DiT shapes
        for (label, out_f, in_f) in [
            ("DiT proj [1024x5376 -> 5376]", 5376usize, 5376usize),
            ("DiT fc1  [1024x5376 -> 14336]", 14336usize, 5376usize),
        ] {
            let rep = h3_rs::quantize::benchmark_linear_int8_vs_svdq4(1024, out_f, in_f, 128, 32)?;
            println!(
                "[2] {label}: INT8(g128) {:.2} ms ({:.2} MiB) vs SvdQ4(r32,g128) {:.2} ms ({:.2} MiB, {:.1}% smaller, quantize {:.0} ms, cos={:.5})",
                rep.int8_ms,
                rep.int8_bytes as f64 / (1u64 << 20) as f64,
                rep.svdq4_ms,
                rep.svdq4_bytes as f64 / (1u64 << 20) as f64,
                100.0 * (1.0 - rep.svdq4_bytes as f64 / rep.int8_bytes.max(1) as f64),
                rep.svdq4_build_ms,
                rep.cos,
            );
        }

        for (m, n, k) in [
            (1024usize, 5376usize, 5376usize),
            (4096, 5376, 5376),
            (14430, 5376, 5376),
            (4096, 14336, 5376),
            (14430, 14336, 5376),
        ] {
            println!("[3] Int8 GEMM [{m}x{k}] @ [{n}x{k}]^T:");
            for row in h3_rs::apple::benchmark_int8_gemm_candidates(m, n, k)? {
                println!(
                    "    {:<16} {:7.2} ms  {:6.2} TFLOPS  cos={:.6}  rel={:.5}",
                    row.name, row.ms, row.tflops, row.cos, row.rel_err
                );
            }
        }

        for (m, n, k) in [
            (4096usize, 5376usize, 5376usize),
            (14430, 5376, 5376),
            (14430, 14336, 5376),
        ] {
            println!("[3b] SvdQ4 GEMM [{m}x{k}] @ [{n}x{k}]^T (g128, r32):");
            for row in h3_rs::apple::benchmark_svdq4_gemm_candidates(m, n, k, 128, 32)? {
                println!(
                    "    {:<16} {:7.2} ms  {:6.2} TFLOPS  cos={:.6}  rel={:.5}",
                    row.name, row.ms, row.tflops, row.cos, row.rel_err
                );
            }
        }

        let (dense_ms, spark_ms) = h3_rs::apple::benchmark_spark_sdpa(16, 14430, 128, 64, 32)?;
        println!(
            "[4] Attention [1, 16, 14430, 128]: Dense {dense_ms:.2} ms vs Spark(b64, topk=32) {spark_ms:.2} ms ({:.2}x)",
            dense_ms / spark_ms.max(0.01)
        );

        let (vae_stock_ms, vae_fused_ms, vae_cos) =
            h3_rs::mlx_vae::benchmark_vae_block_mlx(4, 1797, 2048, 32, 64, 48)?;
        println!(
            "[5] Video VAE block [B=4, S=1797, dim=2048]: stock {vae_stock_ms:.2} ms vs Metal-fused {vae_fused_ms:.2} ms ({:.2}x, cos={vae_cos:.6})",
            vae_stock_ms / vae_fused_ms.max(0.01)
        );

        h3_rs::kernels::trim_pool();
        if let Ok(st) = h3_rs::apple::memory_stats() {
            println!(
                "MLX memory: active {:.1} MiB, peak {:.1} MiB, cache {:.1} MiB",
                st.active as f64 / (1u64 << 20) as f64,
                st.peak as f64 / (1u64 << 20) as f64,
                st.cache as f64 / (1u64 << 20) as f64,
            );
        }
        if let Some(rss) = current_rss_bytes() {
            println!("Process RSS: {:.1} MiB", rss as f64 / (1u64 << 20) as f64);
        }
    }
    #[cfg(not(feature = "mlx"))]
    println!("bench-synth requires --features mlx on Apple Silicon");
    Ok(())
}

fn run_bench_mem() -> Result<()> {
    #[cfg(not(feature = "mlx"))]
    {
        println!("bench-mem requires --features mlx on Apple Silicon");
        Ok(())
    }
    #[cfg(feature = "mlx")]
    {
        bench_mem_mlx::run()
    }
}

#[cfg(feature = "mlx")]
mod bench_mem_mlx {
    use super::current_rss_bytes;
    use anyhow::{Context, Result};
    use candle_core::{DType, Device, Tensor};
    use h3_rs::config::Preset;
    use h3_rs::dit::{Dit, DitCond, AUDIO_COND_TIMESTEP, VISUAL_COND_TIMESTEP};
    use h3_rs::text::{Piece, TextEncoder};
    use h3_rs::vae_video::VideoVae;
    use h3_rs::weights::SafeFile;
    use std::collections::HashMap;
    use std::path::{Path, PathBuf};

    const MIB: f64 = (1u64 << 20) as f64;
    const GIB: f64 = (1u64 << 30) as f64;

    struct TempDirGuard(PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[derive(Clone, Copy)]
    enum Stage {
        Te,
        Dit,
        Vae,
    }

    impl Stage {
        fn parse(s: &str) -> Result<Self> {
            match s {
                "te" => Ok(Self::Te),
                "dit" => Ok(Self::Dit),
                "vae" => Ok(Self::Vae),
                _ => anyhow::bail!("unknown bench-mem stage: {s}"),
            }
        }
        fn as_str(self) -> &'static str {
            match self {
                Self::Te => "te",
                Self::Dit => "dit",
                Self::Vae => "vae",
            }
        }
    }

    #[derive(Clone, Copy)]
    enum Mode {
        Mac36,
        LowRam,
    }

    impl Mode {
        fn parse(s: &str) -> Result<Self> {
            match s {
                "mac36" => Ok(Self::Mac36),
                "low_ram" => Ok(Self::LowRam),
                _ => anyhow::bail!("unknown bench-mem preset: {s}"),
            }
        }
        fn as_str(self) -> &'static str {
            match self {
                Self::Mac36 => "mac36",
                Self::LowRam => "low_ram",
            }
        }
        fn preset(self) -> Preset {
            match self {
                Self::Mac36 => Preset::Mac36,
                Self::LowRam => Preset::LowRam,
            }
        }
        fn label(self) -> &'static str {
            match self {
                Self::Mac36 => "Preset::Mac36",
                Self::LowRam => "Preset::LowRam",
            }
        }
    }

    struct WorkerMetrics {
        ms: f64,
        active_mib: f64,
        peak_mib: f64,
        rss_mib: f64,
        extra: usize,
        extra2: usize,
        extra3: usize,
    }

    impl WorkerMetrics {
        fn format_line(&self) -> String {
            format!(
                "H3_BENCH_MEM_RESULT {:.6} {:.6} {:.6} {:.6} {} {} {}",
                self.ms,
                self.active_mib,
                self.peak_mib,
                self.rss_mib,
                self.extra,
                self.extra2,
                self.extra3
            )
        }

        fn parse_output(stdout: &str) -> Result<Self> {
            let line = stdout
                .lines()
                .rev()
                .find(|l| l.starts_with("H3_BENCH_MEM_RESULT "))
                .context("missing H3_BENCH_MEM_RESULT line from worker")?;
            let parts: Vec<&str> = line.split_whitespace().collect();
            anyhow::ensure!(parts.len() == 8, "malformed worker output: {line}");
            Ok(Self {
                ms: parts[1].parse()?,
                active_mib: parts[2].parse()?,
                peak_mib: parts[3].parse()?,
                rss_mib: parts[4].parse()?,
                extra: parts[5].parse()?,
                extra2: parts[6].parse()?,
                extra3: parts[7].parse()?,
            })
        }
    }

    fn pseudo_rand(i: usize, seed: usize) -> f32 {
        let mut x = (i as u64)
            .wrapping_mul(6364136223846793005)
            .wrapping_add((seed as u64).wrapping_mul(1442695040888963407) ^ 0x9e3779b97f4a7c15);
        x ^= x >> 30;
        x = x.wrapping_mul(0xbf58476d1ce4e5b9);
        x ^= x >> 31;
        ((x >> 40) as f32 / (1u64 << 23) as f32) * 2.0 - 1.0
    }

    fn insert_dense(
        map: &mut HashMap<String, Tensor>,
        prefix: &str,
        out_f: usize,
        in_f: usize,
        seed: usize,
        with_bias: bool,
        dt: DType,
    ) -> Result<()> {
        let scale = 0.25 / (in_f as f32).sqrt();
        let w: Vec<f32> = (0..out_f * in_f)
            .map(|i| pseudo_rand(i, seed) * scale)
            .collect();
        map.insert(
            format!("{prefix}.weight"),
            Tensor::from_vec(w, (out_f, in_f), &Device::Cpu)?.to_dtype(dt)?,
        );
        if with_bias {
            let b: Vec<f32> = (0..out_f)
                .map(|i| pseudo_rand(i, seed + 1) * 0.02)
                .collect();
            map.insert(
                format!("{prefix}.bias"),
                Tensor::from_vec(b, out_f, &Device::Cpu)?.to_dtype(dt)?,
            );
        }
        Ok(())
    }

    fn insert_nvfp4(
        map: &mut HashMap<String, Tensor>,
        prefix: &str,
        out_f: usize,
        in_f: usize,
        seed: usize,
    ) -> Result<()> {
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
        let cq = serde_json::json!({"format": "nvfp4"}).to_string().into_bytes();
        let cq_len = cq.len();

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
            Tensor::from_slice(&[0.25f32], 1, &Device::Cpu)?,
        );
        map.insert(
            format!("{prefix}.pre_quant_scale"),
            Tensor::from_vec(pqs_data, in_f, &Device::Cpu)?.to_dtype(DType::BF16)?,
        );
        map.insert(
            format!("{prefix}.comfy_quant"),
            Tensor::from_vec(cq, cq_len, &Device::Cpu)?,
        );
        Ok(())
    }

    fn insert_i8(
        map: &mut HashMap<String, Tensor>,
        prefix: &str,
        out_f: usize,
        in_f: usize,
        seed: usize,
        convrot: Option<usize>,
        with_bias: bool,
    ) -> Result<()> {
        let mut q = vec![0u8; out_f * in_f];
        let mut sc = vec![0f32; out_f];
        for r in 0..out_f {
            sc[r] = 0.02 + 0.01 * ((r + seed) % 7) as f32;
            for c in 0..in_f {
                let v = (pseudo_rand(r * in_f + c, seed) * 60.0)
                    .round()
                    .clamp(-127.0, 127.0) as i8;
                q[r * in_f + c] = v as u8;
            }
        }
        map.insert(
            format!("{prefix}.weight"),
            Tensor::from_vec(q, (out_f, in_f), &Device::Cpu)?,
        );
        map.insert(
            format!("{prefix}.weight_scale"),
            Tensor::from_vec(sc, (out_f, 1), &Device::Cpu)?,
        );
        let mut quant = serde_json::json!({ "format": "int8_tensorwise" });
        if let Some(g) = convrot {
            quant["convrot"] = serde_json::json!(true);
            quant["convrot_groupsize"] = serde_json::json!(g);
        }
        let jb = quant.to_string().into_bytes();
        let jl = jb.len();
        map.insert(
            format!("{prefix}.comfy_quant"),
            Tensor::from_vec(jb, jl, &Device::Cpu)?,
        );
        if with_bias {
            let b: Vec<f32> = (0..out_f)
                .map(|r| pseudo_rand(r, seed + 2) * 0.05)
                .collect();
            map.insert(
                format!("{prefix}.bias"),
                Tensor::from_vec(b, out_f, &Device::Cpu)?,
            );
        }
        Ok(())
    }

    fn build_synth_te_nvfp4(path: &Path) -> Result<()> {
        let dt = DType::BF16;
        let (layers, vocab, hidden, inter, heads, kv_heads, head_dim) =
            (4usize, 128usize, 512usize, 1024usize, 8usize, 4usize, 64usize);
        let q_out = heads * head_dim;
        let kv_out = kv_heads * head_dim;
        let (vis_dim, vis_ffn, patch_in) = (64usize, 64usize, 1536usize);

        let mut map = HashMap::new();
        let emb_q: Vec<u8> = (0..vocab * hidden).map(|i| ((i * 19 + 3) & 0x3f) as u8).collect();
        let emb_s = vec![0.01f32; vocab];
        map.insert(
            "model.embed_tokens.weight".to_string(),
            Tensor::from_vec(emb_q, (vocab, hidden), &Device::Cpu)?,
        );
        map.insert(
            "model.embed_tokens.weight_scale".to_string(),
            Tensor::from_vec(emb_s, vocab, &Device::Cpu)?,
        );

        let ones_h = Tensor::ones(hidden, dt, &Device::Cpu)?;
        let ones_d = Tensor::ones(head_dim, dt, &Device::Cpu)?;
        for i in 0..layers {
            let p = format!("model.layers.{i}");
            map.insert(format!("{p}.input_layernorm.weight"), ones_h.clone());
            map.insert(format!("{p}.post_attention_layernorm.weight"), ones_h.clone());
            map.insert(format!("{p}.self_attn.q_norm.weight"), ones_d.clone());
            map.insert(format!("{p}.self_attn.k_norm.weight"), ones_d.clone());
            let sd = (i + 1) * 10;
            insert_nvfp4(&mut map, &format!("{p}.self_attn.q_proj"), q_out, hidden, sd)?;
            insert_nvfp4(&mut map, &format!("{p}.self_attn.k_proj"), kv_out, hidden, sd + 1)?;
            insert_nvfp4(&mut map, &format!("{p}.self_attn.v_proj"), kv_out, hidden, sd + 2)?;
            insert_nvfp4(&mut map, &format!("{p}.self_attn.o_proj"), hidden, q_out, sd + 3)?;
            insert_nvfp4(&mut map, &format!("{p}.mlp.gate_proj"), inter, hidden, sd + 4)?;
            insert_nvfp4(&mut map, &format!("{p}.mlp.up_proj"), inter, hidden, sd + 5)?;
            insert_nvfp4(&mut map, &format!("{p}.mlp.down_proj"), hidden, inter, sd + 6)?;
        }

        insert_dense(&mut map, "visual.patch_embed.proj", vis_dim, patch_in, 200, true, dt)?;
        let pos_v: Vec<f32> = (0..16 * vis_dim)
            .map(|i| pseudo_rand(i, 201) * 0.05)
            .collect();
        map.insert(
            "visual.pos_embed.weight".to_string(),
            Tensor::from_vec(pos_v, (16, vis_dim), &Device::Cpu)?.to_dtype(dt)?,
        );
        map.insert(
            "visual.merger.norm.weight".to_string(),
            Tensor::ones(vis_dim, dt, &Device::Cpu)?,
        );
        map.insert(
            "visual.merger.norm.bias".to_string(),
            Tensor::zeros(vis_dim, dt, &Device::Cpu)?,
        );
        insert_dense(&mut map, "visual.merger.linear_fc1", vis_ffn, vis_dim * 4, 202, true, dt)?;
        insert_dense(&mut map, "visual.merger.linear_fc2", hidden, vis_ffn, 203, true, dt)?;

        candle_core::safetensors::save(&map, path)?;
        Ok(())
    }

    fn build_synth_dit_int8_curve(path: &Path) -> Result<()> {
        let dt = DType::BF16;
        let (layers, hidden, head_dim, ffn) = (6usize, 512usize, 128usize, 1024usize);
        let (lat_dim, aud_dim, text_dim, t_dim, grid) = (24usize, 32usize, 64usize, 64usize, 16usize);
        let mut map = HashMap::new();

        insert_dense(&mut map, "video_patch_proj", hidden, lat_dim * 4, 1, true, dt)?;
        insert_dense(&mut map, "audio_patch_proj", hidden, aud_dim, 2, true, dt)?;
        insert_i8(&mut map, "condition_proj", hidden, text_dim, 3, None, true)?;

        let tbl: Vec<f32> = (0..grid * t_dim)
            .map(|i| (i as f32 * 0.03).sin() * 0.25)
            .collect();
        map.insert(
            "adaln_t_table".to_string(),
            Tensor::from_vec(tbl, (grid, t_dim), &Device::Cpu)?,
        );
        let inv_freq: Vec<f32> = (0..16)
            .map(|i| 1.0 / 10000f32.powf(i as f32 / 16.0))
            .collect();
        map.insert(
            "rope.inv_freq".to_string(),
            Tensor::from_vec(inv_freq, 16, &Device::Cpu)?,
        );

        let ones_h = Tensor::ones(hidden, dt, &Device::Cpu)?;
        let ones_d = Tensor::ones(head_dim, dt, &Device::Cpu)?;
        let rp = "token_refiner.blocks.0";
        map.insert(format!("{rp}.norm1.weight"), ones_h.clone());
        map.insert(format!("{rp}.norm2.weight"), ones_h.clone());
        map.insert(format!("{rp}.attn.q_norm.weight"), ones_d.clone());
        map.insert(format!("{rp}.attn.k_norm.weight"), ones_d.clone());
        insert_i8(&mut map, &format!("{rp}.attn.qkv_proj"), 3 * hidden, hidden, 10, Some(64), true)?;
        insert_i8(&mut map, &format!("{rp}.attn.out_proj"), hidden, hidden, 11, Some(64), true)?;
        insert_i8(&mut map, &format!("{rp}.mlp.fc1"), 2 * ffn, hidden, 12, Some(64), false)?;
        insert_i8(&mut map, &format!("{rp}.mlp.fc2"), hidden, ffn, 13, Some(64), false)?;
        map.insert("token_refiner.final_norm.weight".to_string(), ones_h.clone());

        for i in 0..layers {
            let p = format!("blocks.{i}");
            let nw1: Vec<f32> = (0..hidden)
                .map(|c| 0.9 + ((c + i) as f32 * 0.03).sin() * 0.1)
                .collect();
            let nw2: Vec<f32> = (0..hidden)
                .map(|c| 0.9 + ((c + i) as f32 * 0.05).cos() * 0.1)
                .collect();
            map.insert(
                format!("{p}.norm1.weight"),
                Tensor::from_vec(nw1, hidden, &Device::Cpu)?.to_dtype(dt)?,
            );
            map.insert(
                format!("{p}.norm2.weight"),
                Tensor::from_vec(nw2, hidden, &Device::Cpu)?.to_dtype(dt)?,
            );
            map.insert(format!("{p}.attn.q_norm.weight"), ones_d.clone());
            map.insert(format!("{p}.attn.k_norm.weight"), ones_d.clone());
            let sd = 20 + i * 10;
            insert_i8(&mut map, &format!("{p}.attn.qkv_proj"), 3 * hidden, hidden, sd, Some(64), true)?;
            insert_i8(&mut map, &format!("{p}.attn.out_proj"), hidden, hidden, sd + 1, Some(64), true)?;
            insert_i8(&mut map, &format!("{p}.mlp.fc1"), 2 * ffn, hidden, sd + 2, Some(64), false)?;
            insert_i8(&mut map, &format!("{p}.mlp.fc2"), hidden, ffn, sd + 3, Some(64), false)?;
            insert_dense(&mut map, &format!("{p}.adaln_proj.linear"), 18 * hidden, t_dim, sd + 4, true, dt)?;
        }

        map.insert("final_layer.norm.weight".to_string(), ones_h);
        insert_dense(&mut map, "final_layer.adaln_proj.linear", 2 * hidden, t_dim, 90, true, dt)?;
        insert_dense(&mut map, "final_layer.video_out", lat_dim * 4, hidden, 91, true, dt)?;
        insert_dense(&mut map, "final_layer.audio_out", aud_dim, hidden, 92, true, dt)?;

        candle_core::safetensors::save(&map, path)?;
        Ok(())
    }

    fn dit_streamed_bytes_per_forward(path: &Path, layers: usize) -> Result<usize> {
        let f = SafeFile::open(&path.display().to_string())?;
        let mut total = 0usize;
        for i in 0..layers {
            for suffix in [
                "attn.qkv_proj.weight",
                "attn.qkv_proj.weight_scale",
                "attn.out_proj.weight",
                "attn.out_proj.weight_scale",
                "mlp.fc1.weight",
                "mlp.fc1.weight_scale",
                "mlp.fc2.weight",
                "mlp.fc2.weight_scale",
                "adaln_proj.linear.weight",
                "adaln_proj.linear.bias",
            ] {
                let name = format!("blocks.{i}.{suffix}");
                if f.has(&name) {
                    total += f.bytes(&name)?.len();
                }
            }
        }
        Ok(total)
    }

    fn build_synth_vae(path: &Path) -> Result<()> {
        let dt = DType::F16;
        let (blocks, dim, ff_hidden, c_lat) = (2usize, 2048usize, 256usize, 24usize);
        let mut map = HashMap::new();

        let pq_w: Vec<f32> = (0..c_lat * c_lat)
            .map(|i| pseudo_rand(i, 1) * 0.1)
            .collect();
        map.insert(
            "post_quant_conv.weight".to_string(),
            Tensor::from_vec(pq_w, (c_lat, c_lat, 1, 1, 1), &Device::Cpu)?,
        );
        map.insert(
            "post_quant_conv.bias".to_string(),
            Tensor::zeros(c_lat, DType::F32, &Device::Cpu)?,
        );
        insert_dense(&mut map, "decoder.x_embedder", dim, c_lat, 2, true, dt)?;
        insert_dense(&mut map, "decoder.proj_out", 3 * 4 * 16 * 16, dim, 3, true, dt)?;
        map.insert(
            "decoder.register_tokens".to_string(),
            Tensor::zeros((1, 4, dim), dt, &Device::Cpu)?,
        );
        map.insert(
            "decoder.norm_out.weight".to_string(),
            Tensor::ones(dim, dt, &Device::Cpu)?,
        );
        map.insert(
            "decoder.norm_out.bias".to_string(),
            Tensor::zeros(dim, dt, &Device::Cpu)?,
        );

        for i in 0..blocks {
            let p = format!("decoder.transformer_blocks.{i}");
            map.insert(format!("{p}.norm1.weight"), Tensor::ones(dim, dt, &Device::Cpu)?);
            map.insert(format!("{p}.norm2.weight"), Tensor::ones(dim, dt, &Device::Cpu)?);
            map.insert(format!("{p}.scale1"), Tensor::ones(dim, dt, &Device::Cpu)?);
            map.insert(format!("{p}.scale2"), Tensor::ones(dim, dt, &Device::Cpu)?);
            let sd = 10 + i * 10;
            insert_dense(&mut map, &format!("{p}.attn.to_qkv"), dim * 3, dim, sd, true, dt)?;
            insert_dense(&mut map, &format!("{p}.attn.to_out"), dim, dim, sd + 1, true, dt)?;
            insert_dense(&mut map, &format!("{p}.ff.w1"), ff_hidden * 2, dim, sd + 2, true, dt)?;
            insert_dense(&mut map, &format!("{p}.ff.w2"), dim, ff_hidden, sd + 3, false, dt)?;
        }

        map.insert(
            "latents_mean".to_string(),
            Tensor::zeros(c_lat, DType::F32, &Device::Cpu)?,
        );
        map.insert(
            "latents_std".to_string(),
            Tensor::ones(c_lat, DType::F32, &Device::Cpu)?,
        );
        candle_core::safetensors::save(&map, path)?;
        Ok(())
    }

    fn run_worker(spec: &str) -> Result<()> {
        let mut it = spec.splitn(3, ':');
        let stage = Stage::parse(it.next().context("missing stage")?)?;
        let mode = Mode::parse(it.next().context("missing preset")?)?;
        let ckpt = it.next().context("missing ckpt path")?;

        h3_rs::apple::init()?;
        let dev = h3_rs::backend::new_device(0)?;
        h3_rs::kernels::keep_pool_memory(&dev);
        let mem = mode.preset().config();

        let metrics = match stage {
            Stage::Te => {
                let te = TextEncoder::load(ckpt, &dev, &mem)?;
                let pieces: Vec<Piece> = (0..128).map(Piece::Token).collect();
                let warm = te.encode(&pieces)?;
                anyhow::ensure!(warm.hidden.dims() == [128, 512]);
                drop(warm);
                dev.synchronize()?;

                let iters = 3usize;
                let t0 = std::time::Instant::now();
                for _ in 0..iters {
                    let enc = te.encode(&pieces)?;
                    anyhow::ensure!(enc.hidden.dims() == [128, 512]);
                }
                dev.synchronize()?;
                let ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
                let st = h3_rs::apple::memory_stats()?;
                let rss = current_rss_bytes().unwrap_or(0);
                WorkerMetrics {
                    ms,
                    active_mib: st.active as f64 / MIB,
                    peak_mib: st.peak as f64 / MIB,
                    rss_mib: rss as f64 / MIB,
                    extra: 0,
                    extra2: 0,
                    extra3: 0,
                }
            }
            Stage::Dit => {
                let dit = Dit::load(ckpt, &dev, &mem, &[])?;
                let resident = dit.resident_blocks();
                let layers = dit.cfg.layers;
                let text = Tensor::from_vec(
                    (0..16 * 64)
                        .map(|i| pseudo_rand(i, 100) * 0.5)
                        .collect::<Vec<_>>(),
                    (16, 64),
                    &dev,
                )?
                .to_dtype(DType::BF16)?;
                let v = Tensor::from_vec(
                    (0..24 * 3 * 16 * 16)
                        .map(|i| pseudo_rand(i, 101) * 0.5)
                        .collect::<Vec<_>>(),
                    (1, 24, 3, 16, 16),
                    &dev,
                )?;
                let a = Tensor::from_vec(
                    (0..32 * 2 * 16)
                        .map(|i| pseudo_rand(i, 102) * 0.5)
                        .collect::<Vec<_>>(),
                    (1, 32, 2, 16),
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
                    denoise: None,
                    control: None,
                };
                let run = dit.prepare(&cond, v.dims(), a.dim(3)?, vec![])?;
                let (wv, wa) = dit.forward(&run, &v, &a, 0.8)?;
                anyhow::ensure!(wv.dims() == v.dims() && wa.dims() == a.dims());
                drop((wv, wa));
                dev.synchronize()?;

                let iters = 3usize;
                let t0 = std::time::Instant::now();
                for _ in 0..iters {
                    let (ov, oa) = dit.forward(&run, &v, &a, 0.5)?;
                    anyhow::ensure!(ov.dims() == v.dims() && oa.dims() == a.dims());
                }
                dev.synchronize()?;
                let ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
                let st = h3_rs::apple::memory_stats()?;
                let rss = current_rss_bytes().unwrap_or(0);
                WorkerMetrics {
                    ms,
                    active_mib: st.active as f64 / MIB,
                    peak_mib: st.peak as f64 / MIB,
                    rss_mib: rss as f64 / MIB,
                    extra: resident,
                    extra2: layers,
                    extra3: 0,
                }
            }
            Stage::Vae => {
                let vae = VideoVae::load(ckpt, &dev, &mem)?;
                let z = Tensor::from_vec(
                    (0..24 * 6 * 2 * 2)
                        .map(|i| pseudo_rand(i, 300) * 0.25)
                        .collect::<Vec<_>>(),
                    (1, 24, 6, 2, 2),
                    &Device::Cpu,
                )?;
                let iters = 2usize;
                let (ms, peak_buf_bytes, total_buf_bytes, decoded_frames) = match mode {
                    Mode::Mac36 => {
                        let warm = vae.decode(&z)?;
                        let d = warm.dims();
                        anyhow::ensure!(d.len() == 4 && d[0] == 3 && d[1] > 0 && d[2] == 32 && d[3] == 32);
                        drop(warm);
                        dev.synchronize()?;

                        let mut out_bytes = 0usize;
                        let mut frames = 0usize;
                        let t0 = std::time::Instant::now();
                        for _ in 0..iters {
                            let px = vae.decode(&z)?;
                            let d = px.dims();
                            anyhow::ensure!(d.len() == 4 && d[0] == 3 && d[1] > 0 && d[2] == 32 && d[3] == 32);
                            frames = d[1];
                            out_bytes = px.elem_count() * std::mem::size_of::<f32>();
                        }
                        dev.synchronize()?;
                        (
                            t0.elapsed().as_secs_f64() * 1000.0 / iters as f64,
                            out_bytes,
                            out_bytes,
                            frames,
                        )
                    }
                    Mode::LowRam => {
                        let (wf, wh, ww) = vae.decode_u8_stream(&z, None, |_, _| Ok(()))?;
                        anyhow::ensure!(wf > 0 && wh == 32 && ww == 32);
                        dev.synchronize()?;

                        let mut max_chunk_bytes = 0usize;
                        let mut total_u8_bytes = 0usize;
                        let mut frames = 0usize;
                        let t0 = std::time::Instant::now();
                        for _ in 0..iters {
                            max_chunk_bytes = 0;
                            total_u8_bytes = 0;
                            let (f, h, w) = vae.decode_u8_stream(&z, None, |chunk, _| {
                                max_chunk_bytes = max_chunk_bytes.max(chunk.len());
                                total_u8_bytes += chunk.len();
                                Ok(())
                            })?;
                            anyhow::ensure!(f > 0 && h == 32 && w == 32);
                            frames = f;
                        }
                        dev.synchronize()?;
                        (
                            t0.elapsed().as_secs_f64() * 1000.0 / iters as f64,
                            max_chunk_bytes,
                            total_u8_bytes,
                            frames,
                        )
                    }
                };
                let st = h3_rs::apple::memory_stats()?;
                let rss = current_rss_bytes().unwrap_or(0);
                WorkerMetrics {
                    ms,
                    active_mib: st.active as f64 / MIB,
                    peak_mib: st.peak as f64 / MIB,
                    rss_mib: rss as f64 / MIB,
                    extra: peak_buf_bytes,
                    extra2: total_buf_bytes,
                    extra3: decoded_frames,
                }
            }
        };

        println!("{}", metrics.format_line());
        Ok(())
    }

    fn spawn_worker(exe: &Path, stage: Stage, mode: Mode, ckpt: &Path) -> Result<WorkerMetrics> {
        let spec = format!("{}:{}:{}", stage.as_str(), mode.as_str(), ckpt.display());
        let out = std::process::Command::new(exe)
            .arg("bench-mem")
            .env("H3_BENCH_MEM_WORKER", spec)
            .output()
            .with_context(|| format!("spawning worker for {} {}", stage.as_str(), mode.as_str()))?;
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            let stdout = String::from_utf8_lossy(&out.stdout);
            anyhow::bail!(
                "worker {} {} failed ({}):\nstdout: {stdout}\nstderr: {stderr}",
                stage.as_str(),
                mode.as_str(),
                out.status
            );
        }
        WorkerMetrics::parse_output(&String::from_utf8_lossy(&out.stdout))
    }

    pub fn run() -> Result<()> {
        if let Ok(spec) = std::env::var("H3_BENCH_MEM_WORKER") {
            return run_worker(&spec);
        }

        h3_rs::apple::init()?;
        println!("=== h3-rs Apple Silicon Memory Benchmark (bench-mem) ===");
        if let Some(chip) = h3_rs::apple::chip_brand() {
            println!("Hardware: {chip}");
        }
        if let Ok(st) = h3_rs::apple::memory_stats() {
            println!(
                "Unified Memory: {:.2} GiB physical, {:.2} GiB MLX limit",
                st.physical as f64 / GIB,
                st.limit as f64 / GIB,
            );
        }

        let dir = std::env::temp_dir().join(format!("h3_bench_mem_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;
        let _guard = TempDirGuard(dir.clone());

        let te_ckpt = dir.join("te_nvfp4.safetensors");
        let dit_ckpt = dir.join("dit_int8_curve.safetensors");
        let vae_ckpt = dir.join("vae_vit3d.safetensors");
        build_synth_te_nvfp4(&te_ckpt)?;
        build_synth_dit_int8_curve(&dit_ckpt)?;
        build_synth_vae(&vae_ckpt)?;
        let dit_stream_bytes = dit_streamed_bytes_per_forward(&dit_ckpt, 6)?;

        let exe = std::env::current_exe()?;

        // Stage 1: TextEncoder NVFP4
        println!("\n[Stage 1] TextEncoder NVFP4 (4 layers, hidden=512, inter=1024, heads=8, kv_heads=4, head_dim=64, seq=128)");
        for mode in [Mode::Mac36, Mode::LowRam] {
            let m = spawn_worker(&exe, Stage::Te, mode, &te_ckpt)?;
            println!(
                "  {:<14} {:>7.2} ms | MLX active {:>6.2} MiB, peak {:>6.2} MiB | RSS {:>6.2} MiB",
                mode.label(),
                m.ms,
                m.active_mib,
                m.peak_mib,
                m.rss_mib,
            );
        }

        // Stage 2: DiT INT8 curve
        println!("\n[Stage 2] DiT INT8 curve (6 blocks, hidden=512, heads=4, head_dim=128, ffn=1024)");
        for mode in [Mode::Mac36, Mode::LowRam] {
            let m = spawn_worker(&exe, Stage::Dit, mode, &dit_ckpt)?;
            let ms_per_block = m.ms / m.extra2.max(1) as f64;
            let stream_info = if matches!(mode, Mode::LowRam) {
                let mb_s = (dit_stream_bytes as f64 / 1e6) / (m.ms / 1000.0).max(1e-9);
                format!(", stream {:>6.1} MB/s ({:.2} MB/fwd)", mb_s, dit_stream_bytes as f64 / 1e6)
            } else {
                String::new()
            };
            println!(
                "  {:<14} resident {}/{} | {:>7.2} ms/fwd, {:>6.2} ms/block{} | MLX active {:>6.2} MiB, peak {:>6.2} MiB | RSS {:>6.2} MiB",
                mode.label(),
                m.extra,
                m.extra2,
                m.ms,
                ms_per_block,
                stream_info,
                m.active_mib,
                m.peak_mib,
                m.rss_mib,
            );
        }

        // Stage 3: VideoVae
        let mac_vae = spawn_worker(&exe, Stage::Vae, Mode::Mac36, &vae_ckpt)?;
        let low_vae = spawn_worker(&exe, Stage::Vae, Mode::LowRam, &vae_ckpt)?;
        anyhow::ensure!(
            mac_vae.extra3 == low_vae.extra3,
            "VideoVae frame count mismatch: decode()={} vs decode_u8_stream()={}",
            mac_vae.extra3,
            low_vae.extra3
        );
        println!(
            "\n[Stage 3] VideoVae ViT3D (2 blocks, latent_t=6, h=2, w=2 -> {} frames @ 32x32)",
            mac_vae.extra3
        );
        println!(
            "  {:<14} decode()           {:>7.2} ms | MLX peak {:>6.2} MiB | out buf {:>6.3} MiB (f32 full tensor)  | RSS {:>6.2} MiB",
            Mode::Mac36.label(),
            mac_vae.ms,
            mac_vae.peak_mib,
            mac_vae.extra as f64 / MIB,
            mac_vae.rss_mib,
        );
        println!(
            "  {:<14} decode_u8_stream() {:>7.2} ms | MLX peak {:>6.2} MiB | out buf {:>6.3} MiB (u8 peak chunk, {:.3} MiB total) | RSS {:>6.2} MiB",
            Mode::LowRam.label(),
            low_vae.ms,
            low_vae.peak_mib,
            low_vae.extra as f64 / MIB,
            low_vae.extra2 as f64 / MIB,
            low_vae.rss_mib,
        );

        Ok(())
    }
}
