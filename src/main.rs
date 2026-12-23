use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand};
use h3_rs::config::{MemoryConfig, Preset};
use h3_rs::pipeline::{self, ModelPaths, Request};
use h3_rs::sampling::Sampler;
use h3_rs::weights::Placement;

#[derive(Parser)]
#[command(name = "h3", version, about = "MiniMax H3 audio+video generation (ComfyUI checkpoints, CUDA & Apple Silicon MLX)")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

/// `./models` or `~/ComfyUI/models` when one exists, else `~/.cache/h3-rs/models`.
fn default_models_dir() -> PathBuf {
    let home = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_default();
    [PathBuf::from("models"), home.join("ComfyUI/models")].into_iter().find(|p| p.join("diffusion_models").is_dir()).unwrap_or_else(|| home.join(".cache/h3-rs/models"))
}

#[derive(clap::Args, Clone)]
struct Models {
    /// ComfyUI `models` directory (model names below resolve against its subfolders).
    #[arg(long, default_value_os_t = default_models_dir(), env = "H3_MODELS_DIR")]
    models_dir: PathBuf,
    /// Model to run: h3, h3-int4, h3-image, fasth3, singularity, or 10eros-learned; downloaded when missing;
    /// see `h3 models`. `serve` asks when this is left out on a terminal.
    #[arg(long, env = "H3_MODEL")]
    model: Option<String>,
    /// DiT checkpoint file or path; overrides --model (default: fl2va, or ref2va when references are given).
    #[arg(long)]
    dit: Option<String>,
    #[arg(long, default_value = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")]
    text_encoder: String,
    #[arg(long, default_value = "minimax_h3_video_vae_fp16.safetensors")]
    video_vae: String,
    #[arg(long, default_value = "minimax_h3_audio_vae_fp32.safetensors")]
    audio_vae: String,
    /// Latent upscaler (models/latent_upscale_models) for `--upscale` and `h3 upscale`.
    #[arg(long, default_value = pipeline::DEFAULT_UPSCALER)]
    upscaler: String,
}

impl Models {
    /// The chosen `--model`, if any and no explicit `--dit` overrides it.
    fn variant(&self) -> Result<Option<&'static h3_rs::variants::Variant>> {
        match (&self.model, &self.dit) {
            (Some(m), None) => Ok(Some(h3_rs::variants::find(m)?)),
            _ => Ok(None),
        }
    }
}

#[derive(clap::Args, Clone)]
struct Mem {
    /// Memory preset (see `h3 presets`). Defaults to `auto` on Apple Silicon (`low-ram` <30 GB, `mac32` 30-34 GB, `mac36` >=34 GB).
    #[arg(long, value_enum, default_value = if cfg!(feature = "mlx") { "auto" } else { "gb24" })]
    preset: Preset,
    /// TOML file with a [memory] table; overrides the preset.
    #[arg(long)]
    config: Option<String>,
    /// Override: DiT blocks resident on the GPU (-1 = auto).
    #[arg(long, allow_hyphen_values = true)]
    dit_gpu_blocks: Option<i64>,
    /// Override: text encoder layers resident on the GPU (-1 = auto).
    #[arg(long, allow_hyphen_values = true)]
    te_gpu_layers: Option<i64>,
    /// Override: where non-resident weights wait (ram | disk).
    #[arg(long)]
    offload: Option<String>,
    /// Override: max token rows per DiT MLP chunk.
    #[arg(long)]
    mlp_chunk: Option<usize>,
    #[arg(long, default_value_t = 0)]
    device: usize,
}

impl Mem {
    fn resolve(&self) -> Result<MemoryConfig> {
        #[cfg(feature = "mlx")]
        if self.config.is_none() && self.preset == Preset::Auto {
            if let Some(swap) = h3_rs::apple::system_swap_used_bytes() {
                if swap >= h3_rs::config::MAC_SWAP_LOW_RAM_BYTES {
                    eprintln!(
                        "[h3] host swap used is {} -> --preset auto selected low-ram (0/50 SSD stream)",
                        format_gib(swap)
                    );
                }
            }
        }
        let mut m = match &self.config {
            Some(p) => MemoryConfig::from_toml(p)?,
            None => self.preset.config(),
        };
        if let Some(v) = self.dit_gpu_blocks {
            m.dit_gpu_blocks = v;
        }
        if let Some(v) = self.te_gpu_layers {
            m.te_gpu_layers = v;
        }
        if let Some(v) = &self.offload {
            m.offload = match v.as_str() {
                "ram" => Placement::Ram,
                "disk" => Placement::Disk,
                "gpu" => Placement::Gpu,
                o => anyhow::bail!("--offload must be ram or disk, got {o}"),
            };
        }
        if let Some(v) = self.mlp_chunk {
            m.mlp_chunk = v;
        }
        Ok(m)
    }
}

#[derive(Subcommand)]
enum Cmd {
    /// Generate a video with audio.
    Generate {
        /// Prompt text (required unless --batch is supplied).
        #[arg(long, short, required_unless_present = "batch")]
        prompt: Option<String>,
        /// Optional path to a text file of prompts (one per line, `#` comments ignored); loads DiT once.
        #[arg(long, conflicts_with = "prompt")]
        batch: Option<PathBuf>,
        /// Canvas width (default: from the keyframe's aspect ratio, else 1344).
        #[arg(long)]
        width: Option<usize>,
        /// Canvas height (default: from the keyframe's aspect ratio, else 768).
        #[arg(long)]
        height: Option<usize>,
        /// Canvas area when width/height follow an aspect ratio (x 1024^2 pixels, step 32).
        #[arg(long, default_value_t = 1.0)]
        megapixels: f64,
        /// Aspect ratio W:H for text-to-video without explicit size (e.g. 9:16).
        #[arg(long)]
        aspect: Option<String>,
        /// Keyframe fitting when the canvas aspect differs (default: first stretch, last crop).
        #[arg(long, value_enum)]
        fit: Option<pipeline::Fit>,
        /// Reference image for ref2va (<Picture i>, repeatable, up to 9).
        #[arg(long)]
        ref_image: Vec<String>,
        /// Reference video for ref2va (<Video k>, repeatable, up to 3); its soundtrack becomes <Audio j>.
        #[arg(long)]
        ref_video: Vec<String>,
        /// Ignore reference videos' soundtracks.
        #[arg(long)]
        ref_video_mute: bool,
        /// Reference audio for ref2va (<Audio j>, repeatable, up to 3).
        #[arg(long)]
        ref_audio: Vec<String>,
        #[arg(long, value_enum, default_value = "match")]
        ref_image_size: pipeline::RefImageSize,
        /// Frame count at 24 fps (snapped up to 17k+5; 124 = ~5 s).
        #[arg(long, default_value_t = 124)]
        length: usize,
        /// Duration in seconds (overrides --length).
        #[arg(long)]
        seconds: Option<f64>,
        /// Sampling steps (default: the model's own, 20 unless --model says otherwise).
        #[arg(long)]
        steps: Option<usize>,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        /// Optional comma-separated seed sweep (e.g. `1,2,3`); loads DiT once and writes `_s<seed>` outputs.
        #[arg(long, value_delimiter = ',')]
        seeds: Option<Vec<u64>>,
        /// Auto-extend into N chained segments using each segment's last frame as the next first frame.
        #[arg(long, default_value_t = 1)]
        segments: usize,
        #[arg(long, value_enum, default_value = "res-multistep")]
        sampler: Sampler,
        /// Video flow shift (default: 12.0, or 6.0 automatically for Pika-H3-Flex-Turbo LoRAs).
        #[arg(long)]
        shift_video: Option<f64>,
        #[arg(long, default_value_t = 3.0)]
        shift_audio: f64,
        /// First keyframe image (fl2va).
        #[arg(long)]
        image: Option<String>,
        /// Last keyframe image (fl2va).
        #[arg(long)]
        last_image: Option<String>,
        /// Image or clip anchored at a frame, `PATH[@FRAME]` (repeatable; ComfyUI MiniMaxH3AddGuide). A video
        /// file is cut to 5, 22, 39... (17k+5) frames; FRAME defaults to 0 and counts from the end if negative.
        #[arg(long)]
        guide: Vec<String>,
        /// Audio anchored at a frame, `PATH[@FRAME]` (repeatable): speech for a talking image, music... Cropped
        /// to the video's remaining duration; set --seconds to its length. A video file gives its soundtrack.
        #[arg(long, alias = "audio-guide")]
        guide_audio: Vec<String>,
        /// Video (or image) to edit with --mask: the cells the mask keeps come from it, along with its soundtrack.
        #[arg(long, requires = "mask")]
        source: Option<String>,
        /// Ignore the source's soundtrack (the audio is then generated).
        #[arg(long)]
        source_mute: bool,
        /// Denoise mask over --source: an image or video, white = regenerate, black = keep, grey = partly.
        #[arg(long, requires = "source")]
        mask: Option<String>,
        /// What the mask does to the source's audio.
        #[arg(long, value_enum, default_value = "follow")]
        mask_audio: h3_rs::inpaint::MaskAudio,
        /// Fun ControlNet checkpoint (models/model_patches): steers the video with --control-video and/or the
        /// --source + --mask pair as an inpainting hint.
        #[arg(long)]
        controlnet: Option<String>,
        /// Control video for --controlnet (depth, pose, edges...).
        #[arg(long, requires = "controlnet")]
        control_video: Option<String>,
        #[arg(long, default_value_t = 1.0, requires = "controlnet")]
        control_strength: f64,
        /// Share of the sampling at which the ControlNet starts (0 = first step).
        #[arg(long, default_value_t = 0.0, requires = "controlnet")]
        control_start: f64,
        /// Share of the sampling at which the ControlNet stops (1 = last step).
        #[arg(long, default_value_t = 1.0, requires = "controlnet")]
        control_end: f64,
        /// LoRA file or alias (path, name in models/loras, or e.g. `flashgen-4step`, `turbo-8step`); repeat to stack.
        #[arg(long)]
        lora: Vec<String>,
        #[arg(long, default_value_t = 1.0)]
        lora_strength: f64,
        /// Fast draft 768p preset: 4-step FlashGen LoRA + 640x384 -> 2x latent upscale (1280x768, no high-res refine; softer than --hq).
        #[arg(long, conflicts_with_all = ["fast_480p", "hq", "turbo"])]
        fast: bool,
        /// Fastest 480p preset: 4-step FlashGen LoRA at 832x480.
        #[arg(long, conflicts_with_all = ["fast", "hq", "turbo"])]
        fast_480p: bool,
        /// Turbo <=5 min target preset: 3-step Taomate LoRA at 832x480 + --fast-vae + --spark-topk 32 (auto-uses h3-int4 if quantized locally).
        #[arg(long, conflicts_with_all = ["fast", "fast_480p", "hq"])]
        turbo: bool,
        /// Sharp 768p preset: 8-step Grade-A Pika LoRA (shift 6.0) + 640x384 -> 2x upscale (split 0.75) + --fast-vae + --spark-topk 32 + --teacache 0.08.
        #[arg(long, conflicts_with_all = ["fast", "fast_480p", "turbo"])]
        hq: bool,
        /// Keep attached LoRAs on the runtime path (skips slow INT8 merge on startup; auto-enabled on --turbo).
        #[arg(long)]
        lora_runtime: bool,
        /// Sample at the canvas size, upscale the latent SCALE times, and refine the rest of the steps at that
        /// larger size, which is what you get (1 < SCALE <= 4; needs the latent upscaler model).
        #[arg(long)]
        upscale: Option<f64>,
        /// With --upscale: fraction of the steps sampled at the low resolution (default 0.5, or 1.0 with `--fast`).
        #[arg(long)]
        upscale_split: Option<f64>,
        /// Single-frame image generation (`MiniMax-H3-Image`): skips audio decode and ffmpeg, saves PNG/JPG/WebP.
        #[arg(long)]
        image_only: bool,
        /// Two-stage Image-First -> FL2VA workflow: generate a 6-step keyframe first with `h3-image`, then animate it.
        #[arg(long)]
        image_first: bool,
        /// Optional path to keep the Stage 1 keyframe PNG generated by `--image-first`.
        #[arg(long, requires = "image_first")]
        image_first_out: Option<String>,
        /// Steps for the Stage 1 `--image-first` keyframe pass.
        #[arg(long, default_value_t = 6, requires = "image_first")]
        image_first_steps: usize,
        /// Opt-in TeaCache relative-L1 velocity reuse threshold (0 = disabled / lossless; e.g. 0.08).
        #[arg(long)]
        teacache: Option<f64>,
        /// Opt-in Spark-H3 top-K sparse attention blocks per query group (0 = disabled / dense; e.g. 32).
        #[arg(long)]
        spark_topk: Option<usize>,
        /// Fast Video VAE decode: reduces minimum spatial tile overlap from 64 px to 32 px while preserving 7-token temporal RoPE windows.
        #[arg(long)]
        fast_vae: bool,
        /// Safely boost quiet decoded audio tracks up to -1 dB peak without clipping (leaves silence untouched).
        #[arg(long)]
        normalize_audio: bool,
        /// Disable the in-memory and on-disk Qwen3-VL prompt embedding cache.
        #[arg(long)]
        no_prompt_cache: bool,
        #[arg(long, short, default_value = "h3_output.mp4")]
        output: String,
        /// Also save the sampled latents (safetensors) for `h3 decode` / `h3 upscale`.
        #[arg(long)]
        save_latents: Option<String>,
        #[arg(long, default_value_t = 18)]
        crf: u32,
        #[command(flatten)]
        models: Models,
        #[command(flatten)]
        mem: Mem,
    },
    /// Decode saved latents to an MP4.
    Decode {
        latents: String,
        /// Fast Video VAE decode: reduces minimum spatial tile overlap from 64 px to 32 px while preserving 7-token temporal RoPE windows.
        #[arg(long)]
        fast_vae: bool,
        /// Safely boost quiet decoded audio tracks up to -1 dB peak without clipping (leaves silence untouched).
        #[arg(long)]
        normalize_audio: bool,
        #[arg(long, short, default_value = "h3_output.mp4")]
        output: String,
        #[command(flatten)]
        models: Models,
        #[command(flatten)]
        mem: Mem,
    },
    /// Upscale a video file (its audio is kept) or saved latents (`generate --save-latents`) with the latent
    /// upscaler: encode, upscale in latent space, decode. This is the raw learned upscale;
    /// `generate --upscale` also re-noises and refines it with the DiT.
    ///
    /// Recommended (best first): A) the plain upscale, B) `--refine` with the official Open-H3-Regenerate-2K LoRA
    /// (default), C) `--refine` with `--refine-lora minimax_h3_open_regenerate_2k_refiner_rank_384_bf16.safetensors`.
    Upscale {
        /// A video file, or latents saved by `generate --save-latents` (`.safetensors`).
        input: String,
        /// Upscale factor (1 - 4) applied to the input's size (default 1.5).
        #[arg(long, conflicts_with_all = ["width", "height"])]
        scale: Option<f64>,
        /// Target width in pixels (rounded to 32); the height follows the aspect unless --height is given.
        #[arg(long)]
        width: Option<usize>,
        #[arg(long)]
        height: Option<usize>,
        #[arg(long, short, default_value = "h3_upscaled.mp4")]
        output: String,
        /// Also save the upscaled latents (latents input only).
        #[arg(long)]
        save_latents: Option<String>,
        #[arg(long, default_value_t = 18)]
        crf: u32,
        /// Refine instead of a plain upscale: after the latent upscale, re-noise and regenerate with a refiner LoRA
        /// (Open-H3-Regenerate-2K, 3 steps). The value is the prompt describing the video.
        #[arg(long)]
        refine: Option<String>,
        /// With --refine: LoRA file (path, or name in models/loras).
        #[arg(long, default_value = "Open-H3-Regenerate-2K/open_h3_regenerate_2k_lora.safetensors")]
        refine_lora: String,
        #[arg(long, default_value_t = 1.0)]
        refine_lora_strength: f64,
        /// With --refine: comma-separated sigmas, descending to 0 (default 0.909375,0.857143,0.666667,0).
        #[arg(long, value_delimiter = ',')]
        sigmas: Option<Vec<f64>>,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        #[command(flatten)]
        models: Models,
        #[command(flatten)]
        mem: Mem,
    },
    /// Serve an HTTP API (POST /v1/generate -> MP4) with all models kept loaded; see `h3_rs::serve`.
    Serve {
        /// Address to listen on
        #[arg(long, default_value = "127.0.0.1:8188")]
        addr: String,
        /// Default sampling steps for requests that leave it out (default: the model's own)
        #[arg(long)]
        steps: Option<usize>,
        /// Default LoRA for requests that leave `loras` out (repeat to stack; name in models/loras or a path)
        #[arg(long)]
        lora: Vec<String>,
        #[arg(long, default_value_t = 1.0)]
        lora_strength: f64,
        #[command(flatten)]
        models: Models,
        #[command(flatten)]
        mem: Mem,
    },
    /// List the models h3 can run and which are downloaded.
    Models {
        #[arg(long, default_value_os_t = default_models_dir(), env = "H3_MODELS_DIR")]
        models_dir: PathBuf,
    },
    /// Download model checkpoints without running anything (`--fast` or `--turbo` fetches a complete bundle).
    Download {
        /// One or more names from `h3 models` (defaults to `h3` main DiT when `--fast` or `--turbo` is set).
        #[arg(required_unless_present_any = ["fast", "turbo"])]
        names: Vec<String>,
        /// Download all files needed by `h3 generate --fast` (fl2va DiT, Qwen3-VL, Video/Audio VAEs, Upscaler, FlashGen 4-step LoRA).
        #[arg(long)]
        fast: bool,
        /// Download all files needed by `h3 generate --turbo` (same as `--fast` plus `taomate-3step` LoRA).
        #[arg(long)]
        turbo: bool,
        #[arg(long, default_value_os_t = default_models_dir(), env = "H3_MODELS_DIR")]
        models_dir: PathBuf,
    },
    /// Run a standardized Apple Silicon benchmark and print a paste-ready Markdown table.
    Bench,
    /// Print the memory presets as TOML.
    Presets,
    /// Check hardware, memory limits, ffmpeg, and local model checkpoints.
    Doctor {
        #[command(flatten)]
        models: Models,
    },
    /// Quantize an INT8 or BF16/FP16 DiT or Video VAE checkpoint to mixed-precision 4-bit SVDQuant (`h3-int4`).
    Quantize {
        /// Input `.safetensors` file (defaults to `--model` preset in `--models-dir`).
        input: Option<PathBuf>,
        /// Preset target when <INPUT> is omitted: h3, ref2va, fasth3, singularity, or vae.
        #[arg(long, default_value = "h3")]
        model: String,
        /// Output 4-bit SVDQuant `.safetensors` path (defaults to `<models_dir>/.../minimax_h3_*_int4_svdquant.safetensors`).
        #[arg(long, short)]
        output: Option<PathBuf>,
        #[arg(long, default_value_os_t = default_models_dir(), env = "H3_MODELS_DIR")]
        models_dir: PathBuf,
        /// MLX 4-bit affine group size (`32`, `64`, or `128`).
        #[arg(long, default_value_t = 128)]
        group_size: usize,
        /// Rank of the BF16 SVD outlier branch (`0` disables SVD branch).
        #[arg(long, default_value_t = 32)]
        svd_rank: usize,
        /// First `N` DiT blocks kept protected in INT8/BF16.
        #[arg(long, default_value_t = 2)]
        protect_first_blocks: usize,
        /// Last `N` DiT blocks kept protected in INT8/BF16.
        #[arg(long, default_value_t = 2)]
        protect_last_blocks: usize,
    },
}

fn format_gib(bytes: usize) -> String {
    format!("{:.2} GiB", bytes as f64 / (1024.0 * 1024.0 * 1024.0))
}

fn run_doctor(models: &Models) -> Result<()> {
    let backend = if cfg!(feature = "mlx") {
        "Apple Silicon MLX + Metal"
    } else if cfg!(feature = "cuda") {
        "CUDA"
    } else {
        "none"
    };
    println!("h3 doctor");
    println!("  backend:         {backend}");
    #[cfg(feature = "mlx")]
    {
        let swap = h3_rs::apple::system_swap_used_bytes();
        let resolved = h3_rs::apple::physical_memory()
            .map(|phys| h3_rs::config::mac_auto_preset_for_system(phys, swap))
            .unwrap_or(Preset::LowRam)
            .cli_name();
        println!("  default preset:  auto (-> {resolved})");
    }
    #[cfg(not(feature = "mlx"))]
    println!("  default preset:  gb24");

    #[cfg(feature = "mlx")]
    {
        if let Some(brand) = h3_rs::apple::chip_brand() {
            println!("  chip:            {brand}");
        }
        match h3_rs::apple::memory_stats() {
            Ok(st) => {
                println!("  unified memory:  {}", format_gib(st.physical));
                if let Some(avail) = h3_rs::apple::system_available_memory() {
                    println!("  host available:  {} (free + inactive)", format_gib(avail));
                }
                if let Some(swap) = h3_rs::apple::system_swap_used_bytes() {
                    println!("  host swap used:  {}", format_gib(swap));
                }
                println!("  mlx limit:       {}", format_gib(st.limit));
                println!(
                    "  mlx usage:       active {}, peak {}, cache {:.1} MiB",
                    format_gib(st.active),
                    format_gib(st.peak),
                    st.cache as f64 / (1024.0 * 1024.0)
                );
                if let Some(wired) = h3_rs::apple::wired_limit_mb() {
                    if wired == 0 {
                        println!("  wired limit:     0 (macOS default)");
                    } else {
                        println!("  wired limit:     {wired} MiB ({:.2} GiB)", wired as f64 / 1024.0);
                    }
                    if wired == 0 && st.physical <= 48 * (1024 * 1024 * 1024) {
                        let rec_mb = (st.physical / (1024 * 1024)) * 3 / 4;
                        let rec_gb = (rec_mb as f64 / 1024.0).round() as usize;
                        println!("  tip:             to keep ~8-9 GiB free for macOS and prevent MLX buffer thrashing:");
                        println!("                   sudo sysctl iogpu.wired_limit_mb={rec_mb}");
                        println!("                   export H3_UNIFIED_MEMORY_GB={rec_gb}");
                    }
                }
            }
            Err(e) => println!("  mlx memory:      unavailable ({e:#})"),
        }
    }

    match std::process::Command::new("ffmpeg").arg("-version").output() {
        Ok(out) if out.status.success() => {
            let line = String::from_utf8_lossy(&out.stdout)
                .lines()
                .next()
                .unwrap_or("ok")
                .to_string();
            println!("  ffmpeg:          {line}");
        }
        Ok(out) => println!("  ffmpeg:          error (exit {})", out.status),
        Err(e) => println!("  ffmpeg:          missing ({e})"),
    }

    println!("  models dir:      {}", models.models_dir.display());
    if let Some(avail) = h3_rs::download::available_disk_bytes(&models.models_dir) {
        println!(
            "  free disk:       {} (first `--fast` run needs ~43 GB)",
            format_gib(avail as usize)
        );
    }
    for sub in ["diffusion_models", "text_encoders", "vae", "latent_upscale_models", "loras"] {
        let dir = models.models_dir.join(sub);
        let mut found = Vec::new();
        if let Ok(rd) = std::fs::read_dir(&dir) {
            for entry in rd.flatten() {
                let p = entry.path();
                if p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("safetensors") {
                    let sz = entry.metadata().map(|m| m.len() as usize).unwrap_or(0);
                    found.push(format!("{} ({})", entry.file_name().to_string_lossy(), format_gib(sz)));
                } else if p.is_dir() {
                    if let Ok(sub_rd) = std::fs::read_dir(&p) {
                        for sub_e in sub_rd.flatten() {
                            let sp = sub_e.path();
                            if sp.is_file() && sp.extension().and_then(|e| e.to_str()) == Some("safetensors") {
                                let sz = sub_e.metadata().map(|m| m.len() as usize).unwrap_or(0);
                                found.push(format!(
                                    "{}/{} ({})",
                                    entry.file_name().to_string_lossy(),
                                    sub_e.file_name().to_string_lossy(),
                                    format_gib(sz)
                                ));
                            }
                        }
                    }
                }
            }
        }
        found.sort();
        if found.is_empty() {
            println!("    {sub:22} (none)");
        } else {
            println!("    {sub:22} {}", found.join(", "));
        }
    }
    let has_te = models.models_dir.join("text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors").is_file();
    let has_vvae = models.models_dir.join("vae/minimax_h3_video_vae_fp16.safetensors").is_file();
    let has_vvae4 = models.models_dir.join("vae/minimax_h3_video_vae_int4_svdquant.safetensors").is_file();
    let has_avae = models.models_dir.join("vae/minimax_h3_audio_vae_fp32.safetensors").is_file();
    let has_up = models.models_dir.join("latent_upscale_models").join(pipeline::DEFAULT_UPSCALER).is_file();
    let has_h3 = h3_rs::variants::find("h3").is_ok_and(|v| v.downloaded(&models.models_dir));
    let has_h3_4 = h3_rs::variants::find("h3-int4").is_ok_and(|v| v.downloaded(&models.models_dir));
    let has_fg = models.models_dir.join("loras").join(h3_rs::lora::resolve_alias("flashgen-4step").as_ref()).is_file();
    let has_tm = models.models_dir.join("loras").join(h3_rs::lora::resolve_alias("taomate-3step").as_ref()).is_file();
    let yn = |ok: bool| if ok { "ready" } else { "missing" };
    let preset_status = |need_up: bool, need_fg: bool, need_tm: bool| -> String {
        let ok_dit = has_h3 || has_h3_4;
        let ok_vvae = has_vvae || has_vvae4;
        let ok_lora = (!need_fg || has_fg) && (!need_tm || has_tm);
        let ok = ok_dit && has_te && ok_vvae && has_avae && (!need_up || has_up) && ok_lora;
        if !ok {
            return "missing".to_string();
        }
        let mut notes = Vec::new();
        if !has_h3 && has_h3_4 {
            notes.push("h3-int4");
        }
        if !has_vvae && has_vvae4 {
            notes.push("vae-int4");
        }
        if notes.is_empty() {
            "ready".to_string()
        } else {
            format!("ready ({})", notes.join(" + "))
        }
    };
    println!("  presets:");
    println!("    --fast     {} (run `h3 download --fast` if missing)", preset_status(true, true, false));
    println!("    --turbo    {} (run `h3 download --turbo` if missing)", preset_status(false, false, true));
    println!("    h3-int4    {} (optional: run `h3 quantize`)", yn(has_h3_4));
    println!("    vae-int4   {} (optional: run `h3 quantize --model vae`)", yn(has_vvae4));
    #[cfg(target_os = "macos")]
    println!("  video encoder:   {}", if h3_rs::media::videotoolbox_available() { "h264_videotoolbox (HW)" } else { "libx264 (CPU)" });
    Ok(())
}

fn run_bench() -> Result<()> {
    #[cfg(feature = "mlx")]
    {
        h3_rs::apple::init()?;
        let chip = h3_rs::apple::chip_brand().unwrap_or_else(|| "Apple Silicon".into());
        let st = h3_rs::apple::memory_stats()?;
        let avail = h3_rs::apple::system_available_memory()
            .map(format_gib)
            .unwrap_or_else(|| "unknown".into());
        let gemm_rows = h3_rs::apple::benchmark_int8_gemm_candidates(14430, 5376, 5376)?;
        let deq_bf16 = gemm_rows.iter().find(|r| r.name == "dequant_bf16_mm");
        let metal_w8 = gemm_rows.iter().find(|r| r.name == "metal_w8a16_f16");
        let (dense_ms, spark_ms) = h3_rs::apple::benchmark_spark_sdpa(16, 14430, 128, 64, 32)?;
        let (vae_stock_ms, vae_fused_ms, vae_cos) =
            h3_rs::mlx_vae::benchmark_vae_block_mlx(4, 1797, 2048, 32, 64, 48)?;
        let (_, rand_svd_ms, _) = h3_rs::quantize::benchmark_svd(4096, 1024, 32)?;
        println!("### h3-rs-mlx Community Benchmark (`h3 bench`)\n");
        println!("| Metric | Value |");
        println!("| --- | --- |");
        println!("| Chip | `{chip}` |");
        println!("| Unified Memory | `{}` (host available `{avail}`) |", format_gib(st.physical));
        println!("| Randomized Metal SVD [4096x1024, r32] | `{rand_svd_ms:.1} ms` |");
        if let Some(r) = deq_bf16 {
            println!("| INT8 GEMM (`dequant_bf16_mm`) [14430x5376] | `{:.2} ms` (**{:.2} TFLOPS**, cos={:.5}) |", r.ms, r.tflops, r.cos);
        }
        if let Some(r) = metal_w8 {
            println!("| INT8 GEMM (`metal_w8a16_f16`) [14430x5376] | `{:.2} ms` ({:.2} TFLOPS, cos={:.5}) |", r.ms, r.tflops, r.cos);
        }
        println!("| Spark SDPA [1, 16, 14430, 128] | `{dense_ms:.2} ms` -> `{spark_ms:.2} ms` (**{:.2}×**) |", dense_ms / spark_ms.max(0.01));
        println!("| Video VAE Block [B=4, S=1797, dim=2048] | `{vae_stock_ms:.2} ms` -> `{vae_fused_ms:.2} ms` (**{:.2}×**, cos={vae_cos:.6}) |", vae_stock_ms / vae_fused_ms.max(0.01));
        println!("| Video Encoder | `{}` |", if h3_rs::media::videotoolbox_available() { "h264_videotoolbox (HW)" } else { "libx264 (CPU)" });
        Ok(())
    }
    #[cfg(not(feature = "mlx"))]
    {
        anyhow::bail!("`h3 bench` requires --features mlx on Apple Silicon")
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Models { models_dir } => {
            println!("models in {}\n", models_dir.display());
            for l in h3_rs::variants::listing(&models_dir) {
                println!("  {l}");
            }
            println!("\nrun one with `h3 serve --model <name>`; models download on first use (or `h3 download <name>`), existing files in `diffusion_models/` are used as-is");
            println!("hidden 10Eros checkpoints remain selectable with `h3 serve --model 10eros-learned`, `--model 10eros`, or `--model 10eros-hybrid`");
        }
        Cmd::Download { names, fast, turbo, models_dir } => {
            if fast || turbo {
                let mut extra_files = vec![
                    ("text_encoders", "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"),
                    ("vae", "minimax_h3_video_vae_fp16.safetensors"),
                    ("vae", "minimax_h3_audio_vae_fp32.safetensors"),
                    ("latent_upscale_models", pipeline::DEFAULT_UPSCALER),
                    (
                        "loras",
                        "minimax_h3_4step_lora_flashgen_v1.0_768p_fl2va_pruned_avg_rank_13_bf16.safetensors",
                    ),
                ];
                if turbo {
                    extra_files.push((
                        "loras",
                        "minimax_h3_taomate_fl2va_3step_avg_rank_19_bf16.safetensors",
                    ));
                }
                let mut missing_bytes = 0u64;
                if names.is_empty() {
                    let h3_var = h3_rs::variants::find("h3")?;
                    if !h3_var.downloaded(&models_dir) {
                        missing_bytes += (h3_var.main.mb as u64) * 1_000_000;
                    }
                } else {
                    for n in &names {
                        let v = h3_rs::variants::find(n)?;
                        if !v.downloaded(&models_dir) {
                            missing_bytes += (v.main.mb as u64) * 1_000_000;
                        }
                    }
                }
                for &(sub, name) in &extra_files {
                    if !models_dir.join(sub).join(name).is_file() {
                        missing_bytes += h3_rs::download::approx_bytes(sub, name);
                    }
                }
                h3_rs::download::check_disk_space(
                    &models_dir,
                    missing_bytes,
                    if turbo { "the `h3 generate --turbo` model bundle" } else { "the `h3 generate --fast` model bundle" },
                )?;
                if names.is_empty() {
                    h3_rs::variants::find("h3")?.ensure_main(&models_dir)?;
                } else {
                    for n in &names {
                        h3_rs::variants::find(n)?.ensure_all(&models_dir)?;
                    }
                }
                for (sub, name) in extra_files {
                    h3_rs::download::ensure(&models_dir.join(sub), name)?;
                }
            } else {
                for n in names {
                    h3_rs::variants::find(&n)?.ensure_all(&models_dir)?;
                }
            }
        }
        Cmd::Bench => {
            run_bench()?;
        }
        Cmd::Presets => {
            for p in [Preset::Mac36, Preset::Mac32, Preset::Gb24, Preset::Gb16, Preset::Gb12, Preset::Gb8, Preset::Minimal, Preset::LowRam, Preset::Auto] {
                #[derive(serde::Serialize)]
                struct F {
                    memory: MemoryConfig,
                }
                println!("# --preset {:?}\n{}", p, toml::to_string(&F { memory: p.config() })?);
            }
        }
        Cmd::Doctor { models } => {
            run_doctor(&models)?;
        }
        Cmd::Quantize { input, model, output, models_dir, group_size, svd_rank, protect_first_blocks, protect_last_blocks } => {
            #[cfg(feature = "mlx")]
            {
                let (input, default_output) = match input {
                    Some(p) => (
                        p,
                        models_dir
                            .join("diffusion_models")
                            .join("minimax_h3_fl2va_int4_svdquant.safetensors"),
                    ),
                    None => match model.trim().to_ascii_lowercase().as_str() {
                        "h3" | "fl2va" => (
                            h3_rs::variants::find("h3")?.ensure_main(&models_dir)?,
                            models_dir
                                .join("diffusion_models")
                                .join("minimax_h3_fl2va_int4_svdquant.safetensors"),
                        ),
                        "ref2va" | "h3-ref" => (
                            h3_rs::download::ensure(
                                &models_dir.join("diffusion_models"),
                                "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
                            )?,
                            models_dir
                                .join("diffusion_models")
                                .join("minimax_h3_ref2va_int4_svdquant.safetensors"),
                        ),
                        "fasth3" => (
                            h3_rs::variants::find("fasth3")?.ensure_main(&models_dir)?,
                            models_dir
                                .join("diffusion_models")
                                .join("fasth3_omniref_8step_int4_svdquant.safetensors"),
                        ),
                        "singularity" => (
                            h3_rs::variants::find("singularity")?.ensure_main(&models_dir)?,
                            models_dir
                                .join("diffusion_models")
                                .join("Minimax-h3_Singularity_ref2va_v2_int4_svdquant.safetensors"),
                        ),
                        "vae" | "video-vae" => (
                            h3_rs::download::ensure(
                                &models_dir.join("vae"),
                                "minimax_h3_video_vae_fp16.safetensors",
                            )?,
                            models_dir
                                .join("vae")
                                .join("minimax_h3_video_vae_int4_svdquant.safetensors"),
                        ),
                        other => anyhow::bail!(
                            "unknown --model `{other}` for `h3 quantize` (expected h3, ref2va, fasth3, singularity, or vae)"
                        ),
                    },
                };
                let output = output.unwrap_or(default_output);
                let mut mp = h3_rs::config::MixedPrecisionConfig::default();
                mp.protect_first_blocks = protect_first_blocks;
                mp.protect_last_blocks = protect_last_blocks;
                let rep = h3_rs::quantize::quantize_checkpoint(&h3_rs::quantize::QuantizeOptions {
                    input,
                    output: output.clone(),
                    group_size,
                    svd_rank,
                    mixed_precision: mp,
                    progress: None,
                })?;
                println!(
                    "quantized {} layers (protected {} layers): {:.2} GB -> {:.2} GB ({})",
                    rep.quantized_layers,
                    rep.protected_layers,
                    rep.input_bytes as f64 / 1e9,
                    rep.output_bytes as f64 / 1e9,
                    output.display()
                );
            }
            #[cfg(not(feature = "mlx"))]
            {
                let _ = (input, model, output, models_dir, group_size, svd_rank, protect_first_blocks, protect_last_blocks);
                anyhow::bail!("`h3 quantize` requires the Apple Silicon MLX backend (--features mlx)");
            }
        }
        Cmd::Generate {
            prompt,
            batch,
            mut width,
            mut height,
            megapixels,
            aspect,
            fit,
            ref_image,
            ref_video,
            ref_video_mute,
            ref_audio,
            ref_image_size,
            length,
            seconds,
            steps,
            seed,
            seeds,
            segments,
            sampler,
            shift_video,
            shift_audio,
            image,
            last_image,
            guide,
            guide_audio,
            source,
            source_mute,
            mask,
            mask_audio,
            controlnet,
            control_video,
            control_strength,
            control_start,
            control_end,
            mut lora,
            lora_strength,
            fast,
            fast_480p,
            turbo,
            hq,
            lora_runtime,
            mut upscale,
            upscale_split,
            image_only,
            image_first,
            image_first_out,
            image_first_steps,
            mut teacache,
            mut spark_topk,
            mut fast_vae,
            normalize_audio,
            no_prompt_cache,
            output,
            save_latents,
            crf,
            models,
            mem,
        } => {
            let memc = mem.resolve()?;
            let dev = h3_rs::backend::new_device(mem.device)?;
            h3_rs::kernels::keep_pool_memory(&dev);
            let mut refs: Vec<pipeline::RefInput> = ref_image.into_iter().map(pipeline::RefInput::Image).collect();
            for v in ref_video {
                let audio = if !ref_video_mute && h3_rs::media::has_audio(&v) { Some(v.clone()) } else { None };
                refs.push(pipeline::RefInput::Video { path: v, audio });
            }
            refs.extend(ref_audio.into_iter().map(pipeline::RefInput::Audio));
            let default_dit = if refs.is_empty() { "minimax_h3_fl2va_pruned_int8_convrot.safetensors" } else { "minimax_h3_ref2va_pruned_int8_convrot.safetensors" };
            let variant = models.variant()?;
            let mut variant_dit = variant
                .map(|v| -> Result<PathBuf> {
                    if refs.is_empty() {
                        return v.ensure_main(&models.models_dir);
                    }
                    let p = v.reference_path(&models.models_dir);
                    h3_rs::variants::ensure_path(&p)?;
                    Ok(p)
                })
                .transpose()?
                .map(|p| p.display().to_string());
            let has_h3_int8 = h3_rs::variants::find("h3").is_ok_and(|v| v.downloaded(&models.models_dir));
            if variant.is_none() && models.dit.is_none() && refs.is_empty() && (turbo || !has_h3_int8) {
                if let Ok(v4) = h3_rs::variants::find("h3-int4") {
                    if v4.downloaded(&models.models_dir) {
                        if let Ok(p) = v4.ensure_main(&models.models_dir) {
                            if !turbo && !has_h3_int8 {
                                eprintln!(
                                    "[h3] using local 4-bit DiT ({}); pass --model h3 to fetch INT8",
                                    p.file_name().and_then(|n| n.to_str()).unwrap_or("h3-int4")
                                );
                            }
                            variant_dit = Some(p.display().to_string());
                        }
                    }
                }
            }
            let effective_video_vae = if turbo
                && models.video_vae == "minimax_h3_video_vae_fp16.safetensors"
                && models.models_dir.join("vae/minimax_h3_video_vae_int4_svdquant.safetensors").is_file()
            {
                "int4"
            } else {
                models.video_vae.as_str()
            };
            let has_custom_size = width.is_some()
                || height.is_some()
                || aspect.is_some()
                || image.is_some()
                || last_image.is_some()
                || image_first
                || !refs.is_empty();
            let mut supplied_fast_upscale = false;
            let mut supplied_hq_upscale = false;
            if fast || fast_480p {
                if lora.is_empty() && variant.is_none_or(|v| matches!(v.id, "h3" | "h3-int4")) {
                    lora.push("flashgen-4step".to_string());
                }
                if fast {
                    if !has_custom_size {
                        width = Some(640);
                        height = Some(384);
                    }
                    if upscale.is_none() {
                        upscale = Some(2.0);
                        supplied_fast_upscale = true;
                    }
                } else if !has_custom_size {
                    width = Some(832);
                    height = Some(480);
                }
            } else if turbo {
                if lora.is_empty() && variant.is_none_or(|v| matches!(v.id, "h3" | "h3-int4")) {
                    lora.push("taomate-3step".to_string());
                }
                if !has_custom_size {
                    width = Some(832);
                    height = Some(480);
                }
                fast_vae = true;
                if spark_topk.is_none() {
                    spark_topk = Some(32);
                }
            } else if hq {
                if lora.is_empty() && variant.is_none_or(|v| matches!(v.id, "h3" | "h3-int4")) {
                    lora.push("pika-8step".to_string());
                }
                if !has_custom_size {
                    width = Some(640);
                    height = Some(384);
                }
                if upscale.is_none() {
                    upscale = Some(2.0);
                    supplied_hq_upscale = true;
                }
                fast_vae = true;
                if spark_topk.is_none() {
                    spark_topk = Some(32);
                }
                if teacache.is_none() {
                    teacache = Some(0.08);
                }
            }
            if (lora_runtime || turbo) && std::env::var_os("H3_LORA_RUNTIME").is_none() {
                std::env::set_var("H3_LORA_RUNTIME", "1");
            }
            if let Some(avail_disk) = h3_rs::download::available_disk_bytes(&models.models_dir) {
                if avail_disk < (2u64 << 30) {
                    eprintln!(
                        "[h3] warning: low free disk space ({:.2} GiB) in {}",
                        avail_disk as f64 / (1u64 << 30) as f64,
                        models.models_dir.display()
                    );
                }
            }
            #[cfg(feature = "mlx")]
            if let Some(avail_ram) = h3_rs::apple::system_available_memory() {
                if avail_ram < (10u64 << 30) as usize {
                    eprintln!(
                        "[h3] warning: host available RAM is low ({}) — DiT resident blocks may be capped",
                        format_gib(avail_ram)
                    );
                }
            }
            let upscale_split = upscale_split.unwrap_or(if supplied_fast_upscale {
                1.0
            } else if supplied_hq_upscale {
                0.75
            } else {
                0.5
            });
            let resolved_loras: Vec<String> = lora
                .into_iter()
                .map(|l| h3_rs::lora::resolve_alias(&l).into_owned())
                .collect();
            let shift_video = shift_video
                .or_else(|| resolved_loras.iter().find_map(|l| h3_rs::lora::preset_shift_video(l)))
                .unwrap_or(12.0);
            let steps = steps
                .or_else(|| resolved_loras.iter().find_map(|l| h3_rs::lora::preset_steps(l)))
                .or(variant.map(|v| v.steps))
                .unwrap_or(20);
            let paths = ModelPaths::resolve(&models.models_dir, variant_dit.as_deref().or(models.dit.as_deref()).unwrap_or(default_dit), &models.text_encoder, effective_video_vae, &models.audio_vae)?
                .with_upscaler(&models.models_dir, &models.upscaler, upscale.is_some())?;
            let aspect = match aspect {
                Some(a) => {
                    let (x, y) = a.split_once(':').ok_or_else(|| anyhow::anyhow!("--aspect must look like 16:9"))?;
                    Some((x.trim().parse::<f64>()?, y.trim().parse::<f64>()?))
                }
                None => None,
            };
            let loras = resolved_loras
                .into_iter()
                .map(|l| -> anyhow::Result<_> {
                    let p = if std::path::Path::new(&l).is_file() { l } else { h3_rs::download::ensure(&models.models_dir.join("loras"), &l)?.display().to_string() };
                    Ok((p, lora_strength))
                })
                .collect::<anyhow::Result<Vec<_>>>()?;
            let guides: Vec<pipeline::Guide> = guide
                .iter()
                .map(|g| pipeline::Guide::parse(g, pipeline::GuideKind::Visual))
                .chain(guide_audio.iter().map(|g| pipeline::Guide::parse(g, pipeline::GuideKind::Audio)))
                .collect();
            let control = controlnet
                .map(|c| -> anyhow::Result<_> {
                    Ok(pipeline::ControlRequest {
                        model: if std::path::Path::new(&c).is_file() { c.into() } else { h3_rs::download::ensure(&models.models_dir.join("model_patches"), &c)? },
                        video: control_video,
                        strength: control_strength,
                        start: control_start,
                        end: control_end,
                    })
                })
                .transpose()?;
            let length = seconds.map(|s| (s * pipeline::FPS as f64).round() as usize).unwrap_or(length);
            let image_only = image_only || variant.is_some_and(|v| v.id == "h3-image") || length == 1;
            let output = if image_only && output == "h3_output.mp4" {
                "h3_output.png".to_string()
            } else {
                output
            };
            let teacache_threshold = teacache.unwrap_or(memc.teacache_threshold);
            let spark_topk = spark_topk.unwrap_or(memc.spark_topk);
            let prompts: Vec<String> = if let Some(bf) = batch {
                let txt = std::fs::read_to_string(&bf)?;
                let list: Vec<String> = txt
                    .lines()
                    .map(|l| l.trim())
                    .filter(|l| !l.is_empty() && !l.starts_with('#'))
                    .map(String::from)
                    .collect();
                anyhow::ensure!(!list.is_empty(), "batch prompt file {} contained no prompts", bf.display());
                list
            } else {
                vec![prompt.unwrap_or_default()]
            };
            let seed_list: Vec<u64> = seeds.filter(|v| !v.is_empty()).unwrap_or_else(|| vec![seed]);
            let segments = segments.max(1);
            let multi_run = prompts.len() > 1 || seed_list.len() > 1;
            let suffix_output = |base: &str, tag: &str| -> String {
                let p = std::path::Path::new(base);
                let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("h3_output");
                let ext = p.extension().and_then(|s| s.to_str()).unwrap_or("mp4");
                match p.parent().filter(|d| !d.as_os_str().is_empty()) {
                    Some(dir) => dir.join(format!("{stem}_{tag}.{ext}")).display().to_string(),
                    None => format!("{stem}_{tag}.{ext}"),
                }
            };

            if image_first && !multi_run && segments == 1 {
                if image.is_some() {
                    anyhow::bail!("--image-first cannot be combined with --image");
                }
                if !refs.is_empty() {
                    anyhow::bail!("--image-first cannot be combined with references");
                }
                let prompt0 = &prompts[0];
                let kf_path = image_first_out.unwrap_or_else(|| format!("{output}.keyframe.png"));
                let img_dit = h3_rs::variants::find("h3-image")?.ensure_main(&models.models_dir)?;
                let img_paths = ModelPaths::resolve(
                    &models.models_dir,
                    &img_dit.display().to_string(),
                    &models.text_encoder,
                    effective_video_vae,
                    &models.audio_vae,
                )?;
                let img_req = Request {
                    prompt: prompt0.clone(),
                    width,
                    height,
                    megapixels,
                    aspect,
                    fit,
                    refs: vec![],
                    ref_image_size,
                    length: 1,
                    steps: image_first_steps,
                    seed: seed_list[0],
                    sampler,
                    shift_video,
                    shift_audio,
                    first_frame: None,
                    last_frame: None,
                    loras: vec![],
                    guides: vec![],
                    source: None,
                    source_mute: false,
                    mask: None,
                    mask_audio: Default::default(),
                    control: None,
                    upscale: None,
                    image_only: true,
                    teacache_threshold,
                    spark_topk: 0,
                    fast_vae,
                    normalize_audio: false,
                    no_prompt_cache,
                    output: kf_path.clone(),
                    save_latents: None,
                    crf,
                };
                pipeline::generate(&img_req, &img_paths, &memc, &dev)?;
                let req = Request {
                    prompt: prompt0.clone(),
                    width,
                    height,
                    megapixels,
                    aspect,
                    fit,
                    refs,
                    ref_image_size,
                    length,
                    steps,
                    seed: seed_list[0],
                    sampler,
                    shift_video,
                    shift_audio,
                    first_frame: Some(kf_path),
                    last_frame: last_image,
                    loras,
                    guides,
                    source,
                    source_mute,
                    mask,
                    mask_audio,
                    control,
                    upscale: upscale.map(|scale| pipeline::Upscale { scale, split: upscale_split }),
                    image_only,
                    teacache_threshold,
                    spark_topk,
                    fast_vae,
                    normalize_audio,
                    no_prompt_cache,
                    output,
                    save_latents,
                    crf,
                };
                pipeline::generate(&req, &paths, &memc, &dev)?;
            } else if !multi_run && segments == 1 {
                let req = Request {
                    prompt: prompts[0].clone(),
                    width,
                    height,
                    megapixels,
                    aspect,
                    fit,
                    refs,
                    ref_image_size,
                    length,
                    steps,
                    seed: seed_list[0],
                    sampler,
                    shift_video,
                    shift_audio,
                    first_frame: image,
                    last_frame: last_image,
                    loras,
                    guides,
                    source,
                    source_mute,
                    mask,
                    mask_audio,
                    control,
                    upscale: upscale.map(|scale| pipeline::Upscale { scale, split: upscale_split }),
                    image_only,
                    teacache_threshold,
                    spark_topk,
                    fast_vae,
                    normalize_audio,
                    no_prompt_cache,
                    output,
                    save_latents,
                    crf,
                };
                pipeline::generate(&req, &paths, &memc, &dev)?;
            } else {
                // Batch / seed sweep / multi-segment auto-extend: load the DiT & VAEs ONCE.
                let mut eng = pipeline::Engine::new(paths.clone(), None, memc.clone(), dev.clone(), false);
                if segments == 1 {
                    // Sample all latents with DiT loaded once, then decode all videos/images with VAEs loaded once.
                    let all_text_only = image.is_none() && last_image.is_none() && refs.is_empty();
                    if prompts.len() > 1 && all_text_only && !no_prompt_cache {
                        for p_text in &prompts {
                            eng.cache_text_prompt(p_text, false)?;
                        }
                        eng.release_vaes();
                    }
                    let mut pending: Vec<(Request, pipeline::SampledLatents, String)> = Vec::new();
                    let sweep_t0 = std::time::Instant::now();
                    for (pi, p_text) in prompts.iter().enumerate() {
                        for &sd in &seed_list {
                            let tag = if prompts.len() > 1 && seed_list.len() > 1 {
                                format!("{}_s{sd}", pi + 1)
                            } else if prompts.len() > 1 {
                                format!("{}", pi + 1)
                            } else if seed_list.len() > 1 {
                                format!("s{sd}")
                            } else {
                                String::new()
                            };
                            let out_target = if tag.is_empty() { output.clone() } else { suffix_output(&output, &tag) };
                            let lat_target = save_latents.as_deref().map(|lp| {
                                if tag.is_empty() { lp.to_string() } else { suffix_output(lp, &tag) }
                            });
                            let req = Request {
                                prompt: p_text.clone(),
                                width,
                                height,
                                megapixels,
                                aspect,
                                fit,
                                refs: refs.clone(),
                                ref_image_size,
                                length,
                                steps,
                                seed: sd,
                                sampler,
                                shift_video,
                                shift_audio,
                                first_frame: image.clone(),
                                last_frame: last_image.clone(),
                                loras: loras.clone(),
                                guides: guides.clone(),
                                source: source.clone(),
                                source_mute,
                                mask: mask.clone(),
                                mask_audio,
                                control: control.clone(),
                                upscale: upscale.map(|scale| pipeline::Upscale { scale, split: upscale_split }),
                                image_only,
                                teacache_threshold,
                                spark_topk,
                                fast_vae,
                                normalize_audio,
                                no_prompt_cache,
                                output: out_target.clone(),
                                save_latents: lat_target.clone(),
                                crf,
                            };
                            let sampled = eng.sample_latents_keep_dit(&req)?;
                            if let Some(lp) = &lat_target {
                                pipeline::save_latents(lp, &sampled.zv, &sampled.za)?;
                                eprintln!("[h3] latents saved to {lp}");
                            }
                            pending.push((req, sampled, out_target));
                        }
                    }
                    eng.release_dit();
                    let was_keep = eng.keep_models();
                    eng.set_keep_models(true);
                    let mut dec_err = None;
                    for (req, sampled, out_target) in &pending {
                        if let Err(e) = eng.decode_sampled(sampled, req) {
                            dec_err = Some(e);
                            break;
                        }
                        eprintln!("[h3] rendered -> {out_target}");
                    }
                    eng.set_keep_models(was_keep);
                    eng.release_vaes();
                    if let Some(e) = dec_err {
                        return Err(e);
                    }
                    eprintln!(
                        "[h3] batch done: {} output(s) in {:.1}s",
                        pending.len(),
                        sweep_t0.elapsed().as_secs_f64()
                    );
                } else {
                    eng.preload_with(&loras)?;
                    for (pi, p_text) in prompts.iter().enumerate() {
                        for &sd in &seed_list {
                            let out_target = if prompts.len() > 1 && seed_list.len() > 1 {
                                suffix_output(&output, &format!("{}_s{sd}", pi + 1))
                            } else if prompts.len() > 1 {
                                suffix_output(&output, &format!("{}", pi + 1))
                            } else if seed_list.len() > 1 {
                                suffix_output(&output, &format!("s{sd}"))
                            } else {
                                output.clone()
                            };
                            let mut cur_first = image.clone();
                            let mut seg_files = Vec::with_capacity(segments);
                            let mut temp_files = Vec::new();
                            for seg in 0..segments {
                                let seg_out = suffix_output(&out_target, &format!("seg{}", seg + 1));
                                let seg_last = if seg + 1 == segments { last_image.clone() } else { None };
                                let req = Request {
                                    prompt: p_text.clone(),
                                    width,
                                    height,
                                    megapixels,
                                    aspect,
                                    fit,
                                    refs: refs.clone(),
                                    ref_image_size,
                                    length,
                                    steps,
                                    seed: sd.wrapping_add(seg as u64),
                                    sampler,
                                    shift_video,
                                    shift_audio,
                                    first_frame: cur_first.clone(),
                                    last_frame: seg_last,
                                    loras: loras.clone(),
                                    guides: guides.clone(),
                                    source: source.clone(),
                                    source_mute,
                                    mask: mask.clone(),
                                    mask_audio,
                                    control: control.clone(),
                                    upscale: upscale.map(|scale| pipeline::Upscale { scale, split: upscale_split }),
                                    image_only: false,
                                    teacache_threshold,
                                    spark_topk,
                                    fast_vae,
                                    normalize_audio,
                                    no_prompt_cache,
                                    output: seg_out.clone(),
                                    save_latents: None,
                                    crf,
                                };
                                eng.generate(&req)?;
                                if seg + 1 < segments {
                                    let kf = std::env::temp_dir()
                                        .join(format!("h3_seg_kf_{}_{}_{}.png", std::process::id(), sd, seg))
                                        .display()
                                        .to_string();
                                    h3_rs::media::extract_last_frame(&seg_out, &kf)?;
                                    cur_first = Some(kf.clone());
                                    temp_files.push(kf);
                                }
                                seg_files.push(seg_out);
                            }
                            h3_rs::media::concat_mp4_segments(&seg_files, &out_target, crf)?;
                            for f in seg_files.into_iter().chain(temp_files) {
                                let _ = std::fs::remove_file(f);
                            }
                            eprintln!("[h3] stitched {segments} segments -> {out_target}");
                        }
                    }
                }
            }
        }
        Cmd::Serve { addr, steps, lora, lora_strength, mut models, mem } => {
            let mut memc = mem.resolve()?;
            // every model stays loaded: stream the text encoder and VAE decoder, give the DiT the rest
            if mem.te_gpu_layers.is_none() && mem.config.is_none() {
                memc.te_gpu_layers = 0;
            }
            if mem.config.is_none() {
                memc.vae_resident = false;
            }
            if models.model.is_none() && models.dit.is_none() {
                if let Some(v) = h3_rs::variants::choose(&models.models_dir)? {
                    models.model = Some(v.id.to_string());
                } else if !h3_rs::variants::find("h3").is_ok_and(|v| v.downloaded(&models.models_dir))
                    && h3_rs::variants::find("h3-int4").is_ok_and(|v| v.downloaded(&models.models_dir))
                {
                    eprintln!("[h3] using local h3-int4 checkpoint (pass --model h3 to fetch INT8)");
                    models.model = Some("h3-int4".to_string());
                }
            }
            let variant = models.variant()?;
            let steps = steps.or(variant.map(|v| v.steps)).unwrap_or(20);
            let dit = match variant {
                Some(v) => v.ensure_main(&models.models_dir)?.display().to_string(),
                None => models.dit.clone().unwrap_or_else(|| "minimax_h3_fl2va_pruned_int8_convrot.safetensors".into()),
            };
            let paths = ModelPaths::resolve(&models.models_dir, &dit, &models.text_encoder, &models.video_vae, &models.audio_vae)?.with_upscaler(&models.models_dir, &models.upscaler, false)?;
            let ref_dit = match variant {
                Some(v) => v.reference_path(&models.models_dir),
                None => models.models_dir.join("diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors"),
            };
            let ref_dit = Some(ref_dit); // fetched on the first request with references
            let loras_dir = models.models_dir.join("loras");
            let loras = lora
                .into_iter()
                .map(|l| -> anyhow::Result<_> {
                    let resolved = h3_rs::lora::resolve_alias(&l);
                    let p = if std::path::Path::new(resolved.as_ref()).is_file() {
                        resolved.into_owned()
                    } else {
                        h3_rs::download::ensure(&loras_dir, resolved.as_ref())?.display().to_string()
                    };
                    Ok((p, lora_strength))
                })
                .collect::<anyhow::Result<Vec<_>>>()?;
            let info = serde_json::json!({
                "version": env!("CARGO_PKG_VERSION"),
                "model": variant.map(|v| v.id),
                "dit": paths.dit, "ref_dit": ref_dit, "text_encoder": paths.text_encoder,
                "video_vae": paths.video_vae, "audio_vae": paths.audio_vae, "upscaler": paths.upscaler,
                "default_steps": steps, "default_lora": loras.first().map(|l| l.0.clone()),
                "default_loras": loras.iter().map(|(name, strength)| serde_json::json!({"name": name, "strength": strength})).collect::<Vec<_>>(),
                "memory": memc,
            });
            let defaults = h3_rs::serve::Defaults { steps, loras: loras.clone(), loras_dir, patches_dir: models.models_dir.join("model_patches") };
            let device = mem.device;
            h3_rs::serve::run(
                move || {
                    let dev = h3_rs::backend::new_device(device)?;
                    h3_rs::kernels::keep_pool_memory(&dev);
                    let mut eng = h3_rs::pipeline::Engine::new(paths, ref_dit, memc, dev, true);
                    eng.preload_with(&loras)?;
                    Ok(eng)
                },
                defaults,
                &addr,
                info,
            )?;
        }
        Cmd::Upscale { input, scale, width, height, output, save_latents, crf, refine, refine_lora, refine_lora_strength, sigmas, seed, models, mem } => {
            let memc = mem.resolve()?;
            let dev = h3_rs::backend::new_device(mem.device)?;
            h3_rs::kernels::keep_pool_memory(&dev);
            let paths = ModelPaths::resolve(&models.models_dir, models.dit.as_deref().unwrap_or("minimax_h3_fl2va_pruned_int8_convrot.safetensors"), &models.text_encoder, &models.video_vae, &models.audio_vae)?
                .with_upscaler(&models.models_dir, &models.upscaler, true)?;
            let is_video = !input.ends_with(".safetensors");
            // a video is encoded to latents first (whole 17-frame clips, centre-cropped to a multiple of 16 px)
            let (zv, za, source) = if is_video {
                let raw = h3_rs::media::load_video(&input, pipeline::FPS as f64, pipeline::FPS * 30)?;
                let mut n = raw.dim(0)?;
                if n < 5 {
                    anyhow::bail!("{input} has fewer than 5 frames");
                }
                while n % 17 != 5 {
                    n -= 1;
                }
                let (vh, vw) = (raw.dim(1)?, raw.dim(2)?);
                let (ch, cw) = (vh / 16 * 16, vw / 16 * 16);
                let frames = raw.narrow(0, 0, n)?.narrow(1, (vh - ch) / 2, ch)?.narrow(2, (vw - cw) / 2, cw)?.contiguous()?;
                let mut eng = pipeline::Engine::new(paths.clone(), None, memc.clone(), dev.clone(), false);
                let t = std::time::Instant::now();
                let z = eng.video_vae()?.encode_frames(&frames)?;
                eprintln!("[h3] encoded {n} frames at {cw}x{ch} in {:.1}s", t.elapsed().as_secs_f64());
                (z, None, Some((frames.dim(0)?, input.clone())))
            } else {
                let (zv, za) = pipeline::load_latents(&input, &dev)?;
                (zv, Some(za), None)
            };
            let (h, w) = (zv.dim(3)?, zv.dim(4)?);
            // pixel target rounded to 32, like the canvas of a generation
            let r32 = |v: f64| ((v / 32.0).round() as usize * 32).max(32);
            let (tw, th) = match (scale, width, height) {
                (_, Some(tw), Some(th)) => (r32(tw as f64), r32(th as f64)),
                (_, Some(tw), None) => (r32(tw as f64), r32(tw as f64 * h as f64 / w as f64)),
                (_, None, Some(th)) => (r32(th as f64 * w as f64 / h as f64), r32(th as f64)),
                (s, None, None) => {
                    let s = s.unwrap_or(1.5);
                    (r32(w as f64 * 16.0 * s), r32(h as f64 * 16.0 * s))
                }
            };
            let (zv, za) = match &refine {
                Some(prompt) => {
                    let lora = if std::path::Path::new(&refine_lora).is_file() { refine_lora.clone() } else { h3_rs::download::ensure(&models.models_dir.join("loras"), &refine_lora)?.display().to_string() };
                    let req = pipeline::Refine {
                        prompt: prompt.clone(),
                        lora: (lora, refine_lora_strength),
                        sigmas: sigmas.clone().unwrap_or_else(|| pipeline::REFINE_SIGMAS.to_vec()),
                        cells: Some((th / 16, tw / 16)),
                        seed,
                        sampler: h3_rs::sampling::Sampler::Euler,
                        shift_video: 12.0,
                        shift_audio: 3.0,
                    };
                    let mut eng = pipeline::Engine::new(paths.clone(), None, memc.clone(), dev.clone(), false);
                    let (zv, za_out) = eng.refine(&req, &zv, za.as_ref())?;
                    (zv, Some(za_out).filter(|_| !is_video))
                }
                None => (pipeline::upscale_video_latent(paths.upscaler.as_ref().unwrap(), &dev, &zv, (th / 16, tw / 16))?, za),
            };
            let frame_count = pipeline::frames_for_latent(zv.dim(2)?);
            match (source, za) {
                (Some((n, path)), _) => {
                    // video in: decode, and carry the original soundtrack over untouched
                    let mut eng = pipeline::Engine::new(paths.clone(), None, memc.clone(), dev.clone(), false);
                    let frames = eng.decode_frames(&zv, n)?;
                    let nf = frames.dim(0)?;
                    let wave = if h3_rs::media::has_audio(&path) {
                        let wv = h3_rs::media::load_audio(&path, 32000, Some(nf as f64 / pipeline::FPS as f64))?;
                        Some(wv)
                    } else {
                        None
                    };
                    h3_rs::media::write_mp4(&output, &frames, pipeline::FPS as f64, wave.as_ref().map(|w| (w, 32000)), crf)?;
                }
                (None, Some(za)) => {
                    if let Some(p) = &save_latents {
                        pipeline::save_latents(p, &zv, &za)?;
                    }
                    pipeline::decode_and_write(&zv, &za, frame_count, &paths, &memc, &dev, &output, crf)?;
                }
                (None, None) => unreachable!(),
            }
        }
        Cmd::Decode { latents, fast_vae, normalize_audio, output, models, mem } => {
            let mut memc = mem.resolve()?;
            memc.fast_vae = memc.fast_vae || fast_vae;
            memc.normalize_audio = memc.normalize_audio || normalize_audio;
            let dev = h3_rs::backend::new_device(mem.device)?;
            h3_rs::kernels::keep_pool_memory(&dev);
            let paths = ModelPaths::resolve(&models.models_dir, models.dit.as_deref().unwrap_or("minimax_h3_fl2va_pruned_int8_convrot.safetensors"), &models.text_encoder, &models.video_vae, &models.audio_vae)?;
            let (zv, za) = pipeline::load_latents(&latents, &dev)?;
            let frames = pipeline::frames_for_latent(zv.dim(2)?);
            pipeline::decode_and_write(&zv, &za, frames, &paths, &memc, &dev, &output, 18)?;
        }
    }
    Ok(())
}
