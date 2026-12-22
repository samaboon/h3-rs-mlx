//! Fetch model files on demand. The required set is downloaded when the engine starts; optional files
//! (reference DiT, LoRAs, ControlNets, the latent upscaler) the first time something asks for them.
//! Downloads resume from `<file>.part`. Set `H3_NO_DOWNLOAD=1` to turn this off, `HF_ENDPOINT` to use a mirror.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};

use crate::dit::log;
use crate::progress::{self, Stage};

const HF: &str = "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main";
const UPSCALER_URL: &str = "https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler/resolve/main/minimax_h3_latent_upscaler_3d_conv_v1/minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors";

struct Known {
    sub: &'static str,
    name: &'static str,
    /// Full URL, or None for a file in the Comfy-Org repo at `<sub>/<name>`
    url: Option<&'static str>,
    mb: u32,
}


const fn lora(name: &'static str, url: &'static str, mb: u32) -> Known {
    Known { sub: "loras", name, url: Some(url), mb }
}

const fn k(sub: &'static str, name: &'static str, mb: u32) -> Known {
    Known { sub, name, url: None, mb }
}

const KNOWN: &[Known] = &[
    k("diffusion_models", "minimax_h3_fl2va_pruned_int8_convrot.safetensors", 21_000),
    k("text_encoders", "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", 15_700),
    k("vae", "minimax_h3_video_vae_fp16.safetensors", 5_210),
    k("vae", "minimax_h3_audio_vae_fp32.safetensors", 605),
    k("vae", "minimax_h3_video_vae_int8_convrot.safetensors", 2_810),
    k("diffusion_models", "minimax_h3_ref2va_pruned_int8_convrot.safetensors", 21_000),
    k("loras", "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors", 1_960),
    k("loras", "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors", 1_960),
    k("loras", "minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors", 1_960),
    k("model_patches", "minimax_h3_fun_controlnet_union_2.0_pruned_int8_convrot.safetensors", 0),
    k("model_patches", "minimax_h3_fun_controlnet_union_pruned_int8_convrot.safetensors", 0),
    Known { sub: "latent_upscale_models", name: "minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors", url: Some(UPSCALER_URL), mb: 691 },
    // Kijai/MiniMax-H3-experimental: step-distillation and refiner LoRAs
    lora("MiniMax-H3-FL2VA-Acc-8Step_comfy.safetensors", concat!("https://huggingface.co/Kijai/MiniMax-H3-experimental/resolve/main/loras/", "MiniMax-H3-FL2VA-Acc-8Step_comfy.safetensors"), 1_724),
    lora("MiniMax-H3-FL2VA-Acc-8Step_pruned_comfy.safetensors", concat!("https://huggingface.co/Kijai/MiniMax-H3-experimental/resolve/main/loras/", "MiniMax-H3-FL2VA-Acc-8Step_pruned_comfy.safetensors"), 1_726),
    lora("MiniMax-H3-Ref2VA-Acc-8Step_comfy.safetensors", concat!("https://huggingface.co/Kijai/MiniMax-H3-experimental/resolve/main/loras/", "MiniMax-H3-Ref2VA-Acc-8Step_comfy.safetensors"), 1_724),
    lora("MiniMax-H3-Ref2VA-Acc-8Step_pruned_comfy.safetensors", concat!("https://huggingface.co/Kijai/MiniMax-H3-experimental/resolve/main/loras/", "MiniMax-H3-Ref2VA-Acc-8Step_pruned_comfy.safetensors"), 1_726),
    lora("minimax_h3_4step_lora_flashgen_v1.0_768p_fl2va_pruned_avg_rank_13_bf16.safetensors", concat!("https://huggingface.co/Kijai/MiniMax-H3-experimental/resolve/main/loras/", "minimax_h3_4step_lora_flashgen_v1.0_768p_fl2va_pruned_avg_rank_13_bf16.safetensors"), 186),
    lora("minimax_h3_DMAD_4step_full_lora_avg_rank_39_bf16.safetensors", concat!("https://huggingface.co/Kijai/MiniMax-H3-experimental/resolve/main/loras/", "minimax_h3_DMAD_4step_full_lora_avg_rank_39_bf16.safetensors"), 367),
    lora("minimax_h3_ELM_longlive_plug_4step_lora_bf16.safetensors", concat!("https://huggingface.co/Kijai/MiniMax-H3-experimental/resolve/main/loras/", "minimax_h3_ELM_longlive_plug_4step_lora_bf16.safetensors"), 1_956),
    lora("minimax_h3_open_regenerate_2k_refiner_rank_16_bf16.safetensors", concat!("https://huggingface.co/Kijai/MiniMax-H3-experimental/resolve/main/loras/", "minimax_h3_open_regenerate_2k_refiner_rank_16_bf16.safetensors"), 155),
    lora("minimax_h3_open_regenerate_2k_refiner_rank_384_bf16.safetensors", concat!("https://huggingface.co/Kijai/MiniMax-H3-experimental/resolve/main/loras/", "minimax_h3_open_regenerate_2k_refiner_rank_384_bf16.safetensors"), 5_868),
    lora("minimax_h3_pdmd_2step_lora_avg_rank_38_bf16.safetensors", concat!("https://huggingface.co/Kijai/MiniMax-H3-experimental/resolve/main/loras/", "minimax_h3_pdmd_2step_lora_avg_rank_38_bf16.safetensors"), 381),
    lora("minimax_h3_pdmd_4step_lora_avg_rank_57_bf16.safetensors", concat!("https://huggingface.co/Kijai/MiniMax-H3-experimental/resolve/main/loras/", "minimax_h3_pdmd_4step_lora_avg_rank_57_bf16.safetensors"), 559),
    lora("minimax_h3_ref_lora_rank_256_bf16.safetensors", concat!("https://huggingface.co/Kijai/MiniMax-H3-experimental/resolve/main/loras/", "minimax_h3_ref_lora_rank_256_bf16.safetensors"), 2_578),
    lora("minimax_h3_singularity_v2_lora_avg_rank_351_bf16.safetensors", concat!("https://huggingface.co/Kijai/MiniMax-H3-experimental/resolve/main/loras/", "minimax_h3_singularity_v2_lora_avg_rank_351_bf16.safetensors"), 3_300),
    lora("minimax_h3_taomate_fl2va_3step_avg_rank_19_bf16.safetensors", concat!("https://huggingface.co/Kijai/MiniMax-H3-experimental/resolve/main/loras/", "minimax_h3_taomate_fl2va_3step_avg_rank_19_bf16.safetensors"), 177),
    // Efficient-Large-Model/Open-H3-Regenerate-2K (`h3 upscale --refine`)
    lora("Open-H3-Regenerate-2K/open_h3_regenerate_2k_lora.safetensors", concat!("https://huggingface.co/Efficient-Large-Model/Open-H3-Regenerate-2K/resolve/main/lora/", "open_h3_regenerate_2k_lora.safetensors"), 12_452),
    // taobao-content-ai/MiniMax-H3-PTD-RefAsymOPD-LoRAs (ref2va)
    lora("PTD-RefAsymOPD/MiniMax-H3-Ref2VA-PTD-RefAsymOPD-6Step.safetensors", concat!("https://huggingface.co/taobao-content-ai/MiniMax-H3-PTD-RefAsymOPD-LoRAs/resolve/main/", "MiniMax-H3-Ref2VA-PTD-RefAsymOPD-6Step.safetensors"), 8_310),
    lora("PTD-RefAsymOPD/MiniMax-H3-Ref2VA-PTD-RefAsymOPD-8Step.safetensors", concat!("https://huggingface.co/taobao-content-ai/MiniMax-H3-PTD-RefAsymOPD-LoRAs/resolve/main/", "MiniMax-H3-Ref2VA-PTD-RefAsymOPD-8Step.safetensors"), 11_113),
    // akhaliq/Pika-H3-Flex-Turbo-LoRA (video shift 6.0 for fl2va, CFG 1)
    lora("Pika-H3-Flex-Turbo/pika_h3_flex_turbo_4step_fl2va.safetensors", concat!("https://huggingface.co/akhaliq/Pika-H3-Flex-Turbo-LoRA/resolve/main/", "pika_h3_flex_turbo_4step_fl2va.safetensors"), 3_912),
    lora("Pika-H3-Flex-Turbo/pika_h3_flex_turbo_4step_fl2va_lite_r32.safetensors", concat!("https://huggingface.co/akhaliq/Pika-H3-Flex-Turbo-LoRA/resolve/main/", "pika_h3_flex_turbo_4step_fl2va_lite_r32.safetensors"), 310),
    lora("Pika-H3-Flex-Turbo/pika_h3_flex_turbo_8step_hd_fl2va.safetensors", concat!("https://huggingface.co/akhaliq/Pika-H3-Flex-Turbo-LoRA/resolve/main/", "pika_h3_flex_turbo_8step_hd_fl2va.safetensors"), 3_912),
    // TenStrip/MMH3_Sulphur3Eros_Loras-MLP-energy-patches (Eros MLP-only adapters)
    lora("animeNSFW_e995_r8.safetensors", "https://huggingface.co/TenStrip/MMH3_Sulphur3Eros_Loras-MLP-energy-patches/resolve/main/animeNSFW_e995_r8.safetensors", 33),
    lora("ass_jiggle_e995_r13.safetensors", "https://huggingface.co/TenStrip/MMH3_Sulphur3Eros_Loras-MLP-energy-patches/resolve/main/ass_jiggle_e995_r13.safetensors", 52),
    lora("cum_merge_e995_r8.safetensors", "https://huggingface.co/TenStrip/MMH3_Sulphur3Eros_Loras-MLP-energy-patches/resolve/main/cum_merge_e995_r8.safetensors", 43),
    lora("final_cut_e995_r6.safetensors", "https://huggingface.co/TenStrip/MMH3_Sulphur3Eros_Loras-MLP-energy-patches/resolve/main/final_cut_e995_r6.safetensors", 32),
    lora("motion_booster_v2_mlp_e995_r8.safetensors", "https://huggingface.co/TenStrip/MMH3_Sulphur3Eros_Loras-MLP-energy-patches/resolve/main/motion_booster_v2_mlp_e995_r8.safetensors", 39),
    lora("plora_mlp_e995_r4.safetensors", "https://huggingface.co/TenStrip/MMH3_Sulphur3Eros_Loras-MLP-energy-patches/resolve/main/plora_mlp_e995_r4.safetensors", 18),
    lora("silver_anel_warmup_mlp_e995_r8.safetensors", "https://huggingface.co/TenStrip/MMH3_Sulphur3Eros_Loras-MLP-energy-patches/resolve/main/silver_anel_warmup_mlp_e995_r8.safetensors", 41),
    lora("slop_bounce_e995_r8.safetensors", "https://huggingface.co/TenStrip/MMH3_Sulphur3Eros_Loras-MLP-energy-patches/resolve/main/slop_bounce_e995_r8.safetensors", 36),
];

/// Approximate size in bytes for a known `(sub, name)` checkpoint, or `0` if unknown.
pub fn approx_bytes(sub: &str, name: &str) -> u64 {
    KNOWN
        .iter()
        .find(|f| f.sub == sub && f.name == name)
        .map(|f| f.mb as u64 * 1_000_000)
        .unwrap_or(0)
}

fn parse_df_available_kib(output: &str) -> Option<u64> {
    for line in output.lines().skip(1) {
        let tokens: Vec<&str> = line.split_whitespace().collect();
        if let Some(pct_idx) = tokens
            .iter()
            .position(|t| t.ends_with('%') && t[..t.len() - 1].parse::<u64>().is_ok())
        {
            if pct_idx >= 1 {
                if let Ok(avail_kib) = tokens[pct_idx - 1].parse::<u64>() {
                    return Some(avail_kib);
                }
            }
        }
    }
    None
}

/// Available disk space in bytes for `path` (falling back to the nearest existing ancestor).
pub fn available_disk_bytes(path: &Path) -> Option<u64> {
    let probe = path
        .ancestors()
        .find(|p| p.exists())
        .unwrap_or_else(|| Path::new("."));
    let out = std::process::Command::new("df")
        .arg("-Pk")
        .arg(probe)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    parse_df_available_kib(&String::from_utf8_lossy(&out.stdout))
        .map(|kib| kib.saturating_mul(1024))
}

/// Reject downloads when free disk space is below `needed_bytes + 0.5 GiB`.
pub fn check_disk_space(dir: &Path, needed_bytes: u64, label: &str) -> Result<()> {
    const RESERVE_BYTES: u64 = 512 << 20;
    if needed_bytes == 0 {
        return Ok(());
    }
    if let Some(avail) = available_disk_bytes(dir) {
        if avail < needed_bytes.saturating_add(RESERVE_BYTES) {
            bail!(
                "insufficient free disk space in {}: need {:.2} GB (+ 0.5 GB reserve) for {label}, only {:.2} GB available",
                dir.display(),
                needed_bytes as f64 / 1e9,
                avail as f64 / 1e9
            );
        }
    }
    Ok(())
}

/// Files this library knows how to download into `<models_dir>/<sub>/`.
pub fn known(sub: &str) -> impl Iterator<Item = &'static str> + '_ {
    KNOWN.iter().filter(move |f| f.sub == sub).map(|f| f.name)
}

/// `<dir>/<name>` if it exists, downloading it first when it's a known model that is missing.
/// `dir` is `<models_dir>/<sub>`; `name` is a bare file name.
pub fn ensure(dir: &Path, name: &str) -> Result<PathBuf> {
    let path = dir.join(name);
    if path.is_file() {
        return Ok(path);
    }
    let sub = dir.file_name().and_then(|s| s.to_str()).unwrap_or("");
    let Some(f) = KNOWN.iter().find(|f| f.sub == sub && f.name == name) else {
        bail!("model file {name} not found in {}", dir.display());
    };
    if std::env::var_os("H3_NO_DOWNLOAD").is_some_and(|v| v != "0" && !v.is_empty()) {
        bail!("model file {name} not found in {} (downloads disabled by H3_NO_DOWNLOAD)", dir.display());
    }
    let url = match f.url {
        Some(u) => u.to_string(),
        None => format!("{}/{}/{}", HF.replacen("https://huggingface.co", &endpoint(), 1), f.sub, f.name),
    };
    std::fs::create_dir_all(path.parent().unwrap_or(dir))?;
    fetch(&url, &path, f.mb).with_context(|| format!("downloading {name}"))?;
    Ok(path)
}

/// Download `url` to `dest` (resumable, honours `H3_NO_DOWNLOAD` and `HF_ENDPOINT`) unless it is already there.
pub fn ensure_url(dest: &Path, url: &str, approx_mb: u32) -> Result<()> {
    if dest.is_file() {
        return Ok(());
    }
    let name = dest.file_name().and_then(|s| s.to_str()).unwrap_or("model");
    if std::env::var_os("H3_NO_DOWNLOAD").is_some_and(|v| v != "0" && !v.is_empty()) {
        bail!("model file {} not found (downloads disabled by H3_NO_DOWNLOAD)", dest.display());
    }
    let url = url.replacen("https://huggingface.co", &endpoint(), 1);
    if let Some(dir) = dest.parent() {
        std::fs::create_dir_all(dir)?;
    }
    fetch(&url, dest, approx_mb).with_context(|| format!("downloading {name}"))
}

fn endpoint() -> String {
    std::env::var("HF_ENDPOINT").ok().filter(|s| !s.is_empty()).map(|s| s.trim_end_matches('/').to_string()).unwrap_or_else(|| "https://huggingface.co".into())
}

fn parallel_streams() -> usize {
    match std::env::var("H3_DOWNLOAD_STREAMS").ok().and_then(|v| v.parse::<usize>().ok()) {
        Some(n) => n.clamp(1, 16),
        None => 4,
    }
}

/// Probe remote file size and byte-range support via HEAD (or fallback `Range: bytes=0-0`).
fn probe_range(agent: &ureq::Agent, url: &str) -> Option<u64> {
    if let Ok(r) = agent.head(url).call() {
        let accepts = r.header("accept-ranges").is_some_and(|v| v.eq_ignore_ascii_case("bytes"));
        let len = r.header("content-length").and_then(|v| v.parse::<u64>().ok()).unwrap_or(0);
        if accepts && len > 0 {
            return Some(len);
        }
    }
    if let Ok(r) = agent.get(url).set("Range", "bytes=0-0").call() {
        if r.status() == 206 {
            if let Some(cr) = r.header("content-range") {
                if let Some((_, tot)) = cr.rsplit_once('/') {
                    if let Ok(len) = tot.trim().parse::<u64>() {
                        if len > 0 {
                            return Some(len);
                        }
                    }
                }
            }
        }
    }
    None
}

#[cfg(unix)]
fn fetch_parallel_range(
    url: &str,
    part: &Path,
    dest: &Path,
    total: u64,
    streams: usize,
    min_chunk_bytes: u64,
    name: &str,
) -> Result<bool> {
    use std::os::unix::fs::FileExt;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::Mutex;

    let part_len = std::fs::metadata(part).map(|m| m.len()).unwrap_or(0);
    if part_len > 0 && part_len != total {
        return Ok(false); // let single-stream resume finish an existing partial file safely
    }
    check_disk_space(dest.parent().unwrap_or_else(|| Path::new(".")), total, name)?;
    let file = std::fs::OpenOptions::new().create(true).write(true).read(true).truncate(true).open(part)?;
    file.set_len(total)?;
    let chunks = streams.min(((total / min_chunk_bytes.max(1)).max(1)) as usize);
    if chunks <= 1 {
        return Ok(false);
    }
    let chunk_size = total.div_ceil(chunks as u64);
    log::info(&format!("downloading {name} ({:.1} GB, {chunks} parallel streams)", total as f64 / 1e9));
    let done = AtomicU64::new(0);
    let failed = AtomicBool::new(false);
    let first_err: Mutex<Option<anyhow::Error>> = Mutex::new(None);
    let last_log = Mutex::new(Instant::now());
    let file_ref = &file;

    std::thread::scope(|scope| {
        for i in 0..chunks {
            let start = (i as u64) * chunk_size;
            let end = ((i as u64 + 1) * chunk_size).min(total) - 1;
            if start > end {
                continue;
            }
            let done_ref = &done;
            let failed_ref = &failed;
            let err_ref = &first_err;
            let log_ref = &last_log;
            scope.spawn(move || {
                let agent = ureq::AgentBuilder::new()
                    .timeout_connect(Duration::from_secs(30))
                    .timeout_read(Duration::from_secs(60))
                    .build();
                let res = (|| -> Result<()> {
                    let resp = agent
                        .get(url)
                        .set("Range", &format!("bytes={start}-{end}"))
                        .call()
                        .map_err(|e| anyhow!("{e}"))?;
                    if resp.status() != 206 {
                        bail!("server ignored Range header (HTTP {})", resp.status());
                    }
                    let mut body = resp.into_reader();
                    let mut buf = vec![0u8; 512 << 10];
                    let mut off = start;
                    let expected = end + 1;
                    while off < expected {
                        if failed_ref.load(Ordering::Relaxed) {
                            bail!("aborted due to sibling stream error");
                        }
                        progress::check()?;
                        let n = body.read(&mut buf).context("connection lost during parallel download")?;
                        if n == 0 {
                            break;
                        }
                        let take = n.min((expected - off) as usize);
                        file_ref.write_all_at(&buf[..take], off)?;
                        off += take as u64;
                        let cur = done_ref.fetch_add(take as u64, Ordering::Relaxed) + take as u64;
                        progress::count(Stage::Downloading, (cur / 1_000_000) as usize, (total / 1_000_000) as usize);
                        if let Ok(mut lg) = log_ref.try_lock() {
                            if lg.elapsed() >= Duration::from_secs(5) {
                                log::info(&format!("  {name}: {:.1} / {:.1} GB", cur as f64 / 1e9, total as f64 / 1e9));
                                *lg = Instant::now();
                            }
                        }
                    }
                    if off != expected {
                        bail!("range {start}-{end} ended early ({off}/{expected})");
                    }
                    Ok(())
                })();
                if let Err(e) = res {
                    failed_ref.store(true, Ordering::Relaxed);
                    let mut guard = err_ref.lock().unwrap_or_else(|e| e.into_inner());
                    if guard.is_none() {
                        *guard = Some(e);
                    }
                }
            });
        }
    });

    if let Some(e) = first_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
        let _ = std::fs::remove_file(part);
        return Err(e);
    }
    file.sync_all()?;
    drop(file);
    std::fs::rename(part, dest)?;
    log::info(&format!("downloaded {name}"));
    Ok(true)
}

fn fetch(url: &str, dest: &Path, approx_mb: u32) -> Result<()> {
    let part = PathBuf::from(format!("{}.part", dest.display()));
    let have = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
    let agent = ureq::AgentBuilder::new().timeout_connect(Duration::from_secs(30)).timeout_read(Duration::from_secs(60)).build();
    let name = dest.file_name().and_then(|s| s.to_str()).unwrap_or("model");

    #[cfg(unix)]
    {
        let streams = parallel_streams();
        if have == 0 && streams > 1 {
            if let Some(total) = probe_range(&agent, url) {
                if total >= (64 << 20) {
                    if let Ok(true) = fetch_parallel_range(url, &part, dest, total, streams, 16 << 20, name) {
                        return Ok(());
                    }
                }
            }
        }
    }
    let mut req = agent.get(url);
    if have > 0 {
        req = req.set("Range", &format!("bytes={have}-"));
    }
    let resp = match req.call() {
        Ok(r) => r,
        // the .part is already complete
        Err(ureq::Error::Status(416, _)) if have > 0 => {
            std::fs::rename(&part, dest)?;
            return Ok(());
        }
        Err(e) => return Err(anyhow!("{e}")),
    };
    let resumed = resp.status() == 206;
    let remaining: u64 = resp.header("content-length").and_then(|v| v.parse().ok()).unwrap_or(0);
    let start = if resumed { have } else { 0 };
    let total = if remaining > 0 { start + remaining } else { approx_mb as u64 * 1_000_000 };
    let needed = if remaining > 0 { remaining } else { total.saturating_sub(start) };
    check_disk_space(dest.parent().unwrap_or_else(|| Path::new(".")), needed, name)?;
    log::info(&format!("downloading {name} ({:.1} GB){}", total as f64 / 1e9, if resumed { format!(", resuming at {:.1} GB", have as f64 / 1e9) } else { String::new() }));

    let mut out = std::fs::OpenOptions::new().create(true).write(true).append(resumed).truncate(!resumed).open(&part)?;
    let mut body = resp.into_reader();
    let mut buf = vec![0u8; 1 << 20];
    let mut done = start;
    let mut last_log = Instant::now();
    loop {
        progress::check()?;
        let n = body.read(&mut buf).context("connection lost (run again to resume)")?;
        if n == 0 {
            break;
        }
        out.write_all(&buf[..n])?;
        done += n as u64;
        progress::count(Stage::Downloading, (done / 1_000_000) as usize, (total / 1_000_000) as usize);
        if last_log.elapsed() >= Duration::from_secs(5) {
            log::info(&format!("  {name}: {:.1} / {:.1} GB", done as f64 / 1e9, total as f64 / 1e9));
            last_log = Instant::now();
        }
    }
    out.flush()?;
    drop(out);
    if remaining > 0 && done != total {
        bail!("download of {name} ended early ({done} of {total} bytes); run again to resume");
    }
    std::fs::rename(&part, dest)?;
    log::info(&format!("downloaded {name}"));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_df_pk_with_spaces_in_filesystem_and_mount() {
        let mac_df = "\
Filesystem     1024-blocks      Used Available Capacity  Mounted on
/dev/disk3s5   971350180 887476168  47632776    95%    /System/Volumes/Data
My NAS Share   100000000  20000000  80000000    20%    /Volumes/My Data Drive
";
        assert_eq!(parse_df_available_kib(mac_df), Some(47_632_776));
        let spaced = "\
Filesystem   1024-blocks Used Available Capacity Mounted on
remote fs    100000000   20000000 80000000 20% /Volumes/My Data Drive
";
        assert_eq!(parse_df_available_kib(spaced), Some(80_000_000));
    }

    #[test]
    fn available_disk_bytes_handles_nonexistent_child_dir() {
        let nested = std::env::temp_dir().join(format!("h3_df_nonexistent_{}/a/b/c", std::process::id()));
        assert!(available_disk_bytes(&nested).is_some_and(|b| b > 0));
    }

    #[test]
    fn check_disk_space_rejects_impossible_requirement() {
        let err = check_disk_space(&std::env::temp_dir(), u64::MAX / 2, "huge checkpoint").unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("insufficient free disk space"), "unexpected error: {msg}");
    }

    #[cfg(unix)]
    #[test]
    fn parallel_range_download_reassembles_bytes_exactly() -> Result<()> {
        use std::io::{BufRead, BufReader};
        use std::net::TcpListener;

        let payload: Vec<u8> = (0..(1024 * 1024)).map(|i| ((i * 31 + 7) & 0xFF) as u8).collect();
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let addr = listener.local_addr()?;
        let data = std::sync::Arc::new(payload.clone());
        let handle = std::thread::spawn(move || {
            // 1 probe request + 4 parallel chunk requests
            for stream in listener.incoming().take(5).flatten() {
                let data = data.clone();
                std::thread::spawn(move || {
                    let mut br = BufReader::new(stream);
                    let mut line = String::new();
                    let mut range: Option<(usize, usize)> = None;
                    let mut is_head = false;
                    let mut first = true;
                    while br.read_line(&mut line).unwrap_or(0) > 0 {
                        if first {
                            is_head = line.starts_with("HEAD ");
                            first = false;
                        }
                        if line == "\r\n" || line == "\n" {
                            break;
                        }
                        if let Some(v) = line.to_ascii_lowercase().strip_prefix("range: bytes=") {
                            if let Some((a, b)) = v.trim().split_once('-') {
                                if let (Ok(s), Ok(e)) = (a.parse::<usize>(), b.parse::<usize>()) {
                                    range = Some((s, e));
                                }
                            }
                        }
                        line.clear();
                    }
                    let mut sock = br.into_inner();
                    if is_head {
                        let hdr = format!(
                            "HTTP/1.1 200 OK\r\nAccept-Ranges: bytes\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            data.len()
                        );
                        let _ = sock.write_all(hdr.as_bytes());
                    } else if let Some((s, e)) = range {
                        let e = e.min(data.len() - 1);
                        let slice = &data[s..=e];
                        let hdr = format!(
                            "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {s}-{e}/{}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            data.len(),
                            slice.len()
                        );
                        let _ = sock.write_all(hdr.as_bytes());
                        let _ = sock.write_all(slice);
                    }
                });
            }
        });
        let dir = std::env::temp_dir().join(format!("h3_par_dl_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;
        let part = dir.join("blob.part");
        let dest = dir.join("blob.bin");
        let url = format!("http://{addr}/blob.bin");
        let agent = ureq::AgentBuilder::new().build();
        assert_eq!(probe_range(&agent, &url), Some(payload.len() as u64));
        assert!(fetch_parallel_range(&url, &part, &dest, payload.len() as u64, 4, 128 << 10, "blob.bin")?);
        assert_eq!(std::fs::read(&dest)?, payload);
        let _ = handle.join();
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }
}
