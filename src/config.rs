//! Memory configuration: presets for different VRAM / RAM budgets, loadable from TOML.

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

use crate::weights::Placement;

/// Mixed-precision guardrails locking sensitive layers out of 4-bit quantization.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default, deny_unknown_fields)]
pub struct MixedPrecisionConfig {
    /// First `N` DiT transformer blocks locked at INT8/BF16 (`blocks.0..N`).
    pub protect_first_blocks: usize,
    /// Last `N` DiT transformer blocks locked at INT8/BF16 (`blocks.L-N..L`).
    pub protect_last_blocks: usize,
    /// Keep AdaLN modulation projections (`adaln_proj`) at INT8/BF16.
    pub protect_adaln: bool,
    /// Keep patch embeddings, condition_proj, and final output heads at INT8/BF16.
    pub protect_heads: bool,
    /// Keep Video and Audio VAE layers out of 4-bit quantization.
    pub protect_vae: bool,
    /// Error instead of warning when a protected layer is stored in 4-bit.
    pub strict: bool,
}

impl Default for MixedPrecisionConfig {
    fn default() -> Self {
        Self {
            protect_first_blocks: 2,
            protect_last_blocks: 2,
            protect_adaln: true,
            protect_heads: true,
            protect_vae: true,
            strict: false,
        }
    }
}

impl MixedPrecisionConfig {
    pub fn is_dit_layer_protected(&self, name: &str, total_blocks: usize) -> bool {
        if self.protect_heads
            && (name.starts_with("video_patch_proj")
                || name.starts_with("audio_patch_proj")
                || name.starts_with("condition_proj")
                || name.starts_with("final_layer."))
        {
            return true;
        }
        if self.protect_adaln && name.contains("adaln_proj") {
            return true;
        }
        if let Some(rest) = name.strip_prefix("blocks.") {
            if let Some((idx_s, _)) = rest.split_once('.') {
                if let Ok(idx) = idx_s.parse::<usize>() {
                    if total_blocks > self.protect_first_blocks + self.protect_last_blocks {
                        return idx < self.protect_first_blocks
                            || idx + self.protect_last_blocks >= total_blocks;
                    } else if total_blocks > 1 {
                        return (self.protect_first_blocks > 0 && idx == 0)
                            || (self.protect_last_blocks > 0 && idx + 1 == total_blocks);
                    }
                }
            }
        }
        false
    }

    pub fn check_dit_layer(&self, name: &str, total_blocks: usize, is_4bit: bool) -> Result<Option<String>> {
        if is_4bit && self.is_dit_layer_protected(name, total_blocks) {
            let msg = format!(
                "mixed-precision guardrail: protected layer `{name}` is quantized to 4-bit (recommended INT8/BF16)"
            );
            if self.strict {
                bail!("{msg}");
            }
            return Ok(Some(msg));
        }
        Ok(None)
    }
}

/// How the pipeline spends VRAM and RAM. Every field has a preset default; see `configs/*.toml`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MemoryConfig {
    /// DiT transformer blocks (of 50, ~0.39 GB each as int8) kept resident on the GPU. The rest
    /// are uploaded from `offload` every sampling step. `-1` = as many as fit (auto).
    pub dit_gpu_blocks: i64,
    /// Qwen3-VL text encoder layers (of 50, ~0.31 GB each as nvfp4) resident while encoding.
    /// `-1` = auto.
    pub te_gpu_layers: i64,
    /// Where non-resident weights wait between uses: `ram` (a copy in process memory, fastest
    /// upload) or `disk` (mmapped file / page cache, lowest RAM use, slowest when RAM is short).
    pub offload: Placement,
    /// Placement of the text encoder's non-resident layers (default: same as `offload`). It runs once per
    /// request, so `disk` keeps it out of pinned RAM at little cost.
    pub te_offload: Option<Placement>,
    /// Free each model as soon as its stage is done (text encoder -> DiT -> VAEs), so only one
    /// stage's weights are resident at a time.
    pub sequential: bool,
    /// Max token rows per GEMM in the DiT (bounds activation memory of the big projections).
    pub token_chunk: usize,
    /// Max token rows per MLP chunk in the DiT (the fc1 output is 5.3x wider than the stream).
    pub mlp_chunk: usize,
    /// VRAM kept free for activations when `-1` (auto) budgets are resolved, in GB.
    pub reserve_gb: f64,
    /// Video VAE tiles (256 px) computed together per decoder layer.
    pub vae_tile_batch: usize,
    /// Keep the video VAE decoder (~4.8 GB fp16) resident; otherwise its layers stream from
    /// `offload` once per 17-frame chunk.
    pub vae_resident: bool,
    /// Compute dtype of the video VAE: `f16` (ComfyUI default), `bf16` or `f32`.
    pub vae_dtype: String,
    /// Mixed-precision guardrails for 4-bit checkpoints.
    #[serde(default)]
    pub mixed_precision: MixedPrecisionConfig,
    /// Opt-in TeaCache relative-L1 velocity reuse threshold (0.0 = disabled / 100% lossless).
    #[serde(default)]
    pub teacache_threshold: f64,
    /// Opt-in Spark-H3 top-K sparse attention blocks per query group (`0` = disabled / dense).
    #[serde(default)]
    pub spark_topk: usize,
    /// Opt-in fast Video VAE decode mode (32 px min spatial overlap, full 7-token temporal RoPE).
    #[serde(default)]
    pub fast_vae: bool,
    /// Safely boost quiet decoded audio tracks up to -1 dB peak without clipping (ignores silence).
    #[serde(default)]
    pub normalize_audio: bool,
}

impl Default for MemoryConfig {
    fn default() -> Self {
        Preset::Gb24.config()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum Preset {
    /// Auto-fit to the current free VRAM, weights offloaded to RAM (or disk on Apple Silicon).
    Auto,
    /// Apple Silicon 36 GB Unified Memory (e.g. M4 Max 36 GB).
    Mac36,
    /// Apple Silicon 32 GB Unified Memory.
    Mac32,
    /// 24 GB GPU (4090 / 3090) with >= 48 GB RAM.
    Gb24,
    /// 16 GB GPU with >= 32 GB RAM.
    Gb16,
    /// 12 GB GPU with >= 32 GB RAM.
    Gb12,
    /// 8 GB GPU; weights stream from disk, low RAM (>= 16 GB) use.
    Gb8,
    /// Smallest footprint: nothing resident, everything streamed from disk, small chunks.
    Minimal,
    /// Ultra-low RAM (5.0-5.4 GB measured peak footprint, lossless INT8): disk-streamed, single-linear, 64 MiB MLX cache.
    LowRam,
}

/// Host swap usage threshold at which `--preset auto` selects `low-ram` (0/50 SSD streaming).
/// Measured on M4 Max 36 GiB: under elevated host swap, 0/50 beat 40-50/50 resident DiT blocks.
pub const MAC_SWAP_LOW_RAM_BYTES: usize = 4 << 30;

/// Choose the recommended Apple Silicon memory preset for a given unified memory capacity.
pub fn mac_preset_for_bytes(bytes: usize) -> Preset {
    const GIB: usize = 1 << 30;
    if bytes >= 34 * GIB {
        Preset::Mac36
    } else if bytes >= 30 * GIB {
        Preset::Mac32
    } else {
        Preset::LowRam
    }
}

/// Swap-aware preset choice for Apple Silicon `--preset auto`.
pub fn mac_auto_preset_for_system(phys_bytes: usize, swap_used: Option<usize>) -> Preset {
    if swap_used.is_some_and(|s| s >= MAC_SWAP_LOW_RAM_BYTES) {
        return Preset::LowRam;
    }
    mac_preset_for_bytes(phys_bytes)
}

impl Preset {
    pub fn cli_name(self) -> &'static str {
        match self {
            Preset::Auto => "auto",
            Preset::Mac36 => "mac36",
            Preset::Mac32 => "mac32",
            Preset::Gb24 => "gb24",
            Preset::Gb16 => "gb16",
            Preset::Gb12 => "gb12",
            Preset::Gb8 => "gb8",
            Preset::Minimal => "minimal",
            Preset::LowRam => "low-ram",
        }
    }

    pub fn config(self) -> MemoryConfig {
        let base = MemoryConfig {
            dit_gpu_blocks: -1,
            te_gpu_layers: 50,
            offload: Placement::Ram,
            te_offload: None,
            sequential: true,
            token_chunk: 16384,
            mlp_chunk: 8192,
            reserve_gb: 6.0,
            vae_tile_batch: 4,
            vae_resident: true,
            vae_dtype: "f16".into(),
            mixed_precision: MixedPrecisionConfig::default(),
            teacache_threshold: 0.0,
            spark_topk: 0,
            fast_vae: false,
            normalize_audio: false,
        };
        match self {
            Preset::Auto => {
                #[cfg(feature = "mlx")]
                {
                    let swap_used = crate::apple::system_swap_used_bytes();
                    crate::apple::physical_memory()
                        .map(|phys| mac_auto_preset_for_system(phys, swap_used))
                        .unwrap_or(Preset::LowRam)
                        .config()
                }
                #[cfg(not(feature = "mlx"))]
                {
                    MemoryConfig {
                        dit_gpu_blocks: -1,
                        te_gpu_layers: -1,
                        offload: Placement::Ram,
                        te_offload: None,
                        ..base
                    }
                }
            }
            Preset::Mac36 => MemoryConfig {
                dit_gpu_blocks: -1,
                te_gpu_layers: 0,
                offload: Placement::Disk,
                te_offload: Some(Placement::Disk),
                sequential: true,
                token_chunk: 8192,
                mlp_chunk: 4096,
                reserve_gb: 12.0,
                vae_tile_batch: 16,
                vae_resident: true,
                vae_dtype: "f16".into(),
                ..base
            },
            Preset::Mac32 => MemoryConfig {
                dit_gpu_blocks: -1,
                te_gpu_layers: 0,
                offload: Placement::Disk,
                te_offload: Some(Placement::Disk),
                sequential: true,
                token_chunk: 8192,
                mlp_chunk: 2048,
                reserve_gb: 6.5,
                vae_tile_batch: 1,
                vae_resident: true,
                vae_dtype: "f16".into(),
                ..base
            },
            Preset::Gb24 => base,
            Preset::Gb16 => MemoryConfig { dit_gpu_blocks: 14, te_gpu_layers: 30, token_chunk: 8192, mlp_chunk: 4096, vae_tile_batch: 2, ..base },
            Preset::Gb12 => MemoryConfig { dit_gpu_blocks: 4, te_gpu_layers: 16, token_chunk: 8192, mlp_chunk: 2048, vae_tile_batch: 1, ..base },
            Preset::Gb8 => MemoryConfig {
                dit_gpu_blocks: 0,
                te_gpu_layers: 4,
                offload: Placement::Disk,
                token_chunk: 4096,
                mlp_chunk: 1024,
                vae_tile_batch: 1,
                ..base
            },
            Preset::Minimal => MemoryConfig {
                dit_gpu_blocks: 0,
                te_gpu_layers: 0,
                offload: Placement::Disk,
                token_chunk: 2048,
                mlp_chunk: 512,
                vae_tile_batch: 1,
                vae_resident: false,
                ..base
            },
            Preset::LowRam => MemoryConfig {
                dit_gpu_blocks: 0,
                te_gpu_layers: 0,
                offload: Placement::Disk,
                te_offload: Some(Placement::Disk),
                sequential: true,
                token_chunk: 2048,
                mlp_chunk: 512,
                reserve_gb: 2.0,
                vae_tile_batch: 4,
                vae_resident: false,
                ..base
            },
        }
    }
}

impl MemoryConfig {
    pub fn from_toml(path: &str) -> Result<Self> {
        let s = std::fs::read_to_string(path).with_context(|| format!("reading {path}"))?;
        #[derive(Deserialize)]
        struct File {
            memory: Option<MemoryConfig>,
            mixed_precision: Option<MixedPrecisionConfig>,
        }
        let f: File = toml::from_str(&s).with_context(|| format!("parsing {path}"))?;
        let mut mem = f.memory.context("config file needs a [memory] table")?;
        if let Some(mp) = f.mixed_precision {
            mem.mixed_precision = mp;
        }
        Ok(mem)
    }

    pub fn vae_dtype(&self) -> Result<candle_core::DType> {
        Ok(match self.vae_dtype.as_str() {
            "f16" | "fp16" => candle_core::DType::F16,
            "bf16" => candle_core::DType::BF16,
            "f32" | "fp32" => candle_core::DType::F32,
            d => bail!("vae_dtype must be f16, bf16 or f32, got {d}"),
        })
    }

    /// True when running in disk-streamed low-RAM mode (no resident DiT blocks or Video VAE).
    pub fn is_low_ram(&self) -> bool {
        self.dit_gpu_blocks == 0 && !self.vae_resident
    }
}

/// Free / total VRAM in bytes on the current CUDA context.
pub fn vram_info() -> Result<(usize, usize)> {
    crate::kernels::trim_pool();
    #[cfg(feature = "cuda")]
    { candle_core::cuda_backend::cudarc::driver::result::mem_get_info().map_err(|e| anyhow::anyhow!("mem_get_info: {e:?}")) }
    #[cfg(feature = "mlx")]
    { crate::apple::memory_info() }
    #[cfg(not(any(feature = "cuda", feature = "mlx")))]
    { bail!("select the cuda or mlx backend") }
}

/// Resolve a "count of resident units" budget: explicit values clamp to `total`, `-1` fits as many
/// `unit_bytes` units as free VRAM allows after `reserve` bytes.
pub fn resolve_resident(requested: i64, total: usize, unit_bytes: usize, reserve: usize) -> usize {
    if requested >= 0 {
        return (requested as usize).min(total);
    }
    let free = vram_info().map(|(f, _)| f).unwrap_or(0);
    (free.saturating_sub(reserve) / unit_bytes.max(1)).min(total)
}

/// Compute resident DiT block count on Apple Silicon, capping against both the MLX limit
/// and the host's currently available RAM (`free + inactive + speculative`) so other open
/// desktop apps do not trigger macOS memory-compressor thrashing.
pub fn mac_host_capped_resident(
    mlx_free: usize,
    sys_avail: Option<usize>,
    total: usize,
    unit_bytes: usize,
    reserve: usize,
    lora_bytes: usize,
) -> usize {
    let mlx_budget = mlx_free.saturating_sub(reserve);
    let host_headroom = 4_500_000_000usize.saturating_add(lora_bytes);
    let budget = match sys_avail {
        Some(avail) => mlx_budget.min(avail.saturating_sub(host_headroom)),
        None => mlx_budget,
    };
    (budget / unit_bytes.max(1)).min(total)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mac_presets_use_disk_offload() {
        for preset in [Preset::Mac36, Preset::Mac32] {
            let cfg = preset.config();
            assert_eq!(cfg.offload, Placement::Disk);
            assert_eq!(cfg.te_offload, Some(Placement::Disk));
            assert!(cfg.sequential);
            assert_eq!(cfg.te_gpu_layers, 0);
        }
    }

    #[test]
    fn mixed_precision_guardrails_protect_sensitive_layers() -> Result<()> {
        let mp = MixedPrecisionConfig::default();
        for protected in [
            "blocks.0.attn.qkv_proj",
            "blocks.1.mlp.fc1",
            "blocks.48.attn.out_proj",
            "blocks.49.mlp.fc2",
            "blocks.25.adaln_proj.linear",
            "video_patch_proj",
            "audio_patch_proj",
            "condition_proj",
            "final_layer.video_out",
            "final_layer.audio_out",
        ] {
            assert!(mp.is_dit_layer_protected(protected, 50), "{protected} should be protected");
            assert!(mp.check_dit_layer(protected, 50, true)?.is_some());
        }
        assert!(!mp.is_dit_layer_protected("blocks.25.mlp.fc1", 50));
        assert!(mp.check_dit_layer("blocks.25.mlp.fc1", 50, true)?.is_none());

        let mut strict_mp = mp.clone();
        strict_mp.strict = true;
        assert!(strict_mp.check_dit_layer("blocks.0.attn.qkv_proj", 50, true).is_err());
        assert!(strict_mp.check_dit_layer("blocks.25.mlp.fc1", 50, true).is_ok());

        let dir = std::env::temp_dir().join(format!("h3_cfg_mp_{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let path = dir.join("mp.toml");
        std::fs::write(
            &path,
            "[memory]\ndit_gpu_blocks = 50\n[mixed_precision]\nprotect_first_blocks = 3\nstrict = true\n",
        )?;
        let parsed = MemoryConfig::from_toml(path.to_str().unwrap())?;
        assert_eq!(parsed.dit_gpu_blocks, 50);
        assert_eq!(parsed.mixed_precision.protect_first_blocks, 3);
        assert!(parsed.mixed_precision.strict);
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn low_ram_preset_and_toml() -> Result<()> {
        assert!(Preset::LowRam.config().is_low_ram());
        assert!(Preset::Minimal.config().is_low_ram());
        assert!(!Preset::Mac36.config().is_low_ram());
        let cfg = MemoryConfig::from_toml("configs/low_ram.toml")?;
        assert!(cfg.is_low_ram());
        assert_eq!(cfg.dit_gpu_blocks, 0);
        assert_eq!(cfg.te_gpu_layers, 0);
        assert_eq!(cfg.offload, Placement::Disk);
        assert_eq!(cfg.te_offload, Some(Placement::Disk));
        assert!(!cfg.vae_resident);
        assert_eq!(cfg.vae_tile_batch, 4);
        Ok(())
    }

    #[test]
    fn mac_auto_preset_scales_by_physical_memory() {
        const GIB: usize = 1 << 30;
        assert_eq!(mac_preset_for_bytes(16 * GIB), Preset::LowRam);
        assert_eq!(mac_preset_for_bytes(24 * GIB), Preset::LowRam);
        assert_eq!(mac_preset_for_bytes(32 * GIB), Preset::Mac32);
        assert_eq!(mac_preset_for_bytes(36 * GIB), Preset::Mac36);
        assert_eq!(mac_preset_for_bytes(64 * GIB), Preset::Mac36);
        assert_eq!(mac_auto_preset_for_system(36 * GIB, Some(0)), Preset::Mac36);
        assert_eq!(mac_auto_preset_for_system(36 * GIB, Some(2 * GIB)), Preset::Mac36);
        assert_eq!(mac_auto_preset_for_system(36 * GIB, Some(4 * GIB)), Preset::LowRam);
        assert_eq!(mac_auto_preset_for_system(36 * GIB, Some(12 * GIB)), Preset::LowRam);
        assert_eq!(mac_auto_preset_for_system(32 * GIB, Some(5 * GIB)), Preset::LowRam);
        assert_eq!(mac_auto_preset_for_system(36 * GIB, None), Preset::Mac36);
    }

    #[test]
    fn mac_host_capped_resident_throttles_when_host_ram_tight() {
        let block = 230_000_000usize; // ~INT4 block
        let reserve = 14_000_000_000usize;
        let mlx_free = 30_900_000_000usize;
        assert_eq!(mac_host_capped_resident(mlx_free, Some(28_000_000_000), 50, block, reserve, 0), 50);
        assert_eq!(mac_host_capped_resident(mlx_free, Some(14_000_000_000), 50, block, reserve, 0), 41);
        assert_eq!(mac_host_capped_resident(mlx_free, Some(8_400_000_000), 50, block, reserve, 0), 16);
        assert_eq!(mac_host_capped_resident(mlx_free, Some(4_000_000_000), 50, block, reserve, 0), 0);
        assert_eq!(mac_host_capped_resident(mlx_free, None, 50, block, reserve, 0), 50);
    }
}
