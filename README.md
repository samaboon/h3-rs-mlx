# h3-rs-mlx

[![CI (Apple Silicon MLX)](https://github.com/samaboon/h3-rs-mlx/actions/workflows/ci.yml/badge.svg)](https://github.com/samaboon/h3-rs-mlx/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/samaboon/h3-rs-mlx?include_prereleases)](https://github.com/samaboon/h3-rs-mlx/releases)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

**Standalone zero-Python MiniMax-H3 (768p video + 32 kHz stereo audio) engine in Rust + Apple Silicon MLX** — runs `832×480` 5.17 s video+audio in **5.57 min (`334.2 s`, `5.21 GB` peak footprint, `0` swaps)** via `--turbo --preset low-ram` (`h3-int4` + `vae-int4`, measured on Apple M4 Max 36 GiB under 16.76 GB host swap; designed for 16 GB+ Macs, not yet physically tested on 16–24 GB hardware), or **13.2 min** at 768p with built-in 4-bit SVDQuant on 36 GiB Macs.

Built on [apiplant/h3-rs](https://github.com/apiplant/h3-rs) (a Rust port of ComfyUI's `comfy/ldm/minimax` and `comfy_extras/nodes_minimax_h3.py`, Apache-2.0). All heavy neural stages run natively in Apple MLX while lightweight sampler/pipeline glue stays in Candle/Rust. Loads ComfyUI checkpoints as-is (`~/ComfyUI/models` or auto-downloads into `~/.cache/h3-rs/models`). CUDA on Linux is also retained below.

![h3-rs-mlx Web Studio on Apple Silicon](docs/ui.png)

<table>
  <tr>
    <td align="center"><b>--turbo (832×480, 3-step, 5.57 min, 5.21 GB peak)</b><br><img src="docs/turbo_preview.gif" width="420" alt="Animated preview from h3 generate --turbo"></td>
    <td align="center"><b>--hq (1280×768, 8-step, h3-int4 + vae-int4)</b><br><img src="docs/hq_preview.gif" width="420" alt="Animated preview from h3 generate --hq"></td>
  </tr>
</table>

---

## Quick Start (Apple Silicon)

### 1. One-Command Install

**Prebuilt binary with embedded Web Studio (needs only `ffmpeg`, zero Rust/Node build):**

```sh
brew install ffmpeg
curl -fsSL https://raw.githubusercontent.com/samaboon/h3-rs-mlx/master/install.sh | bash
```

**Or build from source** (needs Rust 1.97+, CMake, Xcode Command Line Tools + `MetalToolchain`, `ffmpeg`, and optional `pnpm` for the Web UI):

```sh
git clone https://github.com/samaboon/h3-rs-mlx.git
cd h3-rs-mlx
./install.sh --from-source
```

**Homebrew (Apple Silicon, macOS 15+, auto-installs `ffmpeg`):**

```sh
brew install samaboon/tap/h3-rs-mlx
```

*(Maintainer formula lives in [samaboon/homebrew-tap](https://github.com/samaboon/homebrew-tap); see [docs/HOMEBREW.md](docs/HOMEBREW.md).)*

`install.sh` installs `h3` + `mlx.metallib` into `~/.local/bin` and runs `h3 doctor` (showing chip memory, default preset, preset readiness for `--fast`/`--turbo`/`h3-int4`/`vae-int4`, active video encoder, and free disk space). Optionally run `h3 download --fast` or `h3 download --turbo` first to pre-fetch the bundle via 4-stream parallel HTTP Range downloads with an upfront free-disk check.

### 2. Run in One Line

**CLI (`--preset auto` is swap-aware: selects `low-ram` `0/50` when host swap `>= 4 GiB`, otherwise `low-ram` `<30 GB`, `mac32` `30–34 GB`, `mac36` `>=34 GB`; automatically falls back to local `h3-int4` / `vae-int4` when INT8/FP16 checkpoints are absent):**

```sh
# Fast draft 768p (4-step FlashGen LoRA + 640x384 -> 2x latent upscale, no high-res refine)
h3 generate --fast -p "A red fox trots through fresh snow at dawn, crunching footsteps" -o fox.mp4

# Sharp 768p with high-res refine (Grade-A 8-step Pika LoRA, shift 6.0, split 0.75; pass --upscale-split 0.875 for ~1 refine step faster)
h3 generate --hq --normalize-audio -p "A red fox trots through fresh snow at dawn, crunching footsteps" -o fox_hq.mp4

# Fastest 480p lossless 4-step generation
h3 generate --fast-480p -p "A red fox trots through fresh snow at dawn" -o fox_480p.mp4

# Turbo 480p (3-step Taomate LoRA + runtime LoRA + --fast-vae + --spark-topk 32 + Custom Metal Kernels; auto-uses h3-int4 & vae-int4 if present)
# Tip: add --preset low-ram on 16-24 GB Macs or when multitasking (334.2 s / 5.57 min, 5.21 GB peak on M4 Max!)
h3 generate --turbo --preset low-ram --normalize-audio -p "A red fox trots through fresh snow at dawn" -o fox_turbo.mp4

# Optional: convert INT8 DiT / Ref2VA / FastH3 / Singularity / Video VAE to 4-bit SVDQuant on Metal GPU
# e.g. h3 (20.97 GB -> 13.48 GB in ~1m14s) -> ~13.2 min at 768p; vae (5.21 GB -> 2.20 GB in 15.1 s)
h3 quantize                  # same as: h3 quantize --model h3 (also supports ref2va, fasth3, singularity, vae)
h3 generate --fast --model h3-int4 -p "A red fox trots through fresh snow at dawn" -o fox_int4.mp4
```

**Or use the Web Studio (no flags to remember):**

```sh
h3 serve --lora flashgen-4step
# Open http://127.0.0.1:8188 (API docs at /docs, OpenAPI at /openapi.json)
```

The Web Studio includes live Apple Silicon telemetry (`GET /v1/info`: chip, active/peak MLX RAM, free disk, `h3-int4`/`vae-int4`/`vae-fp16` readiness), live server ETA (`eta_s` / `elapsed_s` in `/v1/status`), per-job cancellation (`DELETE /v1/jobs?id=...`), persistent history restore (`GET /v1/jobs/list`), one-click **4-bit SVDQuant** quantization buttons with live layer percentage & progress bar (`POST /v1/quantize`, `quantize_done`/`quantize_total`/`quantize_pct`), **Segments (1–4)** auto-extend chaining, **Variations (1–4)** seed sweeps, **Video VAE** selector (`auto`/`int4`/`fp16`), **Turbo 480p / Draft 768p / Sharp 768p / Fast 480p / Standard** presets, **MLX Acceleration** toggles (`Fast VAE`, `Normalize audio`, `Spark Top-K`, `TeaCache`), un-gated Latent Upscale, and one-click **Draft Frame -> Use as First Frame / Animate 5s**.

---

## Measured Benchmarks (Apple M4 Max · 36 GiB · 5.17 s / 124 f @ 24 fps + 32 kHz audio)

All runs below were measured directly on **Apple M4 Max (36.00 GiB Unified Memory)** and include Qwen3-VL 32B text encoding, 3–4 step LoRA sampling, Video VAE decode, Audio VAE decode, and H.264/AAC muxing:

| Resolution | Command / Config | Resident DiT | DiT + Upscaler | Video VAE | Total Time | Peak Footprint | Swaps |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `832×480` | `h3-int4` + `vae-int4` · `--turbo --preset low-ram` (0/50 SSD stream) | **`0/50`** (`0.5 s` load) | **`259.8 s`** | `69.2 s` | **`334.2 s (5.57 min)`** | **`5.21 GB`** | `0` |
| `832×480` | `h3-int4` + `vae-int4` · `--turbo --preset auto` | `40/50` (`20.4 s` load) | `263.5 s` | **`64.8 s`** | **`354.4 s (5.91 min)`** | `15.64 GB` | `0` |
| `832×480` | `h3` INT8 · `--turbo` (3-step, LoRA merged, `libx264`) | `23/50` (RAM-capped) | `241.3 s` | `64.1 s` | `362.8 s (6.05 min)` | `18.19 GB` | `0` |
| `832×480` | `h3-int4` · `--turbo` (3-step, runtime LoRA, `h264_videotoolbox`) | `24/50`† | `351.4 s`† | `73.0 s` | `451.3 s (7.52 min)`† | `11.71 GB` | `0` |
| `832×480` | `h3` INT8 · `--preset mac36` | `40/50` | `469.7 s` | `119.1 s` | **620.6 s (10.3 min)** | `22.38 GB` | `0` |
| `832×480` | `h3` INT8 · `--preset low-ram` | `0/50` (SSD stream) | `544.4 s` | `160.8 s` | **729.8 s (12.2 min)** | **5.02 GB** | `0` |
| `1280×768` (`640×384` ×2) | `h3` INT8 · `--preset low-ram` | `0/50` (SSD stream) | `451.5 s` (`14.5 s` up) | `483.0 s` | **957.4 s (16.0 min)** | **5.36 GB** | `0` |
| `1280×768` (`640×384` ×2) | `h3-int4` · `--preset mac36` | `50/50` | `360.6 s` (`64–69 s/it`*) | `390.5 s` | **790.8 s (13.2 min)** | `22.72 GB` | `0` |
| `1280×768` (`640×384` ×2) | `h3-int4` + `vae-int4` · `--hq` (8-step `pika-8step`, 2 refine steps) | `15/50`‡ | `1,194.5 s`‡ (`15.4 s` up) | **`207.7 s`** | **1,444.5 s (24.1 min)**‡ | `22.41 GB` | `0` |

*\*During the 768p `h3-int4` run, `11.2 GB` of pre-existing host swap from other desktop apps was present before launch: steps 1, 2, and 4 ran at `64.2–85.2 s/it` (`64.2 s/it` and `69.2 s/it` uncontended), while step 3 spiked to `133.2 s/it` under host memory contention (`0` process swaps).*

*†Under `12.0–16.76 GB` pre-existing host swap, `--turbo --preset low-ram` (`0/50`) beat higher-resident runs (`334.2 s` / `5.21 GB` peak, `0.5 s` DiT load, vs `354.4 s` at `40/50`, `486.3 s` at `50/50`, and `528.5 s` at `48/50` with `1.01M–1.15M` page faults) because async SSD prefetching avoids pinning `8.9–11.1 GB` against host swap (`0` process swaps; `low-ram` max RSS `10.08 GB` is file-backed clean mmap page cache). Runtime LoRA cut DiT load `43.8 s -> 17.5 s` (`0.5 s` on `low-ram`), disk prompt cache hit in `0.00 s`, and hardware `h264_videotoolbox` cut user CPU `18.05 s -> 4.47–8.34 s`.*

*‡During the full 5.17 s `h3-int4 + vae-int4 --hq` run, `12.3 GB` pre-existing host swap (`11.9 GB` available RAM) capped resident blocks to `15/50` (`5.71M` page faults, `449.8 s sys`, `0` process swaps): steps 1–6 (`640×384`) ran `79.4–89.6 s/it`, upscale `15.4 s`, refine steps 7–8 (`1280×768`) `363.0 s` & `310.9 s`. Notably, Metal VAE v2 + `--fast-vae` + `vae-int4` cut `1280×768` Video VAE decode from **`390.5–483.0 s` → `207.7 s` (`1.88×–2.33×` faster)**.*

### Preset Guide (Command · RAM · Time · Quality)

| Command / Preset | Resolution | Time (M4 Max 36 GiB) | Peak Footprint | Observed Quality & Best Fit |
| --- | --- | --- | --- | --- |
| `h3 generate --turbo` | `832×480` (`taomate-3step`, runtime LoRA, `--fast-vae`, `--spark-topk 32`) | **`334.2 s` (`5.57 min`)** (`low-ram`) / `354.4 s` (`auto`) | **`5.21 GB`** (`low-ram`) / `15.64 GB` (`auto`) | **Fastest / drafts & anime:** clean lighting, consistent frames, no tile seams or flashes, solid 32 kHz stereo audio. Best for calm/stylized shots; fast motion and close-up human faces are softer than 8–20 steps. |
| `h3 generate --fast-480p` | `832×480` (`flashgen-4step`) | **10.3–12.2 min** | `22.38 GB` (`mac36`) / **`5.02 GB`** (`low-ram`) | **Balanced 480p:** steadier than 3-step; verified low-RAM preset fits 16–24 GB Macs comfortably (measured on M4 Max). |
| `h3 generate --fast` | `1280×768` (`640×384` ×2 latent upscale, no refine) | **13.2–16.0 min** | `22.72 GB` (`h3-int4`) / **`5.36 GB`** (`low-ram`) | **Draft 768p:** larger canvas without high-res DiT refine; visibly softer on close-up live-action faces and fine textures. |
| `h3 generate --hq` | `1280×768` (`pika-8step`, `shift=6.0`, `split=0.75`, `--fast-vae`, `--spark-topk 32`, `--teacache 0.08`) | **1,444.5 s (24.1 min)**‡ (`124 f`, `15/50`) | **`22.41 GB`** (`h3-int4` + `vae-int4`, `0` swaps) | **Sharp 768p:** Grade-A 8-step LoRA (`3.9 GB` download) + 2 high-res DiT refine steps; crisp fur, backlit snow spray, and coherent motion even on 4-bit `h3-int4` + `vae-int4`. |
| `h3 generate` (default) | `1344×768` (20-step native) | *Not full-run timed yet* (slowest) | *Depends on preset* (`low-ram` / `mac36`) | **Full native quality:** best motion and fine detail when running unattended. |

![Sample frame from h3 generate --turbo (832x480, 3-step, 6.05 min on M4 Max)](docs/turbo_sample.png)

*Unedited frame (`t = 3.3 s`, `832×480`) generated on M4 Max 36 GiB in **362.8 s (6.05 min, 0 swaps)** via `h3 generate --model h3 --turbo --normalize-audio --seed 42 -p "A cinematic anime-style samurai girl standing on a sunlit cherry blossom bridge as pink petals drift in the warm breeze, gentle wind chimes and rustling leaves"`.*

![Sample frame from h3 generate --hq (1280x768, h3-int4 + vae-int4, 5.17 s / 124 f on M4 Max)](docs/hq_sample.png)

*Unedited frame (`t = 3.8 s`, `1280×768`, `h3-int4` + `vae-int4` + `pika-8step`, 124 f / 5.17 s in **1,444.5 s** under host swap; Video VAE **`207.7 s`**) via `h3 generate --hq --model h3-int4 --normalize-audio --seed 7 -p "A red fox trots through fresh snow at dawn, crisp fur detail, warm golden rim light and soft crunching footsteps"`.*

### What Makes It Fast & Low-RAM on Mac
- **Pure MLX Neural Stages:** Text encoder (`Qwen3-VL 32B NVFP4 + Vision`), `DiT` (`INT8` & `SvdQ4`), `Fun ControlNet`, `3D Latent Upscaler`, `Video VAE` (Encoder + Decoder with native MLX `INT8+ConvRot` / `SvdQ4` weights, `--video-vae int8|int4`, and chunked `ffmpeg` streaming pipe), and `BigVGAN` Audio VAE all execute inside MLX's Metal allocator with zero duplicate Candle Metal weight buffers.
- **Direct BF16 Tensor-Core GEMMs & Two-Tier Prompt Cache:** On-the-fly BF16 dequantization hits **10.3–11.8 TFLOPS** on M4 Max (`cos = 0.999933`), paired with weight-side ConvRot Hadamard-256 (`(X H) W^T = X (W H)^T`), shape-compiled `qk_norm_rope` / SwiGLU / AdaLN / VAE kernels, runtime LoRA (`--lora-runtime`, auto-enabled on `--turbo`, cutting DiT load `43.8 s -> 17.5 s` by skipping the `35.5 s` merge), and a lossless Qwen3-VL prompt embedding cache (16-entry BF16 RAM LRU + atomic `<models_dir>/.prompt_cache/*.safetensors`; disable with `--no-prompt-cache` or `H3_NO_PROMPT_CACHE=1`).
- **Embedded Custom Metal Kernels & Hardware Encoding:** Single-dispatch fused QKV+QK-Norm+RoPE+Transpose (4 simdgroups/TG in Video VAE & DiT), fused `[B,H,S,D] -> [B*S,H*D]` attention output clean/transpose (`fused_attn_out_clean`), register-cached fused Scale-Add+RMSNorm (eliminates global re-read for `dim <= 4096`), 2D-grid fused SwiGLU, and `mlx_rs::ops::addmm` cut Video VAE block time by **1.41×** in `h3 bench` (`146.48 ms -> 103.90 ms`, `cos = 1.000000`), and cut real 5.17 s 480p Video VAE decode from **`75.3 s -> 71.1 s`** (`fp16`, PSNR `45.11 dB` / SSIM `0.9860` vs baseline) and **`67.1 s -> 64.5 s`** (`vae-int4`, **`1.17×`** vs baseline `fp16`, PSNR `42.78 dB` / SSIM `0.9775`). Spark-H3 uses zero-sync GPU `argsort` over MLX Steel SDPA (**2.68×–3.38×** faster than dense on `[1, 16, 14430, 128]`; the tiled `simdgroup_matrix` Block-Sparse FlashAttention v2 kernel hits `197.60 ms` vs `178.68 ms` dense / `0.90×`, so it stays opt-in via `H3_SPARK_KERNEL=metal`). Splash-inspired `0x6400` FP16 `simdgroup_matrix` W4A16/W8A16 GEMMs auto-enable on M1/M2 Macs lacking native BF16 (`H3_METAL_GEMM=auto|metal|dequant|qmm`; `H3_METAL_KERNELS=0` disables all custom Metal kernels). Video muxing uses macOS hardware `h264_videotoolbox` when available (with automatic `libx264` fallback; `H3_VIDEO_ENCODER=auto|videotoolbox|libx264`), cutting encoder user CPU from `18.05 s -> 8.34 s`.
- **Zero-Python Offline Quantizer (`h3 quantize --model <h3|ref2va|fasth3|singularity|vae>`):** Randomized SVD on Metal GPU (`33.8×` faster than exact CPU SVD in `parity bench-synth`) + 4-bit MLX quantization converts `minimax_h3_fl2va_pruned_int8_convrot.safetensors` (`20.97 GB`) -> `minimax_h3_fl2va_int4_svdquant.safetensors` (`13.48 GB`) in **1m14s** while keeping sensitive first/last blocks, AdaLN, heads, and CNN endpoints un-quantized. Also converts Video VAE (`5.21 GB -> 2.20 GB` in `15.10 s`, verified **64.5 s** on 5.17 s 480p and **207.7 s** on 5.17 s 768p with **PSNR `42.78 dB` / SSIM `0.9775`** vs `fp16` — auto-selected on `--turbo` and whenever `video_vae_fp16` is absent locally; pass `--video-vae fp16` to fetch FP16), `fasth3-int4`, and auto-falls back `h3-int4` reference jobs to `ref2va_int4`/`ref2va_int8`.
- **Opt-In Speedups, Parallel Downloads & Audio Gain:** `--hq` (Sharp 768p: `pika-8step`, `shift_video = 6.0`, `upscale_split = 0.75`, `--fast-vae`, `--spark-topk 32`, `--teacache 0.08`), `--fast-vae` (reduces minimum Video VAE spatial tile overlap from 64 px to 32 px while preserving full 7-token temporal RoPE windows), `--normalize-audio` (safely boosts quiet tracks up to `-1 dB` peak without clipping, ignoring silence), `--spark-topk 32`, `--teacache 0.08`, `--upscale-split 1.0`, `--image-only`, `--image-first`, and 4-stream parallel HTTP Range downloads (`H3_DOWNLOAD_STREAMS`, automatic resumable single-stream fallback) with proactive disk (`< 2 GiB`) and RAM (`< 10 GiB`) warnings.

---

## Pros, Cons & Honest Limitations

### Strengths
- **Verified low peak memory footprint:** Measured `5.02 GB` (`480p`) and `5.36 GB` (`768p`) peak footprint with `0` swaps on M4 Max (`--preset low-ram`), compared against `22.38–22.72 GB` when holding `40–50/50` DiT blocks resident.
- **Zero Python runtime for inference:** Single Rust binary (`h3`) compiles cleanly on Apple Silicon (`macOS` + `ffmpeg` + `xcode-select`) with automatic preset selection (`--preset auto`), short LoRA aliases, and OpenAI-compatible HTTP server (`h3 serve`).
- **Offline `h3 quantize` works locally:** Shrinks the pruned INT8 DiT checkpoint from `20.97 GB` to `13.48 GB` in `1m14s` on Metal without downloading a second 13.5 GB checkpoint.
- **ComfyUI parity & IO helpers verified in unit tests:** **108 passed; 0 failed; 1 ignored** with `--no-default-features --features mlx,serve --lib` (including swap-usage parser, swap-aware `--preset auto`, quantize progress callback, parallel HTTP Range downloads, segment concatenation / last-frame extraction, streaming MP4 writer, custom Metal kernel parity, and ComfyUI reference checks with `cos >= 0.99997` on INT8 DiT blocks and `0.999998` on Video/Audio VAEs).

### Tradeoffs & Current Limitations
- **Generation is still minutes, not real-time:** Even with 4-step FlashGen + `h3-int4` (`--fast`), a 5.17 s 768p clip with audio takes **13.2 minutes** (`620.6 s` / `10.3 min` for 480p INT8; `957.4 s` / `16.0 min` for 768p INT8 low-ram; `1,444.5 s` / `24.1 min` for 768p `--hq` 8-step with 2 refine steps under host swap). Metal VAE v2 + `--fast-vae` + `vae-int4` cut `1280×768` Video VAE decode from **`390.5–483.0 s` → `207.7 s` (`1.88×–2.33×`)**.
- **Uncontended host-RAM benchmarks pending:** The `h3-int4 --turbo` runs (`334.2 s` at `low-ram`, `354.4–528.5 s` at `24–50/50`) and full 5.17 s `--hq` (`1,444.5 s`) executed with **`12.0–16.76 GB` of pre-existing host swap** on this Mac (`0` process swaps). Clean zero-swap numbers will likely be even faster.
- **Community hardware data wanted:** All measurements above come from **Apple M4 Max 36 GiB**. If you run M1/M2/M3 or 16–24 GB Macs, please submit your `h3 bench` output via the **Apple Silicon Benchmark** GitHub Issue template.
- **Validation notes (v0.6.2-mlx.1):**
  - `--hq` A/B (`1280×768`, 39 f / 1.62 s, `h3-int4 + vae-int4`, `pika-8step`, seed 7): `split = 0.75` (2 refine steps, **default**) sampled in `299.4 s` (`370.6 s` total); `split = 0.875` (1 refine step) sampled in `272.7 s` (`352.3 s` total, `-26.7 s` / ~9% faster sampling; `PSNR 28.47 dB / SSIM 0.8963` vs `0.75`). Kept `0.75` as default for slightly sharper eye/fur micro-contrast; pass `--upscale-split 0.875` when prioritizing speed.
  - `--seeds` / `--batch` now sample all latents first with DiT loaded once, then decode with Video+Audio VAEs loaded once (`--turbo --length 39 --seeds 10,11`: `224.4 s` total, `0.5 s` single DiT load, `0.00 s` prompt cache hit).
  - Widening async SSD prefetch from `1` → `2` blocks regressed under `9.5 GiB` host swap (`385.6 s`, `5.24 GB` peak, `2.41M` page faults vs `334.2 s`, `5.21 GB` baseline) and was reverted to `1`.
- **16 GB / 24 GB Macs are NOT physically benchmarked yet:** All real-checkpoint numbers above were measured on **Apple M4 Max 36 GiB**. Support for 16–24 GB Macs is inferred from the `5.02–5.36 GB` measured peak footprint on `--preset low-ram`, and macOS host overhead varies by active apps.
- **`--preset low-ram` trades disk/page-cache I/O for RAM:** Streaming `0/50` resident DiT blocks reads weights each step (~84 GB page-cache/SSD reads across 4 steps). Reads do not cause SSD write wear, and `0 swaps` avoids swap writes, but cold SSD reads slow down if macOS evicts pages under tight host RAM.
- **`h3-int4` and `--fast` trade some fidelity for speed:**
  - `SvdQ4` (`h3-int4`, rank-32 BF16) is lossy vs INT8 (`cos = 0.99824–0.99825` on synthetic DiT projections in `parity bench-synth`).
  - `--fast` uses 4-step FlashGen LoRA plus `640×384` -> 2× latent upscale, which is visibly softer than 20-step native `1344×768`.
- **Optional web UI build requires `pnpm`:** `h3 serve` API endpoints (`/v1/generate`, `/v1/jobs`, `/docs`, `/openapi.json`) work without Node/pnpm, while bundling the embedded `ui/` SPA requires `pnpm` (`npm install` hits a Solid 2 RC peer resolution mismatch).
- **Large Hugging Face model downloads required:** Expect ~30–40 GB of model weights (`Qwen3-VL 32B`, `DiT`, `Video VAE`, `Audio VAE`, optional `Upscaler` & `LoRA`) on first run unless reusing an existing `~/ComfyUI/models` directory.

---

## Verify & Benchmark Yourself

Every claim above can be checked locally with these commands:

```bash
# 1. Unit & ComfyUI numerical parity tests (no giant checkpoints required)
cargo test --locked --no-default-features --features mlx,serve --lib
# Observed on M4 Max: 108 passed; 0 failed; 1 ignored (inpaint::tests::matches_comfyui)

# 2. Standardized paste-ready Apple Silicon benchmark table + synthetic MLX benchmarks
cargo build --release --locked --no-default-features --features mlx,serve --bin h3 --bin parity
./target/release/h3 bench
./target/release/parity bench-mem
./target/release/parity bench-synth

# 3. Real end-to-end timed generation + memory footprint (downloads checkpoints if absent)
/usr/bin/time -l ./target/release/h3 generate --fast \
  -p "A golden retriever running on a sunny beach, waves crashing" \
  -o out/verify_768p.mp4
ffprobe -hide_banner out/verify_768p.mp4
```

<details>
<summary>Reference `parity bench-mem` and `parity bench-synth` output on Apple M4 Max (36.00 GiB)</summary>

```text
=== h3-rs Apple Silicon Memory Benchmark (bench-mem) ===
[Stage 1] TextEncoder NVFP4 (4 layers, hidden=512, inter=1024, heads=8, kv_heads=4, head_dim=64, seq=128)
  Preset::Mac36    12.73 ms | MLX active   0.01 MiB, peak   9.98 MiB | RSS  41.45 MiB
  Preset::LowRam   12.80 ms | MLX active   0.01 MiB, peak   8.36 MiB | RSS  33.83 MiB
[Stage 2] DiT INT8 curve (6 blocks, hidden=512, heads=4, head_dim=128, ffn=1024)
  Preset::Mac36  resident 6/6 |    6.17 ms/fwd,   1.03 ms/block | MLX active  33.76 MiB, peak  44.56 MiB | RSS  83.58 MiB
  Preset::LowRam resident 0/6 |   12.92 ms/fwd,   2.15 ms/block, stream 1782.3 MB/s (23.03 MB/fwd) | MLX active   1.27 MiB, peak  14.06 MiB | RSS  71.47 MiB
[Stage 3] VideoVae ViT3D (2 blocks, latent_t=6, h=2, w=2 -> 18 frames @ 32x32)
  Preset::Mac36  decode()              3.82 ms | MLX peak 158.79 MiB | out buf  0.211 MiB (f32 full tensor)  | RSS 211.33 MiB
  Preset::LowRam decode_u8_stream()   12.53 ms | MLX peak 113.59 MiB | out buf  0.050 MiB (u8 peak chunk, 0.053 MiB total) | RSS 230.69 MiB

=== h3-rs Apple Silicon Synthetic Benchmark (bench-synth) ===
[1] SVD [4096x1024, rank=32]: exact CPU 473.4 ms vs randomized Metal 14.0 ms (33.8x faster, cos=1.000000)
[2] DiT proj [1024x5376 -> 5376]: INT8(g128) 9.07 ms (29.29 MiB) vs SvdQ4(r32,g128) 7.03 ms (16.16 MiB, 44.8% smaller, quantize 16 ms, cos=0.99825)
[2] DiT fc1  [1024x5376 -> 14336]: INT8(g128) 17.93 ms (78.09 MiB) vs SvdQ4(r32,g128) 18.66 ms (42.55 MiB, 45.5% smaller, quantize 41 ms, cos=0.99824)
[3] Int8 GEMM [14430x5376] @ [5376x5376]^T: dequant_bf16_mm 70.76 ms (11.79 TFLOPS, cos=0.999933) | metal_w8a16_f16 149.74 ms (5.57 TFLOPS, opt-in)
[3] Int8 GEMM [14430x5376] @ [14336x5376]^T: dequant_bf16_mm 215.47 ms (10.32 TFLOPS, cos=0.999933) | metal_w8a16_f16 424.20 ms (5.24 TFLOPS, opt-in)
[3b] SvdQ4 GEMM [14430x5376] @ [14336x5376]^T (g128, r32): qmm_f32_svd 344.48 ms (6.46 TFLOPS) | deq_full_bf16 209.77 ms (10.60 TFLOPS, cos=0.999972) | deq_q4_plus_svd 214.79 ms (10.36 TFLOPS) | metal_w4a16_f16 522.06 ms (4.26 TFLOPS, opt-in)
[4] Attention [1, 16, 14430, 128]: Dense 171.06 ms vs Spark(b64, topk=32) 53.83 ms (3.18x)
[5] Video VAE block [B=4, S=1797, dim=2048]: stock 80.88 ms vs Metal-fused 69.65 ms (1.16x, cos=1.000000)
```

</details>

---

## Short LoRA Aliases

Pass friendly short names to `--lora` in CLI or `lora` in `h3 serve` (auto-downloads from Hugging Face on first use, auto-sets step count):

| Alias | Canonical LoRA | Default Steps |
| --- | --- | --- |
| `flashgen-4step` (`flashgen`, `4step`) | `minimax_h3_4step_lora_flashgen_v1.0_768p_fl2va_pruned_avg_rank_13_bf16.safetensors` | `4` |
| `turbo-8step` (`8step`) | `minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors` | `8` |
| `turbo-4step` | `minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors` | `4` |
| `ref-4step` | `minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors` | `4` |
| `taomate-3step` (`3step`) | `minimax_h3_taomate_fl2va_3step_avg_rank_19_bf16.safetensors` | `3` |
| `pika-8step` | `Pika-H3-Flex-Turbo/pika_h3_flex_turbo_8step_hd_fl2va.safetensors` | `8` |
| `pika-4step` | `Pika-H3-Flex-Turbo/pika_h3_flex_turbo_4step_fl2va_lite_r32.safetensors` | `4` |

LoRA recommendations (768p visual comparison): **A** `MiniMax-H3-FL2VA-Acc-8Step`, `Pika-H3-Flex-Turbo/pika_h3_flex_turbo_8step_hd_fl2va`; **B** `taomate_fl2va_3step`, `pdmd_4step`, `flashgen_4step`, `DMAD_4step`, `pika_h3_flex_turbo_4step_fl2va` (+ `lite_r32`); **C** `pdmd_2step`.

---

## Models & Checkpoints

Missing files are downloaded automatically from Hugging Face (resumable, into `--models-dir`; set `H3_NO_DOWNLOAD=1` to disable, `HF_ENDPOINT` for a mirror). If you already have a ComfyUI `models/` folder, set `H3_MODELS_DIR=~/ComfyUI/models` or symlink `~/.cache/h3-rs/models` — **no copying needed**.

| file (ComfyUI `models/…`) | format | handled by |
|---|---|---|
| `diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors` | int8 per-row + ConvRot (Hadamard-256) | `dit.rs` |
| `diffusion_models/minimax_h3_fl2va_int4_svdquant.safetensors` | 4-bit SVDQuant + rank-32 BF16 (created by `h3 quantize`) | `quantize.rs` / `apple.rs` |
| `text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | NVFP4 (swizzled fp8 block scales) + AWQ, int8 embeddings | `text.rs` |
| `vae/minimax_h3_video_vae_fp16.safetensors` (or `int8_convrot`, `int4_svdquant`) | fp16 / int8 / int4 | `vae_video.rs` (`--video-vae fp16\|int8\|int4`) |
| `vae/minimax_h3_audio_vae_fp32.safetensors` | fp32 | `vae_audio.rs` |
| `loras/*.safetensors` (optional) | ComfyUI LoRA, incl. PDD head-bank `reshape_weight` | `lora.rs` |
| `model_patches/*.safetensors` (optional) | MiniMax H3 Fun ControlNet (int8 or dense blocks, v1 5 / v2 10 control blocks) | `control.rs` |
| `latent_upscale_models/minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors` (optional) | fp16 3D-conv latent upscaler ([LBH-123-AI](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler), MIT) | `upscaler.rs` |

---

## More CLI Workflows

```sh
# Text -> video+audio (full 20 steps, 1344x768, 124 frames = 5.17 s)
h3 generate -p "A red fox trots through fresh snow at dawn, crunching footsteps." -o fox.mp4

# First / last keyframe (aspect follows image at --megapixels; override with --width/--height/--aspect 9:16)
h3 generate -p "..." --image first.png --last-image last.png

# Reference to video (ref2va selected automatically): <Picture i>, <Video k>, <Audio j>
h3 generate -p "<Picture 1> walks through <Video 1>, speaking with the voice of <Audio 2>" \
  --ref-image person.png --ref-video scene.mp4 --ref-audio voice.wav

# Single-frame image (`MiniMax-H3-Image`) or 2-stage keyframe -> video
h3 generate --model h3-image -p "A red fox in snow" -o fox.png
h3 generate --image-first -p "A red fox trots through snow" -o fox_vid.mp4

# Add timed guides (ComfyUI MiniMaxH3AddGuide): PATH[@FRAME]
h3 generate -p "..." --guide pose.png@40 --guide clip.mp4@-39 --guide-audio voice.wav@12

# Denoise mask inpainting & Fun ControlNet
h3 generate -p "a red scarf" --source walk.mp4 --mask scarf_mask.mp4 --seconds 4
h3 generate -p "..." --controlnet minimax_h3_fun_controlnet.safetensors --control-video depth.mp4 --control-strength 0.8

# Opt-in Fast VAE / Spark-H3 sparse attention / TeaCache / saved-latent decode & upscale
h3 generate --fast --fast-vae --spark-topk 32 -p "..." -o fast_spark.mp4
h3 generate -p "..." --save-latents run.safetensors && h3 upscale run.safetensors -o run_1.5x.mp4

# Auto-extend chained segments, seed sweep, batch prompt file (reuses process & prompt cache), and runtime LoRA
h3 generate --turbo --segments 3 -p "A lantern drifting down a misty river" -o river_15s.mp4
h3 generate --turbo --seeds 1,2,3 -p "A red fox trots through snow" -o fox.mp4
h3 generate --turbo --batch prompts.txt -o out.mp4
h3 generate --fast-480p --lora-runtime -p "A red fox trots through snow" -o fox_rt.mp4
```

<details>
<summary>Model variants & 10Eros notes</summary>

Check available variants with `h3 models`: `h3`, `h3-int4` (`local (run h3 quantize)` until built), `h3-image`, `fasth3`, `fasth3-int4`, `singularity`. `10eros-learned`, `10eros`, and `10eros-hybrid` remain selectable with `--model`. TenStrip's MLP patch LoRAs download on selection in the web UI. Frame counts snap up to `17k+5` at `24 fps`; canvas sizes snap to multiples of `32`; noise matches ComfyUI's `RandomNoise` (`torch` mt19937).

</details>

---

## HTTP Server & Web Studio

```sh
h3 serve --addr 127.0.0.1:8188 --lora flashgen-4step
curl -o out.mp4 -H 'content-type: application/json' localhost:8188/v1/generate \
  -d '{"prompt": "A red fox trots through snow", "seconds": 5, "seed": 3}'
```

`POST /v1/generate` accepts `prompt` (required), `width`, `height`, `megapixels`, `aspect`, `seconds` or `length`, `steps`, `seed`, `sampler`, `shift_video`, `shift_audio`, `image` / `last_image` (base64 or `data:` URLs), `fit`, `guides`, `source` / `source_mute` / `mask` / `mask_audio`, `controlnet` / `control_video` / `control_strength` / `control_start` / `control_end`, `ref_images` / `ref_videos` / `ref_audios`, `ref_video_mute`, `ref_image_size`, `lora` / `lora_strength` or `loras: [{"name", "strength"}]` (aliases supported), `upscale`, `upscale_split` (in `(0, 1]`; `1.0` skips high-res DiT refine), `image_only`, `segments` (`1..=4` auto-extend chained clips), `video_vae` (`auto` | `int4` | `fp16`), `fast_vae`, `normalize_audio`, `no_prompt_cache`, `teacache`, `spark_topk`, and `crf`. `GET /` serves the embedded Web UI, `GET /openapi.json` & `/docs` expose OpenAPI docs, `GET /v1/info` reports Apple Silicon hardware/RAM telemetry + `has_h3_int4`/`has_vae_int4`/`has_vae_fp16`/`quantize_state`/`quantize_done`/`quantize_total`/`quantize_pct`, `POST /v1/quantize` runs offline 4-bit SVDQuant (`{"model": "h3" | "vae"}`) in the background, `GET /v1/status` reports live step progress (`job_id`, `elapsed_s`, `eta_s`), `GET /v1/jobs/list` lists persisted takes for history restore, and `DELETE /v1/jobs?id=<ID>` cancels a queued/running job individually or removes a finished take's folder.

---

## Memory Presets & Knobs

Choose a preset with `--preset` (MLX defaults to `auto`, CUDA to `gb24`), load a TOML file with `--config configs/x.toml`, or run `h3 presets`.

| preset | target | DiT blocks on GPU | TE layers on GPU | non-resident weights | notes |
|---|---|---|---|---|---|
| `auto` (MLX default) | Apple Silicon | `low-ram` if host swap `>= 4 GiB`, else `mac36` (`>=34 GB`), `mac32` (`>=30 GB`), `low-ram` | `0` (disk stream) | disk (mmap) | swap-aware (`sysctl vm.swapusage`) + scales resident blocks via `vm_stat` available RAM to prevent swap/compressor thrash |
| `mac36` | 36 GB+ Unified Memory | auto (`12 GB` reserve -> `40/50` INT8 / `50/50` INT4) | 0 | disk (mmap) | `vae_tile_batch = 16`, avoids macOS memory compressor thrash |
| `mac32` | 32 GB Unified Memory | auto (`6.5 GB` reserve) | 0 | disk (mmap) | `vae_tile_batch = 1` |
| `low-ram` | 16–24 GB Macs / heavy multitasking | 0 | 0 | disk (mmap) | single-linear streaming, `64 MiB` MLX cache, `vae_tile_batch = 4`, **~5.0–5.4 GB peak** |
| `gb24` (CUDA default) | 24 GB GPU, ≥48 GB RAM | auto (fits free VRAM) | 50/50 | RAM (pinned) | |
| `gb16` | 16 GB, ≥32 GB RAM | 14 | 30 | RAM | |
| `gb12` | 12 GB, ≥32 GB RAM | 4 | 16 | RAM | |
| `gb8` | 8 GB, ≥16 GB RAM | 0 | 4 | disk (mmap) | measured peak 6.5 GB at 1344×768×124f |
| `minimal` | smallest GPU | 0 | 0 | disk | VAE decoder streamed too, small chunks |

<details>
<summary>Runtime environment switches & Linux / CUDA build details (from upstream)</summary>

### Apple Silicon Env Switches
- `H3_MLX_DIT=0`, `H3_MLX_TEXT=0`, `H3_MLX_VISION=0`, `H3_MLX_VAE=0`, `H3_MLX_AUDIO=0`, `H3_MLX_UPSCALER=0`: fall back individual stages to Candle Metal
- `H3_ASYNC_STREAM=0`, `H3_ASYNC_TEXT=0`, `H3_ASYNC_VAE=0`: disable background SSD/NVFP4 prefetchers
- `H3_MLX_COMPILE=0`: disable MLX compiled fusions; `H3_GPU_NVFP4=0`: force CPU LUT NVFP4 dequant
- `H3_INT8_GEMM=dequant|qmm`: override automatic BF16 tensor-core GEMM threshold (`rows >= 1024`)
- `H3_SPARK_TOPK=<K>`, `H3_SPARK_BLOCK_SIZE=<B>`: default `0` (dense) / `64`; `H3_SPARK_KERNEL=metal`: opt-in tiled `simdgroup_matrix` Block-Sparse FlashAttention v2 (`197.60 ms` vs `178.68 ms` dense on M4 Max)
- `H3_METAL_GEMM=auto|metal|dequant|qmm`: `auto` enables Splash-inspired FP16 `0x6400` W4A16/W8A16 GEMMs on M1/M2 and keeps M3/M4 on MLX Steel BF16; `H3_METAL_KERNELS=0` disables all custom Metal kernels
- `H3_VIDEO_ENCODER=auto|videotoolbox|libx264`: default `auto` (`h264_videotoolbox` hardware encoding with `libx264` fallback)
- `H3_DOWNLOAD_STREAMS=<N>`: parallel HTTP Range download streams (default `4`; falls back to resumable single-stream)
- `H3_LORA_RUNTIME=1|0`: keep even resident GPU blocks unmerged (auto-enabled on `--turbo`; `Held::File` and 4-bit layers keep runtime LoRA automatically)
- `H3_UNIFIED_MEMORY_GB=<N>`: cap MLX memory limit in GiB (default 80% of physical memory)

### Linux / CUDA Install & Speed (RTX 4090, 1 DiT step)
Upstream CUDA builds require NVIDIA Ampere+ and CUDA 13 (`cargo build --release`, or `--no-default-features --features cuda,serve` to skip flash-attn). For Linux CUDA packages see [apiplant/h3-rs](https://github.com/apiplant/h3-rs); Apple Silicon release archives are built automatically by `.github/workflows/release.yml`:
- `1344×768, 124f`: ComfyUI `15.6 s` vs `h3-rs` **`13.0 s`** (`CUDA int8 Q·Kᵀ/P·V flash kernel` + `cp.async` int8 GEMMs)
- `640×352, 56f`: ComfyUI `0.47 s` vs `h3-rs` `0.52 s`
- CUDA switches: `H3_INT8=0`, `H3_GEMM=cublaslt`, `H3_ROT=gemm`, `H3_ATTN=flash`, `H3_LORA_RUNTIME=1`, `H3_PROFILE=1`

</details>

---

## Guides, Masks, ControlNet & Validation

- **Guides** (`MiniMaxH3AddGuide`): `--guide PATH[@FRAME]` anchors images or `17k+5` clips; `--guide-audio PATH[@FRAME]` (`--audio-guide`) anchors audio.
- **Denoise masks** (`SetLatentNoiseMask`): `--source` + `--mask` with trilinear resampling and `--mask-audio follow|keep|generate`.
- **Fun ControlNet**: `--controlnet NAME` (`models/model_patches/`) with `--control-video`, `--control-strength`, `--control-start`, `--control-end`.
- **Validation**: `cargo test --locked --no-default-features --features mlx,serve --lib` runs **108 passed; 0 failed; 1 ignored** (verified against upstream ComfyUI reference dumps: dequant, text encoder cos `0.99998`, DiT blocks cos `>= 0.99997`, Video VAE decode cos `0.999998`, Audio VAE decode cos `0.999998`, plus download/media/Metal kernel/swap-parser/quantize-progress tests).

*Note: the older `MiniMax-H3-FL2VA-Acc-8Step_comfy` LoRA targets adaLN at a width absent in the pruned checkpoint (skipped as in ComfyUI).*
