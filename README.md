# h3-rs-mlx

[![CI (Apple Silicon MLX)](https://github.com/samaboon/h3-rs-mlx/actions/workflows/ci.yml/badge.svg)](https://github.com/samaboon/h3-rs-mlx/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/samaboon/h3-rs-mlx?include_prereleases)](https://github.com/samaboon/h3-rs-mlx/releases)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

**Standalone zero-Python MiniMax-H3 (768p video + 32 kHz stereo audio) engine in Rust + Apple Silicon MLX** — runs 768p in **5.36 GB peak footprint (0 process swaps)** on `--preset low-ram` (measured on Apple M4 Max 36 GiB; designed for 16 GB+ Macs, not yet physically tested on 16–24 GB hardware), or **13.2 min** with built-in 4-bit SVDQuant on 36 GiB Macs.

Built on [apiplant/h3-rs](https://github.com/apiplant/h3-rs) (a Rust port of ComfyUI's `comfy/ldm/minimax` and `comfy_extras/nodes_minimax_h3.py`, Apache-2.0). All heavy neural stages run natively in Apple MLX while lightweight sampler/pipeline glue stays in Candle/Rust. Loads ComfyUI checkpoints as-is (`~/ComfyUI/models` or auto-downloads into `~/.cache/h3-rs/models`). CUDA on Linux is also retained below.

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

`install.sh` installs `h3` + `mlx.metallib` into `~/.local/bin` and runs `h3 doctor` (showing chip memory, default preset, and free disk space). Optionally run `h3 download --fast` first to pre-fetch the ~43 GB fast bundle with an upfront free-disk check.

### 2. Run in One Line

**CLI (`--preset auto` picks `low-ram` on 16–24 GB Macs, `mac32` on 32 GB, and `mac36` on 36 GB+ automatically):**

```sh
# Fast draft 768p (4-step FlashGen LoRA + 640x384 -> 2x latent upscale, no high-res refine)
h3 generate --fast -p "A red fox trots through fresh snow at dawn, crunching footsteps" -o fox.mp4

# Sharp 768p with high-res refine (Grade-A 8-step Pika LoRA, auto shift 6.0, upscale_split 0.75)
h3 generate --hq --normalize-audio -p "A red fox trots through fresh snow at dawn, crunching footsteps" -o fox_hq.mp4

# Fastest 480p lossless 4-step generation
h3 generate --fast-480p -p "A red fox trots through fresh snow at dawn" -o fox_480p.mp4

# Optional: convert INT8 DiT / Ref2VA / FastH3 / Singularity / Video VAE to 4-bit SVDQuant on Metal GPU
# e.g. h3 (20.97 GB -> 13.48 GB in ~1m14s), letting all 50/50 DiT blocks stay resident on 36 GB Macs -> ~13.2 min at 768p
h3 quantize                  # same as: h3 quantize --model h3 (also supports ref2va, fasth3, singularity, vae)
h3 generate --fast --model h3-int4 -p "A red fox trots through fresh snow at dawn" -o fox_int4.mp4
```

**Or use the Web Studio (no flags to remember):**

```sh
h3 serve --lora flashgen-4step
# Open http://127.0.0.1:8188 (API docs at /docs, OpenAPI at /openapi.json)
```

The Web Studio includes live Apple Silicon telemetry (`GET /v1/info`: chip, active/peak MLX RAM, free disk), one-click **Draft 768p / Sharp 768p / Fast 480p / Standard** presets, **MLX Acceleration** toggles (`Fast VAE`, `Normalize audio`, `Spark Top-K`, `TeaCache`), un-gated Latent Upscale, and one-click **Draft Frame -> Use as First Frame / Animate 5s**.

---

## Measured Benchmarks (Apple M4 Max · 36 GiB · 5.17 s / 124 f @ 24 fps + 32 kHz audio)

All runs below were measured directly on **Apple M4 Max (36.00 GiB Unified Memory)** and include Qwen3-VL 32B text encoding, 4-step FlashGen sampling, Video VAE decode, Audio VAE decode, and H.264/AAC muxing:

| Resolution | Command / Config | Resident DiT | DiT + Upscaler | Video VAE | Total Time | Peak Footprint | Swaps |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `832×480` | `h3` INT8 · `--preset mac36` | `40/50` | `469.7 s` | `119.1 s` | **620.6 s (10.3 min)** | `22.38 GB` | `0` |
| `832×480` | `h3` INT8 · `--preset low-ram` | `0/50` (SSD stream) | `544.4 s` | `160.8 s` | **729.8 s (12.2 min)** | **5.02 GB** | `0` |
| `1280×768` (`640×384` ×2) | `h3` INT8 · `--preset low-ram` | `0/50` (SSD stream) | `451.5 s` (`14.5 s` up) | `483.0 s` | **957.4 s (16.0 min)** | **5.36 GB** | `0` |
| `1280×768` (`640×384` ×2) | `h3-int4` · `--preset mac36` | `50/50` | `360.6 s` (`64–69 s/it`*) | `390.5 s` | **790.8 s (13.2 min)** | `22.72 GB` | `0` |

*\*During the `h3-int4` run, `11.2 GB` of pre-existing host swap from other desktop apps was present before launch: steps 1, 2, and 4 ran at `64.2–85.2 s/it` (`64.2 s/it` and `69.2 s/it` uncontended), while step 3 spiked to `133.2 s/it` under host memory contention (`0` process swaps).*

### What Makes It Fast & Low-RAM on Mac
- **Pure MLX Neural Stages:** Text encoder (`Qwen3-VL 32B NVFP4 + Vision`), `DiT` (`INT8` & `SvdQ4`), `Fun ControlNet`, `3D Latent Upscaler`, `Video VAE` (Encoder + Decoder with native MLX `INT8+ConvRot` / `SvdQ4` weights, `--video-vae int8|int4`, and chunked `ffmpeg` streaming pipe), and `BigVGAN` Audio VAE all execute inside MLX's Metal allocator with zero duplicate Candle Metal weight buffers.
- **Direct BF16 Tensor-Core GEMMs & Two-Tier Prompt Cache:** On-the-fly BF16 dequantization hits **10.3–11.6 TFLOPS** on M4 Max (`cos = 0.999933`), paired with weight-side ConvRot Hadamard-256 (`(X H) W^T = X (W H)^T`), shape-compiled `qk_norm_rope` / SwiGLU / AdaLN / VAE kernels, automatic runtime LoRA caching on disk-streamed & 4-bit layers, and a lossless Qwen3-VL prompt embedding cache (16-entry BF16 RAM LRU + atomic `<models_dir>/.prompt_cache/*.safetensors`; disable with `--no-prompt-cache` or `H3_NO_PROMPT_CACHE=1`).
- **Zero-Python Offline Quantizer (`h3 quantize --model <h3|ref2va|fasth3|singularity|vae>`):** Randomized SVD on Metal GPU (`33.8×` faster than exact CPU SVD in `parity bench-synth`) + 4-bit MLX quantization converts `minimax_h3_fl2va_pruned_int8_convrot.safetensors` (`20.97 GB`) -> `minimax_h3_fl2va_int4_svdquant.safetensors` (`13.48 GB`) in **1m14s** while keeping sensitive first/last blocks, AdaLN, heads, and CNN endpoints un-quantized. Supports `--model vae` for 4-bit Video VAE, `--model fasth3-int4`, and automatic `h3-int4` reference fallback to `ref2va_int4`/`ref2va_int8`.
- **Opt-In Speedups & Audio Gain (lossless default):** `--hq` (Sharp 768p: `pika-8step` with auto `shift_video = 6.0` and `upscale_split = 0.75` high-res refine), `--fast-vae` (reduces minimum Video VAE spatial tile overlap from 64 px to 32 px — 12 -> 8 tiles at 480p, 28 -> 24 tiles at 768p — while keeping full 7-token temporal RoPE windows), `--normalize-audio` (safely boosts quiet tracks up to `-1 dB` peak without clipping, ignoring silence), `--spark-topk 32` (**3.48×** faster attention on `[1, 16, 14430, 128]` in `parity bench-synth`), `--teacache 0.08`, `--upscale-split 1.0`, `--image-only`, and `--image-first`.

---

## Pros, Cons & Honest Limitations

### Strengths
- **Verified low peak memory footprint:** Measured `5.02 GB` (`480p`) and `5.36 GB` (`768p`) peak footprint with `0` swaps on M4 Max (`--preset low-ram`), compared against `22.38–22.72 GB` when holding `40–50/50` DiT blocks resident.
- **Zero Python runtime for inference:** Single Rust binary (`h3`) compiles cleanly on Apple Silicon (`macOS` + `ffmpeg` + `xcode-select`) with automatic preset selection (`--preset auto`), short LoRA aliases, and OpenAI-compatible HTTP server (`h3 serve`).
- **Offline `h3 quantize` works locally:** Shrinks the pruned INT8 DiT checkpoint from `20.97 GB` to `13.48 GB` in `1m14s` on Metal without downloading a second 13.5 GB checkpoint.
- **ComfyUI parity verified in unit tests:** 100 MLX library tests (101 with `--features mlx,serve`) compare MLX layers against upstream ComfyUI reference dumps (`cos >= 0.99997` on INT8 DiT blocks, `0.999998` on Video/Audio VAEs).

### Tradeoffs & Current Limitations
- **Generation is still minutes, not real-time:** Even with 4-step FlashGen + `h3-int4` (`--fast`), a 5.17 s 768p clip with audio takes **13.2 minutes** (`620.6 s` / `10.3 min` for 480p INT8; `957.4 s` / `16.0 min` for 768p INT8 low-ram). Video VAE decode alone takes `390–483 s` at `1280×768`.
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
# Observed on M4 Max: 101 passed; 0 failed; 1 ignored (inpaint::tests::matches_comfyui)

# 2. Synthetic MLX kernels, memory curves, SVD, SvdQ4 & Spark attention benchmarks
cargo build --release --bin parity --no-default-features --features mlx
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
[3] Int8 GEMM [14430x5376] @ [5376x5376]^T: qmm_f32 93.28 ms (8.94 TFLOPS) | dequant_bf16_mm 71.93 ms (11.60 TFLOPS, cos=0.999933)
[3] Int8 GEMM [14430x5376] @ [14336x5376]^T: qmm_f32 284.19 ms (7.83 TFLOPS) | dequant_bf16_mm 215.15 ms (10.34 TFLOPS, cos=0.999933)
[4] Attention [1, 16, 14430, 128]: Dense 187.37 ms vs Spark(b64, topk=32) 53.92 ms (3.48x)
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
```

<details>
<summary>Model variants & 10Eros notes</summary>

Check available variants with `h3 models`: `h3`, `h3-int4` (`local (run h3 quantize)` until built), `h3-image`, `fasth3`, `fasth3-int4`, `singularity`. `10eros-learned`, `10eros`, and `10eros-hybrid` remain selectable with `--model`. TenStrip's MLP patch LoRAs download on selection in the web UI. Frame counts snap up to `17k+5` at `24 fps`; canvas sizes snap to multiples of `32`; noise matches ComfyUI's `RandomNoise` (`torch` mt19937).

</details>

---

## HTTP Server & Web Studio

![the h3 web UI](docs/ui.png)

```sh
h3 serve --addr 127.0.0.1:8188 --lora flashgen-4step
curl -o out.mp4 -H 'content-type: application/json' localhost:8188/v1/generate \
  -d '{"prompt": "A red fox trots through snow", "seconds": 5, "seed": 3}'
```

`POST /v1/generate` accepts `prompt` (required), `width`, `height`, `megapixels`, `aspect`, `seconds` or `length`, `steps`, `seed`, `sampler`, `shift_video`, `shift_audio`, `image` / `last_image` (base64 or `data:` URLs), `fit`, `guides`, `source` / `source_mute` / `mask` / `mask_audio`, `controlnet` / `control_video` / `control_strength` / `control_start` / `control_end`, `ref_images` / `ref_videos` / `ref_audios`, `ref_video_mute`, `ref_image_size`, `lora` / `lora_strength` or `loras: [{"name", "strength"}]` (aliases supported), `upscale`, `upscale_split` (in `(0, 1]`; `1.0` skips high-res DiT refine), `image_only`, `fast_vae`, `normalize_audio`, `no_prompt_cache`, `teacache`, `spark_topk`, and `crf`. `GET /` serves the embedded Web UI, `GET /openapi.json` & `/docs` expose OpenAPI docs, `GET /v1/info` and `/v1/status` report Apple Silicon hardware/RAM telemetry and live step progress.

---

## Memory Presets & Knobs

Choose a preset with `--preset` (MLX defaults to `auto`, CUDA to `gb24`), load a TOML file with `--config configs/x.toml`, or run `h3 presets`.

| preset | target | DiT blocks on GPU | TE layers on GPU | non-resident weights | notes |
|---|---|---|---|---|---|
| `auto` (MLX default) | Apple Silicon | `mac36` (`>=34 GB`), `mac32` (`>=30 GB`), else `low-ram` | `0` (disk stream) | disk (mmap) | scales DiT resident blocks dynamically using `vm_stat` host available RAM to prevent swap/compressor thrash |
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
- `H3_SPARK_TOPK=<K>`, `H3_SPARK_BLOCK_SIZE=<B>`: default `0` (dense) / `64`
- `H3_LORA_RUNTIME=1`: keep even resident GPU blocks unmerged (`Held::File` and 4-bit layers keep runtime LoRA automatically)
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
- **Validation**: `cargo test --locked --no-default-features --features mlx,serve --lib` runs **101 MLX + parity + HTTP unit tests** (plus 100 without `serve`; verified against upstream ComfyUI reference dumps: dequant, text encoder cos `0.99998`, DiT blocks cos `>= 0.99997`, Video VAE decode cos `0.999998`, Audio VAE decode cos `0.999998`).

*Note: the older `MiniMax-H3-FL2VA-Acc-8Step_comfy` LoRA targets adaLN at a width absent in the pruned checkpoint (skipped as in ComfyUI).*
