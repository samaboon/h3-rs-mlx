//! MLX GPU operations. Candle/MLX interoperability currently materializes an activation at
//! each boundary. Both allocators use unified memory, but these boundaries are not zero-copy.
use anyhow::{Context, Result};
use candle_core::{DType, Device, Tensor};
use mlx_rs::ops::indexing::IndexOp;
use mlx_rs::{Array, Dtype};

pub fn init() -> Result<()> {
    static INIT: std::sync::OnceLock<Result<(), String>> = std::sync::OnceLock::new();
    INIT.get_or_init(|| {
        (|| -> Result<()> {
            // Release archives carry the Metal library beside the executable. Homebrew installs
            // it in share/h3-rs. Configure this before MLX initializes the Metal device.
            if let Ok(exe) = std::env::current_exe() {
                if let Some(dir) = exe.parent() {
                    for path in [
                        dir.join("mlx.metallib"),
                        dir.join("../share/h3-rs/mlx.metallib"),
                    ] {
                        if path.is_file() {
                            mlx_rs::metal::set_metallib_path(path.to_string_lossy())?;
                            break;
                        }
                    }
                }
            }
            mlx_rs::Device::set_default(&mlx_rs::Device::new(mlx_rs::DeviceType::Gpu, 0));
            let total = physical_memory()?;
            let limit = match std::env::var("H3_UNIFIED_MEMORY_GB") {
                Ok(v) => {
                    let gb: f64 = v
                        .parse()
                        .context("H3_UNIFIED_MEMORY_GB must be a positive number")?;
                    anyhow::ensure!(
                        gb.is_finite() && gb > 0.0 && gb * (1u64 << 30) as f64 <= total as f64,
                        "H3_UNIFIED_MEMORY_GB must fit physical unified memory"
                    );
                    (gb * (1u64 << 30) as f64) as usize
                }
                Err(_) => total / 5 * 4,
            };
            mlx_rs::memory::set_memory_limit(limit)?;
            mlx_rs::memory::set_cache_limit((limit / 16).min(512 << 20))?;
            Ok(())
        })()
        .map_err(|e| format!("{e:#}"))
    })
    .as_ref()
    .map_err(|e| anyhow::anyhow!(e.clone()))?;
    Ok(())
}

/// Adjust the MLX Metal buffer cache limit in MiB (used by low-RAM streaming presets).
pub fn set_cache_limit_mb(mb: usize) -> Result<()> {
    init()?;
    mlx_rs::memory::set_cache_limit(mb << 20)?;
    Ok(())
}

#[cfg(test)]
pub(crate) fn test_mem_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

pub fn physical_memory() -> Result<usize> {
    let output = std::process::Command::new("/usr/sbin/sysctl")
        .args(["-n", "hw.memsize"])
        .output()?;
    anyhow::ensure!(
        output.status.success(),
        "could not query unified memory size"
    );
    Ok(std::str::from_utf8(&output.stdout)?.trim().parse()?)
}

/// Parse `/usr/bin/vm_stat` output and return `(free + inactive + speculative)` bytes.
pub fn parse_vm_stat_available_bytes(vm_stat_output: &str) -> Option<usize> {
    let mut page_size: usize = 0;
    let mut pages: usize = 0;
    let mut matched = false;
    for line in vm_stat_output.lines() {
        if page_size == 0 {
            if let Some(rest) = line.split("page size of ").nth(1) {
                if let Some(num) = rest.split_whitespace().next() {
                    page_size = num.parse().ok()?;
                }
            }
        }
        if line.starts_with("Pages free:")
            || line.starts_with("Pages inactive:")
            || line.starts_with("Pages speculative:")
        {
            if let Some((_, val)) = line.split_once(':') {
                if let Ok(n) = val.trim().trim_end_matches('.').parse::<usize>() {
                    pages = pages.saturating_add(n);
                    matched = true;
                }
            }
        }
    }
    (page_size > 0 && matched).then(|| pages.saturating_mul(page_size))
}

/// Best-effort query of macOS host-available RAM (`free + inactive + speculative` via `vm_stat`).
pub fn system_available_memory() -> Option<usize> {
    let output = std::process::Command::new("/usr/bin/vm_stat").output().ok()?;
    if !output.status.success() {
        return None;
    }
    parse_vm_stat_available_bytes(std::str::from_utf8(&output.stdout).ok()?)
}

/// Parse `/usr/sbin/sysctl -n vm.swapusage` output and return the `used` swap size in bytes.
/// Example input: `"total = 10240.00M  used = 9824.06M  free = 415.94M  (encrypted)"`.
pub fn parse_swap_used_bytes(sysctl_output: &str) -> Option<usize> {
    let after_used = sysctl_output.split("used =").nth(1)?.trim_start();
    let token = after_used.split_whitespace().next()?;
    let (num_s, mult) = match token.as_bytes().last().copied()? {
        b'K' | b'k' => (&token[..token.len() - 1], 1024.0f64),
        b'M' | b'm' => (&token[..token.len() - 1], (1u64 << 20) as f64),
        b'G' | b'g' => (&token[..token.len() - 1], (1u64 << 30) as f64),
        b'T' | b't' => (&token[..token.len() - 1], (1u64 << 40) as f64),
        b'B' | b'b' => (&token[..token.len() - 1], 1.0f64),
        _ => (token, 1.0f64),
    };
    let val: f64 = num_s.parse().ok()?;
    (val.is_finite() && val >= 0.0).then(|| (val * mult) as usize)
}

/// Best-effort query of macOS host swap usage in bytes via `sysctl -n vm.swapusage`.
pub fn system_swap_used_bytes() -> Option<usize> {
    let output = std::process::Command::new("/usr/sbin/sysctl")
        .args(["-n", "vm.swapusage"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    parse_swap_used_bytes(std::str::from_utf8(&output.stdout).ok()?)
}

pub fn wired_limit_mb() -> Option<u64> {
    let output = std::process::Command::new("/usr/sbin/sysctl")
        .args(["-n", "iogpu.wired_limit_mb"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    std::str::from_utf8(&output.stdout).ok()?.trim().parse().ok()
}

pub fn chip_brand() -> Option<String> {
    let output = std::process::Command::new("/usr/sbin/sysctl")
        .args(["-n", "machdep.cpu.brand_string"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let s = std::str::from_utf8(&output.stdout).ok()?.trim().to_string();
    (!s.is_empty()).then_some(s)
}

/// True on Apple M1 / M2 chips that lack native hardware BF16 `simdgroup_matrix` units.
/// Used to auto-enable the Splash-inspired FP16 `0x6400` fused Metal quantized GEMMs unless overridden.
pub fn is_older_apple_silicon() -> bool {
    chip_brand().is_some_and(|b| b.contains("Apple M1") || b.contains("Apple M2"))
}

pub struct AppleMemoryStats {
    pub physical: usize,
    pub limit: usize,
    pub active: usize,
    pub peak: usize,
    pub cache: usize,
}

pub fn memory_stats() -> Result<AppleMemoryStats> {
    init()?;
    Ok(AppleMemoryStats {
        physical: physical_memory()?,
        limit: mlx_rs::memory::memory_limit()?,
        active: mlx_rs::memory::active_memory()?,
        peak: mlx_rs::memory::peak_memory()?,
        cache: mlx_rs::memory::cache_memory()?,
    })
}

pub fn memory_info() -> Result<(usize, usize)> {
    init()?;
    let total = mlx_rs::memory::memory_limit()?;
    let mut used = mlx_rs::memory::active_memory()?;
    // Candle allocations share the same physical pool; count them in automatic placement.
    if let Device::Metal(d) = Device::new_metal(0)? {
        used = used.max(d.device().current_allocated_size());
    }
    Ok((total.saturating_sub(used), total))
}

pub(crate) fn from_tensor(t: &Tensor) -> Result<Array> {
    init()?;
    let t = t.to_device(&Device::Cpu)?.contiguous()?.flatten_all()?;
    let a = match t.dtype() {
        DType::F16 => Array::from_slice(&t.to_vec1::<half::f16>()?, &[t.elem_count() as i32]),
        DType::BF16 => Array::from_slice(&t.to_vec1::<half::bf16>()?, &[t.elem_count() as i32]),
        DType::U32 => Array::from_slice(&t.to_vec1::<u32>()?, &[t.elem_count() as i32]),
        DType::I64 => Array::from_slice(&t.to_vec1::<i64>()?, &[t.elem_count() as i32]),
        _ => Array::from_slice(
            &t.to_dtype(DType::F32)?.to_vec1::<f32>()?,
            &[t.elem_count() as i32],
        ),
    };
    Ok(a)
}

pub(crate) fn array(t: &Tensor) -> Result<Array> {
    let shape: Vec<i32> = t.dims().iter().map(|&v| v as i32).collect();
    Ok(from_tensor(t)?.reshape(&shape)?)
}

pub(crate) fn tensor(a: &Array, dev: &Device, dtype: DType) -> Result<Tensor> {
    let shape: Vec<usize> = a.shape().iter().map(|&v| v as usize).collect();
    if a.size() == 0 {
        return Ok(Tensor::zeros(shape.as_slice(), dtype, dev)?);
    }
    match dtype {
        DType::F16 => {
            let a = a.as_dtype(Dtype::Float16)?.contiguous()?.reshape(&[-1])?;
            Ok(Tensor::from_slice(
                a.try_as_slice::<half::f16>()?,
                shape.as_slice(),
                dev,
            )?)
        }
        DType::BF16 => {
            let a = a.as_dtype(Dtype::Bfloat16)?.contiguous()?.reshape(&[-1])?;
            Ok(Tensor::from_slice(
                a.try_as_slice::<half::bf16>()?,
                shape.as_slice(),
                dev,
            )?)
        }
        _ => {
            let a = a.as_dtype(Dtype::Float32)?.contiguous()?.reshape(&[-1])?;
            Ok(Tensor::from_slice(a.try_as_slice::<f32>()?, shape.as_slice(), dev)?.to_dtype(dtype)?)
        }
    }
}

/// CPU-side XOR-128 packed int8 weights ready for zero-stall GPU upload on the main thread.
pub struct PackedInt8Cpu {
    pub packed: Vec<u32>,
    pub scales: Vec<f32>,
    pub n: usize,
    pub k: usize,
}

/// Lossless signed int8 -> MLX affine uint32 packing. No re-quantization or dense weight copy.
pub struct Int8Weight {
    n: usize,
    k: usize,
    pub(crate) group_size: usize,
    q: Array,
    scale: Array,
    bias: Array,
}

#[inline]
fn pack_xor128_chunk(src: &[u8], dst: &mut [std::mem::MaybeUninit<u32>]) {
    debug_assert_eq!(src.len(), dst.len() * 4);
    let mut src_chunks = src.chunks_exact(8);
    let mut dst_chunks = dst.chunks_exact_mut(2);
    for (s, d) in src_chunks.by_ref().zip(dst_chunks.by_ref()) {
        let arr: [u8; 8] = s.try_into().unwrap();
        #[cfg(target_endian = "little")]
        let x = u64::from_ne_bytes(arr) ^ 0x8080_8080_8080_8080u64;
        #[cfg(not(target_endian = "little"))]
        let x = u64::from_le_bytes(arr) ^ 0x8080_8080_8080_8080u64;
        d[0].write((x & 0xffff_ffff) as u32);
        d[1].write((x >> 32) as u32);
    }
    let rem_s = src_chunks.remainder();
    let rem_d = dst_chunks.into_remainder();
    if rem_s.len() >= 4 && !rem_d.is_empty() {
        rem_d[0].write(u32::from_le_bytes([
            rem_s[0] ^ 128,
            rem_s[1] ^ 128,
            rem_s[2] ^ 128,
            rem_s[3] ^ 128,
        ]));
    }
}

impl Int8Weight {
    fn pack_u32_xor128(bytes: &[u8], n: usize, k: usize, scales_len: usize) -> Result<Vec<u32>> {
        anyhow::ensure!(
            k % 64 == 0,
            "MLX int8 GEMM requires an input width divisible by 64"
        );
        anyhow::ensure!(
            bytes.len() == n * k,
            "int8 weight byte length {} does not match {n}x{k}",
            bytes.len()
        );
        anyhow::ensure!(
            scales_len == 1 || scales_len == n,
            "int8 scale must be scalar or per-row"
        );
        let total_words = bytes.len() / 4;
        let mut packed: Vec<u32> = Vec::with_capacity(total_words);
        let spare = &mut packed.spare_capacity_mut()[..total_words];
        if bytes.len() >= (1 << 20) {
            let threads = std::thread::available_parallelism()
                .map(|p| p.get())
                .unwrap_or(1)
                .clamp(1, 8);
            let words_per = total_words.div_ceil(threads).next_multiple_of(2).max(2);
            std::thread::scope(|scope| {
                for (src, dst) in bytes.chunks(words_per * 4).zip(spare.chunks_mut(words_per)) {
                    scope.spawn(move || pack_xor128_chunk(src, dst));
                }
            });
        } else {
            pack_xor128_chunk(bytes, spare);
        }
        // Safety: `pack_xor128_chunk` initializes every `MaybeUninit<u32>` in `0..total_words`.
        unsafe {
            packed.set_len(total_words);
        }
        Ok(packed)
    }

    /// Pack raw signed int8 bytes (`[n, k]` row-major) on CPU without touching Metal/MLX.
    pub fn pack_cpu(bytes: &[u8], n: usize, k: usize, scales: Vec<f32>) -> Result<PackedInt8Cpu> {
        let packed = Self::pack_u32_xor128(bytes, n, k, scales.len())?;
        Ok(PackedInt8Cpu {
            packed,
            scales,
            n,
            k,
        })
    }

    fn from_packed_parts(packed: Vec<u32>, scales: &[f32], n: usize, k: usize) -> Result<Self> {
        init()?;
        let group_size = if k % 128 == 0 { 128 } else { 64 };
        let groups = k / group_size;
        let q = Array::from_slice(&packed, &[n as i32, (k / 4) as i32]);
        drop(packed);
        let base = if scales.len() == 1 {
            Array::from_slice(scales, &[1, 1])
        } else {
            Array::from_slice(scales, &[n as i32, 1])
        };
        let scale = mlx_rs::ops::broadcast_to(&base, &[n as i32, groups as i32])?.contiguous()?;
        let bias = scale.multiply(Array::from(-128.0f32))?;
        mlx_rs::transforms::eval([&q, &scale, &bias])?;
        Ok(Self {
            n,
            k,
            group_size,
            q,
            scale,
            bias,
        })
    }

    /// Upload CPU-packed int8 bytes into MLX arrays, expanding per-row scales on GPU via `broadcast_to`.
    pub fn from_packed_cpu(p: PackedInt8Cpu) -> Result<Self> {
        Self::from_packed_parts(p.packed, &p.scales, p.n, p.k)
    }

    /// Pack raw signed int8 bytes (`[n, k]` row-major) and f32 scales (`[1]` or `[n]`) directly into MLX arrays
    /// without creating an intermediate GPU weight tensor.
    pub fn from_raw_bytes(bytes: &[u8], n: usize, k: usize, scales: &[f32]) -> Result<Self> {
        let packed = Self::pack_u32_xor128(bytes, n, k, scales.len())?;
        Self::from_packed_parts(packed, scales, n, k)
    }

    pub fn new(w: &Tensor, scale: &Tensor) -> Result<Self> {
        let (n, k) = w.dims2()?;
        let bytes = w.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<u8>()?;
        let scales = scale
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        Self::from_raw_bytes(&bytes, n, k, &scales)
    }

    pub fn byte_len(&self) -> usize {
        self.n * self.k + 2 * self.n * (self.k / self.group_size) * 4
    }

    /// Row slice `[r0, r0 + n)` of this quantized weight without re-packing.
    pub fn slice_rows(&self, r0: usize, n: usize) -> Result<Self> {
        anyhow::ensure!(r0 + n <= self.n, "row slice {r0}..{} out of bounds ({})", r0 + n, self.n);
        let range = (r0 as i32)..((r0 + n) as i32);
        let q = self.q.index((range.clone(), ..)).contiguous()?;
        let scale = self.scale.index((range.clone(), ..)).contiguous()?;
        let bias = self.bias.index((range, ..)).contiguous()?;
        mlx_rs::transforms::eval([&q, &scale, &bias])?;
        Ok(Self {
            n,
            k: self.k,
            group_size: self.group_size,
            q,
            scale,
            bias,
        })
    }

    pub fn unpack_raw_bytes(&self) -> Result<Vec<u8>> {
        let flat = self.q.contiguous()?.reshape(&[-1])?;
        flat.eval()?;
        let words = flat.try_as_slice::<u32>()?;
        let mut bytes = Vec::with_capacity(self.n * self.k);
        for &w in words {
            let b = w.to_le_bytes();
            bytes.extend_from_slice(&[b[0] ^ 128, b[1] ^ 128, b[2] ^ 128, b[3] ^ 128]);
        }
        Ok(bytes)
    }

    /// Quantized GEMM on an MLX `Array` using Splash-inspired fused Metal W8A16 `simdgroup_matrix`
    /// kernel (zero dense `[N, K]` dequant allocation).
    pub fn forward_metal_fused(&self, x: &Array) -> Result<Array> {
        crate::metal_kernels::fused_w8a16_gemm(x, &self.q, &self.scale, &self.bias, self.group_size)
    }

    /// Quantized GEMM on an MLX `Array`, returning the un-cast result (typically `Float32` because
    /// `scale` and `bias` are `Float32`) so callers can apply `f32` bias before casting back.
    pub fn forward_array_raw(&self, x: &Array) -> Result<Array> {
        Ok(mlx_rs::ops::quantized_matmul(
            x,
            &self.q,
            &self.scale,
            &self.bias,
            true,
            self.group_size as i32,
            8,
        )?)
    }

    /// Dequantize packed 8-bit weights into dense `[n, k]` `Array` of the requested dtype (`Bfloat16`, `Float16`, or `Float32`).
    pub fn dequant_array(&self, dtype: Dtype) -> Result<Array> {
        if dtype == Dtype::Bfloat16 {
            let sc = self.scale.as_dtype(Dtype::Bfloat16)?;
            let bi = self.bias.as_dtype(Dtype::Bfloat16)?;
            return Ok(mlx_rs::ops::dequantize(
                &self.q,
                &sc,
                &bi,
                self.group_size as i32,
                8,
            )?);
        }
        let w = mlx_rs::ops::dequantize(
            &self.q,
            &self.scale,
            &self.bias,
            self.group_size as i32,
            8,
        )?;
        if w.dtype() != dtype {
            Ok(w.as_dtype(dtype)?)
        } else {
            Ok(w)
        }
    }

    pub fn forward_array(&self, x: &Array) -> Result<Array> {
        let dt = x.dtype();
        let y = self.forward_array_raw(x)?;
        if y.dtype() != dt {
            Ok(y.as_dtype(dt)?)
        } else {
            Ok(y)
        }
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let y = self.forward_array_raw(&array(x)?)?;
        tensor(&y, x.device(), x.dtype())
    }
}

/// Candidate Int8 GEMM timings and accuracy for `[m, k] @ [n, k]^T` on Apple Silicon.
pub struct Int8GemmBenchRow {
    pub name: &'static str,
    pub ms: f64,
    pub tflops: f64,
    pub cos: f64,
    pub rel_err: f64,
}

/// Benchmark the 4 Int8 GEMM paths on `[m, k] @ [n, k]^T` (warmup + timed iterations).
pub fn benchmark_int8_gemm_candidates(m: usize, n: usize, k: usize) -> Result<Vec<Int8GemmBenchRow>> {
    init()?;
    let bytes: Vec<u8> = (0..n * k).map(|i| (((i * 37 + 11) % 241) as i16 - 120) as i8 as u8).collect();
    let scales: Vec<f32> = (0..n).map(|i| 0.015 + ((i % 19) as f32) * 0.002).collect();
    let w = Int8Weight::from_raw_bytes(&bytes, n, k, &scales)?;
    let x_vec: Vec<half::bf16> = (0..m * k)
        .map(|i| half::bf16::from_f32((((i % 97) as f32) - 48.0) * 0.03))
        .collect();
    let x = Array::from_slice(&x_vec, &[m as i32, k as i32]);
    x.eval()?;

    let ref_f32 = w.forward_array_raw(&x)?;
    let ref_f32_flat = ref_f32.contiguous()?.reshape(&[-1])?;
    ref_f32_flat.eval()?;
    let ref_slice = ref_f32_flat.try_as_slice::<f32>()?.to_vec();

    let scale_bf16 = w.scale.as_dtype(Dtype::Bfloat16)?;
    let bias_bf16 = w.bias.as_dtype(Dtype::Bfloat16)?;
    mlx_rs::transforms::eval([&scale_bf16, &bias_bf16])?;

    fn measure_gemm<F>(
        name: &'static str,
        flops: f64,
        ref_slice: &[f32],
        mut run: F,
    ) -> Result<Int8GemmBenchRow>
    where
        F: FnMut() -> Result<Array>,
    {
        let warm = run()?;
        warm.eval()?;
        let iters = 5usize;
        let t0 = std::time::Instant::now();
        let mut last = warm;
        for _ in 0..iters {
            last = run()?;
            last.eval()?;
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
        let tflops = flops / (ms * 1e9);
        let got_f32 = last.as_dtype(Dtype::Float32)?.contiguous()?.reshape(&[-1])?;
        got_f32.eval()?;
        let got_slice = got_f32.try_as_slice::<f32>()?;
        let (mut dot, mut ng, mut nw, mut diff, mut ref_abs) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for (&g, &r) in got_slice.iter().zip(ref_slice.iter()) {
            let (gf, rf) = (g as f64, r as f64);
            dot += gf * rf;
            ng += gf * gf;
            nw += rf * rf;
            diff += (gf - rf).abs();
            ref_abs += rf.abs();
        }
        Ok(Int8GemmBenchRow {
            name,
            ms,
            tflops,
            cos: dot / (ng.sqrt() * nw.sqrt()).max(1e-12),
            rel_err: diff / ref_abs.max(1e-12),
        })
    }

    let flops = 2.0 * (m as f64) * (n as f64) * (k as f64);
    let r1 = measure_gemm("qmm_f32", flops, &ref_slice, || {
        Ok(w.forward_array_raw(&x)?.as_dtype(Dtype::Bfloat16)?)
    })?;
    let r2 = measure_gemm("qmm_bf16", flops, &ref_slice, || {
        Ok(mlx_rs::ops::quantized_matmul(
            &x,
            &w.q,
            &scale_bf16,
            &bias_bf16,
            true,
            w.group_size as i32,
            8,
        )?)
    })?;
    let r3 = measure_gemm("dequant_bf16_mm", flops, &ref_slice, || {
        let wt = w.dequant_array(Dtype::Bfloat16)?.transpose_axes(&[1, 0])?;
        Ok(x.matmul(&wt)?)
    })?;
    let r4 = measure_gemm("dequant_f16_mm", flops, &ref_slice, || {
        let wt = w.dequant_array(Dtype::Float16)?.transpose_axes(&[1, 0])?;
        let x16 = x.as_dtype(Dtype::Float16)?;
        Ok(x16.matmul(&wt)?.as_dtype(Dtype::Bfloat16)?)
    })?;
    let wt_bf16 = w.dequant_array(Dtype::Bfloat16)?.transpose_axes(&[1, 0])?;
    wt_bf16.eval()?;
    let r5 = measure_gemm("pure_bf16_mm", flops, &ref_slice, || Ok(x.matmul(&wt_bf16)?))?;
    let wt_f16 = w.dequant_array(Dtype::Float16)?.transpose_axes(&[1, 0])?;
    let x16 = x.as_dtype(Dtype::Float16)?;
    mlx_rs::transforms::eval([&wt_f16, &x16])?;
    let r6 = measure_gemm("pure_f16_mm", flops, &ref_slice, || {
        Ok(x16.matmul(&wt_f16)?.as_dtype(Dtype::Bfloat16)?)
    })?;
    let mut rows = vec![r1, r2, r3, r4, r5, r6];
    if crate::metal_kernels::custom_metal_enabled() && k.is_multiple_of(32) && k.is_multiple_of(w.group_size) {
        let r7 = measure_gemm("metal_w8a16_f16", flops, &ref_slice, || {
            Ok(w.forward_metal_fused(&x16)?.as_dtype(Dtype::Bfloat16)?)
        })?;
        rows.push(r7);
    }
    Ok(rows)
}

/// Benchmark SvdQ4 GEMM paths on `[m, k] @ [n, k]^T` (with rank-`r` BF16 branch).
pub fn benchmark_svdq4_gemm_candidates(
    m: usize,
    n: usize,
    k: usize,
    group_size: usize,
    rank: usize,
) -> Result<Vec<Int8GemmBenchRow>> {
    init()?;
    let words: Vec<u32> = (0..n * (k / 8))
        .map(|i| {
            let mut w = 0u32;
            for b in 0..8u32 {
                w |= ((i as u32 * 5 + b * 3 + 1) & 0xF) << (b * 4);
            }
            w
        })
        .collect();
    let q = Array::from_slice(&words, &[n as i32, (k / 8) as i32]);
    let ng = k / group_size;
    let sc_v: Vec<f32> = (0..n * ng).map(|i| 0.01 + (i % 13) as f32 * 0.002).collect();
    let bi_v: Vec<f32> = (0..n * ng).map(|i| -0.05 + (i % 7) as f32 * 0.01).collect();
    let sc = Array::from_slice(&sc_v, &[n as i32, ng as i32]);
    let bi = Array::from_slice(&bi_v, &[n as i32, ng as i32]);
    let down_v: Vec<half::bf16> = (0..rank * k)
        .map(|i| half::bf16::from_f32((((i % 73) as f32) - 36.0) * 0.003))
        .collect();
    let up_v: Vec<half::bf16> = (0..n * rank)
        .map(|i| half::bf16::from_f32((((i % 61) as f32) - 30.0) * 0.003))
        .collect();
    let down = Array::from_slice(&down_v, &[rank as i32, k as i32]);
    let up = Array::from_slice(&up_v, &[n as i32, rank as i32]);
    let w = SvdQ4Weight::from_mlx_arrays(q, sc, bi, group_size, Some(down), Some(up))?;

    let x_vec: Vec<half::bf16> = (0..m * k)
        .map(|i| half::bf16::from_f32((((i % 97) as f32) - 48.0) * 0.03))
        .collect();
    let x = Array::from_slice(&x_vec, &[m as i32, k as i32]);
    let x16 = x.as_dtype(Dtype::Float16)?;
    mlx_rs::transforms::eval([&x, &x16])?;

    let ref_f32 = w.forward_array_raw(&x)?.contiguous()?.reshape(&[-1])?;
    ref_f32.eval()?;
    let ref_slice = ref_f32.try_as_slice::<f32>()?.to_vec();

    fn measure<F>(
        name: &'static str,
        flops: f64,
        ref_slice: &[f32],
        mut run: F,
    ) -> Result<Int8GemmBenchRow>
    where
        F: FnMut() -> Result<Array>,
    {
        let warm = run()?;
        warm.eval()?;
        let iters = 5usize;
        let t0 = std::time::Instant::now();
        let mut last = warm;
        for _ in 0..iters {
            last = run()?;
            last.eval()?;
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
        let tflops = flops / (ms * 1e9);
        let got = last.as_dtype(Dtype::Float32)?.contiguous()?.reshape(&[-1])?;
        got.eval()?;
        let gs = got.try_as_slice::<f32>()?;
        let (mut dot, mut ng, mut nw, mut diff, mut ref_abs) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for (&g, &r) in gs.iter().zip(ref_slice.iter()) {
            let (gf, rf) = (g as f64, r as f64);
            dot += gf * rf;
            ng += gf * gf;
            nw += rf * rf;
            diff += (gf - rf).abs();
            ref_abs += rf.abs();
        }
        Ok(Int8GemmBenchRow {
            name,
            ms,
            tflops,
            cos: dot / (ng.sqrt() * nw.sqrt()).max(1e-12),
            rel_err: diff / ref_abs.max(1e-12),
        })
    }

    let flops = 2.0 * (m as f64) * (n as f64) * (k as f64);
    let mut rows = vec![
        measure("qmm_f32_svd", flops, &ref_slice, || {
            Ok(w.forward_array_raw(&x)?.as_dtype(Dtype::Bfloat16)?)
        })?,
        measure("deq_full_bf16", flops, &ref_slice, || {
            let wt = w.dequant_array(Dtype::Bfloat16)?.transpose_axes(&[1, 0])?;
            Ok(x.matmul(&wt)?)
        })?,
        measure("deq_q4_plus_svd", flops, &ref_slice, || {
            let wt = w.dequant_q4_only(Dtype::Bfloat16)?.transpose_axes(&[1, 0])?;
            let mut y = x.matmul(&wt)?;
            if let Some(r) = w.forward_svd_branch(&x, Dtype::Bfloat16)? {
                y = y.add(&r)?;
            }
            Ok(y)
        })?,
    ];
    if crate::metal_kernels::custom_metal_enabled() && k.is_multiple_of(32) && k.is_multiple_of(group_size) {
        rows.push(measure("metal_w4a16_f16", flops, &ref_slice, || {
            Ok(w.forward_metal_fused(&x16)?.as_dtype(Dtype::Bfloat16)?)
        })?);
    }
    Ok(rows)
}

const NVFP4_E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

fn fp8_e4m3(v: u8) -> f32 {
    let e = (v >> 3) & 15;
    let m = v & 7;
    let x = if e == 0 {
        (m as f32 / 8.0) * 2f32.powi(-6)
    } else if e == 15 && m == 7 {
        f32::NAN
    } else {
        (1.0 + m as f32 / 8.0) * 2f32.powi(e as i32 - 7)
    };
    if v & 128 != 0 {
        -x
    } else {
        x
    }
}

fn fp8_e4m3_lut() -> &'static [f32; 256] {
    static LUT: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
    LUT.get_or_init(|| std::array::from_fn(|i| fp8_e4m3(i as u8)))
}

pub(crate) fn gpu_nvfp4_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("H3_GPU_NVFP4").map(|v| v != "0").unwrap_or(true))
}

thread_local! {
    static E2M1_PAIR_LUT: std::cell::OnceCell<Array> = const { std::cell::OnceCell::new() };
}

fn e2m1_pair_lut() -> Result<Array> {
    E2M1_PAIR_LUT.with(|cell| {
        if let Some(arr) = cell.get() {
            return Ok(arr.clone());
        }
        let mut lut = [0.0f32; 512];
        for b in 0..256usize {
            lut[b * 2] = NVFP4_E2M1_LUT[b >> 4];
            lut[b * 2 + 1] = NVFP4_E2M1_LUT[b & 15];
        }
        let arr = Array::from_slice(&lut, &[256, 2]);
        arr.eval()?;
        let _ = cell.set(arr.clone());
        Ok(arr)
    })
}

pub(crate) fn unswizzle_nvfp4_scales(
    bs_bytes: &[u8],
    global: f32,
    n: usize,
    nblocks: usize,
) -> Result<Vec<f32>> {
    if n == 0 || nblocks == 0 {
        return Ok(Vec::new());
    }
    let scale_lut: [f32; 256] = {
        let lut = fp8_e4m3_lut();
        std::array::from_fn(|i| lut[i] * global)
    };
    let ncb = nblocks.div_ceil(4);
    let mut scales = vec![0.0f32; n * nblocks];
    let fill_rows = |r0: usize, out_chunk: &mut [f32]| -> Result<()> {
        for (dr, out_row) in out_chunk.chunks_exact_mut(nblocks).enumerate() {
            let r = r0 + dr;
            let row_base = (r / 128 * ncb) * 512 + (r % 32) * 16 + (r % 128 / 32) * 4;
            let mut b = 0usize;
            let mut dst_chunks = out_row.chunks_exact_mut(4);
            for (g, dst4) in dst_chunks.by_ref().enumerate() {
                let off = row_base + g * 512;
                let s4 = bs_bytes
                    .get(off..off + 4)
                    .context("truncated NVFP4 scale table")?;
                dst4[0] = scale_lut[s4[0] as usize];
                dst4[1] = scale_lut[s4[1] as usize];
                dst4[2] = scale_lut[s4[2] as usize];
                dst4[3] = scale_lut[s4[3] as usize];
                b += 4;
            }
            for dst in dst_chunks.into_remainder() {
                let off = row_base + (b / 4) * 512 + (b % 4);
                let sb = *bs_bytes
                    .get(off)
                    .context("truncated NVFP4 scale table")?;
                *dst = scale_lut[sb as usize];
                b += 1;
            }
        }
        Ok(())
    };
    let threads = if n * nblocks >= 65_536 {
        std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
            .clamp(1, 8)
            .min(n)
    } else {
        1
    };
    if threads <= 1 {
        fill_rows(0, &mut scales)?;
    } else {
        let rows_per = n.div_ceil(threads);
        let chunk_elems = rows_per * nblocks;
        std::thread::scope(|scope| -> Result<()> {
            let mut handles = Vec::with_capacity(threads);
            for (t_idx, out_chunk) in scales.chunks_mut(chunk_elems).enumerate() {
                let r0 = t_idx * rows_per;
                handles.push(scope.spawn(move || fill_rows(r0, out_chunk)));
            }
            for h in handles {
                h.join()
                    .map_err(|_| anyhow::anyhow!("NVFP4 scale unswizzle thread panicked"))??;
            }
            Ok(())
        })?;
    }
    Ok(scales)
}

/// Dequantize packed NVFP4 nibbles and unswizzled block-16 scales directly on Metal GPU.
pub(crate) fn nvfp4_dequant_to_mlx_from_parts(
    q_bytes: &[u8],
    scales: &[f32],
    n: usize,
    kp: usize,
    out_dt: Dtype,
) -> Result<Array> {
    init()?;
    let k = 2 * kp;
    anyhow::ensure!(
        q_bytes.len() >= n * kp,
        "NVFP4 weight buffer {} < expected {}x{}",
        q_bytes.len(),
        n,
        kp
    );
    anyhow::ensure!(
        k % 16 == 0,
        "NVFP4 GPU dequant requires k={k} divisible by 16"
    );
    if n == 0 || k == 0 {
        let arr = Array::from_slice::<f32>(&[], &[n as i32, k as i32]);
        let arr = if out_dt != Dtype::Float32 {
            arr.as_dtype(out_dt)?
        } else {
            arr
        };
        arr.eval()?;
        return Ok(arr);
    }
    let nblocks = k / 16;
    anyhow::ensure!(
        scales.len() >= n * nblocks,
        "NVFP4 scale buffer {} < expected {}x{}",
        scales.len(),
        n,
        nblocks
    );
    let lut = e2m1_pair_lut()?;
    let q_arr = Array::from_slice(&q_bytes[..n * kp], &[n as i32, kp as i32]);
    let vals = lut
        .take_axis(&q_arr, 0)?
        .reshape(&[n as i32, nblocks as i32, 16])?;
    let s_arr = Array::from_slice(&scales[..n * nblocks], &[n as i32, nblocks as i32, 1]);
    let deq = vals.multiply(&s_arr)?.reshape(&[n as i32, k as i32])?;
    let deq = if out_dt != Dtype::Float32 {
        deq.as_dtype(out_dt)?
    } else {
        deq
    };
    deq.eval()?;
    Ok(deq)
}

fn nvfp4_dequant_to_mlx_gpu(
    q_bytes: &[u8],
    bs_bytes: &[u8],
    global: f32,
    n: usize,
    kp: usize,
    out_dt: Dtype,
) -> Result<Array> {
    let k = 2 * kp;
    anyhow::ensure!(
        q_bytes.len() >= n * kp,
        "NVFP4 weight buffer {} < expected {}x{}",
        q_bytes.len(),
        n,
        kp
    );
    if n == 0 || k == 0 {
        return nvfp4_dequant_to_mlx_from_parts(q_bytes, &[], n, kp, out_dt);
    }
    let nblocks = k / 16;
    let scales = unswizzle_nvfp4_scales(bs_bytes, global, n, nblocks)?;
    nvfp4_dequant_to_mlx_from_parts(q_bytes, &scales, n, kp, out_dt)
}

fn nvfp4_dequant_to_mlx_cpu(
    q_bytes: &[u8],
    bs_bytes: &[u8],
    global: f32,
    n: usize,
    kp: usize,
    out_dt: Dtype,
) -> Result<Array> {
    let k = 2 * kp;
    if out_dt == Dtype::Bfloat16 {
        let bytes = crate::kernels::dequant_nvfp4_slices_bf16_bytes(q_bytes, bs_bytes, global, n, kp)?;
        let arr = array_from_safetensors_bytes(&bytes, "BF16", &[n, k])?;
        arr.eval()?;
        Ok(arr)
    } else {
        let vals = crate::kernels::dequant_nvfp4_slices_f32(q_bytes, bs_bytes, global, n, kp)?;
        let arr = Array::from_slice(&vals, &[n as i32, k as i32]);
        let arr = if out_dt != Dtype::Float32 {
            arr.as_dtype(out_dt)?
        } else {
            arr
        };
        arr.eval()?;
        Ok(arr)
    }
}

/// Dequantize swizzled NVFP4 (`e2m1` + `fp8 e4m3` block-16 scales + global scalar) directly into an MLX Array.
pub fn nvfp4_dequant_to_mlx(
    q_bytes: &[u8],
    bs_bytes: &[u8],
    global: f32,
    n: usize,
    kp: usize,
    out_dt: Dtype,
) -> Result<Array> {
    init()?;
    let k = 2 * kp;
    if gpu_nvfp4_enabled() && k % 16 == 0 {
        return nvfp4_dequant_to_mlx_gpu(q_bytes, bs_bytes, global, n, kp, out_dt);
    }
    nvfp4_dequant_to_mlx_cpu(q_bytes, bs_bytes, global, n, kp, out_dt)
}

#[cfg(target_endian = "little")]
fn bytes_to_vec_le<T>(bytes: &[u8], expected_elems: usize, _from_le: fn(&[u8]) -> T) -> Vec<T> {
    debug_assert_eq!(bytes.len(), expected_elems * std::mem::size_of::<T>());
    let mut v: Vec<T> = Vec::with_capacity(expected_elems);
    if !bytes.is_empty() {
        // Safety: `v` has capacity for `expected_elems` elements (`bytes.len()` bytes),
        // `bytes` and `v` are disjoint, and byte-wise copy works for any alignment of `bytes`.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), v.as_mut_ptr() as *mut u8, bytes.len());
            v.set_len(expected_elems);
        }
    }
    v
}

#[cfg(not(target_endian = "little"))]
fn bytes_to_vec_le<T>(bytes: &[u8], expected_elems: usize, from_le: fn(&[u8]) -> T) -> Vec<T> {
    let elem_size = std::mem::size_of::<T>();
    debug_assert_eq!(bytes.len(), expected_elems * elem_size);
    bytes.chunks_exact(elem_size).map(from_le).collect()
}

/// Convert raw little-endian safetensors bytes directly into an MLX `Array` without Candle intermediate.
pub fn array_i8_from_bytes(bytes: &[u8], shape: &[usize]) -> Result<Array> {
    init()?;
    let shape_i32: Vec<i32> = shape.iter().map(|&d| d as i32).collect();
    let expected_elems: usize = shape.iter().product();
    anyhow::ensure!(expected_elems == bytes.len(), "I8 byte length mismatch");
    // Safety: `u8` and `i8` have identical 1-byte size and alignment.
    let s = unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const i8, bytes.len()) };
    let arr = Array::from_slice(s, &shape_i32);
    arr.eval()?;
    Ok(arr)
}

pub fn array_from_safetensors_bytes(bytes: &[u8], dtype: &str, shape: &[usize]) -> Result<Array> {
    init()?;
    let shape_i32: Vec<i32> = shape.iter().map(|&d| d as i32).collect();
    let expected_elems: usize = shape.iter().product();
    let arr = match dtype {
        "I8" => {
            anyhow::ensure!(expected_elems == bytes.len(), "I8 byte length mismatch");
            // Safety: `u8` and `i8` have identical 1-byte size and alignment.
            let s =
                unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const i8, bytes.len()) };
            Array::from_slice(s, &shape_i32)
        }
        "U8" => {
            anyhow::ensure!(expected_elems == bytes.len(), "U8 byte length mismatch");
            Array::from_slice(bytes, &shape_i32)
        }
        "U32" => {
            anyhow::ensure!(
                expected_elems.checked_mul(4) == Some(bytes.len()),
                "U32 byte length mismatch"
            );
            let v = bytes_to_vec_le::<u32>(bytes, expected_elems, |b| {
                u32::from_le_bytes([b[0], b[1], b[2], b[3]])
            });
            Array::from_slice(&v, &shape_i32)
        }
        "F32" => {
            anyhow::ensure!(
                expected_elems.checked_mul(4) == Some(bytes.len()),
                "F32 byte length mismatch"
            );
            let v = bytes_to_vec_le::<f32>(bytes, expected_elems, |b| {
                f32::from_le_bytes([b[0], b[1], b[2], b[3]])
            });
            Array::from_slice(&v, &shape_i32)
        }
        "F16" => {
            anyhow::ensure!(
                expected_elems.checked_mul(2) == Some(bytes.len()),
                "F16 byte length mismatch"
            );
            let v = bytes_to_vec_le::<half::f16>(bytes, expected_elems, |b| {
                half::f16::from_le_bytes([b[0], b[1]])
            });
            Array::from_slice(&v, &shape_i32)
        }
        "BF16" => {
            anyhow::ensure!(
                expected_elems.checked_mul(2) == Some(bytes.len()),
                "BF16 byte length mismatch"
            );
            let v = bytes_to_vec_le::<half::bf16>(bytes, expected_elems, |b| {
                half::bf16::from_le_bytes([b[0], b[1]])
            });
            Array::from_slice(&v, &shape_i32)
        }
        other => anyhow::bail!("unsupported MLX safetensors dtype {other}"),
    };
    arr.eval()?;
    Ok(arr)
}

/// CPU-side raw tensors for background SSD streaming of 4-bit SVDQuant weights (`Send`).
pub struct PackedSvdQ4Cpu {
    pub q_bytes: Vec<u8>,
    pub q_shape: Vec<usize>,
    pub scales_bytes: Vec<u8>,
    pub scales_dtype: String,
    pub scales_shape: Vec<usize>,
    pub biases_bytes: Vec<u8>,
    pub biases_dtype: String,
    pub biases_shape: Vec<usize>,
    pub svd_down: Option<(Vec<u8>, String, Vec<usize>)>,
    pub svd_up: Option<(Vec<u8>, String, Vec<usize>)>,
    pub group_size: usize,
}

/// 4-bit MLX affine quantized weight + optional rank-R BF16 SVD outlier branch (`(x @ A^T) @ B^T`).
pub struct SvdQ4Weight {
    n: usize,
    k: usize,
    pub(crate) group_size: usize,
    q: Array,
    scales: Array,
    biases: Array,
    /// Pre-transposed rank-R BF16 outlier branch: `(down_t [k, r], up_t [r, n])`.
    svd: Option<(Array, Array)>,
}

impl SvdQ4Weight {
    pub fn from_packed_cpu(p: PackedSvdQ4Cpu) -> Result<Self> {
        let q = array_from_safetensors_bytes(&p.q_bytes, "U32", &p.q_shape)?;
        let scales = array_from_safetensors_bytes(&p.scales_bytes, &p.scales_dtype, &p.scales_shape)?;
        let biases = array_from_safetensors_bytes(&p.biases_bytes, &p.biases_dtype, &p.biases_shape)?;
        let svd_down = p
            .svd_down
            .map(|(b, dt, sh)| array_from_safetensors_bytes(&b, &dt, &sh))
            .transpose()?;
        let svd_up = p
            .svd_up
            .map(|(b, dt, sh)| array_from_safetensors_bytes(&b, &dt, &sh))
            .transpose()?;
        Self::from_mlx_arrays(q, scales, biases, p.group_size, svd_down, svd_up)
    }

    pub fn from_mlx_arrays(
        q: Array,
        scales: Array,
        biases: Array,
        group_size: usize,
        svd_down: Option<Array>,
        svd_up: Option<Array>,
    ) -> Result<Self> {
        init()?;
        anyhow::ensure!(q.dtype() == Dtype::Uint32, "SvdQ4 q must be uint32");
        anyhow::ensure!(q.ndim() == 2, "SvdQ4 q must be 2D");
        let n = q.shape()[0] as usize;
        let k = (q.shape()[1] as usize) * 8;
        anyhow::ensure!(
            matches!(group_size, 32 | 64 | 128 | 256),
            "unsupported SvdQ4 group_size {group_size}"
        );
        anyhow::ensure!(k % group_size == 0, "SvdQ4 width {k} not divisible by group_size {group_size}");

        let (scales, biases, group_size) = if group_size == 256 {
            let g256 = (k / 256) as i32;
            let g128 = (k / 128) as i32;
            let expand = |a: Array| -> Result<Array> {
                let s = a.shape();
                anyhow::ensure!(
                    s == [n as i32, g256],
                    "SvdQ4 group_size=256 expected [{n}, {g256}], got {s:?}"
                );
                Ok(
                    mlx_rs::ops::broadcast_to(&a.expand_dims(-1)?, &[n as i32, g256, 2])?
                        .reshape(&[n as i32, g128])?
                        .contiguous()?,
                )
            };
            (expand(scales)?, expand(biases)?, 128)
        } else {
            (scales.contiguous()?, biases.contiguous()?, group_size)
        };

        let expected = [n as i32, (k / group_size) as i32];
        anyhow::ensure!(
            scales.shape() == expected,
            "SvdQ4 scales shape {:?} != expected {:?}",
            scales.shape(),
            expected
        );
        anyhow::ensure!(
            biases.shape() == expected,
            "SvdQ4 biases shape {:?} != expected {:?}",
            biases.shape(),
            expected
        );

        let q = q.contiguous()?;
        mlx_rs::transforms::eval([&q, &scales, &biases])?;

        let svd = match (svd_down, svd_up) {
            (Some(down), Some(up)) => {
                anyhow::ensure!(down.ndim() == 2 && up.ndim() == 2, "SVD factors must be 2D");
                let r = down.shape()[0] as usize;
                anyhow::ensure!(
                    down.shape() == [r as i32, k as i32],
                    "SVD down shape {:?} != [{r}, {k}]",
                    down.shape()
                );
                anyhow::ensure!(
                    up.shape() == [n as i32, r as i32],
                    "SVD up shape {:?} != [{n}, {r}]",
                    up.shape()
                );
                let down_t = down
                    .as_dtype(Dtype::Bfloat16)?
                    .transpose_axes(&[1, 0])?
                    .contiguous()?;
                let up_t = up
                    .as_dtype(Dtype::Bfloat16)?
                    .transpose_axes(&[1, 0])?
                    .contiguous()?;
                mlx_rs::transforms::eval([&down_t, &up_t])?;
                Some((down_t, up_t))
            }
            (None, None) => None,
            _ => anyhow::bail!("SvdQ4 requires both svd_down and svd_up when either is present"),
        };

        Ok(Self {
            n,
            k,
            group_size,
            q,
            scales,
            biases,
            svd,
        })
    }

    pub fn quantize_dense_with_svd(
        w_f32: &Array,
        group_size: usize,
        svd_down: Option<Array>,
        svd_up: Option<Array>,
    ) -> Result<Self> {
        init()?;
        let (q, scales, biases) = mlx_rs::ops::quantize(w_f32, group_size as i32, 4)?;
        Self::from_mlx_arrays(q, scales, biases, group_size, svd_down, svd_up)
    }

    pub fn byte_len(&self) -> usize {
        let base = self.q.nbytes() + self.scales.nbytes() + self.biases.nbytes();
        let svd = self
            .svd
            .as_ref()
            .map(|(d, u)| d.nbytes() + u.nbytes())
            .unwrap_or(0);
        base + svd
    }

    pub fn slice_rows(&self, r0: usize, n: usize) -> Result<Self> {
        anyhow::ensure!(
            r0 + n <= self.n,
            "SvdQ4 row slice {r0}..{} out of bounds ({})",
            r0 + n,
            self.n
        );
        let range = (r0 as i32)..((r0 + n) as i32);
        let q = self.q.index((range.clone(), ..)).contiguous()?;
        let scales = self.scales.index((range.clone(), ..)).contiguous()?;
        let biases = self.biases.index((range.clone(), ..)).contiguous()?;
        mlx_rs::transforms::eval([&q, &scales, &biases])?;
        let svd = match &self.svd {
            Some((down_t, up_t)) => {
                let up_slice = up_t.index((.., range)).contiguous()?;
                up_slice.eval()?;
                Some((down_t.clone(), up_slice))
            }
            None => None,
        };
        Ok(Self {
            n,
            k: self.k,
            group_size: self.group_size,
            q,
            scales,
            biases,
            svd,
        })
    }

    /// Dequantize ONLY the packed 4-bit base weight into `[n, k]` without materializing dense `up @ down`.
    pub fn dequant_q4_only(&self, dt: Dtype) -> Result<Array> {
        if dt == Dtype::Bfloat16 {
            let sc = if self.scales.dtype() != Dtype::Bfloat16 {
                self.scales.as_dtype(Dtype::Bfloat16)?
            } else {
                self.scales.clone()
            };
            let bi = if self.biases.dtype() != Dtype::Bfloat16 {
                self.biases.as_dtype(Dtype::Bfloat16)?
            } else {
                self.biases.clone()
            };
            Ok(mlx_rs::ops::dequantize(
                &self.q,
                &sc,
                &bi,
                self.group_size as i32,
                4,
            )?)
        } else {
            let w = mlx_rs::ops::dequantize(
                &self.q,
                &self.scales,
                &self.biases,
                self.group_size as i32,
                4,
            )?;
            if w.dtype() != dt {
                Ok(w.as_dtype(dt)?)
            } else {
                Ok(w)
            }
        }
    }

    /// Evaluate the rank-`r` SVD residual branch `(x @ down_t) @ up_t` without forming `[n, k]`.
    pub fn forward_svd_branch(&self, x: &Array, out_dt: Dtype) -> Result<Option<Array>> {
        let Some((down_t, up_t)) = &self.svd else {
            return Ok(None);
        };
        let x_svd = if x.dtype() != down_t.dtype() {
            x.as_dtype(down_t.dtype())?
        } else {
            x.clone()
        };
        let r = x_svd.matmul(down_t)?.matmul(up_t)?;
        let r = if r.dtype() != out_dt {
            r.as_dtype(out_dt)?
        } else {
            r
        };
        Ok(Some(r))
    }

    /// Splash-inspired fused Metal W4A16 GEMM + rank-`r` SVD residual branch.
    pub fn forward_metal_fused(&self, x: &Array) -> Result<Array> {
        let dt = x.dtype();
        let mut y = crate::metal_kernels::fused_w4a16_gemm(
            x,
            &self.q,
            &self.scales,
            &self.biases,
            self.group_size,
        )?;
        if let Some(r) = self.forward_svd_branch(x, dt)? {
            y = y.add(&r)?;
        }
        Ok(y)
    }

    pub fn dequant_array(&self, dt: Dtype) -> Result<Array> {
        let mut w = self.dequant_q4_only(dt)?;
        if let Some((down_t, up_t)) = &self.svd {
            let up = up_t.transpose_axes(&[1, 0])?;
            let up = if up.dtype() != dt { up.as_dtype(dt)? } else { up };
            let down = down_t.transpose_axes(&[1, 0])?;
            let down = if down.dtype() != dt { down.as_dtype(dt)? } else { down };
            w = w.add(&up.matmul(&down)?)?;
        }
        Ok(w)
    }

    pub fn forward_array_raw(&self, x: &Array) -> Result<Array> {
        let mut y = mlx_rs::ops::quantized_matmul(
            x,
            &self.q,
            &self.scales,
            &self.biases,
            true,
            self.group_size as i32,
            4,
        )?;
        if let Some((down_t, up_t)) = &self.svd {
            let x_svd = if x.dtype() != down_t.dtype() {
                x.as_dtype(down_t.dtype())?
            } else {
                x.clone()
            };
            let r = x_svd.matmul(down_t)?.matmul(up_t)?;
            let r = if r.dtype() != y.dtype() {
                r.as_dtype(y.dtype())?
            } else {
                r
            };
            y = y.add(&r)?;
        }
        Ok(y)
    }

    pub fn forward_array(&self, x: &Array) -> Result<Array> {
        let dt = x.dtype();
        let y = self.forward_array_raw(x)?;
        if y.dtype() != dt {
            Ok(y.as_dtype(dt)?)
        } else {
            Ok(y)
        }
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let y = self.forward_array_raw(&array(x)?)?;
        tensor(&y, x.device(), x.dtype())
    }
}

/// Exported micro-benchmark helper for Dense vs Coarse-Group Spark SDPA on Apple Silicon.
pub fn benchmark_spark_sdpa(heads: usize, seq: usize, head_dim: usize, block_size: usize, topk: usize) -> Result<(f64, f64)> {
    init()?;
    let n = heads * seq * head_dim;
    let make = |seed: usize| -> Result<Array> {
        let v: Vec<half::bf16> = (0..n)
            .map(|i| half::bf16::from_f32((((i * 17 + seed) % 97) as f32 - 48.0) * 0.03))
            .collect();
        let a = Array::from_slice(&v, &[1, heads as i32, seq as i32, head_dim as i32]);
        a.eval()?;
        Ok(a)
    };
    let (q, k, v) = (make(1)?, make(2)?, make(3)?);
    let scale = 1.0 / (head_dim as f32).sqrt();

    let w_d = mlx_rs::fast::scaled_dot_product_attention(&q, &k, &v, scale, None, None)?;
    w_d.eval()?;
    let t0 = std::time::Instant::now();
    for _ in 0..3 {
        let o = mlx_rs::fast::scaled_dot_product_attention(&q, &k, &v, scale, None, None)?;
        o.eval()?;
    }
    let dense_ms = t0.elapsed().as_secs_f64() * 1000.0 / 3.0;

    let w_s = crate::mlx_dit::attend_spark_mlx(&q, &k, &v, head_dim, block_size, topk, 64)?;
    w_s.eval()?;
    let t1 = std::time::Instant::now();
    for _ in 0..3 {
        let o = crate::mlx_dit::attend_spark_mlx(&q, &k, &v, head_dim, block_size, topk, 64)?;
        o.eval()?;
    }
    let spark_ms = t1.elapsed().as_secs_f64() * 1000.0 / 3.0;
    Ok((dense_ms, spark_ms))
}

pub fn attention(q: &Tensor, k: &Tensor, v: &Tensor, causal: bool) -> Result<Tensor> {
    let qa = array(q)?.transpose_axes(&[0, 2, 1, 3])?;
    let ka = array(k)?.transpose_axes(&[0, 2, 1, 3])?;
    let va = array(v)?.transpose_axes(&[0, 2, 1, 3])?;
    let mask = causal.then_some(mlx_rs::fast::ScaledDotProductAttentionMask::Causal);
    let y = mlx_rs::fast::scaled_dot_product_attention(
        &qa,
        &ka,
        &va,
        1.0 / (q.dim(3)? as f32).sqrt(),
        mask,
        None,
    )?;
    tensor(&y.transpose_axes(&[0, 2, 1, 3])?, q.device(), q.dtype())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mlx_int8_preserves_signed_weights_and_row_scales() -> Result<()> {
        let dev = crate::backend::new_device(0)?;
        let bytes: Vec<u8> = (0..128).map(|i| (i as i8).wrapping_mul(3) as u8).collect();
        let w = Tensor::from_vec(bytes, (2, 64), &dev)?;
        let scales = Tensor::from_slice(&[0.125f32, 0.25], (2, 1), &dev)?;
        let input: Vec<f32> = (0..192).map(|i| (i as f32 * 0.13).sin()).collect();
        let x = Tensor::from_vec(input, (3, 64), &dev)?;
        let got = Int8Weight::new(&w, &scales)?
            .forward(&x)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let reference = x
            .matmul(&crate::kernels::dequant_i8(&w, &scales, DType::F32)?.t()?)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        for (a, b) in got.iter().zip(reference) {
            assert!((a - b).abs() < 1e-3, "{a} != {b}");
        }
        Ok(())
    }

    #[test]
    fn mlx_attention_matches_chunked_gqa_with_causal_mask() -> Result<()> {
        let dev = crate::backend::new_device(0)?;
        let q = Tensor::from_vec(
            (0..4 * 2 * 64)
                .map(|i| (i as f32 * 0.07).sin())
                .collect::<Vec<_>>(),
            (1, 4, 2, 64),
            &dev,
        )?;
        let k = Tensor::from_vec(
            (0..4 * 64)
                .map(|i| (i as f32 * 0.05).cos())
                .collect::<Vec<_>>(),
            (1, 4, 1, 64),
            &dev,
        )?;
        let v = (&k * 0.7)?;
        let got = attention(&q, &k, &v, true)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let reference = crate::ops::attention_fallback(&q, &k, &v, 0.125, true)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        for (a, b) in got.iter().zip(reference) {
            assert!((a - b).abs() < 1e-4, "{a} != {b}");
        }
        Ok(())
    }

    #[test]
    fn mlx_tensor_roundtrip_f16_and_bf16() -> Result<()> {
        let dev = crate::backend::new_device(0)?;
        let vals: Vec<f32> = (0..24).map(|i| (i as f32 - 12.0) * 0.25).collect();
        for dt in [DType::F16, DType::BF16] {
            let orig = Tensor::from_vec(vals.clone(), (2, 3, 4), &dev)?.to_dtype(dt)?;
            let arr = array(&orig)?;
            let back = tensor(&arr, &dev, dt)?;
            assert_eq!(back.dtype(), dt);
            assert_eq!(back.dims(), &[2, 3, 4]);
            let a = orig.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            let b = back.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            assert_eq!(a, b);
        }
        Ok(())
    }

    #[test]
    fn mlx_int8_from_raw_bytes_matches_reference() -> Result<()> {
        let dev = crate::backend::new_device(0)?;
        let bytes: Vec<u8> = (0..128).map(|i| (i as i8).wrapping_mul(3) as u8).collect();
        let scales = vec![0.125f32, 0.25];
        let w = Tensor::from_vec(bytes.clone(), (2, 64), &dev)?;
        let scales_t = Tensor::from_slice(&scales, (2, 1), &dev)?;
        let input: Vec<f32> = (0..192).map(|i| (i as f32 * 0.13).sin()).collect();
        let x = Tensor::from_vec(input, (3, 64), &dev)?;
        let got = Int8Weight::from_raw_bytes(&bytes, 2, 64, &scales)?
            .forward(&x)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let reference = x
            .matmul(&crate::kernels::dequant_i8(&w, &scales_t, DType::F32)?.t()?)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        for (a, b) in got.iter().zip(reference) {
            assert!((a - b).abs() < 1e-3, "{a} != {b}");
        }
        Ok(())
    }

    #[test]
    fn mlx_int8_unpack_raw_bytes_roundtrips() -> Result<()> {
        let bytes: Vec<u8> = (0..128).map(|i| (i as i8).wrapping_mul(5) as u8).collect();
        let scales = vec![0.125f32, 0.25];
        let w = Int8Weight::from_raw_bytes(&bytes, 2, 64, &scales)?;
        assert_eq!(w.byte_len(), 128 + 2 * 2 * 4);
        assert_eq!(w.unpack_raw_bytes()?, bytes);
        Ok(())
    }

    #[test]
    fn mlx_int8_forward_array_preserves_bf16_dtype_and_accuracy() -> Result<()> {
        let dev = crate::backend::new_device(0)?;
        let bytes: Vec<u8> = (0..256).map(|i| ((i as i32 * 17) as i8) as u8).collect();
        let scales = vec![0.125f32, 0.25, 0.0625, 0.5];
        let w_mlx = Int8Weight::from_raw_bytes(&bytes, 4, 64, &scales)?;
        let w_t = Tensor::from_vec(bytes, (4, 64), &dev)?;
        let s_t = Tensor::from_slice(&scales, (4, 1), &dev)?;

        let input: Vec<f32> = (0..192).map(|i| (i as f32 * 0.13).sin()).collect();
        let x_bf16 = Tensor::from_vec(input, (3, 64), &dev)?.to_dtype(DType::BF16)?;
        let x_arr = array(&x_bf16)?;
        assert_eq!(x_arr.dtype(), Dtype::Bfloat16);

        let y_arr = w_mlx.forward_array(&x_arr)?;
        assert_eq!(y_arr.dtype(), Dtype::Bfloat16);
        let got = tensor(&y_arr, &dev, DType::BF16)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let reference = x_bf16
            .to_dtype(DType::F32)?
            .matmul(&crate::kernels::dequant_i8(&w_t, &s_t, DType::F32)?.t()?)?
            .flatten_all()?
            .to_vec1::<f32>()?;

        let (mut dot, mut ng, mut nw) = (0.0f64, 0.0f64, 0.0f64);
        for (a, b) in got.iter().zip(reference.iter()) {
            let (af, bf) = (*a as f64, *b as f64);
            dot += af * bf;
            ng += af * af;
            nw += bf * bf;
        }
        let cos = dot / (ng.sqrt() * nw.sqrt()).max(1e-12);
        assert!(cos >= 0.99999, "bf16 forward_array cos {cos} < 0.99999");
        Ok(())
    }

    #[test]
    fn mlx_array_preserves_u32_dtype() -> Result<()> {
        let dev = crate::backend::new_device(0)?;
        let t = Tensor::from_slice(&[0u32, 2, 1], 3, &dev)?;
        let arr = array(&t)?;
        assert_eq!(arr.dtype(), Dtype::Uint32);
        arr.eval()?;
        assert_eq!(arr.as_slice::<u32>(), &[0, 2, 1]);
        Ok(())
    }

    #[test]
    fn mlx_int8_group128_halves_scale_memory_and_matches_reference() -> Result<()> {
        let dev = crate::backend::new_device(0)?;
        for (k, exp_gs) in [(128usize, 128usize), (64usize, 64usize)] {
            let n = 4usize;
            let bytes: Vec<u8> = (0..n * k).map(|i| ((i * 11 + 3) as i8) as u8).collect();
            let scales = vec![0.125f32, 0.25, 0.0625, 0.5];
            let w_mlx = Int8Weight::from_raw_bytes(&bytes, n, k, &scales)?;
            assert_eq!(w_mlx.group_size, exp_gs);
            assert_eq!(w_mlx.byte_len(), n * k + 2 * n * (k / exp_gs) * 4);

            let w_t = Tensor::from_vec(bytes, (n, k), &dev)?;
            let s_t = Tensor::from_slice(&scales, (n, 1), &dev)?;
            let x_vec: Vec<f32> = (0..3 * k).map(|i| (i as f32 * 0.09).sin()).collect();
            let x = Tensor::from_vec(x_vec, (3, k), &dev)?;
            let got = w_mlx.forward(&x)?.flatten_all()?.to_vec1::<f32>()?;
            let reference = x
                .matmul(&crate::kernels::dequant_i8(&w_t, &s_t, DType::F32)?.t()?)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            for (a, b) in got.iter().zip(reference) {
                assert!((a - b).abs() < 1e-3, "k={k}: {a} != {b}");
            }
        }
        Ok(())
    }

    #[test]
    fn mlx_int8_slice_rows_matches_full_forward() -> Result<()> {
        let dev = crate::backend::new_device(0)?;
        let (n, k) = (6usize, 128usize);
        let bytes: Vec<u8> = (0..n * k).map(|i| ((i * 7 + 5) as i8) as u8).collect();
        let scales: Vec<f32> = (0..n).map(|r| 0.05 * (1.0 + r as f32 * 0.25)).collect();
        let w_full = Int8Weight::from_raw_bytes(&bytes, n, k, &scales)?;
        let w_slice = w_full.slice_rows(2, 3)?;

        let x_vec: Vec<f32> = (0..4 * k).map(|i| (i as f32 * 0.11).cos()).collect();
        let x = Tensor::from_vec(x_vec, (4, k), &dev)?.to_dtype(DType::BF16)?;
        let y_full = w_full
            .forward(&x)?
            .narrow(1, 2, 3)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let y_slice = w_slice
            .forward(&x)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert_eq!(y_full, y_slice);
        Ok(())
    }

    #[test]
    fn mlx_svdq4_quantize_with_rank32_svd_matches_reference() -> Result<()> {
        let dev = crate::backend::new_device(0)?;
        let (n, k, r) = (64usize, 256usize, 32usize);

        // Construct a matrix with strong rank-32 outlier structure + smooth base.
        let mut down_f = vec![0f32; r * k];
        let mut up_f = vec![0f32; n * r];
        for i in 0..r * k {
            down_f[i] = ((i as f32 * 0.13).sin()) * 0.5;
        }
        for i in 0..n * r {
            up_f[i] = ((i as f32 * 0.17).cos()) * 0.5;
        }
        let down = Array::from_slice(&down_f, &[r as i32, k as i32]);
        let up = Array::from_slice(&up_f, &[n as i32, r as i32]);
        let outlier = up.matmul(&down)?;
        let base_v: Vec<f32> = (0..n * k).map(|i| (i as f32 * 0.07).sin() * 0.15).collect();
        let base = Array::from_slice(&base_v, &[n as i32, k as i32]);
        let w_target = base.add(&outlier)?;
        w_target.eval()?;

        let x_vec: Vec<f32> = (0..6 * k).map(|i| (i as f32 * 0.05).sin()).collect();
        let x_t = Tensor::from_vec(x_vec, (6, k), &dev)?.to_dtype(DType::BF16)?;
        let x_arr = array(&x_t)?;

        let cos_arrays = |a: &Array, b: &Array| -> Result<f64> {
            let af = a.as_dtype(Dtype::Float32)?.contiguous()?.reshape(&[-1])?;
            let bf = b.as_dtype(Dtype::Float32)?.contiguous()?.reshape(&[-1])?;
            mlx_rs::transforms::eval([&af, &bf])?;
            let xs = af.try_as_slice::<f32>()?;
            let ys = bf.try_as_slice::<f32>()?;
            let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
            for (&x, &y) in xs.iter().zip(ys.iter()) {
                let (xf, yf) = (x as f64, y as f64);
                dot += xf * yf;
                na += xf * xf;
                nb += yf * yf;
            }
            Ok(dot / (na.sqrt() * nb.sqrt()).max(1e-12))
        };

        for gs in [64usize, 128usize] {
            let svdq = SvdQ4Weight::quantize_dense_with_svd(
                &base,
                gs,
                Some(down.clone()),
                Some(up.clone()),
            )?;
            let y_arr = svdq.forward_array(&x_arr)?;
            assert_eq!(y_arr.dtype(), Dtype::Bfloat16);

            // Exact match against dequant_array
            let w_deq = svdq.dequant_array(Dtype::Bfloat16)?;
            let y_deq = x_arr.matmul(&w_deq.transpose_axes(&[1, 0])?)?;
            let c_deq = cos_arrays(&y_arr, &y_deq)?;
            assert!(c_deq >= 0.99999, "gs={gs} deq cos {c_deq}");

            // High fidelity against dense target (Phase 4 gate: cos >= 0.995)
            let y_target = x_arr
                .as_dtype(Dtype::Float32)?
                .matmul(&w_target.transpose_axes(&[1, 0])?)?;
            let c_target = cos_arrays(&y_arr, &y_target)?;
            assert!(c_target >= 0.995, "gs={gs} target cos {c_target}");

            // slice_rows parity
            let sub = svdq.slice_rows(16, 32)?;
            let y_sub = sub.forward_array(&x_arr)?;
            let c_sub = cos_arrays(&y_sub, &y_arr.index((.., 16..48)))?;
            assert!(c_sub >= 0.999999, "gs={gs} slice_rows cos {c_sub}");
        }

        // Verify group_size = 256 -> 128 expansion path
        let q256 = Array::from_slice(&vec![0x12345678u32; n * (k / 8)], &[n as i32, (k / 8) as i32]);
        let s256 = Array::from_slice(&vec![0.1f32; n * (k / 256)], &[n as i32, (k / 256) as i32]);
        let b256 = Array::from_slice(&vec![-0.8f32; n * (k / 256)], &[n as i32, (k / 256) as i32]);
        let w256 = SvdQ4Weight::from_mlx_arrays(q256, s256, b256, 256, Some(down), Some(up))?;
        assert_eq!(w256.group_size, 128);
        assert_eq!(w256.forward_array(&x_arr)?.shape(), &[6, n as i32]);

        Ok(())
    }

    #[test]
    fn nvfp4_mlx_matches_candle_dequant() -> Result<()> {
        let dev = crate::backend::new_device(0)?;
        let (n, kp) = (512usize, 64usize); // exercises >128 row tiles & parallel worker path (>= 65k elems)
        let k = 2 * kp;
        let q_bytes: Vec<u8> = (0..n * kp)
            .map(|i| (((i * 7 + 3) & 0x0f) << 4) as u8 | (((i * 11 + 5) & 0x0f) as u8))
            .collect();
        let ncb = (k / 16).div_ceil(4);
        let tiles_r = n.div_ceil(128);
        let mut bs_bytes = vec![0x38u8; tiles_r * ncb * 512];
        for (i, b) in bs_bytes.iter_mut().enumerate() {
            // valid positive e4m3 codes in [0x20..=0x48]
            *b = [0x28, 0x30, 0x38, 0x3c, 0x40, 0x44][i % 6];
        }
        let g = 0.375f32;
        let q_t = Tensor::from_vec(q_bytes.clone(), (n, kp), &dev)?;
        let bs_t = Tensor::from_vec(bs_bytes.clone(), bs_bytes.len(), &dev)?;
        let g_t = Tensor::new(&[g], &dev)?;

        let ref_f32 = crate::kernels::dequant_nvfp4(&q_t, &bs_t, &g_t, DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let mlx_f32 = nvfp4_dequant_to_mlx(&q_bytes, &bs_bytes, g, n, kp, Dtype::Float32)?;
        let got_f32 = tensor(&mlx_f32, &dev, DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let max_abs = ref_f32
            .iter()
            .zip(got_f32.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_abs < 1e-6, "NVFP4 F32 max_abs={max_abs}");

        let mlx_bf16 = nvfp4_dequant_to_mlx(&q_bytes, &bs_bytes, g, n, kp, Dtype::Bfloat16)?;
        assert_eq!(mlx_bf16.dtype(), Dtype::Bfloat16);
        let got_bf16 = tensor(&mlx_bf16, &dev, DType::BF16)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let (mut dot, mut ng, mut nr) = (0.0f64, 0.0f64, 0.0f64);
        for (&a, &b) in got_bf16.iter().zip(ref_f32.iter()) {
            let (af, bf) = (a as f64, b as f64);
            dot += af * bf;
            ng += af * af;
            nr += bf * bf;
        }
        let cos = dot / (ng.sqrt() * nr.sqrt()).max(1e-12);
        assert!(cos >= 0.99999, "NVFP4 BF16 cos={cos}");
        Ok(())
    }

    #[test]
    fn pack_cpu_matches_naive_xor128_small_and_large() -> Result<()> {
        let naive_pack = |bytes: &[u8]| -> Vec<u32> {
            bytes
                .chunks_exact(4)
                .map(|b| u32::from_le_bytes([b[0] ^ 128, b[1] ^ 128, b[2] ^ 128, b[3] ^ 128]))
                .collect()
        };

        // Small buffers
        for (n, k) in [(3usize, 64usize), (5usize, 128usize)] {
            let bytes: Vec<u8> = (0..n * k).map(|i| (i.wrapping_mul(37) ^ (i >> 3)) as u8).collect();
            let got = Int8Weight::pack_cpu(&bytes, n, k, vec![0.25])?;
            assert_eq!(got.packed, naive_pack(&bytes));
        }

        // Trailing 4-byte chunk when (bytes.len() / 4) % 2 == 1
        let odd_bytes: Vec<u8> = (0..12u8).map(|i| i.wrapping_mul(29).wrapping_add(7)).collect();
        let mut odd_out = Vec::<u32>::with_capacity(3);
        pack_xor128_chunk(&odd_bytes, &mut odd_out.spare_capacity_mut()[..3]);
        unsafe { odd_out.set_len(3) };
        assert_eq!(odd_out, naive_pack(&odd_bytes));

        // Large > 1 MiB buffer exercising parallel std::thread::scope path
        let (n, k) = (2049usize, 576usize); // 1,180,224 bytes >= 1 MiB
        let large: Vec<u8> = (0..n * k)
            .map(|i| (i.wrapping_mul(131) ^ (i >> 5)) as u8)
            .collect();
        assert!(large.len() >= (1 << 20));
        let got = Int8Weight::pack_cpu(&large, n, k, vec![0.5; n])?;
        assert_eq!(got.packed, naive_pack(&large));
        Ok(())
    }

    #[test]
    fn array_from_safetensors_bytes_aligned_and_unaligned() -> Result<()> {
        let check_unaligned = |raw: &[u8], dtype: &str, shape: &[usize]| -> Result<Array> {
            let aligned_arr = array_from_safetensors_bytes(raw, dtype, shape)?;
            let mut padded = Vec::with_capacity(raw.len() + 1);
            padded.push(0xA5);
            padded.extend_from_slice(raw);
            let unaligned = &padded[1..];
            assert_eq!((unaligned.as_ptr() as usize) % 2, 1);
            let unaligned_arr = array_from_safetensors_bytes(unaligned, dtype, shape)?;
            assert_eq!(aligned_arr.dtype(), unaligned_arr.dtype());
            assert_eq!(aligned_arr.shape(), unaligned_arr.shape());
            Ok(unaligned_arr)
        };

        let u32_vals = [0x1234_5678u32, 0xDEAD_BEEF, 0, u32::MAX, 42, 999_999];
        let u32_raw: Vec<u8> = u32_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let arr = check_unaligned(&u32_raw, "U32", &[2, 3])?;
        assert_eq!(arr.as_slice::<u32>(), &u32_vals);

        let f32_vals = [-3.5f32, 0.0, 1.25, 42.125, -0.0625, 1024.5];
        let f32_raw: Vec<u8> = f32_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let arr = check_unaligned(&f32_raw, "F32", &[3, 2])?;
        assert_eq!(arr.as_slice::<f32>(), &f32_vals);

        let f16_vals: Vec<half::f16> = f32_vals.iter().map(|&v| half::f16::from_f32(v)).collect();
        let f16_raw: Vec<u8> = f16_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let arr = check_unaligned(&f16_raw, "F16", &[2, 3])?;
        assert_eq!(arr.as_slice::<half::f16>(), f16_vals.as_slice());

        let bf16_vals: Vec<half::bf16> = f32_vals.iter().map(|&v| half::bf16::from_f32(v)).collect();
        let bf16_raw: Vec<u8> = bf16_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let arr = check_unaligned(&bf16_raw, "BF16", &[2, 3])?;
        assert_eq!(arr.as_slice::<half::bf16>(), bf16_vals.as_slice());

        Ok(())
    }

    #[test]
    fn gpu_nvfp4_dequant_matches_kernels_f32_and_bf16() -> Result<()> {
        let valid_fp8 = [0x20u8, 0x28, 0x30, 0x38, 0x3c, 0x40, 0x44, 0x48];
        for (n, kp) in [
            (5usize, 8usize),      // k=16 (nblocks=1)
            (131usize, 40usize),   // k=80 (nblocks=5, >128 rows, nblocks%4 != 0)
            (1024usize, 512usize), // k=1024 (nblocks=64, triggers parallel scale unswizzle >= 65536)
            (4usize, 4usize),      // k=8 (k%16 != 0 CPU fallback)
        ] {
            let k = 2 * kp;
            let q_bytes: Vec<u8> = (0..n * kp)
                .map(|i| (((i * 13 + 1) & 0x0f) << 4) as u8 | (((i * 5 + 9) & 0x0f) as u8))
                .collect();
            let ncb = k.div_ceil(16).div_ceil(4);
            let tiles_r = n.div_ceil(128);
            let bs_bytes: Vec<u8> = (0..tiles_r * ncb * 512)
                .map(|i| valid_fp8[(i * 3 + 1) % valid_fp8.len()])
                .collect();
            let g = 0.375f32;

            let ref_f32 = crate::kernels::dequant_nvfp4_slices_f32(&q_bytes, &bs_bytes, g, n, kp)?;
            let mlx_f32 = nvfp4_dequant_to_mlx(&q_bytes, &bs_bytes, g, n, kp, Dtype::Float32)?;
            let got_f32 = mlx_f32.contiguous()?.reshape(&[-1])?;
            got_f32.eval()?;
            let max_abs = ref_f32
                .iter()
                .zip(got_f32.try_as_slice::<f32>()?.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_abs < 1e-6, "n={n} k={k}: F32 max_abs={max_abs}");

            let ref_bf16_bytes =
                crate::kernels::dequant_nvfp4_slices_bf16_bytes(&q_bytes, &bs_bytes, g, n, kp)?;
            let ref_bf16: Vec<half::bf16> = ref_bf16_bytes
                .chunks_exact(2)
                .map(|b| half::bf16::from_le_bytes([b[0], b[1]]))
                .collect();
            let mlx_bf16 = nvfp4_dequant_to_mlx(&q_bytes, &bs_bytes, g, n, kp, Dtype::Bfloat16)?;
            assert_eq!(mlx_bf16.dtype(), Dtype::Bfloat16);
            let got_bf16 = mlx_bf16.contiguous()?.reshape(&[-1])?;
            got_bf16.eval()?;
            let got_slice = got_bf16.try_as_slice::<half::bf16>()?;
            assert_eq!(got_slice.len(), ref_bf16.len());
            for (idx, (a, b)) in got_slice.iter().zip(ref_bf16.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "n={n} k={k} idx={idx}: got {a:?} != ref {b:?}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn unswizzle_nvfp4_scales_handles_empty_dims() -> Result<()> {
        assert!(unswizzle_nvfp4_scales(&[], 1.0, 0, 0)?.is_empty());
        assert!(unswizzle_nvfp4_scales(&[], 1.0, 4, 0)?.is_empty());
        assert!(unswizzle_nvfp4_scales(&[], 1.0, 0, 4)?.is_empty());
        Ok(())
    }

    #[test]
    fn parse_vm_stat_available_bytes_parses_macos_output() {
        let sample = "\
Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                                   735055.
Pages active:                                 530421.
Pages inactive:                               514244.
Pages speculative:                             11038.
Pages wired down:                             257792.
";
        let got = parse_vm_stat_available_bytes(sample).expect("parsed");
        assert_eq!(got, (735055 + 514244 + 11038) * 16384);
        assert!(parse_vm_stat_available_bytes("invalid output").is_none());
    }

    #[test]
    fn parse_swap_used_bytes_parses_macos_output() {
        let s = "total = 10240.00M  used = 9824.06M  free = 415.94M  (encrypted)\n";
        let got = parse_swap_used_bytes(s).expect("parsed");
        assert_eq!(got, (9824.06 * (1u64 << 20) as f64) as usize);
        let zero = "total = 0.00M  used = 0.00M  free = 0.00M  (encrypted)\n";
        assert_eq!(parse_swap_used_bytes(zero), Some(0));
        let gb = "total = 16.00G  used = 4.50G  free = 11.50G  (encrypted)";
        assert_eq!(parse_swap_used_bytes(gb), Some((4.5 * (1u64 << 30) as f64) as usize));
        assert!(parse_swap_used_bytes("invalid").is_none());
    }
}
