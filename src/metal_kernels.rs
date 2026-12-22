//! Custom Apple Silicon Metal kernels dispatched via `mlx_sys::mlx_fast_metal_kernel`.
//!
//! All MSL source strings are compiled on demand by macOS Metal JIT and cached per kernel name
//! (runtime tensor dimensions are passed via a tiny `params` buffer so shapes never trigger
//! shader recompilation). Keeping the MSL embedded inside Rust keeps the repository zero-Python
//! and ships as the single `h3` binary.

use std::collections::HashMap;
use std::ffi::CString;
use std::sync::{Mutex, OnceLock};

use anyhow::{bail, Context, Result};
use mlx_rs::{Array, Dtype, Stream};

/// Returns whether custom Metal kernels are enabled (default `true`; set `H3_METAL_KERNELS=0|false`
/// to disable for A/B benchmarking against stock MLX ops).
pub fn custom_metal_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| match std::env::var("H3_METAL_KERNELS").ok().as_deref() {
        Some("0") | Some("false") | Some("FALSE") | Some("no") | Some("off") => false,
        _ => true,
    })
}

/// Optional override for quantized GEMM dispatch (`H3_METAL_GEMM=auto|metal|dequant|qmm`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetalGemmMode {
    Auto,
    Metal,
    Dequant,
    Qmm,
}

pub fn metal_gemm_mode() -> MetalGemmMode {
    static MODE: OnceLock<MetalGemmMode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("H3_METAL_GEMM").ok().as_deref() {
        Some("metal") | Some("fused") => MetalGemmMode::Metal,
        Some("dequant") => MetalGemmMode::Dequant,
        Some("qmm") => MetalGemmMode::Qmm,
        _ => MetalGemmMode::Auto,
    })
}

fn to_mlx_dtype(dt: Dtype) -> Result<mlx_sys::mlx_dtype> {
    Ok(match dt {
        Dtype::Float16 => mlx_sys::mlx_dtype__MLX_FLOAT16,
        Dtype::Bfloat16 => mlx_sys::mlx_dtype__MLX_BFLOAT16,
        Dtype::Float32 => mlx_sys::mlx_dtype__MLX_FLOAT32,
        Dtype::Uint32 => mlx_sys::mlx_dtype__MLX_UINT32,
        Dtype::Int32 => mlx_sys::mlx_dtype__MLX_INT32,
        other => bail!("unsupported MLX dtype for Metal kernel: {other:?}"),
    })
}

struct VecString(mlx_sys::mlx_vector_string);

impl VecString {
    fn new(items: &[&str]) -> Result<Self> {
        let cstrs: Vec<CString> = items
            .iter()
            .map(|s| CString::new(*s))
            .collect::<std::result::Result<_, _>>()?;
        let mut ptrs: Vec<*const std::ffi::c_char> = cstrs.iter().map(|c| c.as_ptr()).collect();
        let vec = unsafe { mlx_sys::mlx_vector_string_new_data(ptrs.as_mut_ptr(), ptrs.len()) };
        if vec.ctx.is_null() {
            bail!("mlx_vector_string_new_data returned null");
        }
        Ok(Self(vec))
    }
}

impl Drop for VecString {
    fn drop(&mut self) {
        if !self.0.ctx.is_null() {
            unsafe {
                mlx_sys::mlx_vector_string_free(self.0);
            }
        }
    }
}

struct VecArray(mlx_sys::mlx_vector_array);

impl VecArray {
    fn empty() -> Result<Self> {
        let vec = unsafe { mlx_sys::mlx_vector_array_new() };
        if vec.ctx.is_null() {
            bail!("mlx_vector_array_new returned null");
        }
        Ok(Self(vec))
    }

    fn from_arrays(arrays: &[&Array]) -> Result<Self> {
        let ptrs: Vec<mlx_sys::mlx_array> = arrays.iter().map(|a| a.as_ptr()).collect();
        let vec = unsafe { mlx_sys::mlx_vector_array_new_data(ptrs.as_ptr(), ptrs.len()) };
        if vec.ctx.is_null() {
            bail!("mlx_vector_array_new_data returned null");
        }
        Ok(Self(vec))
    }

    fn get(&self, idx: usize) -> Result<Array> {
        unsafe {
            let mut out = mlx_sys::mlx_array_new();
            let rc = mlx_sys::mlx_vector_array_get(&mut out, self.0, idx);
            if rc != 0 {
                mlx_sys::mlx_array_free(out);
                bail!("mlx_vector_array_get({idx}) failed with code {rc}");
            }
            Ok(Array::from_ptr(out))
        }
    }
}

impl Drop for VecArray {
    fn drop(&mut self) {
        if !self.0.ctx.is_null() {
            unsafe {
                mlx_sys::mlx_vector_array_free(self.0);
            }
        }
    }
}

struct KernelConfig(mlx_sys::mlx_fast_metal_kernel_config);

impl KernelConfig {
    fn new() -> Result<Self> {
        let cfg = unsafe { mlx_sys::mlx_fast_metal_kernel_config_new() };
        if cfg.ctx.is_null() {
            bail!("mlx_fast_metal_kernel_config_new returned null");
        }
        Ok(Self(cfg))
    }

    fn add_output(&self, shape: &[i32], dt: Dtype) -> Result<()> {
        let mdt = to_mlx_dtype(dt)?;
        let rc = unsafe {
            mlx_sys::mlx_fast_metal_kernel_config_add_output_arg(
                self.0,
                shape.as_ptr(),
                shape.len(),
                mdt,
            )
        };
        if rc != 0 {
            bail!("add_output_arg failed with code {rc}");
        }
        Ok(())
    }

    fn set_grid(&self, x: i32, y: i32, z: i32) -> Result<()> {
        let rc = unsafe { mlx_sys::mlx_fast_metal_kernel_config_set_grid(self.0, x, y, z) };
        if rc != 0 {
            bail!("set_grid({x}, {y}, {z}) failed with code {rc}");
        }
        Ok(())
    }

    fn set_thread_group(&self, x: i32, y: i32, z: i32) -> Result<()> {
        let rc = unsafe { mlx_sys::mlx_fast_metal_kernel_config_set_thread_group(self.0, x, y, z) };
        if rc != 0 {
            bail!("set_thread_group({x}, {y}, {z}) failed with code {rc}");
        }
        Ok(())
    }

    fn add_dtype(&self, name: &str, dt: Dtype) -> Result<()> {
        let cname = CString::new(name)?;
        let mdt = to_mlx_dtype(dt)?;
        let rc = unsafe {
            mlx_sys::mlx_fast_metal_kernel_config_add_template_arg_dtype(
                self.0,
                cname.as_ptr(),
                mdt,
            )
        };
        if rc != 0 {
            bail!("add_template_arg_dtype({name}) failed with code {rc}");
        }
        Ok(())
    }

    fn add_int(&self, name: &str, val: i32) -> Result<()> {
        let cname = CString::new(name)?;
        let rc = unsafe {
            mlx_sys::mlx_fast_metal_kernel_config_add_template_arg_int(self.0, cname.as_ptr(), val)
        };
        if rc != 0 {
            bail!("add_template_arg_int({name}={val}) failed with code {rc}");
        }
        Ok(())
    }
}

impl Drop for KernelConfig {
    fn drop(&mut self) {
        if !self.0.ctx.is_null() {
            unsafe {
                mlx_sys::mlx_fast_metal_kernel_config_free(self.0);
            }
        }
    }
}

struct CachedMetalKernel(mlx_sys::mlx_fast_metal_kernel);

// MLX fast::metal_kernel objects are immutable handles compiled and dispatched on the thread's
// Metal stream; caching avoids rebuilding the wrapper on every layer call.
unsafe impl Send for CachedMetalKernel {}

impl CachedMetalKernel {
    fn new(
        name: &str,
        input_names: &[&str],
        output_names: &[&str],
        source: &str,
        header: &str,
    ) -> Result<Self> {
        let cname = CString::new(name)?;
        let csrc = CString::new(source)?;
        let chdr = CString::new(header)?;
        let ins = VecString::new(input_names)?;
        let outs = VecString::new(output_names)?;
        let k = unsafe {
            mlx_sys::mlx_fast_metal_kernel_new(
                cname.as_ptr(),
                ins.0,
                outs.0,
                csrc.as_ptr(),
                chdr.as_ptr(),
                true,  // ensure_row_contiguous
                false, // atomic_outputs
            )
        };
        if k.ctx.is_null() {
            bail!("mlx_fast_metal_kernel_new({name}) returned null");
        }
        Ok(Self(k))
    }

    fn apply(&self, inputs: &[&Array], cfg: &KernelConfig, n_outputs: usize) -> Result<Vec<Array>> {
        let in_vec = VecArray::from_arrays(inputs)?;
        let mut out_vec = VecArray::empty()?;
        let stream = Stream::thread_local_or_default();
        let rc = unsafe {
            mlx_sys::mlx_fast_metal_kernel_apply(
                &mut out_vec.0,
                self.0,
                in_vec.0,
                cfg.0,
                stream.as_ref().as_ptr(),
            )
        };
        if rc != 0 {
            bail!("mlx_fast_metal_kernel_apply failed with code {rc}");
        }
        let mut out = Vec::with_capacity(n_outputs);
        for i in 0..n_outputs {
            out.push(out_vec.get(i)?);
        }
        Ok(out)
    }
}

impl Drop for CachedMetalKernel {
    fn drop(&mut self) {
        if !self.0.ctx.is_null() {
            unsafe {
                mlx_sys::mlx_fast_metal_kernel_free(self.0);
            }
        }
    }
}

fn with_kernel<F, R>(
    name: &'static str,
    input_names: &[&str],
    output_names: &[&str],
    source: &str,
    header: &str,
    f: F,
) -> Result<R>
where
    F: FnOnce(&CachedMetalKernel) -> Result<R>,
{
    static CACHE: OnceLock<Mutex<HashMap<&'static str, CachedMetalKernel>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
    if !guard.contains_key(name) {
        let k = CachedMetalKernel::new(name, input_names, output_names, source, header)?;
        guard.insert(name, k);
    }
    let k = guard.get(name).context("kernel cache missing entry")?;
    f(k)
}

fn params_i32(vals: &[i32]) -> Array {
    Array::from_slice(vals, &[vals.len() as i32])
}

// =============================================================================
// 1. Splash-inspired Fused W4A16 & W8A16 simdgroup_matrix GEMMs
// =============================================================================
//
// `X [M, K]` (F16 or BF16) @ `W_packed [N, K/pack]`^T -> `Y [M, N]` (same dtype as X).
// Unpacks quantized 4-bit nibbles (or 8-bit bytes) directly into `threadgroup half` using
// Splash's exact FP16 bitwise trick (`as_type<half>(uint16_t(0x6400u | v)) - 1024.0h`) scaled
// by `scale` and `bias`, then multiplies with `simdgroup_half8x8` -> `simdgroup_float8x8`
// accumulators. Zero dense `[N, K]` DRAM materialization and zero transpose.
//
// Tile shape: BM = 64, BN = 32, BK = 32 with 4 simdgroups (128 threads, organized 2x2):
// Each simdgroup computes a 32x16 output patch (4x2 grid of 8x8 simdgroup fragments).
const FUSED_QUANT_GEMM_HEADER: &str = r#"
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
"#;

const FUSED_W4A16_GEMM_SRC: &str = r#"
// Register-friendly v1 tile: BM=64, BN=32, BK=32, 4 simdgroups (2x2 -> 32x16 each = 4x2 8x8 fragments).
// Avoids Apple GPU register spilling (measured 4.48 vs 2.12 TFLOPS on M4 Max) with FP32 accumulators.
constexpr uint BM = 64;
constexpr uint BN = 32;
constexpr uint BK = 32;
constexpr uint A_STRIDE = BK + 8;
constexpr uint B_STRIDE = BK + 8;

uint M = uint(params[0]);
uint N = uint(params[1]);
uint K = uint(params[2]);
uint K_words = K >> 3;
uint K_groups = K / uint(GROUP_SIZE);

uint sg = simdgroup_index_in_threadgroup; // 0..3
uint lane = thread_index_in_simdgroup;    // 0..31
uint tid = sg * 32u + lane;               // 0..127

uint tg_n = threadgroup_position_in_grid.x;
uint tg_m = threadgroup_position_in_grid.y;
uint m0 = tg_m * BM;
uint n0 = tg_n * BN;

uint sg_m = (sg >> 1) * 32u;
uint sg_n = (sg & 1u) * 16u;

threadgroup half As[BM * A_STRIDE];
threadgroup half Bs[BN * B_STRIDE];
threadgroup float Cs[4 * 64];

simdgroup_float8x8 acc[4][2];
for (uint i = 0; i < 4; ++i) {
    for (uint j = 0; j < 2; ++j) {
        acc[i][j] = simdgroup_float8x8(0.0f);
    }
}

bool full_m = (m0 + BM <= M);
bool full_n = (n0 + BN <= N);

for (uint k0 = 0; k0 < K; k0 += BK) {
    for (uint idx = tid; idx < BM * BK; idx += 128u) {
        uint lm = idx / BK;
        uint lk = idx % BK;
        uint gm = m0 + lm;
        uint gk = k0 + lk;
        half v = 0.0h;
        if (full_m || gm < M) {
            if (gk < K) {
                v = half(x[gm * K + gk]);
            }
        }
        As[lm * A_STRIDE + lk] = v;
    }

    uint ln = tid >> 2;
    uint lw = tid & 3u;
    uint lk0 = lw * 8u;
    uint gn = n0 + ln;
    uint gk0 = k0 + lk0;
    if ((full_n || gn < N) && (gk0 < K)) {
        uint g_idx = gk0 / uint(GROUP_SIZE);
        half sc = half(scales[gn * K_groups + g_idx]);
        half bi = half(biases[gn * K_groups + g_idx]);
        uint word = q[gn * K_words + (gk0 >> 3)];
        uint dst = ln * B_STRIDE + lk0;
        #pragma unroll
        for (uint b = 0; b < 8; ++b) {
            uint nib = (word >> (b * 4u)) & 0xFu;
            half qh = as_type<half>(ushort(0x6400u | nib)) - 1024.0h;
            Bs[dst + b] = fma(qh, sc, bi);
        }
    } else {
        uint dst = ln * B_STRIDE + lk0;
        #pragma unroll
        for (uint b = 0; b < 8; ++b) {
            Bs[dst + b] = 0.0h;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint kk = 0; kk < BK; kk += 8u) {
        simdgroup_half8x8 fa[4];
        simdgroup_half8x8 fb[2];
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            simdgroup_load(fa[i], &As[(sg_m + i * 8u) * A_STRIDE + kk], A_STRIDE);
        }
        #pragma unroll
        for (uint j = 0; j < 2; ++j) {
            simdgroup_load(fb[j], &Bs[(sg_n + j * 8u) * B_STRIDE + kk], B_STRIDE, ulong2(0, 0), true);
        }
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            #pragma unroll
            for (uint j = 0; j < 2; ++j) {
                simdgroup_multiply_accumulate(acc[i][j], fa[i], fb[j], acc[i][j]);
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
}

threadgroup float* sg_c = &Cs[sg * 64];
for (uint i = 0; i < 4; ++i) {
    uint rm = m0 + sg_m + i * 8u;
    for (uint j = 0; j < 2; ++j) {
        uint cn = n0 + sg_n + j * 8u;
        if (rm >= M || cn >= N) continue;
        simdgroup_store(acc[i][j], sg_c, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint p = lane; p < 64u; p += 32u) {
            uint dr = p >> 3;
            uint dc = p & 7u;
            if (rm + dr < M && cn + dc < N) {
                out[(rm + dr) * N + (cn + dc)] = T(sg_c[p]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}
"#;

const FUSED_W8A16_GEMM_SRC: &str = r#"
constexpr uint BM = 64;
constexpr uint BN = 32;
constexpr uint BK = 32;
constexpr uint A_STRIDE = BK + 8;
constexpr uint B_STRIDE = BK + 8;

uint M = uint(params[0]);
uint N = uint(params[1]);
uint K = uint(params[2]);
uint K_words = K >> 2;
uint K_groups = K / uint(GROUP_SIZE);

uint sg = simdgroup_index_in_threadgroup;
uint lane = thread_index_in_simdgroup;
uint tid = sg * 32u + lane;

uint tg_n = threadgroup_position_in_grid.x;
uint tg_m = threadgroup_position_in_grid.y;
uint m0 = tg_m * BM;
uint n0 = tg_n * BN;

uint sg_m = (sg >> 1) * 32u;
uint sg_n = (sg & 1u) * 16u;

threadgroup half As[BM * A_STRIDE];
threadgroup half Bs[BN * B_STRIDE];
threadgroup float Cs[4 * 64];

simdgroup_float8x8 acc[4][2];
for (uint i = 0; i < 4; ++i) {
    for (uint j = 0; j < 2; ++j) {
        acc[i][j] = simdgroup_float8x8(0.0f);
    }
}

bool full_m = (m0 + BM <= M);
bool full_n = (n0 + BN <= N);

for (uint k0 = 0; k0 < K; k0 += BK) {
    for (uint idx = tid; idx < BM * BK; idx += 128u) {
        uint lm = idx / BK;
        uint lk = idx % BK;
        uint gm = m0 + lm;
        uint gk = k0 + lk;
        half v = 0.0h;
        if (full_m || gm < M) {
            if (gk < K) {
                v = half(x[gm * K + gk]);
            }
        }
        As[lm * A_STRIDE + lk] = v;
    }

    for (uint widx = tid; widx < BN * (BK >> 2); widx += 128u) {
        uint ln = widx >> 3;
        uint lw = widx & 7u;
        uint lk0 = lw * 4u;
        uint gn = n0 + ln;
        uint gk0 = k0 + lk0;
        uint dst = ln * B_STRIDE + lk0;
        if ((full_n || gn < N) && (gk0 < K)) {
            uint g_idx = gk0 / uint(GROUP_SIZE);
            half sc = half(scales[gn * K_groups + g_idx]);
            half bi = half(biases[gn * K_groups + g_idx]);
            uint word = q[gn * K_words + (gk0 >> 2)];
            #pragma unroll
            for (uint b = 0; b < 4; ++b) {
                uint qv = (word >> (b * 8u)) & 0xFFu;
                half qh = as_type<half>(ushort(0x6400u | qv)) - 1024.0h;
                Bs[dst + b] = fma(qh, sc, bi);
            }
        } else {
            #pragma unroll
            for (uint b = 0; b < 4; ++b) {
                Bs[dst + b] = 0.0h;
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint kk = 0; kk < BK; kk += 8u) {
        simdgroup_half8x8 fa[4];
        simdgroup_half8x8 fb[2];
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            simdgroup_load(fa[i], &As[(sg_m + i * 8u) * A_STRIDE + kk], A_STRIDE);
        }
        #pragma unroll
        for (uint j = 0; j < 2; ++j) {
            simdgroup_load(fb[j], &Bs[(sg_n + j * 8u) * B_STRIDE + kk], B_STRIDE, ulong2(0, 0), true);
        }
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            #pragma unroll
            for (uint j = 0; j < 2; ++j) {
                simdgroup_multiply_accumulate(acc[i][j], fa[i], fb[j], acc[i][j]);
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
}

threadgroup float* sg_c = &Cs[sg * 64];
for (uint i = 0; i < 4; ++i) {
    uint rm = m0 + sg_m + i * 8u;
    for (uint j = 0; j < 2; ++j) {
        uint cn = n0 + sg_n + j * 8u;
        if (rm >= M || cn >= N) continue;
        simdgroup_store(acc[i][j], sg_c, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint p = lane; p < 64u; p += 32u) {
            uint dr = p >> 3;
            uint dc = p & 7u;
            if (rm + dr < M && cn + dc < N) {
                out[(rm + dr) * N + (cn + dc)] = T(sg_c[p]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}
"#;

/// Splash-inspired fused W4A16 GEMM: `x [M, K]` @ `q [N, K/8]`^T -> `out [M, N]`.
/// Unpacks 4-bit nibbles via the FP16 `0x6400` bit-trick directly inside threadgroup/registers.
pub fn fused_w4a16_gemm(
    x: &Array,
    q: &Array,
    scales: &Array,
    biases: &Array,
    group_size: usize,
) -> Result<Array> {
    anyhow::ensure!(
        x.ndim() == 2 && q.ndim() == 2,
        "fused_w4a16_gemm expects 2D x and q"
    );
    anyhow::ensure!(
        group_size >= 32 && group_size.is_multiple_of(32),
        "fused_w4a16_gemm requires group_size multiple of 32, got {group_size}"
    );
    let m = x.shape()[0] as usize;
    let k = x.shape()[1] as usize;
    let n = q.shape()[0] as usize;
    anyhow::ensure!(
        k.is_multiple_of(32) && k.is_multiple_of(group_size),
        "fused_w4a16_gemm requires k={k} multiple of 32 and group_size={group_size}"
    );
    let dt = x.dtype();
    anyhow::ensure!(
        matches!(dt, Dtype::Float16 | Dtype::Bfloat16),
        "fused_w4a16_gemm expects Float16 or Bfloat16 input, got {dt:?}"
    );
    let sc = if scales.dtype() != Dtype::Float16 {
        scales.as_dtype(Dtype::Float16)?
    } else {
        scales.clone()
    };
    let bi = if biases.dtype() != Dtype::Float16 {
        biases.as_dtype(Dtype::Float16)?
    } else {
        biases.clone()
    };
    let p = params_i32(&[m as i32, n as i32, k as i32]);
    let tg_x = n.div_ceil(32) as i32;
    let tg_y = m.div_ceil(64) as i32;

    with_kernel(
        "h3_fused_w4a16_gemm_v1",
        &["x", "q", "scales", "biases", "params"],
        &["out"],
        FUSED_W4A16_GEMM_SRC,
        FUSED_QUANT_GEMM_HEADER,
        |kern| {
            let cfg = KernelConfig::new()?;
            cfg.add_dtype("T", dt)?;
            cfg.add_int("GROUP_SIZE", group_size as i32)?;
            cfg.add_output(&[m as i32, n as i32], dt)?;
            cfg.set_thread_group(128, 1, 1)?;
            cfg.set_grid(tg_x * 128, tg_y, 1)?;
            Ok(kern.apply(&[x, q, &sc, &bi, &p], &cfg, 1)?.pop().unwrap())
        },
    )
}

/// Splash-inspired fused W8A16 GEMM: `x [M, K]` @ `q [N, K/4]`^T -> `out [M, N]`.
/// Unpacks packed uint8 weights via the FP16 `0x6400` bit-trick directly inside threadgroup/registers.
pub fn fused_w8a16_gemm(
    x: &Array,
    q: &Array,
    scales: &Array,
    biases: &Array,
    group_size: usize,
) -> Result<Array> {
    anyhow::ensure!(
        x.ndim() == 2 && q.ndim() == 2,
        "fused_w8a16_gemm expects 2D x and q"
    );
    anyhow::ensure!(
        group_size >= 32 && group_size.is_multiple_of(32),
        "fused_w8a16_gemm requires group_size multiple of 32, got {group_size}"
    );
    let m = x.shape()[0] as usize;
    let k = x.shape()[1] as usize;
    let n = q.shape()[0] as usize;
    anyhow::ensure!(
        k.is_multiple_of(32) && k.is_multiple_of(group_size),
        "fused_w8a16_gemm requires k={k} multiple of 32 and group_size={group_size}"
    );
    let dt = x.dtype();
    anyhow::ensure!(
        matches!(dt, Dtype::Float16 | Dtype::Bfloat16),
        "fused_w8a16_gemm expects Float16 or Bfloat16 input, got {dt:?}"
    );
    let sc = if scales.dtype() != Dtype::Float16 {
        scales.as_dtype(Dtype::Float16)?
    } else {
        scales.clone()
    };
    let bi = if biases.dtype() != Dtype::Float16 {
        biases.as_dtype(Dtype::Float16)?
    } else {
        biases.clone()
    };
    let p = params_i32(&[m as i32, n as i32, k as i32]);
    let tg_x = n.div_ceil(32) as i32;
    let tg_y = m.div_ceil(64) as i32;

    with_kernel(
        "h3_fused_w8a16_gemm_v1",
        &["x", "q", "scales", "biases", "params"],
        &["out"],
        FUSED_W8A16_GEMM_SRC,
        FUSED_QUANT_GEMM_HEADER,
        |kern| {
            let cfg = KernelConfig::new()?;
            cfg.add_dtype("T", dt)?;
            cfg.add_int("GROUP_SIZE", group_size as i32)?;
            cfg.add_output(&[m as i32, n as i32], dt)?;
            cfg.set_thread_group(128, 1, 1)?;
            cfg.set_grid(tg_x * 128, tg_y, 1)?;
            Ok(kern.apply(&[x, q, &sc, &bi, &p], &cfg, 1)?.pop().unwrap())
        },
    )
}

// =============================================================================
// 2. Fused QKV + QK-RMSNorm + RoPE + Transpose -> [B, H, S, D]
// =============================================================================

const FUSED_QKV_NORM_ROPE_HEADER: &str = r#"
#include <metal_stdlib>
using namespace metal;
"#;

// Video VAE layout: qkv is [B*S, H, 3*D]. No norm weights. Writes qa, ka, va in [B, H, S, D].
// 4 simdgroups (128 threads) per threadgroup process up to 4 heads of one row -> 4x fewer TGs.
const FUSED_QKV_VAE_SRC: &str = r#"
uint B = uint(params[0]);
uint S = uint(params[1]);
uint H = uint(params[2]);
uint D = uint(params[3]);
uint ROT = uint(params[4]);
uint HALF = ROT >> 1;
float eps = as_type<float>(uint(params[5]));

uint lane = thread_index_in_simdgroup;
uint sg = simdgroup_index_in_threadgroup;
uint hd_idx = threadgroup_position_in_grid.x * 4u + sg; // 0..H-1
uint row = threadgroup_position_in_grid.y;               // 0..B*S-1
if (hd_idx >= H || row >= B * S) return;

uint b = row / S;
uint s = row - b * S;
uint src_base = (row * H + hd_idx) * (3u * D);
uint dst_base = (((b * H + hd_idx) * S) + s) * D;
uint cs_base = row * HALF;

float qv[4];
float kv[4];
float q_ss = 0.0f;
float k_ss = 0.0f;
uint n_elem = 0;
for (uint d = lane; d < D; d += 32u) {
    float qx = float(qkv[src_base + d]);
    float kx = float(qkv[src_base + D + d]);
    float vx = float(qkv[src_base + 2u * D + d]);
    qv[n_elem] = qx;
    kv[n_elem] = kx;
    q_ss += qx * qx;
    k_ss += kx * kx;
    va[dst_base + d] = T(vx);
    n_elem++;
}
float q_inv = rsqrt(simd_sum(q_ss) / float(D) + eps);
float k_inv = rsqrt(simd_sum(k_ss) / float(D) + eps);

// Store normalized Q/K into per-simdgroup threadgroup scratch for pair-wise RoPE (half-split).
threadgroup float q_buf[4][128];
threadgroup float k_buf[4][128];
uint idx = 0;
for (uint d = lane; d < D; d += 32u) {
    q_buf[sg][d] = qv[idx] * q_inv;
    k_buf[sg][d] = kv[idx] * k_inv;
    idx++;
}
simdgroup_barrier(mem_flags::mem_threadgroup);

for (uint d = lane; d < D; d += 32u) {
    if (d < HALF) {
        float c = float(cos_t[cs_base + d]);
        float sn = float(sin_t[cs_base + d]);
        qa[dst_base + d] = T(q_buf[sg][d] * c - q_buf[sg][d + HALF] * sn);
        ka[dst_base + d] = T(k_buf[sg][d] * c - k_buf[sg][d + HALF] * sn);
    } else if (d < ROT) {
        uint j = d - HALF;
        float c = float(cos_t[cs_base + j]);
        float sn = float(sin_t[cs_base + j]);
        qa[dst_base + d] = T(q_buf[sg][j] * sn + q_buf[sg][d] * c);
        ka[dst_base + d] = T(k_buf[sg][j] * sn + k_buf[sg][d] * c);
    } else {
        qa[dst_base + d] = T(q_buf[sg][d]);
        ka[dst_base + d] = T(k_buf[sg][d]);
    }
}
"#;

// DiT layout: qkv is [S, 3*H*D] = [Q_all | K_all | V_all]. Learned q_norm[D], k_norm[D].
// Writes qa, ka, va in [1, H, S, D]. Supports D <= 128.
const FUSED_QKV_DIT_SRC: &str = r#"
uint S = uint(params[0]);
uint H = uint(params[1]);
uint D = uint(params[2]);
uint ROT = uint(params[3]);
uint HALF = ROT >> 1;
float eps = as_type<float>(uint(params[4]));

uint lane = thread_index_in_simdgroup;
uint hd_idx = threadgroup_position_in_grid.x; // 0..H-1
uint s = threadgroup_position_in_grid.y;      // 0..S-1
if (hd_idx >= H || s >= S) return;

uint hd_tot = H * D;
uint q_base = s * (3u * hd_tot) + hd_idx * D;
uint k_base = q_base + hd_tot;
uint v_base = k_base + hd_tot;
uint dst_base = (hd_idx * S + s) * D;
uint cs_base = s * HALF;

float qv[4];
float kv[4];
float q_ss = 0.0f;
float k_ss = 0.0f;
uint n_elem = 0;
for (uint d = lane; d < D; d += 32u) {
    float qx = float(qkv[q_base + d]);
    float kx = float(qkv[k_base + d]);
    float vx = float(qkv[v_base + d]);
    qv[n_elem] = qx;
    kv[n_elem] = kx;
    q_ss += qx * qx;
    k_ss += kx * kx;
    va[dst_base + d] = T(vx);
    n_elem++;
}
float q_inv = rsqrt(simd_sum(q_ss) / float(D) + eps);
float k_inv = rsqrt(simd_sum(k_ss) / float(D) + eps);

threadgroup float q_buf[128];
threadgroup float k_buf[128];
uint idx = 0;
for (uint d = lane; d < D; d += 32u) {
    q_buf[d] = qv[idx] * q_inv * float(q_norm[d]);
    k_buf[d] = kv[idx] * k_inv * float(k_norm[d]);
    idx++;
}
simdgroup_barrier(mem_flags::mem_threadgroup);

for (uint d = lane; d < D; d += 32u) {
    if (d < HALF) {
        float c = float(cos_t[cs_base + d]);
        float sn = float(sin_t[cs_base + d]);
        qa[dst_base + d] = T(q_buf[d] * c - q_buf[d + HALF] * sn);
        ka[dst_base + d] = T(k_buf[d] * c - k_buf[d + HALF] * sn);
    } else if (d < ROT) {
        uint j = d - HALF;
        float c = float(cos_t[cs_base + j]);
        float sn = float(sin_t[cs_base + j]);
        qa[dst_base + d] = T(q_buf[j] * sn + q_buf[d] * c);
        ka[dst_base + d] = T(k_buf[j] * sn + k_buf[d] * c);
    } else {
        qa[dst_base + d] = T(q_buf[d]);
        ka[dst_base + d] = T(k_buf[d]);
    }
}
"#;

/// Fused Video VAE QKV split + QK-RMSNorm (no weight) + RoPE + transpose to `[B, H, S, D]`.
#[allow(clippy::too_many_arguments)]
pub fn fused_qkv_qk_norm_rope_vae(
    qkv: &Array,
    cos: &Array,
    sin: &Array,
    b: usize,
    s: usize,
    h: usize,
    d: usize,
    rot: usize,
    eps: f32,
) -> Result<(Array, Array, Array)> {
    anyhow::ensure!(d <= 128 && rot <= d && rot.is_multiple_of(2));
    let dt = qkv.dtype();
    let cos_f = if cos.dtype() != Dtype::Float32 {
        cos.as_dtype(Dtype::Float32)?
    } else {
        cos.clone()
    };
    let sin_f = if sin.dtype() != Dtype::Float32 {
        sin.as_dtype(Dtype::Float32)?
    } else {
        sin.clone()
    };
    let p = params_i32(&[
        b as i32,
        s as i32,
        h as i32,
        d as i32,
        rot as i32,
        eps.to_bits() as i32,
    ]);
    let out_shape = [b as i32, h as i32, s as i32, d as i32];
    let mut outs = with_kernel(
        "h3_fused_qkv_vae_v2",
        &["qkv", "cos_t", "sin_t", "params"],
        &["qa", "ka", "va"],
        FUSED_QKV_VAE_SRC,
        FUSED_QKV_NORM_ROPE_HEADER,
        |kern| {
            let cfg = KernelConfig::new()?;
            cfg.add_dtype("T", dt)?;
            cfg.add_output(&out_shape, dt)?;
            cfg.add_output(&out_shape, dt)?;
            cfg.add_output(&out_shape, dt)?;
            cfg.set_thread_group(128, 1, 1)?;
            cfg.set_grid((h.div_ceil(4) * 128) as i32, (b * s) as i32, 1)?;
            kern.apply(&[qkv, &cos_f, &sin_f, &p], &cfg, 3)
        },
    )?;
    let va = outs.pop().unwrap();
    let ka = outs.pop().unwrap();
    let qa = outs.pop().unwrap();
    Ok((qa, ka, va))
}

/// Fused DiT QKV split (`[S, 3*H*D]`) + learned QK-RMSNorm + RoPE + transpose to `[1, H, S, D]`.
#[allow(clippy::too_many_arguments)]
pub fn fused_qkv_qk_norm_rope_dit(
    qkv: &Array,
    q_norm: &Array,
    k_norm: &Array,
    cos: &Array,
    sin: &Array,
    s: usize,
    h: usize,
    d: usize,
    rot: usize,
    eps: f32,
) -> Result<(Array, Array, Array)> {
    anyhow::ensure!(d <= 128 && rot <= d && rot.is_multiple_of(2));
    let dt = qkv.dtype();
    let qn = if q_norm.dtype() != Dtype::Float32 {
        q_norm.as_dtype(Dtype::Float32)?
    } else {
        q_norm.clone()
    };
    let kn = if k_norm.dtype() != Dtype::Float32 {
        k_norm.as_dtype(Dtype::Float32)?
    } else {
        k_norm.clone()
    };
    let cos_f = if cos.dtype() != Dtype::Float32 {
        cos.as_dtype(Dtype::Float32)?
    } else {
        cos.clone()
    };
    let sin_f = if sin.dtype() != Dtype::Float32 {
        sin.as_dtype(Dtype::Float32)?
    } else {
        sin.clone()
    };
    let p = params_i32(&[
        s as i32,
        h as i32,
        d as i32,
        rot as i32,
        eps.to_bits() as i32,
    ]);
    let out_shape = [1, h as i32, s as i32, d as i32];
    let mut outs = with_kernel(
        "h3_fused_qkv_dit_v1",
        &["qkv", "q_norm", "k_norm", "cos_t", "sin_t", "params"],
        &["qa", "ka", "va"],
        FUSED_QKV_DIT_SRC,
        FUSED_QKV_NORM_ROPE_HEADER,
        |kern| {
            let cfg = KernelConfig::new()?;
            cfg.add_dtype("T", dt)?;
            cfg.add_output(&out_shape, dt)?;
            cfg.add_output(&out_shape, dt)?;
            cfg.add_output(&out_shape, dt)?;
            cfg.set_thread_group(32, 1, 1)?;
            cfg.set_grid((h * 32) as i32, s as i32, 1)?;
            kern.apply(&[qkv, &qn, &kn, &cos_f, &sin_f, &p], &cfg, 3)
        },
    )?;
    let va = outs.pop().unwrap();
    let ka = outs.pop().unwrap();
    let qa = outs.pop().unwrap();
    Ok((qa, ka, va))
}

// =============================================================================
// 3. Fused Scale-Add + RMSNorm, Scale-Add, and SwiGLU
// =============================================================================

// Fused [B, H, S, D] -> [B*S, H*D] transpose + NaN-zero + clamp (eliminates separate DRAM pass).
const FUSED_ATTN_OUT_CLEAN_SRC: &str = r#"
uint B = uint(params[0]);
uint H = uint(params[1]);
uint S = uint(params[2]);
uint D = uint(params[3]);
float clamp_max = as_type<float>(uint(params[4]));

uint hd = thread_position_in_grid.x;
uint row = thread_position_in_grid.y;
uint dim = H * D;
if (hd >= dim || row >= B * S) return;

uint h = hd / D;
uint d = hd - h * D;
uint b = row / S;
uint s = row - b * S;
uint src = (((b * H + h) * S) + s) * D + d;
float v = float(inp[src]);
if (isnan(v)) v = 0.0f;
v = clamp(v, -clamp_max, clamp_max);
out[row * dim + hd] = T(v);
"#;

const FUSED_SCALE_ADD_RMSNORM_SRC: &str = r#"
uint rows = uint(params[0]);
uint dim = uint(params[1]);
float eps = as_type<float>(uint(params[2]));
float clamp_max = as_type<float>(uint(params[3]));

uint tid = thread_index_in_threadgroup; // 0..255
uint row = threadgroup_position_in_grid.y;
if (row >= rows) return;

uint base_off = row * dim;
float local_ss = 0.0f;
// Keep up to 16 elems/thread (dim <= 4096) in registers to skip reading `updated` back from DRAM.
if (dim <= 4096u) {
    float vals[16];
    uint k = 0;
    for (uint c = tid; c < dim; c += 256u) {
        float dv = float(delta[base_off + c]);
        if (isnan(dv)) dv = 0.0f;
        dv = clamp(dv, -clamp_max, clamp_max);
        float up = float(base[base_off + c]) + dv * float(scale[c]);
        vals[k++] = up;
        updated[base_off + c] = T(up);
        local_ss += up * up;
    }
    float ssum = simd_sum(local_ss);
    threadgroup float tg_sums[8];
    if (thread_index_in_simdgroup == 0) {
        tg_sums[simdgroup_index_in_threadgroup] = ssum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float total_ss = 0.0f;
        for (uint i = 0; i < 8; ++i) total_ss += tg_sums[i];
        tg_sums[0] = rsqrt(total_ss / float(dim) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = tg_sums[0];
    k = 0;
    for (uint c = tid; c < dim; c += 256u) {
        normed[base_off + c] = T(vals[k++] * inv_rms * float(norm_w[c]));
    }
} else {
    for (uint c = tid; c < dim; c += 256u) {
        float dv = float(delta[base_off + c]);
        if (isnan(dv)) dv = 0.0f;
        dv = clamp(dv, -clamp_max, clamp_max);
        float up = float(base[base_off + c]) + dv * float(scale[c]);
        updated[base_off + c] = T(up);
        local_ss += up * up;
    }
    float ssum = simd_sum(local_ss);
    threadgroup float tg_sums[8];
    if (thread_index_in_simdgroup == 0) {
        tg_sums[simdgroup_index_in_threadgroup] = ssum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float total_ss = 0.0f;
        for (uint i = 0; i < 8; ++i) total_ss += tg_sums[i];
        tg_sums[0] = rsqrt(total_ss / float(dim) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = tg_sums[0];
    for (uint c = tid; c < dim; c += 256u) {
        float up = float(updated[base_off + c]);
        normed[base_off + c] = T(up * inv_rms * float(norm_w[c]));
    }
}
"#;

const FUSED_SCALE_ADD_SRC: &str = r#"
uint total = uint(params[0]);
uint dim = uint(params[1]);
float clamp_max = as_type<float>(uint(params[2]));
uint idx = thread_position_in_grid.x;
if (idx >= total) return;
uint c = idx % dim;
float dv = float(delta[idx]);
if (isnan(dv)) dv = 0.0f;
dv = clamp(dv, -clamp_max, clamp_max);
out[idx] = T(float(base[idx]) + dv * float(scale[c]));
"#;

const FUSED_SWIGLU_SRC: &str = r#"
uint rows = uint(params[0]);
uint half_dim = uint(params[1]);
uint col = thread_position_in_grid.x;
uint row = thread_position_in_grid.y;
if (col >= half_dim || row >= rows) return;
uint src = row * (half_dim * 2u) + col;
float g = float(hdn[src]);
float u = float(hdn[src + half_dim]);
float sig = 1.0f / (1.0f + metal::exp(-g));
out[row * half_dim + col] = T(g * sig * u);
"#;

/// Fused `[B, H, S, D]` -> `[B*S, H*D]` transpose + NaN-zero + clamp in one Metal dispatch.
pub fn fused_attn_out_clean(
    o: &Array,
    b: usize,
    h: usize,
    s: usize,
    d: usize,
    clamp_max: f32,
) -> Result<Array> {
    let dt = o.dtype();
    let o_c = o.contiguous()?;
    let rows = b * s;
    let dim = h * d;
    let p = params_i32(&[
        b as i32,
        h as i32,
        s as i32,
        d as i32,
        clamp_max.to_bits() as i32,
    ]);
    let gx = dim.div_ceil(256) * 256;
    with_kernel(
        "h3_fused_attn_out_clean_v1",
        &["inp", "params"],
        &["out"],
        FUSED_ATTN_OUT_CLEAN_SRC,
        FUSED_QKV_NORM_ROPE_HEADER,
        |kern| {
            let cfg = KernelConfig::new()?;
            cfg.add_dtype("T", dt)?;
            cfg.add_output(&[rows as i32, dim as i32], dt)?;
            cfg.set_thread_group(256, 1, 1)?;
            cfg.set_grid(gx as i32, rows as i32, 1)?;
            Ok(kern.apply(&[&o_c, &p], &cfg, 1)?.pop().unwrap())
        },
    )
}

/// Computes `updated = base + nan_clamp(delta, clamp_max) * scale` and
/// `normed = rms_norm(updated, norm_w, eps)` in a single Metal dispatch.
pub fn fused_scale_add_rmsnorm(
    base: &Array,
    delta: &Array,
    scale: &Array,
    norm_w: &Array,
    eps: f32,
    clamp_max: f32,
) -> Result<(Array, Array)> {
    let dt = base.dtype();
    let shape = base.shape().to_vec();
    let dim = *shape.last().context("empty shape")? as usize;
    let total: usize = shape.iter().map(|&d| d as usize).product();
    let rows = total / dim;
    let p = params_i32(&[
        rows as i32,
        dim as i32,
        eps.to_bits() as i32,
        clamp_max.to_bits() as i32,
    ]);
    let mut outs = with_kernel(
        "h3_fused_scale_add_rmsnorm_v2",
        &["base", "delta", "scale", "norm_w", "params"],
        &["updated", "normed"],
        FUSED_SCALE_ADD_RMSNORM_SRC,
        FUSED_QKV_NORM_ROPE_HEADER,
        |kern| {
            let cfg = KernelConfig::new()?;
            cfg.add_dtype("T", dt)?;
            cfg.add_output(&shape, dt)?;
            cfg.add_output(&shape, dt)?;
            cfg.set_thread_group(256, 1, 1)?;
            cfg.set_grid(256, rows as i32, 1)?;
            kern.apply(&[base, delta, scale, norm_w, &p], &cfg, 2)
        },
    )?;
    let normed = outs.pop().unwrap();
    let updated = outs.pop().unwrap();
    Ok((updated, normed))
}

/// Computes `out = base + nan_clamp(delta, clamp_max) * scale` in a single Metal dispatch.
pub fn fused_scale_add(base: &Array, delta: &Array, scale: &Array, clamp_max: f32) -> Result<Array> {
    let dt = base.dtype();
    let shape = base.shape().to_vec();
    let dim = *shape.last().context("empty shape")? as usize;
    let total: usize = shape.iter().map(|&d| d as usize).product();
    let p = params_i32(&[total as i32, dim as i32, clamp_max.to_bits() as i32]);
    let grid = total.div_ceil(256) * 256;
    with_kernel(
        "h3_fused_scale_add_v1",
        &["base", "delta", "scale", "params"],
        &["out"],
        FUSED_SCALE_ADD_SRC,
        FUSED_QKV_NORM_ROPE_HEADER,
        |kern| {
            let cfg = KernelConfig::new()?;
            cfg.add_dtype("T", dt)?;
            cfg.add_output(&shape, dt)?;
            cfg.set_thread_group(256, 1, 1)?;
            cfg.set_grid(grid as i32, 1, 1)?;
            Ok(kern.apply(&[base, delta, scale, &p], &cfg, 1)?.pop().unwrap())
        },
    )
}

/// Computes `silu(hdn[..., :half]) * hdn[..., half:]` in a single Metal dispatch (FP32 math, 2D grid).
pub fn fused_swiglu(hdn: &Array) -> Result<Array> {
    let dt = hdn.dtype();
    let mut out_shape = hdn.shape().to_vec();
    let last = *out_shape.last().context("empty shape")? as usize;
    anyhow::ensure!(last.is_multiple_of(2), "fused_swiglu requires even last dim");
    let half_dim = last / 2;
    *out_shape.last_mut().unwrap() = half_dim as i32;
    let total: usize = out_shape.iter().map(|&d| d as usize).product();
    let rows = total / half_dim;
    let p = params_i32(&[rows as i32, half_dim as i32]);
    let gx = half_dim.div_ceil(256) * 256;
    with_kernel(
        "h3_fused_swiglu_v2",
        &["hdn", "params"],
        &["out"],
        FUSED_SWIGLU_SRC,
        FUSED_QKV_NORM_ROPE_HEADER,
        |kern| {
            let cfg = KernelConfig::new()?;
            cfg.add_dtype("T", dt)?;
            cfg.add_output(&out_shape, dt)?;
            cfg.set_thread_group(256, 1, 1)?;
            cfg.set_grid(gx as i32, rows as i32, 1)?;
            Ok(kern.apply(&[hdn, &p], &cfg, 1)?.pop().unwrap())
        },
    )
}

// =============================================================================
// 4. Zero-Sync Block-Sparse FlashAttention (`Spark-H3`, D=128)
// =============================================================================
//
// Tiled simdgroup_matrix Block-Sparse FlashAttention v2 (D=128, BQ=32, BK=16, 4 simdgroups).
// Each simdgroup handles 8 Q rows; computes Q@K^T and P@V with `simdgroup_half8x8` tensor ops
// and online FP32 softmax without `take_axis` K/V DRAM copies. Kept behind `H3_SPARK_KERNEL=metal`
// unless it beats MLX Steel SDPA in `parity bench-synth` on the target GPU.
const BLOCK_SPARSE_FLASH_ATTN_SRC: &str = r#"
constexpr uint D = 128;
constexpr uint BQ = 32;
constexpr uint BK = 16;
constexpr uint D_PAD = 128;

uint H = uint(params[0]);
uint S = uint(params[1]);
uint BLOCK_SIZE = uint(params[2]);
uint N_SELECTED = uint(params[3]);
uint Q_GROUP_BLOCKS = uint(params[4]);
float scale = as_type<float>(uint(params[5]));
uint N_BLOCKS = (S + BLOCK_SIZE - 1u) / BLOCK_SIZE;

uint sg = simdgroup_index_in_threadgroup; // 0..3 (8 Q rows per simdgroup -> 32 Q rows/TG)
uint lane = thread_index_in_simdgroup;    // 0..31
uint tid = sg * 32u + lane;               // 0..127

uint q_tile = threadgroup_position_in_grid.x;
uint h_idx = threadgroup_position_in_grid.y;
if (h_idx >= H) return;

uint q_start = q_tile * BQ;
uint hs_off = h_idx * S * D;

// Total threadgroup storage: Qs(8KB) + KVs(4KB) + O_tg(8KB) + S_tg(2KB) + P_tg(1KB) = 23 KB < 32 KB.
threadgroup half Qs[BQ * D_PAD];
threadgroup half KVs[BK * D_PAD];
threadgroup half O_tg[BQ * D_PAD];
threadgroup float S_tg[4 * 8 * BK];
threadgroup half P_tg[4 * 8 * BK];

// Load Q tile [32, 128] scaled into threadgroup half, zero O_tg.
for (uint idx = tid; idx < BQ * D; idx += 128u) {
    uint r = idx >> 7;
    uint c = idx & 127u;
    uint q_row = q_start + r;
    half qv = (q_row < S) ? half(float(q[hs_off + q_row * D + c]) * scale) : 0.0h;
    Qs[idx] = qv;
    O_tg[idx] = 0.0h;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

float m_row[8];
float l_row[8];
#pragma unroll
for (uint r = 0; r < 8; ++r) {
    m_row[r] = -INFINITY;
    l_row[r] = 0.0f;
}

uint sg_q0 = sg * 8u;
uint q_row_0 = min(q_start + sg_q0, S - 1u);
uint q_grp = (q_row_0 / BLOCK_SIZE) / Q_GROUP_BLOCKS;
uint grp_base = q_grp * N_SELECTED;

threadgroup float* s_sg = &S_tg[sg * 8u * BK];
threadgroup half* p_sg = &P_tg[sg * 8u * BK];

for (uint si = 0; si < N_SELECTED; ++si) {
    int kb_i = block_indices[grp_base + si];
    if (kb_i < 0 || uint(kb_i) >= N_BLOCKS) continue;
    uint k_blk0 = uint(kb_i) * BLOCK_SIZE;
    uint k_blk1 = min(k_blk0 + BLOCK_SIZE, S);

    for (uint k0 = k_blk0; k0 < k_blk1; k0 += BK) {
        // Load K tile [16, 128] into KVs.
        for (uint idx = tid; idx < BK * D; idx += 128u) {
            uint kr = idx >> 7;
            uint kc = idx & 127u;
            uint k_row = k0 + kr;
            KVs[idx] = (k_row < k_blk1) ? half(k[hs_off + k_row * D + kc]) : 0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Compute S_sg [8, 16] = Q_sg [8, 128] @ K_tile [16, 128]^T using simdgroup_matrix.
        simdgroup_float8x8 s0 = simdgroup_float8x8(0.0f);
        simdgroup_float8x8 s1 = simdgroup_float8x8(0.0f);
        #pragma unroll
        for (uint d0 = 0; d0 < D; d0 += 8u) {
            simdgroup_half8x8 fq, fk0, fk1;
            simdgroup_load(fq, &Qs[sg_q0 * D_PAD + d0], D_PAD);
            simdgroup_load(fk0, &KVs[0 * D_PAD + d0], D_PAD, ulong2(0, 0), true);
            simdgroup_load(fk1, &KVs[8 * D_PAD + d0], D_PAD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s0, fq, fk0, s0);
            simdgroup_multiply_accumulate(s1, fq, fk1, s1);
        }
        simdgroup_store(s0, s_sg, BK);
        simdgroup_store(s1, s_sg + 8, BK);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // Online softmax across the 16 K columns for each of the 8 Q rows owned by this simdgroup.
        if (lane < 8u) {
            uint r = lane;
            float row_max = m_row[r];
            for (uint kc = 0; kc < BK; ++kc) {
                float sc = (k0 + kc < k_blk1) ? s_sg[r * BK + kc] : -INFINITY;
                row_max = max(row_max, sc);
            }
            float alpha = (m_row[r] == -INFINITY) ? 0.0f : metal::exp(m_row[r] - row_max);
            float row_l = l_row[r] * alpha;
            for (uint kc = 0; kc < BK; ++kc) {
                float p = (k0 + kc < k_blk1) ? metal::exp(s_sg[r * BK + kc] - row_max) : 0.0f;
                p_sg[r * BK + kc] = half(p);
                row_l += p;
            }
            m_row[r] = row_max;
            l_row[r] = row_l;
            threadgroup half* o_row = &O_tg[(sg_q0 + r) * D_PAD];
            for (uint d = 0; d < D; ++d) {
                o_row[d] = half(float(o_row[d]) * alpha);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Load V tile [16, 128] into KVs (safe after barrier).
        for (uint idx = tid; idx < BK * D; idx += 128u) {
            uint vr = idx >> 7;
            uint vc = idx & 127u;
            uint v_row = k0 + vr;
            KVs[idx] = (v_row < k_blk1) ? half(v[hs_off + v_row * D + vc]) : 0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Accumulate O_sg [8, 128] += P_sg [8, 16] @ V_tile [16, 128] in 4 passes of 32 dims.
        simdgroup_half8x8 fp0, fp1;
        simdgroup_load(fp0, p_sg, BK);
        simdgroup_load(fp1, p_sg + 8, BK);
        #pragma unroll
        for (uint d0 = 0; d0 < D; d0 += 32u) {
            simdgroup_half8x8 fo0, fo1, fo2, fo3;
            simdgroup_half8x8 fv0, fv1;
            simdgroup_load(fo0, &O_tg[sg_q0 * D_PAD + d0], D_PAD);
            simdgroup_load(fo1, &O_tg[sg_q0 * D_PAD + d0 + 8u], D_PAD);
            simdgroup_load(fo2, &O_tg[sg_q0 * D_PAD + d0 + 16u], D_PAD);
            simdgroup_load(fo3, &O_tg[sg_q0 * D_PAD + d0 + 24u], D_PAD);

            simdgroup_load(fv0, &KVs[0 * D_PAD + d0], D_PAD);
            simdgroup_load(fv1, &KVs[8 * D_PAD + d0], D_PAD);
            simdgroup_multiply_accumulate(fo0, fp0, fv0, fo0);
            simdgroup_multiply_accumulate(fo0, fp1, fv1, fo0);

            simdgroup_load(fv0, &KVs[0 * D_PAD + d0 + 8u], D_PAD);
            simdgroup_load(fv1, &KVs[8 * D_PAD + d0 + 8u], D_PAD);
            simdgroup_multiply_accumulate(fo1, fp0, fv0, fo1);
            simdgroup_multiply_accumulate(fo1, fp1, fv1, fo1);

            simdgroup_load(fv0, &KVs[0 * D_PAD + d0 + 16u], D_PAD);
            simdgroup_load(fv1, &KVs[8 * D_PAD + d0 + 16u], D_PAD);
            simdgroup_multiply_accumulate(fo2, fp0, fv0, fo2);
            simdgroup_multiply_accumulate(fo2, fp1, fv1, fo2);

            simdgroup_load(fv0, &KVs[0 * D_PAD + d0 + 24u], D_PAD);
            simdgroup_load(fv1, &KVs[8 * D_PAD + d0 + 24u], D_PAD);
            simdgroup_multiply_accumulate(fo3, fp0, fv0, fo3);
            simdgroup_multiply_accumulate(fo3, fp1, fv1, fo3);

            simdgroup_store(fo0, &O_tg[sg_q0 * D_PAD + d0], D_PAD);
            simdgroup_store(fo1, &O_tg[sg_q0 * D_PAD + d0 + 8u], D_PAD);
            simdgroup_store(fo2, &O_tg[sg_q0 * D_PAD + d0 + 16u], D_PAD);
            simdgroup_store(fo3, &O_tg[sg_q0 * D_PAD + d0 + 24u], D_PAD);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Broadcast l_row[0..7] via S_tg and write normalized output rows to DRAM.
if (lane < 8u) {
    s_sg[lane] = (l_row[lane] > 0.0f) ? (1.0f / l_row[lane]) : 0.0f;
}
simdgroup_barrier(mem_flags::mem_threadgroup);
for (uint r = 0; r < 8u; ++r) {
    uint q_row = q_start + sg_q0 + r;
    if (q_row >= S) continue;
    float inv_l = s_sg[r];
    uint dst = hs_off + q_row * D;
    threadgroup half* o_row = &O_tg[(sg_q0 + r) * D_PAD];
    for (uint d = lane; d < D; d += 32u) {
        out[dst + d] = T(float(o_row[d]) * inv_l);
    }
}
"#;

/// Zero-sync Metal Block-Sparse FlashAttention for `[1, H, S, 128]` tensors.
/// `block_indices` is `[n_q_groups, n_selected]` `Int32` (negative entries skipped for dedup).
#[allow(clippy::too_many_arguments)]
pub fn fused_block_sparse_flash_attn(
    q: &Array,
    k: &Array,
    v: &Array,
    block_indices: &Array,
    n_selected: usize,
    scale: f32,
    block_size: usize,
    q_group_blocks: usize,
) -> Result<Array> {
    let shape = q.shape();
    anyhow::ensure!(
        shape.len() == 4 && shape[0] == 1 && shape[3] == 128,
        "fused_block_sparse_flash_attn expects [1, H, S, 128], got {shape:?}"
    );
    let h = shape[1] as usize;
    let s = shape[2] as usize;
    let dt = q.dtype();
    let idx_i32 = if block_indices.dtype() != Dtype::Int32 {
        block_indices.as_dtype(Dtype::Int32)?
    } else {
        block_indices.clone()
    };
    let p = params_i32(&[
        h as i32,
        s as i32,
        block_size as i32,
        n_selected as i32,
        q_group_blocks as i32,
        scale.to_bits() as i32,
    ]);
    let n_q_tiles = s.div_ceil(32) as i32;
    with_kernel(
        "h3_block_sparse_flash_attn_d128_v2",
        &["q", "k", "v", "block_indices", "params"],
        &["out"],
        BLOCK_SPARSE_FLASH_ATTN_SRC,
        FUSED_QUANT_GEMM_HEADER,
        |kern| {
            let cfg = KernelConfig::new()?;
            cfg.add_dtype("T", dt)?;
            cfg.add_output(&[1, h as i32, s as i32, 128], dt)?;
            cfg.set_thread_group(128, 1, 1)?;
            cfg.set_grid(n_q_tiles * 128, h as i32, 1)?;
            Ok(kern
                .apply(&[q, k, v, &idx_i32, &p], &cfg, 1)?
                .pop()
                .unwrap())
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_rs::ops::indexing::IndexOp;

    fn cosine(a: &[f32], b: &[f32]) -> f64 {
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b.iter()) {
            let (xf, yf) = (x as f64, y as f64);
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        dot / (na.sqrt() * nb.sqrt()).max(1e-12)
    }

    fn to_f32_vec(a: &Array) -> Result<Vec<f32>> {
        let f = a.as_dtype(Dtype::Float32)?.contiguous()?.reshape(&[-1])?;
        f.eval()?;
        Ok(f.try_as_slice::<f32>()?.to_vec())
    }

    #[test]
    fn metal_fused_w4a16_and_w8a16_gemm_parity() -> Result<()> {
        crate::apple::init()?;
        for dt in [Dtype::Float16, Dtype::Bfloat16] {
            for (m, n, k, gs) in [(17usize, 37usize, 128usize, 64usize), (96, 64, 256, 128)] {
                let x_f32: Vec<f32> = (0..m * k)
                    .map(|i| (((i * 29 + 7) % 101) as f32 - 50.0) * 0.02)
                    .collect();
                let x = Array::from_slice(&x_f32, &[m as i32, k as i32]).as_dtype(dt)?;
                // W4A16
                let words4: Vec<u32> = (0..n * (k / 8))
                    .map(|i| {
                        let mut w = 0u32;
                        for b in 0..8u32 {
                            w |= ((i as u32 * 5 + b * 3 + 1) & 0xF) << (b * 4);
                        }
                        w
                    })
                    .collect();
                let q4 = Array::from_slice(&words4, &[n as i32, (k / 8) as i32]);
                let ng = k / gs;
                let sc_v: Vec<f32> = (0..n * ng).map(|i| 0.01 + (i % 13) as f32 * 0.004).collect();
                let bi_v: Vec<f32> = (0..n * ng).map(|i| -0.05 + (i % 7) as f32 * 0.01).collect();
                let sc = Array::from_slice(&sc_v, &[n as i32, ng as i32]).as_dtype(Dtype::Float32)?;
                let bi = Array::from_slice(&bi_v, &[n as i32, ng as i32]).as_dtype(Dtype::Float32)?;
                let got4 = fused_w4a16_gemm(&x, &q4, &sc, &bi, gs)?;
                let want4 = mlx_rs::ops::quantized_matmul(&x, &q4, &sc, &bi, true, gs as i32, 4)?;
                let c4 = cosine(&to_f32_vec(&got4)?, &to_f32_vec(&want4)?);
                assert!(c4 >= 0.999, "w4a16 {dt:?} ({m},{n},{k},g{gs}) cos={c4}");

                // W8A16
                let words8: Vec<u32> = (0..n * (k / 4))
                    .map(|i| {
                        let mut w = 0u32;
                        for b in 0..4u32 {
                            w |= ((i as u32 * 17 + b * 29 + 3) & 0xFF) << (b * 8);
                        }
                        w
                    })
                    .collect();
                let q8 = Array::from_slice(&words8, &[n as i32, (k / 4) as i32]);
                let got8 = fused_w8a16_gemm(&x, &q8, &sc, &bi, gs)?;
                let want8 = mlx_rs::ops::quantized_matmul(&x, &q8, &sc, &bi, true, gs as i32, 8)?;
                let c8 = cosine(&to_f32_vec(&got8)?, &to_f32_vec(&want8)?);
                assert!(c8 >= 0.999, "w8a16 {dt:?} ({m},{n},{k},g{gs}) cos={c8}");
            }
        }
        Ok(())
    }

    #[test]
    fn metal_fused_vae_qkv_scale_add_and_swiglu_parity() -> Result<()> {
        crate::apple::init()?;
        let (b, s, h, d, rot) = (2usize, 13usize, 4usize, 64usize, 48usize);
        let half = rot / 2;
        for dt in [Dtype::Float16, Dtype::Bfloat16] {
            let qkv_v: Vec<f32> = (0..b * s * h * 3 * d)
                .map(|i| ((i as f32) * 0.071).sin())
                .collect();
            let qkv = Array::from_slice(&qkv_v, &[(b * s) as i32, h as i32, (3 * d) as i32])
                .as_dtype(dt)?;
            let cos_v: Vec<f32> = (0..b * s * half).map(|i| ((i as f32) * 0.13).cos()).collect();
            let sin_v: Vec<f32> = (0..b * s * half).map(|i| ((i as f32) * 0.13).sin()).collect();
            let cos = Array::from_slice(&cos_v, &[(b * s) as i32, 1, half as i32]);
            let sin = Array::from_slice(&sin_v, &[(b * s) as i32, 1, half as i32]);
            let (qa, ka, va) = fused_qkv_qk_norm_rope_vae(&qkv, &cos, &sin, b, s, h, d, rot, 1e-5)?;
            // Reference
            let q_r = mlx_rs::fast::rms_norm(
                &qkv.as_dtype(Dtype::Float32)?
                    .index((.., .., 0..d as i32)),
                None,
                1e-5,
            )?;
            let a = q_r.index((.., .., 0..half as i32));
            let bb = q_r.index((.., .., half as i32..rot as i32));
            let left = a.multiply(&cos)?.subtract(&bb.multiply(&sin)?)?;
            let right = a.multiply(&sin)?.add(&bb.multiply(&cos)?)?;
            let tail = q_r.index((.., .., rot as i32..d as i32));
            let q_want = mlx_rs::ops::concatenate(&[&left, &right, &tail], 2)?
                .reshape(&[b as i32, s as i32, h as i32, d as i32])?
                .transpose_axes(&[0, 2, 1, 3])?
                .as_dtype(dt)?;
            assert!(cosine(&to_f32_vec(&qa)?, &to_f32_vec(&q_want)?) >= 0.9999);
            assert_eq!(ka.shape(), [b as i32, h as i32, s as i32, d as i32]);
            assert_eq!(va.shape(), [b as i32, h as i32, s as i32, d as i32]);

            // Scale-add + RMSNorm
            let dim = 128usize;
            let base_v: Vec<f32> = (0..5 * dim).map(|i| ((i as f32) * 0.11).cos()).collect();
            let mut delta_v: Vec<f32> = (0..5 * dim).map(|i| ((i as f32) * 0.19).sin()).collect();
            delta_v[3] = f32::NAN;
            let sc_v: Vec<f32> = (0..dim).map(|i| 0.5 + (i % 5) as f32 * 0.1).collect();
            let nw_v: Vec<f32> = (0..dim).map(|i| 0.8 + (i % 7) as f32 * 0.05).collect();
            let base = Array::from_slice(&base_v, &[5, dim as i32]).as_dtype(dt)?;
            let delta = Array::from_slice(&delta_v, &[5, dim as i32]).as_dtype(dt)?;
            let scale = Array::from_slice(&sc_v, &[dim as i32]).as_dtype(dt)?;
            let nw = Array::from_slice(&nw_v, &[dim as i32]).as_dtype(dt)?;
            let (upd, nrm) = fused_scale_add_rmsnorm(&base, &delta, &scale, &nw, 1e-5, 65504.0)?;
            let upd2 = fused_scale_add(&base, &delta, &scale, 65504.0)?;
            let d_clean = mlx_rs::ops::select(&delta.eq(&delta)?, &delta, &Array::from(0.0f32).as_dtype(dt)?)?;
            let want_u = base.add(&d_clean.multiply(&scale)?)?;
            let want_n = mlx_rs::fast::rms_norm(&want_u, Some(&nw), 1e-5)?;
            assert!(cosine(&to_f32_vec(&upd)?, &to_f32_vec(&want_u)?) >= 0.9999);
            assert!(cosine(&to_f32_vec(&upd2)?, &to_f32_vec(&want_u)?) >= 0.9999);
            assert!(cosine(&to_f32_vec(&nrm)?, &to_f32_vec(&want_n)?) >= 0.9999);

            // SwiGLU
            let hdn_v: Vec<f32> = (0..7 * 64).map(|i| ((i as f32) * 0.09).sin() * 2.0).collect();
            let hdn = Array::from_slice(&hdn_v, &[7, 64]).as_dtype(dt)?;
            let got_sw = fused_swiglu(&hdn)?;
            let parts = hdn.split_equal(2, -1)?;
            let want_sw = mlx_rs::nn::silu(&parts[0].as_dtype(Dtype::Float32)?)?
                .multiply(&parts[1].as_dtype(Dtype::Float32)?)?
                .as_dtype(dt)?;
            assert!(cosine(&to_f32_vec(&got_sw)?, &to_f32_vec(&want_sw)?) >= 0.9999);

            // Fused attention output transpose + NaN-zero + clamp
            let mut o_v: Vec<f32> = (0..b * h * s * d).map(|i| ((i as f32) * 0.05).sin()).collect();
            o_v[17] = f32::NAN;
            let o_in = Array::from_slice(&o_v, &[b as i32, h as i32, s as i32, d as i32]).as_dtype(dt)?;
            let got_o = fused_attn_out_clean(&o_in, b, h, s, d, 65504.0)?;
            let o_tr = o_in.transpose_axes(&[0, 2, 1, 3])?.reshape(&[(b * s) as i32, (h * d) as i32])?;
            let want_o = mlx_rs::ops::select(&o_tr.eq(&o_tr)?, &o_tr, &Array::from(0.0f32).as_dtype(dt)?)?;
            assert_eq!(got_o.shape(), [(b * s) as i32, (h * d) as i32]);
            assert!(cosine(&to_f32_vec(&got_o)?, &to_f32_vec(&want_o)?) >= 0.99999);
        }
        Ok(())
    }

    #[test]
    fn metal_block_sparse_flash_attn_matches_dense_when_all_selected() -> Result<()> {
        crate::apple::init()?;
        let (h, s, d, bs) = (4usize, 130usize, 128usize, 64usize);
        let n_blocks = s.div_ceil(bs); // 3
        let idx_v: Vec<i32> = (0..n_blocks).flat_map(|_| [0i32, 1, 2]).collect();
        let block_idx = Array::from_slice(&idx_v, &[n_blocks as i32, 3]);
        for dt in [Dtype::Float16, Dtype::Bfloat16] {
            let mk = |seed: usize| -> Result<Array> {
                let v: Vec<f32> = (0..h * s * d)
                    .map(|i| (((i * 17 + seed) % 97) as f32 - 48.0) * 0.03)
                    .collect();
                Ok(Array::from_slice(&v, &[1, h as i32, s as i32, d as i32]).as_dtype(dt)?)
            };
            let (q, k, v) = (mk(1)?, mk(2)?, mk(3)?);
            let scale = 1.0 / (d as f32).sqrt();
            let got = fused_block_sparse_flash_attn(&q, &k, &v, &block_idx, 3, scale, bs, 1)?;
            let want = mlx_rs::fast::scaled_dot_product_attention(&q, &k, &v, scale, None, None)?;
            let c = cosine(&to_f32_vec(&got)?, &to_f32_vec(&want)?);
            assert!(c >= 0.9995, "block-sparse flash attn {dt:?} cos={c}");
        }
        Ok(())
    }
}
