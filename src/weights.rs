//! ComfyUI checkpoint access: mmapped safetensors, per-tensor placement (GPU / RAM / disk) and the
//! quantized linear layer used by every model (dense, `int8_tensorwise` + ConvRot, `w6a8_int8`, `nvfp4` + AWQ).

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use candle_core::{DType, Device, Tensor, D};
use memmap2::Mmap;

use crate::kernels;

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub dtype: String,
    pub shape: Vec<usize>,
    start: usize,
    end: usize,
}

/// A memory-mapped `.safetensors` file. Raw bytes are only read when a tensor is materialized.
pub struct SafeFile {
    pub path: String,
    fh: std::fs::File,
    mmap: Mmap,
    data_start: usize,
    pub tensors: HashMap<String, TensorInfo>,
    pub metadata: HashMap<String, String>,
}

impl SafeFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Arc<Self>> {
        let path = path.as_ref();
        let file = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
        let mmap = unsafe { Mmap::map(&file)? };
        let n = u64::from_le_bytes(mmap[..8].try_into()?) as usize;
        let header: serde_json::Map<String, serde_json::Value> = serde_json::from_slice(&mmap[8..8 + n])?;
        let mut tensors = HashMap::new();
        let mut metadata = HashMap::new();
        for (k, v) in header {
            if k == "__metadata__" {
                if let Some(m) = v.as_object() {
                    for (mk, mv) in m {
                        metadata.insert(mk.clone(), mv.as_str().map(str::to_string).unwrap_or_else(|| mv.to_string()));
                    }
                }
                continue;
            }
            let dtype = v["dtype"].as_str().unwrap_or_default().to_string();
            let shape = v["shape"].as_array().context("shape")?.iter().map(|x| x.as_u64().unwrap_or(0) as usize).collect();
            let offs = v["data_offsets"].as_array().context("offsets")?;
            let (start, end) = (offs[0].as_u64().unwrap_or(0) as usize, offs[1].as_u64().unwrap_or(0) as usize);
            // some exports keep the ComfyUI checkpoint prefix on the diffusion model's tensors
            let k = k.strip_prefix("model.diffusion_model.").map(str::to_string).unwrap_or(k);
            tensors.insert(k, TensorInfo { dtype, shape, start, end });
        }
        Ok(Arc::new(Self { path: path.display().to_string(), fh: file, mmap, data_start: 8 + n, tensors, metadata }))
    }

    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn info(&self, name: &str) -> Result<&TensorInfo> {
        self.tensors.get(name).with_context(|| format!("tensor {name} not found in {}", self.path))
    }

    pub fn bytes(&self, name: &str) -> Result<&[u8]> {
        let i = self.info(name)?;
        Ok(&self.mmap[self.data_start + i.start..self.data_start + i.end])
    }

    pub fn shape(&self, name: &str) -> Result<Vec<usize>> {
        Ok(self.info(name)?.shape.clone())
    }

    /// Read a tensor's bytes with `pread` into `buf` (large sequential reads, no page faults).
    pub fn read_into(&self, name: &str, buf: &mut [u8]) -> Result<()> {
        use std::os::unix::fs::FileExt;
        let i = self.info(name)?;
        let len = i.end - i.start;
        self.fh.read_exact_at(&mut buf[..len], (self.data_start + i.start) as u64)?;
        Ok(())
    }

    /// Ask the kernel to read a tensor's pages ahead (sequential, asynchronous readahead), so a later
    /// copy doesn't fault them in one page at a time.
    pub fn prefetch(&self, name: &str) {
        if let Ok(i) = self.info(name) {
            let (off, len) = (self.data_start + i.start, i.end - i.start);
            let page = 4096;
            let start = off / page * page;
            let _ = self.mmap.advise_range(memmap2::Advice::WillNeed, start, len + (off - start));
        }
    }

    /// Ask the kernel to release resident page-cache pages for a tensor once a streamed read finishes.
    pub fn evict(&self, name: &str) {
        #[cfg(unix)]
        if let Ok(i) = self.info(name) {
            let (off, len) = (self.data_start + i.start, i.end - i.start);
            let page = 4096;
            let start = off / page * page;
            // Safety: callers invoke `evict` only after any `&[u8]` slice into this range is dropped,
            // and `SafeFile` maps read-only safetensors files.
            let _ = unsafe {
                self.mmap
                    .unchecked_advise_range(memmap2::UncheckedAdvice::DontNeed, start, len + (off - start))
            };
        }
    }

    /// The storage dtype candle uses for a file dtype (int8 and fp8 are kept as raw bytes).
    pub fn storage_dtype(file_dtype: &str) -> Result<DType> {
        Ok(match file_dtype {
            "F32" => DType::F32,
            "F16" => DType::F16,
            "BF16" => DType::BF16,
            "I8" | "U8" | "F8_E4M3" | "BOOL" => DType::U8,
            "U32" => DType::U32,
            "I64" => DType::I64,
            "I32" => DType::I32,
            "F64" => DType::F64,
            d => bail!("unsupported safetensors dtype {d}"),
        })
    }

    /// Load a tensor in its storage dtype onto `dev`.
    pub fn load(&self, name: &str, dev: &Device) -> Result<Tensor> {
        let i = self.info(name)?;
        let dt = Self::storage_dtype(&i.dtype)?;
        let shape = if i.shape.is_empty() { vec![1] } else { i.shape.clone() };
        Ok(Tensor::from_raw_buffer(self.bytes(name)?, dt, &shape, dev)?)
    }

    /// Load and convert to `dtype` (float tensors only).
    pub fn load_as(&self, name: &str, dev: &Device, dtype: DType) -> Result<Tensor> {
        Ok(self.load(name, dev)?.to_dtype(dtype)?)
    }

    pub fn names_with_prefix(&self, prefix: &str) -> Vec<String> {
        let mut v: Vec<_> = self.tensors.keys().filter(|k| k.starts_with(prefix)).cloned().collect();
        v.sort();
        v
    }

    /// Parse the `<prefix>.comfy_quant` JSON blob, if any.
    pub fn comfy_quant(&self, prefix: &str) -> Result<Option<serde_json::Value>> {
        let key = format!("{prefix}.comfy_quant");
        if !self.has(&key) {
            return Ok(None);
        }
        Ok(Some(serde_json::from_slice(self.bytes(&key)?)?))
    }
}

/// Where a weight lives between uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Placement {
    /// Resident on the GPU for the lifetime of the model.
    Gpu,
    /// Copied into process RAM at load, uploaded to the GPU for every use.
    Ram,
    /// Left in the mmapped file (OS page cache), uploaded for every use. Lowest RAM footprint.
    Disk,
}

impl std::fmt::Display for Placement {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Placement::Gpu => "GPU",
            Placement::Ram => "RAM",
            Placement::Disk => "disk",
        })
    }
}

/// A tensor held according to a [`Placement`]; `get` always returns it on the compute device.
#[derive(Clone)]
pub enum Held {
    Dev(Tensor),
    Host(Tensor),
    /// Raw bytes in page-locked RAM, uploaded on the copy stream (overlaps compute).
    Pinned { buf: Arc<PinnedHostSlice<u8>>, shape: Vec<usize> },
    File { file: Arc<SafeFile>, name: String },
    #[cfg(feature = "mlx")]
    Mlx {
        weight: Arc<crate::apple::Int8Weight>,
        shape: Vec<usize>,
        /// Original safetensors location when unmodified, so `demote` returns to `Held::File` and frees Unified Memory.
        origin: Option<(Arc<SafeFile>, String)>,
    },
    #[cfg(feature = "mlx")]
    MlxQ4 {
        weight: Arc<crate::apple::SvdQ4Weight>,
        shape: Vec<usize>,
        /// Original safetensors location `(file, prefix, group_size)` so `demote` returns to `Held::File`.
        origin: Option<(Arc<SafeFile>, String, usize)>,
    },
}

#[cfg(feature = "mlx")]
pub(crate) fn dummy_u8_tensor() -> Result<Tensor> {
    static DUMMY: std::sync::OnceLock<Tensor> = std::sync::OnceLock::new();
    if let Some(t) = DUMMY.get() {
        return Ok(t.clone());
    }
    let t = Tensor::zeros(1, DType::U8, &Device::Cpu)?;
    Ok(DUMMY.get_or_init(|| t).clone())
}

// ---------------------------------------------------------------------------------------------
// Asynchronous uploads: a second CUDA stream per device. cudarc's event tracking makes kernels on
// candle's stream wait for these copies, so callers just enqueue the next layer's upload before
// the current layer's kernels have finished.

#[cfg(feature = "cuda")]
use candle_core::cuda_backend::cudarc::driver::PinnedHostSlice;
#[cfg(feature = "cuda")]
pub use cuda_upload::upload_u8_async;
#[cfg(feature = "cuda")]
use cuda_upload::{pin_bytes, upload_from_file};
#[cfg(feature = "cuda")]
mod cuda_upload {
use candle_core::cuda_backend::cudarc::driver::CudaStream;
use super::*;
use candle_core::cuda_backend::CudaStorage;

fn copy_stream(dev: &candle_core::CudaDevice) -> Result<Arc<CudaStream>> {
    static STREAMS: std::sync::Mutex<Vec<(candle_core::cuda_backend::DeviceId, Arc<CudaStream>)>> = std::sync::Mutex::new(Vec::new());
    let id = dev.id();
    let mut g = STREAMS.lock().unwrap();
    if let Some((_, s)) = g.iter().find(|(o, _)| *o == id) {
        return Ok(s.clone());
    }
    let s = dev.cuda_stream().context().new_stream().map_err(|e| anyhow::anyhow!("new_stream: {e:?}"))?;
    g.push((id, s.clone()));
    Ok(s)
}

/// Hands a prepared storage to candle as the output of a no-op custom op.
struct Adopt(std::sync::Mutex<Option<CudaStorage>>, candle_core::Shape);
impl candle_core::CustomOp1 for Adopt {
    fn name(&self) -> &'static str {
        "adopt"
    }
    fn cpu_fwd(&self, _: &candle_core::CpuStorage, _: &candle_core::Layout) -> candle_core::Result<(candle_core::CpuStorage, candle_core::Shape)> {
        candle_core::bail!("adopt: cuda only")
    }
    fn cuda_fwd(&self, _: &CudaStorage, _: &candle_core::Layout) -> candle_core::Result<(CudaStorage, candle_core::Shape)> {
        Ok((self.0.lock().unwrap().take().expect("adopt used once"), self.1.clone()))
    }
}

/// Upload raw u8 bytes on the copy stream; returns a U8 tensor of `shape` on `dev`.
pub fn upload_u8_async<S: candle_core::cuda_backend::cudarc::driver::HostSlice<u8> + ?Sized>(src: &S, shape: &[usize], dev: &Device) -> Result<Tensor> {
    let cd = match dev {
        Device::Cuda(c) => c,
        _ => bail!("async upload needs a CUDA device"),
    };
    let slice = upload_slice(cd, src)?;
    let storage = CudaStorage::wrap_cuda_slice(slice, cd.clone());
    let seed = Tensor::zeros(1, DType::U8, dev)?;
    Ok(seed.apply_op1_no_bwd(&Adopt(std::sync::Mutex::new(Some(storage)), shape.into()))?)
}

/// Disk -> pinned staging buffer (pread) -> GPU. The staging buffer is reused, so the copy is
/// completed before returning; reads run at disk speed instead of page-fault speed.
pub(super) fn upload_from_file(file: &SafeFile, name: &str, shape: &[usize], dev: &Device) -> Result<Tensor> {
    static STAGING: std::sync::Mutex<Option<PinnedHostSlice<u8>>> = std::sync::Mutex::new(None);
    let Device::Cuda(cd) = dev else { bail!("needs a CUDA device") };
    let len = file.bytes(name)?.len();
    let mut g = STAGING.lock().unwrap();
    if g.as_ref().map(|b| b.len() < len).unwrap_or(true) {
        *g = None;
        *g = Some(unsafe { cd.cuda_stream().context().alloc_pinned::<u8>(len.max(64 << 20)) }.map_err(|e| anyhow::anyhow!("pinned staging: {e:?}"))?);
    }
    let buf = g.as_mut().unwrap();
    let host = unsafe { std::slice::from_raw_parts_mut(buf.as_mut_ptr().map_err(|e| anyhow::anyhow!("{e:?}"))?, len) };
    file.read_into(name, host)?;
    let view = unsafe { std::slice::from_raw_parts(host.as_ptr(), len) };
    let slice = upload_slice(cd, view)?;
    copy_stream(cd)?.synchronize().map_err(|e| anyhow::anyhow!("{e:?}"))?;
    let storage = CudaStorage::wrap_cuda_slice(slice, cd.clone());
    let seed = Tensor::zeros(1, DType::U8, dev)?;
    Ok(seed.apply_op1_no_bwd(&Adopt(std::sync::Mutex::new(Some(storage)), shape.into()))?)
}

/// Allocate on candle's compute stream (so the buffer is freed in order behind every kernel that
/// reads it, including the raw-pointer custom kernels) and copy on the copy stream: the copy waits
/// for the allocation, readers wait for the copy (cudarc's write event on the slice).
fn upload_slice<S: candle_core::cuda_backend::cudarc::driver::HostSlice<u8> + ?Sized>(
    cd: &candle_core::CudaDevice,
    src: &S,
) -> Result<candle_core::cuda_backend::cudarc::driver::CudaSlice<u8>> {
    let main = cd.cuda_stream();
    let copy = copy_stream(cd)?;
    let mut dst = unsafe { main.alloc::<u8>(src.len()) }.map_err(|e| anyhow::anyhow!("alloc: {e:?}"))?;
    let ready = main.record_event(None).map_err(|e| anyhow::anyhow!("{e:?}"))?;
    copy.wait(&ready).map_err(|e| anyhow::anyhow!("{e:?}"))?;
    copy.memcpy_htod(src, &mut dst).map_err(|e| anyhow::anyhow!("upload: {e:?}"))?;
    Ok(dst)
}

pub(super) fn pin_bytes(bytes: &[u8], dev: &Device) -> Option<Arc<PinnedHostSlice<u8>>> {
    let Device::Cuda(cd) = dev else { return None };
    let mut p = unsafe { cd.cuda_stream().context().alloc_pinned::<u8>(bytes.len()) }.ok()?;
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), p.as_mut_ptr().ok()?, bytes.len()) };
    Some(Arc::new(p))
}

}

#[cfg(not(feature = "cuda"))]
fn upload_from_file(file: &SafeFile, name: &str, _: &[usize], dev: &Device) -> Result<Tensor> { file.load(name, dev) }

#[cfg(not(feature = "cuda"))]
fn pin_bytes(_: &[u8], _: &Device) -> Option<Arc<PinnedHostSlice<u8>>> { None }

#[cfg(not(feature = "cuda"))]
#[derive(Clone)]
pub struct PinnedHostSlice<T>(Vec<T>);
#[cfg(not(feature = "cuda"))]
impl<T> PinnedHostSlice<T> {
    fn len(&self) -> usize { self.0.len() }
    fn as_slice(&self) -> Result<&[T]> { Ok(&self.0) }
}
#[cfg(not(feature = "cuda"))]
fn upload_u8_async(src: &PinnedHostSlice<u8>, shape: &[usize], dev: &Device) -> Result<Tensor> { Ok(Tensor::from_slice(&src.0, shape, dev)?) }

impl Held {
    pub fn new(file: &Arc<SafeFile>, name: &str, place: Placement, dev: &Device) -> Result<Self> {
        Ok(match place {
            Placement::Gpu => Held::Dev(file.load(name, dev)?),
            Placement::Ram => {
                let i = file.info(name)?;
                let pinned = if SafeFile::storage_dtype(&i.dtype)? == DType::U8 { pin_bytes(file.bytes(name)?, dev) } else { None };
                match pinned {
                    Some(buf) => Held::Pinned { buf, shape: i.shape.clone() },
                    None => Held::Host(file.load(name, &Device::Cpu)?),
                }
            }
            Placement::Disk => {
                file.info(name)?;
                Held::File { file: file.clone(), name: name.to_string() }
            }
        })
    }

    /// Small tensors (norms, biases, scales) are always kept on the device.
    pub fn small(file: &Arc<SafeFile>, name: &str, dev: &Device) -> Result<Self> {
        Ok(Held::Dev(file.load(name, dev)?))
    }

    pub fn from_tensor(t: Tensor) -> Self {
        Held::Dev(t)
    }

    pub fn get(&self, dev: &Device) -> Result<Tensor> {
        Ok(match self {
            Held::Dev(t) => t.clone(),
            Held::Host(t) => t.to_device(dev)?,
            Held::Pinned { buf, shape } => upload_u8_async(&**buf, shape, dev)?,
            Held::File { file, name } => {
                let i = file.info(name)?;
                if SafeFile::storage_dtype(&i.dtype)? == DType::U8 && dev.is_cuda() {
                    upload_from_file(file, name, &i.shape, dev)?
                } else {
                    file.load(name, dev)?
                }
            }
            #[cfg(feature = "mlx")]
            Held::Mlx { weight, shape, origin } => {
                if let Some((file, name)) = origin {
                    let t = file.load(name, dev)?;
                    if dev.is_metal() {
                        file.evict(name);
                    }
                    t
                } else {
                    Tensor::from_vec(weight.unpack_raw_bytes()?, shape.as_slice(), dev)?
                }
            }
            #[cfg(feature = "mlx")]
            Held::MlxQ4 { weight, .. } => {
                crate::apple::tensor(&weight.dequant_array(mlx_rs::Dtype::Float32)?, dev, DType::F32)?
            }
        })
    }

    pub fn shape(&self) -> Result<Vec<usize>> {
        Ok(match self {
            Held::Dev(t) | Held::Host(t) => t.dims().to_vec(),
            Held::Pinned { shape, .. } => shape.clone(),
            Held::File { file, name } => file.shape(name)?,
            #[cfg(feature = "mlx")]
            Held::Mlx { shape, .. } | Held::MlxQ4 { shape, .. } => shape.clone(),
        })
    }

    pub fn bytes(&self) -> usize {
        match self {
            Held::Dev(t) | Held::Host(t) => t.elem_count() * t.dtype().size_in_bytes(),
            Held::Pinned { buf, .. } => buf.len(),
            Held::File { file, name } => file.bytes(name).map(|b| b.len()).unwrap_or(0),
            #[cfg(feature = "mlx")]
            Held::Mlx { weight, .. } => weight.byte_len(),
            #[cfg(feature = "mlx")]
            Held::MlxQ4 { weight, .. } => weight.byte_len(),
        }
    }

    /// Start reading a disk-held tensor into the page cache (no-op otherwise).
    pub fn prefetch(&self) {
        if let Held::File { file, name } = self {
            file.prefetch(name);
        }
    }

    /// Release page-cache pages for a disk-held tensor (no-op otherwise).
    pub fn evict(&self) {
        if let Held::File { file, name } = self {
            file.evict(name);
        }
    }

    pub fn on_gpu(&self) -> bool {
        #[cfg(feature = "mlx")]
        if matches!(self, Held::Mlx { .. } | Held::MlxQ4 { .. }) {
            return true;
        }
        matches!(self, Held::Dev(_))
    }

    /// Move a device-resident byte tensor (an int8 / fp4 weight) to pinned host memory; its VRAM is
    /// released once the last handle to it drops. Other holders are left alone.
    pub fn demote(&mut self, dev: &Device) -> Result<()> {
        match self {
            Held::Dev(t) if t.dtype() == DType::U8 => {
                let host = t.to_device(&Device::Cpu)?;
                let shape = host.dims().to_vec();
                *self = match pin_bytes(&host.flatten_all()?.to_vec1::<u8>()?, dev) {
                    Some(buf) => Held::Pinned { buf, shape },
                    None => Held::Host(host),
                };
            }
            #[cfg(feature = "mlx")]
            Held::Mlx { weight, shape, origin } => {
                if let Some((file, name)) = origin.take() {
                    *self = Held::File { file, name };
                } else {
                    let bytes = weight.unpack_raw_bytes()?;
                    let host = Tensor::from_vec(bytes, shape.as_slice(), &Device::Cpu)?;
                    *self = Held::Host(host);
                }
            }
            #[cfg(feature = "mlx")]
            Held::MlxQ4 { origin, .. } => {
                if let Some((file, prefix, _)) = origin.take() {
                    *self = Held::File {
                        file,
                        name: format!("{prefix}.weight"),
                    };
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// Upload a host-held tensor back to the device (the inverse of [`demote`](Self::demote)).
    pub fn promote(&mut self, dev: &Device) -> Result<()> {
        if matches!(self, Held::Pinned { .. } | Held::Host(_)) {
            *self = Held::Dev(self.get(dev)?);
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub enum QFormat {
    /// Plain floating point weight.
    Dense,
    /// int8 with f32 per-row (or scalar) scale; ConvRot weights are stored Hadamard-rotated per
    /// `group` input channels, so activations get the same rotation online.
    Int8 { convrot: Option<usize> },
    /// NVFP4 (e2m1 + fp8 e4m3 block-16 scales + f32 global), optional AWQ input smoothing.
    Nvfp4,
    /// ComfyUI W6A8: packed uniform int6 codes, FP8 group scales, per-row scale, and ConvRot.
    W6A8 { group_size: usize, convrot: Option<usize> },
    /// 4-bit MLX affine quantized weights (`uint32` packed) + optional rank-R BF16 SVD outlier branch.
    SvdQ4 { group_size: usize, convrot: Option<usize> },
}

impl QFormat {
    pub(crate) fn convrot(&self) -> Option<usize> {
        match self {
            Self::Int8 { convrot } | Self::W6A8 { convrot, .. } | Self::SvdQ4 { convrot, .. } => *convrot,
            _ => None,
        }
    }

    pub fn is_4bit(&self) -> bool {
        matches!(self, Self::Nvfp4 | Self::SvdQ4 { .. })
    }
}

/// A low-rank delta `scale * B @ A` added to a linear layer's output.
#[derive(Clone)]
pub struct LoraDelta {
    pub a: Tensor, // [r, in]
    pub b: Tensor, // [out, r]
    pub scale: f64,
    #[cfg(feature = "mlx")]
    pub mlx_cache: std::cell::RefCell<
        Option<(mlx_rs::Dtype, mlx_rs::Array, mlx_rs::Array, mlx_rs::Array)>,
    >,
}

/// A layer's stored weight tensors on the device (see [`QLinear::fetch`]).
#[derive(Clone)]
pub struct Raw {
    pub w: Tensor,
    pub bs: Option<Tensor>,
    #[cfg(feature = "mlx")]
    pub mlx: Option<std::sync::Arc<crate::apple::Int8Weight>>,
    #[cfg(feature = "mlx")]
    pub mlx_q4: Option<std::sync::Arc<crate::apple::SvdQ4Weight>>,
}

impl Raw {
    /// Output rows `[r0, r0 + n)` of an int8 weight (pairs with [`QLinear::rows`]).
    pub fn rows(&self, r0: usize, n: usize) -> Result<Raw> {
        if self.bs.is_some() {
            bail!("row slices of block-scaled weights are not supported");
        }
        #[cfg(feature = "mlx")]
        if self.mlx.is_some() || self.mlx_q4.is_some() {
            bail!("row slices of pre-packed MLX weights are not supported");
        }
        Ok(Raw {
            w: self.w.narrow(0, r0, n)?,
            bs: None,
            #[cfg(feature = "mlx")]
            mlx: None,
            #[cfg(feature = "mlx")]
            mlx_q4: None,
        })
    }
}

#[derive(Clone)]
pub struct QLinear {
    pub name: String,
    pub fmt: QFormat,
    pub weight: Held,
    pub scale: Option<Held>,
    pub block_scale: Option<Held>,
    pub pre_quant_scale: Option<Tensor>,
    pub bias: Option<Tensor>,
    pub out_features: usize,
    pub in_features: usize,
    pub loras: Vec<LoraDelta>,
    /// Output rows reordered to (gate, up) pairs: `[g0, u0, g1, u1, ...]` (fused swiglu GEMM).
    pub interleaved: bool,
    /// Cached per-row (or scalar) f32 scales on CPU so disk prefetching never touches Metal.
    #[cfg(feature = "mlx")]
    pub(crate) scale_cpu: Option<Arc<Vec<f32>>>,
    /// Cached NVFP4 global scale scalar so disk prefetching never touches Metal.
    #[cfg(feature = "mlx")]
    pub(crate) nvfp4_global_scale: Option<f32>,
}

/// Normalized regular Hadamard matrix (ConvRot): Kronecker powers of the 4x4 regular Hadamard.
pub fn hadamard(size: usize, dev: &Device, dtype: DType) -> Result<Tensor> {
    let h4: [f32; 16] = [1., 1., 1., -1., 1., 1., -1., 1., 1., -1., 1., 1., -1., 1., 1., 1.];
    let mut h = h4.to_vec();
    let mut n = 4;
    while n < size {
        let mut out = vec![0f32; n * 4 * n * 4];
        for i in 0..n {
            for j in 0..n {
                for a in 0..4 {
                    for b in 0..4 {
                        out[(i * 4 + a) * (n * 4) + j * 4 + b] = h[i * n + j] * h4[a * 4 + b];
                    }
                }
            }
        }
        h = out;
        n *= 4;
    }
    if n != size {
        bail!("ConvRot group size {size} is not a power of 4");
    }
    let norm = (size as f32).sqrt();
    let h: Vec<f32> = h.into_iter().map(|v| v / norm).collect();
    Ok(Tensor::from_vec(h, (size, size), dev)?.to_dtype(dtype)?)
}

thread_local! {
    static HADAMARD: std::cell::RefCell<HashMap<(usize, String), Tensor>> = Default::default();
}

fn cached_hadamard(size: usize, dev: &Device, dtype: DType) -> Result<Tensor> {
    let key = (size, format!("{:?}{:?}", dev.location(), dtype));
    if let Some(h) = HADAMARD.with(|c| c.borrow().get(&key).cloned()) {
        return Ok(h);
    }
    let h = hadamard(size, dev, dtype)?;
    HADAMARD.with(|c| c.borrow_mut().insert(key, h.clone()));
    Ok(h)
}

/// Rotate the last dim of `x` group-wise by the ConvRot Hadamard.
pub fn rotate_activation(x: &Tensor, group: usize) -> Result<Tensor> {
    if x.dim(D::Minus1)? % group != 0 {
        bail!("ConvRot group {group} does not divide {:?}", x.dims());
    }
    let h = cached_hadamard(group, x.device(), x.dtype())?;
    let n = x.elem_count() / group;
    Ok(x.contiguous()?.reshape((n, group))?.matmul(&h)?.reshape(x.shape())?)
}

#[cfg(feature = "mlx")]
fn load_svdq4_from_file(
    file: &SafeFile,
    prefix: &str,
    group_size: usize,
) -> Result<crate::apple::SvdQ4Weight> {
    let arr_from = |key: &str| -> Result<mlx_rs::Array> {
        let info = file.info(key)?;
        let a = crate::apple::array_from_safetensors_bytes(file.bytes(key)?, &info.dtype, &info.shape)?;
        file.evict(key);
        Ok(a)
    };
    let q = arr_from(&format!("{prefix}.weight"))?;
    let scales = arr_from(&format!("{prefix}.scales"))?;
    let biases = arr_from(&format!("{prefix}.biases"))?;
    let svd_pair = [
        (format!("{prefix}.lora_down"), format!("{prefix}.lora_up")),
        (format!("{prefix}.svd_a"), format!("{prefix}.svd_b")),
        (format!("{prefix}.lora_A.weight"), format!("{prefix}.lora_B.weight")),
    ]
    .into_iter()
    .find(|(a, b)| file.has(a) && file.has(b));
    let (svd_down, svd_up) = match svd_pair {
        Some((da, ub)) => (Some(arr_from(&da)?), Some(arr_from(&ub)?)),
        None => (None, None),
    };
    crate::apple::SvdQ4Weight::from_mlx_arrays(q, scales, biases, group_size, svd_down, svd_up)
}

impl QLinear {
    /// Load `<prefix>.weight` (+ quantization side tensors, + `<prefix>.bias`) from a ComfyUI file.
    pub fn load(file: &Arc<SafeFile>, prefix: &str, place: Placement, dev: &Device, compute: DType) -> Result<Self> {
        let wname = format!("{prefix}.weight");
        let winfo = file.info(&wname)?;
        let wshape = winfo.shape.clone();
        let conf = file.comfy_quant(prefix)?;
        let bias_name = format!("{prefix}.bias");
        let bias = if file.has(&bias_name) { Some(file.load_as(&bias_name, dev, DType::F32)?) } else { None };
        let fmt_name = conf.as_ref().and_then(|c| c["format"].as_str().map(str::to_string));
        let is_u32_q4 = fmt_name.is_none()
            && winfo.dtype == "U32"
            && file.has(&format!("{prefix}.scales"))
            && file.has(&format!("{prefix}.biases"));
        let effective_fmt = if is_u32_q4 { Some("mlx_q4") } else { fmt_name.as_deref() };
        let (fmt, scale, block_scale, pqs, in_features) = match effective_fmt {
            None => (QFormat::Dense, None, None, None, wshape[1]),
            Some("int8_tensorwise") => {
                let c = conf.as_ref().unwrap();
                let convrot = if c["convrot"].as_bool().unwrap_or(false) {
                    Some(c["convrot_groupsize"].as_u64().unwrap_or(256) as usize)
                } else {
                    None
                };
                let s = Held::small(file, &format!("{prefix}.weight_scale"), dev)?;
                (QFormat::Int8 { convrot }, Some(s), None, None, wshape[1])
            }
            Some("w6a8_int8") => {
                if wshape[1] % 3 != 0 {
                    bail!("{prefix}: W6A8 packed width {} is not divisible by 3", wshape[1]);
                }
                let c = conf.as_ref().unwrap();
                let group_size = c["group_size"].as_u64().unwrap_or(16) as usize;
                let convrot = if c["convrot"].as_bool().unwrap_or(false) {
                    Some(c["convrot_groupsize"].as_u64().unwrap_or(256) as usize)
                } else {
                    None
                };
                let s = Held::small(file, &format!("{prefix}.weight_s_channel"), dev)?;
                let gs = Held::small(file, &format!("{prefix}.weight_s_rel"), dev)?;
                (QFormat::W6A8 { group_size, convrot }, Some(s), Some(gs), None, wshape[1] * 4 / 3)
            }
            Some("nvfp4") => {
                let g = Held::small(file, &format!("{prefix}.weight_scale_2"), dev)?;
                let bs = Held::new(file, &format!("{prefix}.weight_scale"), place, dev)?;
                let pq_name = format!("{prefix}.pre_quant_scale");
                let pq = if file.has(&pq_name) { Some(file.load_as(&pq_name, dev, compute)?) } else { None };
                (QFormat::Nvfp4, Some(g), Some(bs), pq, wshape[1] * 2)
            }
            Some("svdquant_int4" | "mlx_q4") => {
                let in_f = wshape[1] * 8;
                let scales_shape = file.shape(&format!("{prefix}.scales"))?;
                let inferred_gs = in_f / scales_shape.get(1).copied().unwrap_or(1).max(1);
                let group_size = conf
                    .as_ref()
                    .and_then(|c| c["group_size"].as_u64())
                    .map(|g| g as usize)
                    .unwrap_or(inferred_gs);
                let convrot = conf.as_ref().and_then(|c| {
                    if c["convrot"].as_bool().unwrap_or(false) {
                        Some(c["convrot_groupsize"].as_u64().unwrap_or(256) as usize)
                    } else {
                        None
                    }
                });
                (QFormat::SvdQ4 { group_size, convrot }, None, None, None, in_f)
            }
            Some(f) => bail!("{prefix}: unsupported quantization format {f}"),
        };
        #[cfg(feature = "mlx")]
        let scale_cpu = if matches!(fmt, QFormat::Int8 { .. }) && in_features % 64 == 0 {
            let v = file
                .load_as(&format!("{prefix}.weight_scale"), &Device::Cpu, DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            Some(Arc::new(v))
        } else {
            None
        };
        #[cfg(feature = "mlx")]
        let nvfp4_global_scale = if matches!(fmt, QFormat::Nvfp4) {
            let g = file
                .load_as(&format!("{prefix}.weight_scale_2"), &Device::Cpu, DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?[0];
            Some(g)
        } else {
            None
        };
        #[cfg(feature = "mlx")]
        let weight = if place == Placement::Gpu
            && dev.is_metal()
            && matches!(fmt, QFormat::Int8 { .. })
            && in_features % 64 == 0
        {
            let scales = scale_cpu.as_ref().unwrap();
            let packed = {
                let bytes = file.bytes(&wname)?;
                crate::apple::Int8Weight::from_raw_bytes(bytes, wshape[0], in_features, scales)?
            };
            file.evict(&wname);
            Held::Mlx {
                weight: Arc::new(packed),
                shape: wshape.clone(),
                origin: Some((file.clone(), wname)),
            }
        } else if let QFormat::SvdQ4 { group_size, .. } = fmt {
            if place == Placement::Gpu {
                if !dev.is_metal() {
                    bail!("{prefix}: SvdQ4 4-bit weights require the Apple Silicon MLX backend");
                }
                let svdq = load_svdq4_from_file(file, prefix, group_size)?;
                Held::MlxQ4 {
                    weight: Arc::new(svdq),
                    shape: wshape.clone(),
                    origin: Some((file.clone(), prefix.to_string(), group_size)),
                }
            } else {
                Held::File {
                    file: file.clone(),
                    name: wname,
                }
            }
        } else {
            Held::new(file, &wname, place, dev)?
        };
        #[cfg(not(feature = "mlx"))]
        let weight = {
            if matches!(fmt, QFormat::SvdQ4 { .. }) {
                bail!("{prefix}: SvdQ4 4-bit weights require the Apple Silicon MLX backend");
            }
            Held::new(file, &wname, place, dev)?
        };
        Ok(Self {
            name: prefix.to_string(),
            fmt,
            weight,
            scale,
            block_scale,
            pre_quant_scale: pqs,
            bias,
            out_features: wshape[0],
            in_features,
            loras: vec![],
            interleaved: false,
            #[cfg(feature = "mlx")]
            scale_cpu,
            #[cfg(feature = "mlx")]
            nvfp4_global_scale,
        })
    }

    /// This layer restricted to output rows `[r0, r0 + n)`: the same linear for a head group of a fused
    /// projection, to run against [`Raw::rows`]. Needs no LoRA deltas and a plain (int8 / dense) weight.
    pub fn rows(&self, r0: usize, n: usize, dev: &Device) -> Result<QLinear> {
        if !self.loras.is_empty() || self.interleaved || self.block_scale.is_some() {
            bail!("{}: cannot slice rows of this layer", self.name);
        }
        let mut l = self.clone();
        l.out_features = n;
        if let Some(sc) = &self.scale {
            let t = sc.get(dev)?;
            if t.elem_count() == self.out_features {
                let rows = t.flatten_all()?.narrow(0, r0, n)?.contiguous()?;
                l.scale = Some(Held::from_tensor(if t.rank() == 2 { rows.reshape((n, 1))? } else { rows }));
            }
        }
        l.bias = self.bias.as_ref().map(|b| b.narrow(0, r0, n).and_then(|t| t.contiguous())).transpose()?;
        #[cfg(feature = "mlx")]
        if let Some(sc) = &self.scale_cpu {
            if sc.len() == self.out_features {
                l.scale_cpu = Some(Arc::new(sc[r0..r0 + n].to_vec()));
            }
        }
        Ok(l)
    }

    pub fn weight_bytes(&self) -> usize {
        self.weight.bytes() + self.block_scale.as_ref().map(|b| b.bytes()).unwrap_or(0)
    }

    /// Readahead for disk-held weights (see [`SafeFile::prefetch`]).
    pub fn prefetch(&self) {
        self.weight.prefetch();
        if let Some(b) = &self.block_scale {
            b.prefetch();
        }
    }

    /// Extract a `Send + Sync` disk-packing descriptor if this layer is disk-held int8 or SvdQ4 on Metal.
    #[cfg(feature = "mlx")]
    pub(crate) fn disk_spec(&self) -> Option<DiskLinearSpec> {
        if matches!(self.fmt, QFormat::Int8 { .. }) && self.in_features % 64 == 0 {
            if let (Held::File { file, name }, Some(scales)) = (&self.weight, &self.scale_cpu) {
                return Some(DiskLinearSpec::Int8 {
                    file: file.clone(),
                    name: name.clone(),
                    n: self.out_features,
                    k: self.in_features,
                    scales: scales.clone(),
                });
            }
        } else if let QFormat::SvdQ4 { group_size, .. } = self.fmt {
            if let Held::File { file, .. } = &self.weight {
                return Some(DiskLinearSpec::SvdQ4 {
                    file: file.clone(),
                    prefix: self.name.clone(),
                    group_size,
                });
            }
        }
        None
    }

    /// Extract a `Send + Sync` NVFP4 disk-decoding descriptor for background text prefetcher.
    #[cfg(feature = "mlx")]
    pub(crate) fn disk_nvfp4_spec(&self) -> Option<DiskNvfp4Spec> {
        if matches!(self.fmt, QFormat::Nvfp4) {
            if let (
                Held::File { file, name: w_name },
                Some(Held::File { name: bs_name, .. }),
                Some(global_scale),
            ) = (&self.weight, &self.block_scale, self.nvfp4_global_scale)
            {
                return Some(DiskNvfp4Spec {
                    file: file.clone(),
                    weight_name: w_name.clone(),
                    bs_name: bs_name.clone(),
                    global_scale,
                    n: self.out_features,
                    kp: self.in_features / 2,
                });
            }
        }
        None
    }

    #[cfg(feature = "mlx")]
    fn scales_cow(&self, dev: &Device) -> Result<std::borrow::Cow<'_, [f32]>> {
        if let Some(sc) = &self.scale_cpu {
            return Ok(std::borrow::Cow::Borrowed(sc.as_slice()));
        }
        Ok(std::borrow::Cow::Owned(
            self.scale
                .as_ref()
                .context("int8 scale missing")?
                .get(dev)?
                .to_device(&Device::Cpu)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?,
        ))
    }

    #[cfg(feature = "mlx")]
    pub(crate) fn scales_vec(&self, dev: &Device) -> Result<Vec<f32>> {
        Ok(self.scales_cow(dev)?.into_owned())
    }

    /// Start uploading the stored weight (async for streamed int8 / nvfp4 weights).
    pub fn fetch(&self, dev: &Device) -> Result<Raw> {
        #[cfg(feature = "mlx")]
        if let QFormat::SvdQ4 { group_size, .. } = self.fmt {
            if dev.is_metal() {
                match &self.weight {
                    Held::MlxQ4 { weight, .. } => {
                        return Ok(Raw {
                            w: dummy_u8_tensor()?,
                            bs: None,
                            mlx: None,
                            mlx_q4: Some(weight.clone()),
                        });
                    }
                    Held::File { file, .. } => {
                        let svdq = load_svdq4_from_file(file, &self.name, group_size)?;
                        return Ok(Raw {
                            w: dummy_u8_tensor()?,
                            bs: None,
                            mlx: None,
                            mlx_q4: Some(Arc::new(svdq)),
                        });
                    }
                    _ => {}
                }
            }
        }
        #[cfg(feature = "mlx")]
        if matches!(self.fmt, QFormat::Int8 { .. }) && dev.is_metal() && self.in_features % 64 == 0 {
            match &self.weight {
                Held::Mlx { weight, .. } => {
                    return Ok(Raw {
                        w: dummy_u8_tensor()?,
                        bs: None,
                        mlx: Some(weight.clone()),
                        mlx_q4: None,
                    });
                }
                Held::File { file, name } => {
                    let scales = self.scales_cow(dev)?;
                    let packed = {
                        let bytes = file.bytes(name)?;
                        crate::apple::Int8Weight::from_raw_bytes(bytes, self.out_features, self.in_features, &scales)?
                    };
                    self.weight.evict();
                    return Ok(Raw {
                        w: dummy_u8_tensor()?,
                        bs: None,
                        mlx: Some(Arc::new(packed)),
                        mlx_q4: None,
                    });
                }
                Held::Host(t) => {
                    let bytes = t.flatten_all()?.to_vec1::<u8>()?;
                    let scales = self.scales_cow(dev)?;
                    let packed = crate::apple::Int8Weight::from_raw_bytes(&bytes, self.out_features, self.in_features, &scales)?;
                    return Ok(Raw {
                        w: dummy_u8_tensor()?,
                        bs: None,
                        mlx: Some(Arc::new(packed)),
                        mlx_q4: None,
                    });
                }
                _ => {}
            }
        }
        Ok(Raw {
            w: self.weight.get(dev)?,
            bs: self.block_scale.as_ref().map(|b| b.get(dev)).transpose()?,
            #[cfg(feature = "mlx")]
            mlx: None,
            #[cfg(feature = "mlx")]
            mlx_q4: None,
        })
    }

    pub fn demote(&mut self, dev: &Device) -> Result<()> {
        self.weight.demote(dev)
    }

    pub fn promote(&mut self, dev: &Device) -> Result<()> {
        #[cfg(feature = "mlx")]
        if dev.is_metal() {
            if let QFormat::SvdQ4 { group_size, .. } = self.fmt {
                match &self.weight {
                    Held::MlxQ4 { .. } => return Ok(()),
                    Held::File { file, .. } => {
                        let svdq = load_svdq4_from_file(file, &self.name, group_size)?;
                        self.weight = Held::MlxQ4 {
                            weight: Arc::new(svdq),
                            shape: vec![self.out_features, self.in_features / 8],
                            origin: Some((file.clone(), self.name.clone(), group_size)),
                        };
                        return Ok(());
                    }
                    _ => {}
                }
            }
        }
        #[cfg(feature = "mlx")]
        if dev.is_metal() && matches!(self.fmt, QFormat::Int8 { .. }) && self.in_features % 64 == 0 {
            match &self.weight {
                Held::Mlx { .. } => return Ok(()),
                Held::File { file, name } => {
                    let packed = {
                        let sc = self.scales_cow(dev)?;
                        let bytes = file.bytes(name)?;
                        crate::apple::Int8Weight::from_raw_bytes(bytes, self.out_features, self.in_features, &sc)?
                    };
                    file.evict(name);
                    self.weight = Held::Mlx {
                        weight: Arc::new(packed),
                        shape: vec![self.out_features, self.in_features],
                        origin: Some((file.clone(), name.clone())),
                    };
                    return Ok(());
                }
                Held::Host(t) => {
                    let bytes = t.flatten_all()?.to_vec1::<u8>()?;
                    let shape = t.dims().to_vec();
                    let packed = {
                        let sc = self.scales_cow(dev)?;
                        crate::apple::Int8Weight::from_raw_bytes(&bytes, self.out_features, self.in_features, &sc)?
                    };
                    self.weight = Held::Mlx {
                        weight: Arc::new(packed),
                        shape,
                        origin: None,
                    };
                    return Ok(());
                }
                _ => {}
            }
        }
        self.weight.promote(dev)
    }

    /// Dequantized `[out, in]` weight in `dtype` on `dev`. For ConvRot weights this is still in the
    /// rotated basis (the caller rotates its activations).
    pub fn dequant(&self, dev: &Device, dtype: DType) -> Result<Tensor> {
        #[cfg(feature = "mlx")]
        if let QFormat::SvdQ4 { group_size, .. } = self.fmt {
            if dev.is_metal() {
                return match &self.weight {
                    Held::MlxQ4 { weight, .. } => {
                        crate::apple::tensor(&weight.dequant_array(mlx_rs::Dtype::Float32)?, dev, dtype)
                    }
                    Held::File { file, .. } => {
                        let svdq = load_svdq4_from_file(file, &self.name, group_size)?;
                        crate::apple::tensor(&svdq.dequant_array(mlx_rs::Dtype::Float32)?, dev, dtype)
                    }
                    _ => bail!("{}: unsupported SvdQ4 weight holder", self.name),
                };
            }
        }
        let raw = Raw {
            w: self.weight.get(dev)?,
            bs: self.block_scale.as_ref().map(|b| b.get(dev)).transpose()?,
            #[cfg(feature = "mlx")]
            mlx: None,
            #[cfg(feature = "mlx")]
            mlx_q4: None,
        };
        let out = self.dequant_raw(&raw, dev, dtype)?;
        #[cfg(feature = "mlx")]
        if dev.is_metal() {
            self.weight.evict();
            if let Some(b) = &self.block_scale {
                b.evict();
            }
        }
        Ok(out)
    }

    pub fn dequant_raw(&self, raw: &Raw, dev: &Device, dtype: DType) -> Result<Tensor> {
        let w = &raw.w;
        Ok(match &self.fmt {
            QFormat::Dense => w.to_dtype(dtype)?,
            QFormat::Int8 { .. } => kernels::dequant_i8(w, &self.scale.as_ref().unwrap().get(dev)?, dtype)?,
            QFormat::W6A8 { group_size, .. } => kernels::dequant_w6(
                w,
                raw.bs.as_ref().context("W6A8 group scales missing")?,
                &self.scale.as_ref().unwrap().get(dev)?,
                *group_size,
                dtype,
            )?,
            QFormat::Nvfp4 => kernels::dequant_nvfp4(w, raw.bs.as_ref().unwrap(), &self.scale.as_ref().unwrap().get(dev)?, dtype)?,
            QFormat::SvdQ4 { .. } => {
                #[cfg(feature = "mlx")]
                if let Some(q4) = &raw.mlx_q4 {
                    return crate::apple::tensor(&q4.dequant_array(mlx_rs::Dtype::Float32)?, dev, dtype);
                }
                bail!("{}: SvdQ4 dequant_raw requires MLX backend", self.name);
            }
        })
    }

    /// Dequantized weight in the plain (unrotated) basis.
    pub fn dequant_plain(&self, dev: &Device, dtype: DType) -> Result<Tensor> {
        let w = self.dequant(dev, DType::F32)?;
        let w = match self.fmt.convrot() { Some(g) => rotate_activation(&w, g)?, None => w };
        Ok(w.to_dtype(dtype)?)
    }

    /// `y = x @ W^T + b` (+ LoRA), processing at most `chunk` rows of `x` per GEMM.
    pub fn forward_chunked(&self, x: &Tensor, chunk: usize) -> Result<Tensor> {
        #[cfg(feature = "cuda")]
        if x.device().is_cuda() && matches!(self.fmt, QFormat::W6A8 { .. }) && int8_enabled() {
            return self.forward_raw(x, &self.fetch(x.device())?, chunk);
        }
        #[cfg(feature = "mlx")]
        if x.device().is_metal()
            && (matches!(self.fmt, QFormat::SvdQ4 { .. })
                || (matches!(self.fmt, QFormat::Int8 { .. } | QFormat::W6A8 { .. }) && self.in_features % 64 == 0))
        {
            return self.forward_raw(x, &self.fetch(x.device())?, chunk);
        }
        let w = self.dequant(x.device(), x.dtype())?;
        self.apply(x, &w, chunk)
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.forward_chunked(x, usize::MAX)
    }

    /// Apply with an already dequantized weight (see [`QLinear::dequant`]).
    pub fn apply(&self, x: &Tensor, w: &Tensor, chunk: usize) -> Result<Tensor> {
        let dims = x.dims().to_vec();
        let k = *dims.last().unwrap();
        let rows = x.elem_count() / k;
        let x2 = x.reshape((rows, k))?;
        let x2 = match &self.pre_quant_scale {
            Some(s) => x2.broadcast_mul(&s.to_dtype(x.dtype())?)?,
            None => x2,
        };
        let wt = w.t()?;
        let mut outs = vec![];
        let chunk = chunk.max(1);
        let mut start = 0;
        while start < rows {
            let n = chunk.min(rows - start);
            let xc = x2.narrow(0, start, n)?;
            let xr = match self.fmt.convrot() { Some(g) => rotate_activation(&xc, g)?, None => xc.clone() };
            let mut y = xr.matmul(&wt)?;
            if let Some(b) = &self.bias {
                y = y.broadcast_add(&b.to_dtype(y.dtype())?)?;
            }
            for l in &self.loras {
                let a = l.a.to_dtype(x.dtype())?;
                let b = l.b.to_dtype(x.dtype())?;
                let d = xc.matmul(&a.t()?)?.matmul(&b.t()?)?;
                y = (y + (d * l.scale)?)?;
            }
            outs.push(y);
            start += n;
        }
        let y = if outs.len() == 1 { outs.pop().unwrap() } else { Tensor::cat(&outs, 0)? };
        let mut od = dims;
        *od.last_mut().unwrap() = self.out_features;
        Ok(y.reshape(od)?)
    }
}

/// Pre-packed/copied CPU weight ready for zero-stall MLX array upload.
#[cfg(feature = "mlx")]
pub(crate) enum PackedLinearCpu {
    Int8(crate::apple::PackedInt8Cpu),
    SvdQ4(crate::apple::PackedSvdQ4Cpu),
}

/// Pure CPU/mmap descriptor for background SSD prefetching (strictly `Send + Sync`, zero Metal/MLX handles).
#[cfg(feature = "mlx")]
pub(crate) enum DiskLinearSpec {
    Int8 {
        file: Arc<SafeFile>,
        name: String,
        n: usize,
        k: usize,
        scales: Arc<Vec<f32>>,
    },
    SvdQ4 {
        file: Arc<SafeFile>,
        prefix: String,
        group_size: usize,
    },
}

#[cfg(feature = "mlx")]
impl DiskLinearSpec {
    pub fn prefetch(&self) {
        match self {
            Self::Int8 { file, name, .. } => file.prefetch(name),
            Self::SvdQ4 { file, prefix, .. } => {
                file.prefetch(&format!("{prefix}.weight"));
                file.prefetch(&format!("{prefix}.scales"));
                file.prefetch(&format!("{prefix}.biases"));
            }
        }
    }

    pub fn pack_cpu(&self) -> Result<PackedLinearCpu> {
        match self {
            Self::Int8 { file, name, n, k, scales } => {
                let packed = {
                    let bytes = file.bytes(name)?;
                    crate::apple::Int8Weight::pack_cpu(bytes, *n, *k, (**scales).clone())?
                };
                file.evict(name);
                Ok(PackedLinearCpu::Int8(packed))
            }
            Self::SvdQ4 { file, prefix, group_size } => {
                let take = |key: &str| -> Result<(Vec<u8>, String, Vec<usize>)> {
                    let info = file.info(key)?;
                    let bytes = file.bytes(key)?.to_vec();
                    file.evict(key);
                    Ok((bytes, info.dtype.clone(), info.shape.clone()))
                };
                let (q_bytes, _, q_shape) = take(&format!("{prefix}.weight"))?;
                let (scales_bytes, scales_dtype, scales_shape) = take(&format!("{prefix}.scales"))?;
                let (biases_bytes, biases_dtype, biases_shape) = take(&format!("{prefix}.biases"))?;
                let svd_pair = [
                    (format!("{prefix}.lora_down"), format!("{prefix}.lora_up")),
                    (format!("{prefix}.svd_a"), format!("{prefix}.svd_b")),
                    (format!("{prefix}.lora_A.weight"), format!("{prefix}.lora_B.weight")),
                ]
                .into_iter()
                .find(|(a, b)| file.has(a) && file.has(b));
                let (svd_down, svd_up) = match svd_pair {
                    Some((da, ub)) => (Some(take(&da)?), Some(take(&ub)?)),
                    None => (None, None),
                };
                Ok(PackedLinearCpu::SvdQ4(crate::apple::PackedSvdQ4Cpu {
                    q_bytes,
                    q_shape,
                    scales_bytes,
                    scales_dtype,
                    scales_shape,
                    biases_bytes,
                    biases_dtype,
                    biases_shape,
                    svd_down,
                    svd_up,
                    group_size: *group_size,
                }))
            }
        }
    }
}

/// Prefetched NVFP4 payload produced by the background CPU thread for MLX text layers.
#[cfg(feature = "mlx")]
pub(crate) enum PrefetchedNvfp4 {
    GpuParts {
        q_bytes: Vec<u8>,
        scales: Vec<f32>,
        n: usize,
        kp: usize,
    },
    CpuBf16(Vec<u8>),
}

/// Pure CPU/mmap NVFP4 descriptor for background Qwen3-VL prefetcher (`Send + Sync`, zero Metal/MLX handles).
#[cfg(feature = "mlx")]
pub(crate) struct DiskNvfp4Spec {
    pub file: Arc<SafeFile>,
    pub weight_name: String,
    pub bs_name: String,
    pub global_scale: f32,
    pub n: usize,
    pub kp: usize,
}

#[cfg(feature = "mlx")]
impl DiskNvfp4Spec {
    pub fn prefetch(&self) {
        self.file.prefetch(&self.weight_name);
        self.file.prefetch(&self.bs_name);
    }

    pub fn decode_bf16_cpu(&self) -> Result<Vec<u8>> {
        let q_bytes = self.file.bytes(&self.weight_name)?;
        let bs_bytes = self.file.bytes(&self.bs_name)?;
        let out = crate::kernels::dequant_nvfp4_slices_bf16_bytes(
            q_bytes,
            bs_bytes,
            self.global_scale,
            self.n,
            self.kp,
        )?;
        self.file.evict(&self.weight_name);
        self.file.evict(&self.bs_name);
        Ok(out)
    }

    pub fn prefetch_decode_cpu(&self) -> Result<PrefetchedNvfp4> {
        if crate::apple::gpu_nvfp4_enabled() && (2 * self.kp) % 16 == 0 {
            let raw_q = self.file.bytes(&self.weight_name)?;
            anyhow::ensure!(
                raw_q.len() >= self.n * self.kp,
                "NVFP4 weight buffer {} < expected {}x{}",
                raw_q.len(),
                self.n,
                self.kp
            );
            let q_bytes = raw_q[..self.n * self.kp].to_vec();
            let bs_bytes = self.file.bytes(&self.bs_name)?;
            let scales = crate::apple::unswizzle_nvfp4_scales(
                bs_bytes,
                self.global_scale,
                self.n,
                (2 * self.kp) / 16,
            )?;
            self.file.evict(&self.weight_name);
            self.file.evict(&self.bs_name);
            Ok(PrefetchedNvfp4::GpuParts {
                q_bytes,
                scales,
                n: self.n,
                kp: self.kp,
            })
        } else {
            Ok(PrefetchedNvfp4::CpuBf16(self.decode_bf16_cpu()?))
        }
    }
}

/// Load a small dense tensor as `dtype` on `dev`.
pub fn small(file: &SafeFile, name: &str, dev: &Device, dtype: DType) -> Result<Tensor> {
    file.load_as(name, dev, dtype)
}

/// A point on the compute stream the host can wait for (bounds how far uploads run ahead).
#[cfg(feature = "cuda")]
pub struct Marker(Option<candle_core::cuda_backend::cudarc::driver::CudaEvent>);
#[cfg(not(feature = "cuda"))]
pub struct Marker;

#[cfg(feature = "cuda")]
impl Marker {
    pub fn record(dev: &Device) -> Self {
        match dev {
            Device::Cuda(c) => Marker(c.cuda_stream().record_event(None).ok()),
            _ => Marker(None),
        }
    }
    pub fn wait(&self) {
        if let Some(e) = &self.0 {
            let _ = e.synchronize();
        }
    }
}

/// Interleave the two halves of a row dimension: `[a0..aF, b0..bF]` -> `[a0, b0, a1, b1, ...]`.
pub(crate) fn interleave_rows(t: &Tensor) -> Result<Tensor> {
    let n = t.dim(0)?;
    let rest: Vec<usize> = t.dims()[1..].to_vec();
    let mut shape = vec![2, n / 2];
    shape.extend(&rest);
    let mut perm: Vec<usize> = (0..shape.len()).collect();
    perm.swap(0, 1);
    Ok(t.reshape(shape)?.permute(perm)?.contiguous()?.reshape(t.shape())?)
}

impl QLinear {
    /// Fold attached LoRA deltas into the weight (like ComfyUI's LoRA patching of quantized
    /// weights: dequantize, add, requantize), so they cost nothing per step.
    pub fn merge_loras(&mut self, dev: &Device) -> Result<()> {
        if self.loras.is_empty() || self.interleaved {
            return Ok(());
        }
        if matches!(self.weight, Held::File { .. }) {
            return Ok(()); // keep disk-streamed weights on disk; apply attached LoRAs at runtime
        }
        let delta = |r0: usize, n: usize| -> Result<Tensor> {
            let mut acc: Option<Tensor> = None;
            for l in &self.loras {
                let b = l.b.to_device(dev)?.narrow(0, r0, n)?.to_dtype(DType::F32)?;
                let d = (b.matmul(&l.a.to_device(dev)?.to_dtype(DType::F32)?)? * l.scale)?;
                acc = Some(match acc {
                    None => d,
                    Some(a) => (a + d)?,
                });
            }
            Ok(acc.unwrap())
        };
        match self.fmt {
            QFormat::Nvfp4 | QFormat::SvdQ4 { .. } => return Ok(()), // keep the runtime path for 4-bit weights
            QFormat::W6A8 { .. } => return Ok(()), // preserve the packed format; apply attached LoRAs at runtime
            QFormat::Dense => {
                let w = self.weight.get(dev)?;
                let dt = w.dtype();
                let merged = (w.to_dtype(DType::F32)? + delta(0, self.out_features)?)?.to_dtype(dt)?;
                self.weight = Held::Dev(merged);
            }
            QFormat::Int8 { convrot } => {
                #[cfg(feature = "mlx")]
                let was_mlx_resident = matches!(self.weight, Held::Mlx { .. });
                // row chunks keep the f32 temporaries small (the GPU may be shared)
                let raw = self.weight.get(dev)?;
                let sc = self.scale.as_ref().unwrap().get(dev)?.to_dtype(DType::F32)?;
                let per_row = sc.elem_count() == self.out_features;
                let (mut qs, mut scales) = (vec![], vec![]);
                let step = (1usize << 26) / self.in_features.max(1);
                let mut r0 = 0;
                while r0 < self.out_features {
                    let n = step.min(self.out_features - r0);
                    let s_rows = if per_row { sc.reshape(self.out_features)?.narrow(0, r0, n)?.contiguous()? } else { sc.clone() };
                    let w = kernels::dequant_i8(&raw.narrow(0, r0, n)?.contiguous()?, &s_rows, DType::F32)?;
                    let w = match convrot {
                        Some(g) => rotate_activation(&w, g)?, // back to the plain basis
                        None => w,
                    };
                    let w = (w + delta(r0, n)?)?;
                    let w = match convrot {
                        Some(g) => rotate_activation(&w, g)?,
                        None => w,
                    };
                    let scale = (w.abs()?.max_keepdim(1)? / 127.0)?.clamp(1e-30, f64::MAX)?;
                    let q = w.broadcast_div(&scale)?.round()?.clamp(-128.0, 127.0)?;
                    // int8 two's complement stored as bytes
                    let q = q.ge(0.0)?.where_cond(&q, &(&q + 256.0)?)?.to_dtype(DType::U8)?;
                    qs.push(q.to_device(&Device::Cpu)?);
                    scales.push(scale);
                    r0 += n;
                }
                drop(raw);
                let host = Tensor::cat(&qs, 0)?;
                let scale_cat = Tensor::cat(&scales, 0)?;
                #[cfg(feature = "mlx")]
                {
                    let scale_vec = scale_cat
                        .to_device(&Device::Cpu)?
                        .to_dtype(DType::F32)?
                        .flatten_all()?
                        .to_vec1::<f32>()?;
                    self.scale_cpu = Some(Arc::new(scale_vec.clone()));
                    if was_mlx_resident && dev.is_metal() && self.in_features % 64 == 0 {
                        // Drop the old MLX weight before allocating the merged one so both never sit live together.
                        self.weight = Held::Host(dummy_u8_tensor()?);
                        let bytes = host.flatten_all()?.to_vec1::<u8>()?;
                        let shape = host.dims().to_vec();
                        let packed = crate::apple::Int8Weight::from_raw_bytes(&bytes, self.out_features, self.in_features, &scale_vec)?;
                        self.scale = Some(Held::Dev(scale_cat));
                        self.weight = Held::Mlx {
                            weight: Arc::new(packed),
                            shape,
                            origin: None,
                        };
                        self.loras.clear();
                        return Ok(());
                    }
                }
                self.scale = Some(Held::Dev(scale_cat));
                self.weight = match &self.weight {
                    Held::Dev(_) => Held::Dev(host.to_device(dev)?),
                    _ => {
                        let bytes = host.flatten_all()?.to_vec1::<u8>()?;
                        match pin_bytes(&bytes, dev) {
                            Some(buf) => Held::Pinned { buf, shape: host.dims().to_vec() },
                            None => Held::Host(host),
                        }
                    }
                };
            }
        }
        self.loras.clear();
        Ok(())
    }

    /// Reorder a gate/up projection's output rows into pairs so `swiglu` fuses into the int8 GEMM.
    /// Weights streamed from disk are left as they are.
    pub fn interleave_swiglu(&mut self) -> Result<()> {
        #[cfg(feature = "mlx")]
        if matches!(self.weight, Held::Mlx { .. } | Held::MlxQ4 { .. }) {
            return Ok(());
        }
        if self.interleaved || matches!(self.weight, Held::File { .. }) || !matches!(self.fmt, QFormat::Int8 { .. }) {
            return Ok(());
        }
        let w = match &self.weight {
            Held::Dev(t) => t.to_device(&Device::Cpu)?,
            Held::Host(t) => t.clone(),
            Held::Pinned { buf, shape } => Tensor::from_vec(buf.as_slice().map_err(|e| anyhow::anyhow!("{e:?}"))?.to_vec(), shape.as_slice(), &Device::Cpu)?,
            Held::File { .. } => unreachable!(),
            #[cfg(feature = "mlx")]
            Held::Mlx { .. } | Held::MlxQ4 { .. } => unreachable!(),
        };
        let wi = interleave_rows(&w)?;
        self.weight = match &self.weight {
            Held::Dev(t) => Held::Dev(wi.to_device(t.device())?),
            Held::Host(_) => Held::Host(wi),
            Held::Pinned { shape, .. } => {
                let bytes = wi.flatten_all()?.to_vec1::<u8>()?;
                let dev = self.scale.as_ref().and_then(|s| if let Held::Dev(t) = s { Some(t.device().clone()) } else { None }).unwrap_or(Device::Cpu);
                match pin_bytes(&bytes, &dev) {
                    Some(buf) => Held::Pinned { buf, shape: shape.clone() },
                    None => Held::Host(wi),
                }
            }
            Held::File { .. } => unreachable!(),
            #[cfg(feature = "mlx")]
            Held::Mlx { .. } | Held::MlxQ4 { .. } => unreachable!(),
        };
        if let Some(Held::Dev(sc)) = &self.scale {
            if sc.elem_count() == self.out_features {
                self.scale = Some(Held::Dev(interleave_rows(sc)?));
            }
        }
        if let Some(b) = &self.bias {
            self.bias = Some(interleave_rows(b)?);
        }
        for l in &mut self.loras {
            l.b = interleave_rows(&l.b)?;
        }
        self.interleaved = true;
        Ok(())
    }
}

/// `silu(gate) * up` for a `[.., 2F]` tensor in interleaved (`g0, u0, g1, u1, ...`) layout.
pub fn swiglu_interleaved(x: &Tensor) -> Result<Tensor> {
    let dims = x.dims().to_vec();
    let f = dims[dims.len() - 1] / 2;
    let rows = x.elem_count() / (2 * f);
    let x = x.reshape((rows, f, 2))?;
    let g = x.narrow(2, 0, 1)?.squeeze(2)?.contiguous()?;
    let u = x.narrow(2, 1, 1)?.squeeze(2)?;
    let mut od = dims;
    *od.last_mut().unwrap() = f;
    Ok((candle_nn::ops::silu(&g)? * u)?.reshape(od)?)
}

/// int8 weights run on int8 tensor cores (cuBLASLt) unless `H3_INT8=0`.
pub fn int8_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("H3_INT8").map(|v| v != "0").unwrap_or(true))
}

/// A weight ready for GEMMs: raw int8 (tensor-core path) or dequantized.
pub enum Prepared {
    Int8(Raw),
    #[cfg(feature = "mlx")]
    Mlx(std::sync::Arc<crate::apple::Int8Weight>),
    #[cfg(feature = "mlx")]
    MlxQ4(std::sync::Arc<crate::apple::SvdQ4Weight>),
    Deq(Tensor),
}

impl QLinear {
    pub fn prepare(&self, raw: Raw, dev: &Device, dtype: DType) -> Result<Prepared> {
        #[cfg(feature = "mlx")]
        if let Some(w) = raw.mlx_q4 {
            return Ok(Prepared::MlxQ4(w));
        }
        #[cfg(feature = "mlx")]
        if let Some(w) = raw.mlx {
            return Ok(Prepared::Mlx(w));
        }
        #[cfg(feature = "mlx")]
        if matches!(self.fmt, QFormat::Int8 { .. }) && dev.is_metal() && self.in_features % 64 == 0 {
            return Ok(Prepared::Mlx(std::sync::Arc::new(crate::apple::Int8Weight::new(&raw.w, &self.scale.as_ref().unwrap().get(dev)?)?)));
        }
        if let QFormat::W6A8 { group_size, .. } = self.fmt {
            if int8_enabled() && dev.is_cuda() {
                let w = kernels::dequant_w6_int8(&raw.w, raw.bs.as_ref().context("W6A8 group scales missing")?, group_size)?;
                return Ok(Prepared::Int8(Raw {
                    w,
                    bs: None,
                    #[cfg(feature = "mlx")]
                    mlx: None,
                    #[cfg(feature = "mlx")]
                    mlx_q4: None,
                }));
            }
        }
        Ok(match self.fmt {
            QFormat::Int8 { .. } if int8_enabled() && dev.is_cuda() => Prepared::Int8(raw),
            _ => Prepared::Deq(self.dequant_raw(&raw, dev, dtype)?),
        })
    }

    /// `forward_chunked` with an already fetched weight.
    pub fn forward_raw(&self, x: &Tensor, raw: &Raw, chunk: usize) -> Result<Tensor> {
        let p = self.prepare(raw.clone(), x.device(), x.dtype())?;
        self.run(x, &p, chunk)
    }

    pub fn run(&self, x: &Tensor, p: &Prepared, chunk: usize) -> Result<Tensor> {
        match p {
            Prepared::Deq(w) => self.apply(x, w, chunk),
            Prepared::Int8(raw) => self.apply_int8(x, raw, chunk),
            #[cfg(feature = "mlx")]
            Prepared::Mlx(w) => self.apply_mlx_with(x, chunk, |xr| w.forward(xr)),
            #[cfg(feature = "mlx")]
            Prepared::MlxQ4(w) => self.apply_mlx_with(x, chunk, |xr| w.forward(xr)),
        }
    }

    /// `swiglu(self(x))` with the activation fused into the int8 epilogue when possible.
    pub fn run_swiglu(&self, x: &Tensor, p: &Prepared, chunk: usize) -> Result<Tensor> {
        if self.interleaved {
            if let (Prepared::Int8(raw), true) = (p, self.loras.is_empty()) {
                if let Some(y) = self.try_gemm_s8(x, raw, true)? {
                    return Ok(y);
                }
            }
            return swiglu_interleaved(&self.run(x, p, chunk)?);
        }
        match p {
            Prepared::Int8(raw) if self.loras.is_empty() => {
                let k = x.dim(D::Minus1)?;
                let rows = x.elem_count() / k;
                let x2 = x.reshape((rows, k))?;
                let dev = x.device();
                let fuse = self.fmt.convrot().is_some_and(|g| kernels::can_fuse_rotation(k, g));
                let xr = crate::dit::prof::time("  rotate", dev, || match self.fmt.convrot() {
                    Some(g) if !fuse => rotate_activation(&x2, g),
                    _ => Ok(x2),
                })?;
                let scale = self.scale.as_ref().unwrap().get(x.device())?;
                let _ = chunk;
                crate::dit::prof::time("  int8 gemm", dev, || Ok(kernels::int8_linear_ex(&xr, &raw.w, &scale, self.bias.as_ref(), x.dtype(), true, fuse)?))
            }
            _ => crate::ops::swiglu(&self.run(x, p, chunk)?),
        }
    }

    /// The fused int8 GEMM (sm_80+, bf16 activations, K % 64 == 0), `None` when it doesn't apply.
    fn try_gemm_s8(&self, x: &Tensor, raw: &Raw, swiglu: bool) -> Result<Option<Tensor>> {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let on = *ON.get_or_init(|| std::env::var("H3_GEMM").map(|v| v != "cublaslt").unwrap_or(true));
        let k = x.dim(D::Minus1)?;
        if !on || x.dtype() != DType::BF16 || k % 64 != 0 || self.out_features % 128 != 0 || !crate::attn8::available_arch(x.device()) {
            return Ok(None);
        }
        let rows = x.elem_count() / k;
        let x2 = x.reshape((rows, k))?;
        // the warp-level rotation is fused into the quantizer (group 256, K <= 56 groups)
        let fused_rot = self.fmt.convrot() == Some(256) && k / 256 <= 56 && std::env::var("H3_ROT").map(|v| v != "gemm").unwrap_or(true);
        let xr = match self.fmt.convrot() {
            Some(g) if !fused_rot => crate::dit::prof::time("  rotate", x.device(), || rotate_activation(&x2, g))?,
            _ => x2,
        };
        let scale = self.scale.as_ref().unwrap().get(x.device())?;
        let y = crate::dit::prof::time("  int8 gemm", x.device(), || Ok::<_, anyhow::Error>(crate::attn8::gemm_s8(&xr, &raw.w, &scale, self.bias.as_ref(), swiglu, fused_rot)?))?;
        let mut od = x.dims().to_vec();
        *od.last_mut().unwrap() = if swiglu { self.out_features / 2 } else { self.out_features };
        Ok(Some(y.reshape(od)?))
    }

    fn apply_int8(&self, x: &Tensor, raw: &Raw, chunk: usize) -> Result<Tensor> {
        if self.loras.is_empty() {
            if let Some(y) = self.try_gemm_s8(x, raw, false)? {
                return Ok(y);
            }
        }
        let dims = x.dims().to_vec();
        let k = *dims.last().unwrap();
        let rows = x.elem_count() / k;
        let x2 = x.reshape((rows, k))?;
        let scale = self.scale.as_ref().unwrap().get(x.device())?;
        // the int32 accumulator is rows x out: keep it near 1 GB
        let chunk = chunk.min((1usize << 28) / self.out_features.max(1)).max(1);
        let mut outs = vec![];
        let mut start = 0;
        while start < rows {
            let n = chunk.min(rows - start);
            let xc = x2.narrow(0, start, n)?;
            let dev = x.device();
            let fuse = self.fmt.convrot().is_some_and(|g| kernels::can_fuse_rotation(k, g));
            let xr = crate::dit::prof::time("  rotate", dev, || match self.fmt.convrot() {
                Some(g) if !fuse => rotate_activation(&xc, g),
                _ => Ok(xc.clone()),
            })?;
            let mut y = crate::dit::prof::time("  int8 gemm", dev, || kernels::int8_linear_ex(&xr, &raw.w, &scale, self.bias.as_ref(), x.dtype(), false, fuse))?;
            for l in &self.loras {
                let d = xc.matmul(&l.a.to_dtype(x.dtype())?.t()?)?.matmul(&l.b.to_dtype(x.dtype())?.t()?)?;
                y = (y + (d * l.scale)?)?;
            }
            outs.push(y);
            start += n;
        }
        let y = if outs.len() == 1 { outs.pop().unwrap() } else { Tensor::cat(&outs, 0)? };
        let mut od = dims;
        *od.last_mut().unwrap() = self.out_features;
        Ok(y.reshape(od)?)
    }
}

#[cfg(not(feature = "cuda"))]
impl Marker {
    pub fn record(_: &Device) -> Self { Self }
    pub fn wait(&self) {}
}

#[cfg(feature = "mlx")]
impl QLinear {
    fn apply_mlx_with(&self, x: &Tensor, chunk: usize, fwd: impl Fn(&Tensor) -> Result<Tensor>) -> Result<Tensor> {
        let dims = x.dims().to_vec();
        let k = self.in_features;
        let rows = x.elem_count() / k;
        let x2 = x.reshape((rows, k))?;
        let x2 = match &self.pre_quant_scale {
            Some(s) => x2.broadcast_mul(&s.to_dtype(x.dtype())?)?,
            None => x2,
        };
        let mut outs = Vec::new();
        for start in (0..rows).step_by(chunk.max(1)) {
            let xc = x2.narrow(0, start, chunk.max(1).min(rows - start))?;
            let xr = match self.fmt.convrot() { Some(g) => rotate_activation(&xc, g)?, None => xc.clone() };
            let mut y = fwd(&xr)?;
            if let Some(b) = &self.bias { y = y.broadcast_add(&b.to_dtype(y.dtype())?)?; }
            for l in &self.loras {
                let d = xc.matmul(&l.a.to_dtype(x.dtype())?.t()?)?.matmul(&l.b.to_dtype(x.dtype())?.t()?)?;
                y = (y + (d * l.scale)?)?;
            }
            outs.push(y);
        }
        let mut shape = dims;
        *shape.last_mut().unwrap() = self.out_features;
        Ok(Tensor::cat(&outs, 0)?.reshape(shape)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn safefile_evict_succeeds() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("h3_evict_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let path = dir.join("tiny.safetensors");
        let t = Tensor::zeros((2, 64), DType::U8, &Device::Cpu)?;
        let mut map = HashMap::new();
        map.insert("w".to_string(), t);
        candle_core::safetensors::save(&map, &path)?;

        let sf = SafeFile::open(&path)?;
        let len = sf.bytes("w")?.len();
        assert_eq!(len, 128);
        sf.prefetch("w");
        sf.evict("w");
        assert_eq!(sf.bytes("w")?.len(), 128);

        let held = Held::new(&sf, "w", Placement::Disk, &Device::Cpu)?;
        held.evict();

        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[cfg(feature = "mlx")]
    #[test]
    fn mlx_resident_load_demote_promote_and_lora_merge() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("h3_mlx_held_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let path = dir.join("int8.safetensors");

        let (n, k) = (64usize, 64usize);
        let w_bytes: Vec<u8> = (0..n * k)
            .map(|i| (((i * 7 + 3) % 200) as i32 - 100) as i8 as u8)
            .collect();
        let scales: Vec<f32> = (0..n).map(|r| 0.01 * (1.0 + (r % 5) as f32 * 0.25)).collect();
        let quant_json = serde_json::json!({
            "format": "int8_tensorwise",
            "convrot": true,
            "convrot_groupsize": 64
        })
        .to_string()
        .into_bytes();
        let quant_len = quant_json.len();

        let mut map = HashMap::new();
        map.insert("proj.weight".to_string(), Tensor::from_vec(w_bytes, (n, k), &Device::Cpu)?);
        map.insert("proj.weight_scale".to_string(), Tensor::from_vec(scales, (n, 1), &Device::Cpu)?);
        map.insert("proj.comfy_quant".to_string(), Tensor::from_vec(quant_json, quant_len, &Device::Cpu)?);
        candle_core::safetensors::save(&map, &path)?;

        let dev = crate::backend::new_device(0)?;
        let sf = SafeFile::open(&path)?;
        let mut lin = QLinear::load(&sf, "proj", Placement::Gpu, &dev, DType::BF16)?;
        assert!(matches!(lin.weight, Held::Mlx { origin: Some(_), .. }));
        assert!(lin.weight.on_gpu());
        assert!(lin.fetch(&dev)?.mlx.is_some());

        let x_vec: Vec<f32> = (0..3 * k).map(|i| (i as f32 * 0.11).sin()).collect();
        let x = Tensor::from_vec(x_vec, (3, k), &dev)?.to_dtype(DType::BF16)?;
        let y_base = lin.forward(&x)?;

        lin.demote(&dev)?;
        assert!(matches!(lin.weight, Held::File { .. }));
        assert!(!lin.weight.on_gpu());
        let y_demoted = lin.forward(&x)?;
        let diff_demoted = (&y_base.to_dtype(DType::F32)? - &y_demoted.to_dtype(DType::F32)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(diff_demoted < 1e-4, "demoted diff {diff_demoted}");

        lin.promote(&dev)?;
        assert!(matches!(lin.weight, Held::Mlx { origin: Some(_), .. }));

        let a_vec: Vec<f32> = (0..4 * k).map(|i| (i as f32 * 0.03).cos() * 0.1).collect();
        let b_vec: Vec<f32> = (0..n * 4).map(|i| (i as f32 * 0.05).sin() * 0.1).collect();
        lin.loras.push(LoraDelta {
            a: Tensor::from_vec(a_vec, (4, k), &dev)?.to_dtype(DType::BF16)?,
            b: Tensor::from_vec(b_vec, (n, 4), &dev)?.to_dtype(DType::BF16)?,
            scale: 0.75,
            #[cfg(feature = "mlx")]
            mlx_cache: std::cell::RefCell::new(None),
        });
        let y_runtime_lora = lin.forward(&x)?.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;

        lin.merge_loras(&dev)?;
        assert!(matches!(lin.weight, Held::Mlx { origin: None, .. }));
        assert!(lin.loras.is_empty());
        let y_merged = lin.forward(&x)?.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;

        let cos = |a: &[f32], b: &[f32]| -> f64 {
            let (mut d, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
            for (x, y) in a.iter().zip(b.iter()) {
                let (xf, yf) = (*x as f64, *y as f64);
                d += xf * yf;
                na += xf * xf;
                nb += yf * yf;
            }
            d / (na.sqrt() * nb.sqrt()).max(1e-12)
        };
        let c1 = cos(&y_runtime_lora, &y_merged);
        assert!(c1 >= 0.9999, "LoRA merged cos {c1} < 0.9999");

        // Demoting a LoRA-merged MLX weight moves it to Held::Host, and promoting restores Held::Mlx.
        lin.demote(&dev)?;
        assert!(matches!(lin.weight, Held::Host(_)));
        lin.promote(&dev)?;
        assert!(matches!(lin.weight, Held::Mlx { origin: None, .. }));
        let y_roundtrip = lin.forward(&x)?.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let c2 = cos(&y_merged, &y_roundtrip);
        assert!(c2 >= 0.999999, "LoRA demote/promote cos {c2}");

        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[cfg(feature = "mlx")]
    #[test]
    fn mlx_merge_loras_preserves_disk_streamed_weight() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("h3_mlx_disk_lora_{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let path = dir.join("int8_disk.safetensors");

        let (n, k) = (64usize, 64usize);
        let w_bytes: Vec<u8> = (0..n * k)
            .map(|i| (((i * 11 + 5) % 200) as i32 - 100) as i8 as u8)
            .collect();
        let scales: Vec<f32> = (0..n).map(|r| 0.01 * (1.0 + (r % 5) as f32 * 0.25)).collect();
        let quant_json = serde_json::json!({
            "format": "int8_tensorwise",
            "convrot": true,
            "convrot_groupsize": 64
        })
        .to_string()
        .into_bytes();
        let quant_len = quant_json.len();

        let mut map = HashMap::new();
        map.insert("proj.weight".to_string(), Tensor::from_vec(w_bytes, (n, k), &Device::Cpu)?);
        map.insert("proj.weight_scale".to_string(), Tensor::from_vec(scales, (n, 1), &Device::Cpu)?);
        map.insert("proj.comfy_quant".to_string(), Tensor::from_vec(quant_json, quant_len, &Device::Cpu)?);
        candle_core::safetensors::save(&map, &path)?;

        let dev = crate::backend::new_device(0)?;
        let sf = SafeFile::open(&path)?;
        let mut lin = QLinear::load(&sf, "proj", Placement::Disk, &dev, DType::BF16)?;
        assert!(matches!(lin.weight, Held::File { .. }));

        let a_vec: Vec<f32> = (0..4 * k).map(|i| (i as f32 * 0.03).cos() * 0.1).collect();
        let b_vec: Vec<f32> = (0..n * 4).map(|i| (i as f32 * 0.05).sin() * 0.1).collect();
        lin.loras.push(LoraDelta {
            a: Tensor::from_vec(a_vec, (4, k), &dev)?.to_dtype(DType::BF16)?,
            b: Tensor::from_vec(b_vec, (n, 4), &dev)?.to_dtype(DType::BF16)?,
            scale: 0.75,
            mlx_cache: std::cell::RefCell::new(None),
        });

        let x_vec: Vec<f32> = (0..3 * k).map(|i| (i as f32 * 0.11).sin()).collect();
        let x = Tensor::from_vec(x_vec, (3, k), &dev)?.to_dtype(DType::BF16)?;
        let y_before = lin.forward(&x)?;

        lin.merge_loras(&dev)?;
        assert!(matches!(lin.weight, Held::File { .. }));
        assert!(!lin.loras.is_empty());

        let y_after = lin.forward(&x)?;
        let max_abs = (&y_before.to_dtype(DType::F32)? - &y_after.to_dtype(DType::F32)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(max_abs < 1e-5, "disk-streamed LoRA forward mismatch {max_abs}");

        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }
}
