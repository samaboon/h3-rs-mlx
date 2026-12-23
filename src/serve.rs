//! HTTP server: `POST /v1/generate` renders a prompt (+ optional keyframes / references) to an MP4 with
//! stereo audio, keeping every model loaded between requests.
//!
//! The GPU engine is single-tenant, so one worker thread owns the [`Engine`] and requests queue for it; the
//! ntex handlers only parse requests and forward the result. Endpoints:
//!
//! - `POST /v1/generate`: JSON `{"prompt": ..., "width", "height", "megapixels", "aspect": "9:16", "seconds",
//!   "length", "steps", "seed", "sampler": "res_multistep"|"euler", "shift_video", "shift_audio",
//!   "image": b64, "last_image": b64, "fit": "stretch"|"crop", "ref_images": [b64], "ref_videos": [b64],
//!   "ref_video_mute", "ref_audios": [b64], "ref_image_size": "match"|"max",
//!   "guides": [{"kind": "image"|"audio", "data": b64, "frame": 0}], "source": b64, "source_mute", "mask": b64,
//!   "mask_audio": "follow"|"keep"|"generate", "controlnet": name, "control_video": b64, "control_strength",
//!   "control_start", "control_end", "lora": name, "lora_strength", "loras": [{"name", "strength"}],
//!   "upscale", "upscale_split", "crf"}` (only `prompt` is required; media fields are base64 file contents, a
//!   `data:` URL prefix is accepted). Returns `video/mp4`. A plain-text body is taken as the prompt.
//! - `GET /v1/info`: models, memory settings, available LoRAs, queue length. `GET /v1/status`: what the engine is
//!   doing right now (stage and step), for progress bars. `GET /health`: `ok`.
//! - `GET /`: a web UI for all of the above (built from `ui/` and embedded). `GET /openapi.json`: the API as
//!   OpenAPI 3.1, and `GET /docs` renders it (Scalar, loaded from a CDN).

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc as std_mpsc;
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::{anyhow, Result};
use ntex::http::StatusCode;
use ntex::util::Bytes;
use ntex::web::{self, App, HttpRequest, HttpResponse, HttpServer};
use serde::Deserialize;
use tokio::sync::oneshot;

use crate::inpaint::MaskAudio;
use crate::pipeline::{ControlRequest, Engine, Fit, Guide, GuideKind, RefImageSize, RefInput, Request, Upscale};
use crate::sampling::Sampler;

/// Request defaults (from the `serve` command line).
#[derive(Clone)]
pub struct Defaults {
    pub steps: usize,
    pub loras: Vec<(String, f64)>,
    pub loras_dir: PathBuf,
    /// Fun ControlNet checkpoints (`models/model_patches`).
    pub patches_dir: PathBuf,
}

/// One `MiniMaxH3AddGuide`: an image, clip or audio file anchored at a frame.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GuideIn {
    /// "image" (a picture or a video clip, default) or "audio"
    kind: Option<String>,
    /// base64 file contents
    data: String,
    /// start frame; negative counts from the end (default 0)
    frame: Option<i64>,
}

#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct GenRequest {
    prompt: String,
    width: Option<usize>,
    height: Option<usize>,
    megapixels: Option<f64>,
    aspect: Option<String>,
    seconds: Option<f64>,
    length: Option<usize>,
    steps: Option<usize>,
    seed: Option<u64>,
    sampler: Option<String>,
    shift_video: Option<f64>,
    shift_audio: Option<f64>,
    image: Option<String>,
    last_image: Option<String>,
    fit: Option<String>,
    #[serde(default)]
    ref_images: Vec<String>,
    #[serde(default)]
    ref_videos: Vec<String>,
    #[serde(default)]
    ref_video_mute: bool,
    #[serde(default)]
    ref_audios: Vec<String>,
    ref_image_size: Option<String>,
    #[serde(default)]
    guides: Vec<GuideIn>,
    /// video (or image) to edit under `mask`
    source: Option<String>,
    #[serde(default)]
    source_mute: bool,
    /// denoise mask over `source`: image or video, white = regenerate
    mask: Option<String>,
    /// "follow" (default), "keep" or "generate"
    mask_audio: Option<String>,
    /// Fun ControlNet checkpoint name in models/model_patches
    controlnet: Option<String>,
    control_video: Option<String>,
    control_strength: Option<f64>,
    control_start: Option<f64>,
    control_end: Option<f64>,
    /// Legacy single LoRA file name in models/loras ("" or "none" disables the server default).
    lora: Option<String>,
    lora_strength: Option<f64>,
    /// Ordered LoRA stack. When present, including an empty list, it overrides the server default.
    loras: Option<Vec<LoraIn>>,
    /// Sample at 1/N of the size, upscale the latent, refine at full size (0 or 1: off)
    upscale: Option<f64>,
    /// With `upscale`: fraction of the steps sampled at the low resolution (default 0.5)
    upscale_split: Option<f64>,
    #[serde(default)]
    image_only: bool,
    /// Chain 1..=4 segments using each segment's last frame as the next first frame.
    segments: Option<usize>,
    /// Optional per-request Video VAE selector: "auto" | "int4" | "fp16" (must exist locally).
    video_vae: Option<String>,
    teacache: Option<f64>,
    spark_topk: Option<usize>,
    #[serde(default)]
    fast_vae: bool,
    #[serde(default)]
    normalize_audio: bool,
    #[serde(default)]
    no_prompt_cache: bool,
    crf: Option<u32>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LoraIn {
    name: String,
    strength: Option<f64>,
}

struct Job {
    req: GenRequest,
    gen: u64,
    /// Folder name in the temp dir (`h3-serve-<pid>-<n>`), also the id clients poll with.
    name: String,
    /// `POST /v1/generate` waits on the finished media `(bytes, job, content_type)` here; `POST /v1/jobs` clients poll instead.
    done: Option<oneshot::Sender<Result<(Vec<u8>, String, &'static str)>>>,
}

/// `queued` / `running` / `done` / `failed: <why>` per job id, for `GET /v1/jobs`.
fn states() -> &'static Mutex<HashMap<String, String>> {
    static S: OnceLock<Mutex<HashMap<String, String>>> = OnceLock::new();
    S.get_or_init(Default::default)
}

fn set_state(name: &str, state: impl Into<String>) {
    states().lock().unwrap().insert(name.to_string(), state.into());
}

/// Per-request directory in the temp dir. A failed request's is removed on drop; a finished one is kept
/// (`keep`) until the user deletes the take in the UI (`DELETE /v1/jobs`).
struct Scratch(PathBuf, bool);
impl Scratch {
    fn keep(&mut self) {
        self.1 = true;
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        if !self.1 {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
}

/// A job folder name as the worker makes them: `h3-serve-<pid>-<n>`.
fn is_job_name(s: &str) -> bool {
    s.strip_prefix("h3-serve-").is_some_and(|r| r.split('-').count() == 2 && r.split('-').all(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit())))
}

/// Metadata retained for recent jobs so `GET /v1/jobs/list` lets the Web UI restore history across reloads.
#[derive(Clone, serde::Serialize)]
struct JobMeta {
    id: String,
    state: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
    prompt: String,
    seed: Option<u64>,
    is_image: bool,
    seconds: Option<f64>,
    took_s: Option<f64>,
}

fn job_metas() -> &'static Mutex<Vec<JobMeta>> {
    static M: OnceLock<Mutex<Vec<JobMeta>>> = OnceLock::new();
    M.get_or_init(Default::default)
}

fn upsert_meta(id: &str, state: &str, error: Option<String>, took_s: Option<f64>) {
    let mut list = job_metas().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(m) = list.iter_mut().find(|m| m.id == id) {
        m.state = state.to_string();
        m.error = error;
        if took_s.is_some() {
            m.took_s = took_s;
        }
    }
}

fn record_meta(id: &str, req: &GenRequest) {
    let mut list = job_metas().lock().unwrap_or_else(|e| e.into_inner());
    list.push(JobMeta {
        id: id.to_string(),
        state: "queued".into(),
        error: None,
        prompt: req.prompt.clone(),
        seed: req.seed,
        is_image: req.image_only,
        seconds: req.seconds,
        took_s: None,
    });
    if list.len() > 50 {
        let drop_n = list.len() - 50;
        list.drain(0..drop_n);
    }
}

/// Delete a finished job's folder, or cancel a queued/running job individually (`DELETE /v1/jobs?id=h3-serve-<pid>-<n>`).
async fn delete_job(req: HttpRequest) -> HttpResponse {
    let Some(id) = job_id(&req) else { return error(StatusCode::BAD_REQUEST, "bad job id") };
    let cur_state = states().lock().unwrap_or_else(|e| e.into_inner()).get(&id).cloned();
    if matches!(cur_state.as_deref(), Some("queued") | Some("running")) {
        crate::progress::cancel_job(&id);
        if cur_state.as_deref() == Some("queued") {
            set_state(&id, "failed: cancelled");
            upsert_meta(&id, "failed", Some("cancelled".into()), None);
        }
        return HttpResponse::Ok().content_type("text/plain; charset=utf-8").body("cancelled\n");
    }
    match std::fs::remove_dir_all(std::env::temp_dir().join(&id)) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return error(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
    states().lock().unwrap_or_else(|e| e.into_inner()).remove(&id);
    job_metas().lock().unwrap_or_else(|e| e.into_inner()).retain(|m| m.id != id);
    crate::progress::clear_job_cancelled(&id);
    HttpResponse::Ok().content_type("text/plain; charset=utf-8").body("deleted\n")
}

/// `GET /v1/jobs/list`: recent jobs in newest-first order so the Web UI can restore history across reloads.
async fn list_jobs() -> HttpResponse {
    let mut items = job_metas().lock().unwrap_or_else(|e| e.into_inner()).clone();
    items.reverse();
    HttpResponse::Ok().header("cache-control", "no-store").json(&items)
}

fn decode_b64(s: &str) -> Result<Vec<u8>> {
    let s = s.split_once("base64,").map(|(_, b)| b).unwrap_or(s);
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    let (mut acc, mut bits) = (0u32, 0u32);
    for c in s.bytes() {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' | b'\n' | b'\r' | b' ' => continue,
            _ => anyhow::bail!("invalid base64"),
        } as u32;
        acc = (acc << 6) | v;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
        }
    }
    Ok(out)
}

fn to_request(g: GenRequest, d: &Defaults, dir: &std::path::Path) -> Result<Request> {
    let mut n = 0;
    let mut save = |b64: &str, ext: &str| -> Result<String> {
        n += 1;
        let p = dir.join(format!("in{n}.{ext}"));
        std::fs::write(&p, decode_b64(b64)?)?;
        Ok(p.display().to_string())
    };
    let first_frame = g.image.as_deref().map(|b| save(b, "img")).transpose()?;
    let last_frame = g.last_image.as_deref().map(|b| save(b, "img")).transpose()?;
    let mut refs = vec![];
    for b in &g.ref_images {
        refs.push(RefInput::Image(save(b, "img")?));
    }
    for b in &g.ref_videos {
        let p = save(b, "mp4")?;
        let audio = if !g.ref_video_mute && crate::media::has_audio(&p) { Some(p.clone()) } else { None };
        refs.push(RefInput::Video { path: p, audio });
    }
    for b in &g.ref_audios {
        refs.push(RefInput::Audio(save(b, "audio")?));
    }
    let mut guides = vec![];
    for gi in &g.guides {
        let kind = match gi.kind.as_deref() {
            None | Some("image") | Some("video") => GuideKind::Visual,
            Some("audio") => GuideKind::Audio,
            Some(k) => anyhow::bail!("guide kind must be image or audio, got {k}"),
        };
        guides.push(Guide { path: save(&gi.data, "bin")?, frame: gi.frame.unwrap_or(0), kind });
    }
    let source = g.source.as_deref().map(|b| save(b, "bin")).transpose()?;
    let mask = g.mask.as_deref().map(|b| save(b, "bin")).transpose()?;
    let mask_audio = match g.mask_audio.as_deref() {
        None | Some("follow") => MaskAudio::Follow,
        Some("keep") => MaskAudio::Keep,
        Some("generate") => MaskAudio::Generate,
        Some(v) => anyhow::bail!("mask_audio must be follow, keep or generate, got {v}"),
    };
    let control = match g.controlnet.as_deref() {
        None | Some("") | Some("none") => None,
        Some(name) => {
            let model = if std::path::Path::new(name).is_absolute() { PathBuf::from(name) } else { crate::download::ensure(&d.patches_dir, name)? };
            if !model.is_file() {
                anyhow::bail!("ControlNet {name} not found");
            }
            Some(ControlRequest {
                model,
                video: g.control_video.as_deref().map(|b| save(b, "bin")).transpose()?,
                strength: g.control_strength.unwrap_or(1.0),
                start: g.control_start.unwrap_or(0.0),
                end: g.control_end.unwrap_or(1.0),
            })
        }
    };
    let resolve_lora = |name: &str, strength: f64| -> Result<Option<(String, f64)>> {
        if name.is_empty() || name == "none" {
            return Ok(None);
        }
        let resolved = crate::lora::resolve_alias(name);
        let p = if std::path::Path::new(resolved.as_ref()).is_absolute() {
            PathBuf::from(resolved.as_ref())
        } else {
            crate::download::ensure(&d.loras_dir, resolved.as_ref())?
        };
        if !p.is_file() {
            anyhow::bail!("LoRA {name} not found");
        }
        Ok(Some((p.display().to_string(), strength)))
    };
    let loras: Vec<(String, f64)> = match g.loras {
        Some(stack) => stack
            .into_iter()
            .map(|l| resolve_lora(&l.name, l.strength.unwrap_or(1.0)))
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .flatten()
            .collect(),
        None => match g.lora.as_deref() {
            Some(name) => resolve_lora(name, g.lora_strength.unwrap_or(1.0))?.into_iter().collect(),
            None => d.loras.iter().map(|(p, s)| (p.clone(), g.lora_strength.unwrap_or(*s))).collect(),
        },
    };
    let aspect = g
        .aspect
        .as_deref()
        .map(|a| -> Result<(f64, f64)> {
            let (x, y) = a.split_once(':').ok_or_else(|| anyhow!("aspect must look like 16:9"))?;
            Ok((x.trim().parse()?, y.trim().parse()?))
        })
        .transpose()?;
    let sampler = match g.sampler.as_deref() {
        None | Some("res_multistep") | Some("res-multistep") => Sampler::ResMultistep,
        Some("euler") => Sampler::Euler,
        Some(s) => anyhow::bail!("unknown sampler {s}"),
    };
    let fit = match g.fit.as_deref() {
        None => None,
        Some("stretch") => Some(Fit::Stretch),
        Some("crop") => Some(Fit::Crop),
        Some(f) => anyhow::bail!("fit must be stretch or crop, got {f}"),
    };
    let ref_image_size = match g.ref_image_size.as_deref() {
        None | Some("match") => RefImageSize::Match,
        Some("max") => RefImageSize::Max,
        Some(v) => anyhow::bail!("ref_image_size must be match or max, got {v}"),
    };
    let length = g.seconds.map(|s| (s * crate::pipeline::FPS as f64).round() as usize).or(g.length).unwrap_or(124);
    if length > 24 * 30 {
        anyhow::bail!("at most 30 s per request");
    }
    let image_only = g.image_only || length == 1;
    let out_name = if image_only { "out.png" } else { "out.mp4" };
    Ok(Request {
        prompt: g.prompt,
        width: g.width,
        height: g.height,
        megapixels: g.megapixels.unwrap_or(1.0),
        aspect,
        fit,
        refs,
        ref_image_size,
        length,
        steps: g.steps.unwrap_or(d.steps),
        seed: g.seed.unwrap_or_else(|| std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|t| t.as_nanos() as u64).unwrap_or(0)),
        sampler,
        shift_video: g.shift_video.or_else(|| loras.iter().find_map(|(p, _)| crate::lora::preset_shift_video(p))).unwrap_or(12.0),
        shift_audio: g.shift_audio.unwrap_or(3.0),
        first_frame,
        last_frame,
        loras,
        guides,
        source,
        source_mute: g.source_mute,
        mask,
        mask_audio,
        control,
        upscale: g.upscale.filter(|s| *s != 0.0 && *s != 1.0).map(|scale| Upscale { scale, split: g.upscale_split.unwrap_or(0.5) }),
        image_only,
        teacache_threshold: g.teacache.unwrap_or(0.0),
        spark_topk: g.spark_topk.unwrap_or(0),
        fast_vae: g.fast_vae,
        normalize_audio: g.normalize_audio,
        no_prompt_cache: g.no_prompt_cache,
        output: dir.join(out_name).display().to_string(),
        save_latents: None,
        crf: g.crf.unwrap_or(18),
    })
}

/// The engine thread: runs jobs one at a time.
fn worker(mut eng: Engine, defaults: Defaults, jobs: std_mpsc::Receiver<Job>, pending: Arc<AtomicUsize>) {
    let default_vvae_path = eng.video_vae_path().to_path_buf();
    let models_dir = defaults.loras_dir.parent().unwrap_or(&defaults.loras_dir).to_path_buf();
    for job in jobs {
        let name = job.name.clone();
        if crate::progress::is_cancelled(job.gen) || crate::progress::is_job_cancelled(&name) {
            crate::progress::clear_job_cancelled(&name);
            pending.fetch_sub(1, Ordering::Relaxed);
            set_state(&name, "failed: cancelled");
            upsert_meta(&name, "failed", Some("cancelled".into()), None);
            if let Some(done) = job.done {
                let _ = done.send(Err(anyhow!("cancelled")));
            }
            continue;
        }
        crate::progress::begin_job(job.gen, &name);
        set_state(&name, "running");
        upsert_meta(&name, "running", None, None);
        let t0 = std::time::Instant::now();
        let want_bytes = job.done.is_some();
        let dir = std::env::temp_dir().join(&name);
        let mut scratch = Scratch(dir.clone(), false);
        let segs = job.req.segments.unwrap_or(1).clamp(1, 4);
        let vvae_choice = job.req.video_vae.as_deref().map(|s| s.trim().to_ascii_lowercase());
        let r = std::fs::create_dir_all(&dir).map_err(anyhow::Error::from).and_then(|_| {
            let target_vvae = match vvae_choice.as_deref() {
                None | Some("") | Some("auto") => default_vvae_path.clone(),
                Some("int4") => {
                    let p = models_dir.join("vae/minimax_h3_video_vae_int4_svdquant.safetensors");
                    if !p.is_file() {
                        anyhow::bail!("4-bit Video VAE not found locally; quantize it first");
                    }
                    p
                }
                Some("fp16") => {
                    let p = models_dir.join("vae/minimax_h3_video_vae_fp16.safetensors");
                    if !p.is_file() {
                        anyhow::bail!("FP16 Video VAE not found locally");
                    }
                    p
                }
                Some(other) => anyhow::bail!("video_vae must be auto, int4, or fp16, got {other}"),
            };
            eng.set_video_vae_override(target_vvae);
            let req = to_request(job.req, &defaults, &dir)?;
            let ct = if req.image_only { "image/png" } else { "video/mp4" };
            if segs == 1 || req.image_only {
                eng.generate(&req)?;
            } else {
                let mut cur_first = req.first_frame.clone();
                let mut seg_files = Vec::with_capacity(segs);
                let mut temp_files = Vec::new();
                for seg in 0..segs {
                    let seg_out = dir.join(format!("seg{}.mp4", seg + 1)).display().to_string();
                    let mut seg_req = req.clone();
                    seg_req.seed = req.seed.wrapping_add(seg as u64);
                    seg_req.first_frame = cur_first.clone();
                    seg_req.last_frame = if seg + 1 == segs { req.last_frame.clone() } else { None };
                    seg_req.output = seg_out.clone();
                    eng.generate(&seg_req)?;
                    if seg + 1 < segs {
                        let kf = dir.join(format!("seg_kf_{}.png", seg + 1)).display().to_string();
                        crate::media::extract_last_frame(&seg_out, &kf)?;
                        cur_first = Some(kf.clone());
                        temp_files.push(kf);
                    }
                    seg_files.push(seg_out);
                }
                crate::media::concat_mp4_segments(&seg_files, &req.output, req.crf)?;
                for f in seg_files.into_iter().chain(temp_files) {
                    let _ = std::fs::remove_file(f);
                }
            }
            let bytes = if want_bytes { std::fs::read(&req.output)? } else { Vec::new() };
            Ok((bytes, ct))
        });
        let took_s = t0.elapsed().as_secs_f64();
        if r.is_ok() {
            scratch.keep();
        }
        match &r {
            Ok(_) => {
                set_state(&name, "done");
                upsert_meta(&name, "done", None, Some(took_s));
            }
            Err(e) => {
                eprintln!("[h3] request failed: {e:#}");
                let msg = format!("{e:#}");
                set_state(&name, format!("failed: {msg}"));
                upsert_meta(&name, "failed", Some(msg), Some(took_s));
            }
        }
        crate::progress::clear_job_cancelled(&name);
        crate::progress::idle();
        pending.fetch_sub(1, Ordering::Relaxed);
        if let Some(done) = job.done {
            let _ = done.send(r.map(|(bytes, ct)| (bytes, name, ct)));
        }
    }
}

fn error(status: StatusCode, msg: impl std::fmt::Display) -> HttpResponse {
    HttpResponse::builder(status).content_type("text/plain; charset=utf-8").body(format!("{msg}\n"))
}

fn parse_body(req: &HttpRequest, body: &Bytes) -> Result<GenRequest, HttpResponse> {
    let is_json = req.headers().get("content-type").and_then(|v| v.to_str().ok()).is_some_and(|v| v.contains("json")) || body.first() == Some(&b'{');
    let g = if is_json {
        serde_json::from_slice::<GenRequest>(body).map_err(|e| error(StatusCode::BAD_REQUEST, format!("bad JSON: {e}")))?
    } else {
        GenRequest { prompt: String::from_utf8_lossy(body).into_owned(), ..Default::default() }
    };
    if g.prompt.trim().is_empty() {
        return Err(error(StatusCode::BAD_REQUEST, "no prompt"));
    }
    Ok(g)
}

/// Queue a request; the id names its folder in the temp dir.
fn submit(jobs: &std_mpsc::Sender<Job>, pending: &AtomicUsize, req: GenRequest, done: Option<oneshot::Sender<Result<(Vec<u8>, String, &'static str)>>>) -> Result<String, HttpResponse> {
    static N: AtomicUsize = AtomicUsize::new(0);
    let name = format!("h3-serve-{}-{}", std::process::id(), N.fetch_add(1, Ordering::Relaxed));
    set_state(&name, "queued");
    record_meta(&name, &req);
    pending.fetch_add(1, Ordering::Relaxed);
    if jobs.send(Job { req, gen: crate::progress::generation(), name: name.clone(), done }).is_err() {
        pending.fetch_sub(1, Ordering::Relaxed);
        return Err(error(StatusCode::SERVICE_UNAVAILABLE, "engine stopped"));
    }
    Ok(name)
}

async fn generate(jobs: std_mpsc::Sender<Job>, pending: Arc<AtomicUsize>, req: HttpRequest, body: Bytes) -> HttpResponse {
    let g = match parse_body(&req, &body) {
        Ok(g) => g,
        Err(r) => return r,
    };
    let (done, rx) = oneshot::channel();
    if let Err(r) = submit(&jobs, &pending, g, Some(done)) {
        return r;
    }
    match rx.await {
        Ok(Ok((bytes, job, ct))) => HttpResponse::Ok().content_type(ct).header("x-h3-job", job).body(bytes),
        Ok(Err(e)) => error(StatusCode::BAD_REQUEST, format!("{e:#}")),
        Err(_) => error(StatusCode::SERVICE_UNAVAILABLE, "engine stopped"),
    }
}

/// `POST /v1/jobs`: queue a request and return its id at once; poll `GET /v1/jobs?id=`.
async fn create_job(jobs: std_mpsc::Sender<Job>, pending: Arc<AtomicUsize>, req: HttpRequest, body: Bytes) -> HttpResponse {
    let g = match parse_body(&req, &body) {
        Ok(g) => g,
        Err(r) => return r,
    };
    match submit(&jobs, &pending, g, None) {
        Ok(id) => HttpResponse::Accepted().json(&serde_json::json!({ "id": id })),
        Err(r) => r,
    }
}

fn job_id(req: &HttpRequest) -> Option<String> {
    let id = req.query_string().split('&').find_map(|kv| kv.strip_prefix("id="))?;
    is_job_name(id).then(|| id.to_string())
}

#[derive(Clone)]
struct QuantizeProgress {
    state: String,
    done: usize,
    total: usize,
}

fn quantize_state() -> &'static Mutex<QuantizeProgress> {
    static Q: OnceLock<Mutex<QuantizeProgress>> = OnceLock::new();
    Q.get_or_init(|| Mutex::new(QuantizeProgress { state: "idle".to_string(), done: 0, total: 0 }))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct QuantizeIn {
    model: String,
}

async fn start_quantize(models_dir: PathBuf, body: Bytes) -> HttpResponse {
    let Ok(req) = serde_json::from_slice::<QuantizeIn>(&body) else {
        return error(StatusCode::BAD_REQUEST, "expected JSON {\"model\": \"h3\" | \"vae\"}");
    };
    let target = req.model.trim().to_ascii_lowercase();
    #[cfg(not(feature = "mlx"))]
    {
        let _ = (models_dir, target);
        return error(StatusCode::BAD_REQUEST, "quantize requires Apple Silicon MLX backend");
    }
    #[cfg(feature = "mlx")]
    {
        let (label, src_candidates, out_path, min_gib) = match target.as_str() {
            "h3" | "fl2va" => (
                "h3-int4",
                vec![
                    models_dir.join("diffusion_models/h3/minimax_h3_fl2va_pruned_int8_convrot.safetensors"),
                    models_dir.join("diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors"),
                ],
                models_dir.join("diffusion_models/minimax_h3_fl2va_int4_svdquant.safetensors"),
                15u64,
            ),
            "vae" | "video-vae" => (
                "vae-int4",
                vec![models_dir.join("vae/minimax_h3_video_vae_fp16.safetensors")],
                models_dir.join("vae/minimax_h3_video_vae_int4_svdquant.safetensors"),
                3u64,
            ),
            _ => return error(StatusCode::BAD_REQUEST, "supported targets: h3, vae"),
        };
        let Some(input) = src_candidates.into_iter().find(|p| p.is_file()) else {
            return error(StatusCode::BAD_REQUEST, format!("source checkpoint for {label} not found in models dir"));
        };
        if let Some(free) = crate::download::available_disk_bytes(&models_dir) {
            if free < min_gib * (1u64 << 30) {
                return error(
                    StatusCode::BAD_REQUEST,
                    format!("need at least {min_gib} GiB free disk to quantize {label}"),
                );
            }
        }
        {
            let mut st = quantize_state().lock().unwrap();
            if st.state.starts_with("running:") {
                return error(StatusCode::CONFLICT, format!("quantize already in progress ({})", st.state));
            }
            st.state = format!("running: {label}");
            st.done = 0;
            st.total = 0;
        }
        std::thread::spawn(move || {
            let label_cb = label;
            let res = crate::quantize::quantize_checkpoint(&crate::quantize::QuantizeOptions {
                input,
                output: out_path,
                group_size: 128,
                svd_rank: 32,
                mixed_precision: crate::config::MixedPrecisionConfig::default(),
                progress: Some(Arc::new(move |done, total| {
                    let mut st = quantize_state().lock().unwrap();
                    st.done = done;
                    st.total = total;
                    if total > 0 {
                        let pct = (done * 100) / total;
                        st.state = format!("running: {label_cb} ({done}/{total} · {pct}%)");
                    }
                })),
            });
            let mut st = quantize_state().lock().unwrap();
            match res {
                Ok(rep) => {
                    st.done = rep.quantized_layers;
                    st.total = rep.quantized_layers;
                    st.state = format!("done: {label} ({:.2} GB)", rep.output_bytes as f64 / 1e9);
                }
                Err(e) => {
                    st.state = format!("failed: {e:#}");
                }
            }
        });
        HttpResponse::Accepted().json(&serde_json::json!({ "state": format!("running: {label}") }))
    }
}

/// `GET /v1/jobs?id=`: `{"state": "queued" | "running" | "done" | "failed", "error"?}`. A folder left by an earlier
/// server run counts as done when its mp4 is there.
async fn job_state(req: HttpRequest) -> HttpResponse {
    let Some(id) = job_id(&req) else { return error(StatusCode::BAD_REQUEST, "bad job id") };
    let st = states().lock().unwrap().get(&id).cloned();
    let st = st.or_else(|| {
        let dir = std::env::temp_dir().join(&id);
        (dir.join("out.mp4").is_file() || dir.join("out.png").is_file()).then(|| "done".to_string())
    });
    let body = match st.as_deref() {
        None => return error(StatusCode::NOT_FOUND, "unknown job"),
        Some(s) => match s.strip_prefix("failed: ") {
            Some(e) => serde_json::json!({ "state": "failed", "error": e }),
            None => serde_json::json!({ "state": s }),
        },
    };
    HttpResponse::Ok().header("cache-control", "no-store").json(&body)
}

/// `GET /v1/jobs/result?id=`: the finished mp4 or png.
async fn job_result(req: HttpRequest) -> HttpResponse {
    let Some(id) = job_id(&req) else { return error(StatusCode::BAD_REQUEST, "bad job id") };
    let dir = std::env::temp_dir().join(&id);
    if let Ok(mp4) = std::fs::read(dir.join("out.mp4")) {
        return HttpResponse::Ok().content_type("video/mp4").body(mp4);
    }
    match std::fs::read(dir.join("out.png")) {
        Ok(png) => HttpResponse::Ok().content_type("image/png").body(png),
        Err(_) => error(StatusCode::NOT_FOUND, "no result for this job"),
    }
}

/// The web UI's files (`ui/dist`) as `(path, bytes)`, embedded by build.rs; empty when it was not built.
static UI: &[(&str, &[u8])] = include!(concat!(env!("OUT_DIR"), "/ui.rs"));

const DOCS_HTML: &str = r#"<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>h3 API</title>
  </head>
  <body>
    <script id="api-reference" data-url="/openapi.json"></script>
    <script src="https://cdn.jsdelivr.net/npm/@scalar/api-reference@1"></script>
  </body>
</html>
"#;

fn openapi() -> String {
    include_str!("openapi.json").replacen("\"VERSION\"", &format!("{:?}", env!("CARGO_PKG_VERSION")), 1)
}

fn content_type(path: &str) -> &'static str {
    match path.rsplit('.').next() {
        Some("html") => "text/html; charset=utf-8",
        Some("js") => "text/javascript",
        Some("css") => "text/css",
        Some("svg") => "image/svg+xml",
        Some("png") => "image/png",
        Some("ico") => "image/x-icon",
        Some("json") => "application/json",
        Some("woff2") => "font/woff2",
        _ => "application/octet-stream",
    }
}

async fn ui(req: HttpRequest) -> HttpResponse {
    let path = req.path().trim_start_matches('/');
    let path = if path.is_empty() { "index.html" } else { path };
    match UI.iter().find(|(p, _)| *p == path) {
        Some((p, bytes)) => {
            let cache = if p.starts_with("assets/") { "public, max-age=31536000, immutable" } else { "no-cache" };
            HttpResponse::Ok().content_type(content_type(p)).header("cache-control", cache).body(Bytes::from_static(bytes))
        }
        None if UI.is_empty() && path == "index.html" => error(
            StatusCode::NOT_FOUND,
            "this h3 was built without its web UI: run `pnpm install && pnpm build` in ui/, then rebuild",
        ),
        None => error(StatusCode::NOT_FOUND, "not found"),
    }
}

/// Names of the LoRA files the server can load (`models/loras/*.safetensors`), sorted.
fn list_loras(dir: &std::path::Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| e.path().extension().is_some_and(|x| x == "safetensors"))
        .filter_map(|e| e.file_name().into_string().ok())
        .collect();
    // known models are listed too: asking for one downloads it
    let sub = dir.file_name().and_then(|s| s.to_str()).unwrap_or("");
    names.extend(crate::download::known(sub).map(String::from));
    names.sort();
    names.dedup();
    // recommended LoRAs first (stable: alphabetical within a rating)
    names.sort_by_key(|n| crate::lora::rating_rank(n));
    names
}

fn status_json(pending: &AtomicUsize) -> serde_json::Value {
    let queued = pending.load(Ordering::Relaxed);
    let (stage, done, total, job_id, elapsed_s, eta_s) = crate::progress::snapshot_detailed();
    let state = match (queued, stage) {
        (0, _) => "idle",
        (_, crate::progress::Stage::Idle) => "starting",
        _ => "running",
    };
    serde_json::json!({
        "state": state,
        "queued": queued,
        "stage": stage.name(),
        "done": done,
        "total": total,
        "job_id": job_id,
        "elapsed_s": (elapsed_s * 10.0).round() / 10.0,
        "eta_s": eta_s.map(|e| (e * 10.0).round() / 10.0),
    })
}

/// Load the engine with `load` on a dedicated thread (CUDA state stays on the thread that created it), then
/// serve it on `addr` until the process is stopped (Ctrl-C).
pub fn run<F>(load: F, defaults: Defaults, addr: &str, info: serde_json::Value) -> Result<()>
where
    F: FnOnce() -> Result<Engine> + Send + 'static,
{
    let loras_dir = defaults.loras_dir.clone();
    let (jobs, rx) = std_mpsc::channel::<Job>();
    let (ready_tx, ready) = std_mpsc::channel::<Result<()>>();
    let pending = Arc::new(AtomicUsize::new(0));
    let p2 = pending.clone();
    std::thread::Builder::new().name("h3-engine".into()).spawn(move || match load() {
        Ok(eng) => {
            let _ = ready_tx.send(Ok(()));
            worker(eng, defaults, rx, p2)
        }
        Err(e) => {
            let _ = ready_tx.send(Err(e));
        }
    })?;
    ready.recv().map_err(|_| anyhow!("engine thread died while loading"))??;
    serve(jobs, pending, addr.to_string(), info, loras_dir)?;
    Ok(())
}

/// The startup banner: where to point a browser, and what is loaded.
fn banner(addr: &str, info: &serde_json::Value) {
    use std::io::IsTerminal;
    let tty = std::io::stderr().is_terminal();
    let c = |code: &str, t: &str| if tty { format!("\x1b[{code}m{t}\x1b[0m") } else { t.to_string() };
    let host = addr.replace("0.0.0.0", "localhost").replace("[::]", "localhost");
    let file = |k: &str| info[k].as_str().and_then(|p| std::path::Path::new(p).file_name()).map(|f| f.to_string_lossy().into_owned()).unwrap_or_else(|| "-".into());
    let lora = info["default_lora"].as_str().and_then(|p| std::path::Path::new(p).file_name()).map(|f| f.to_string_lossy().into_owned());
    let ver = info["version"].as_str().unwrap_or("");
    eprintln!();
    eprintln!("  {}  {}", c("1;38;5;215", "▐▌ h3"), c("2", &format!("v{ver} · MiniMax H3 video + audio")));
    eprintln!();
    eprintln!("  {}  {}", c("38;5;215", "web UI   "), c("4", &format!("http://{host}/")));
    eprintln!("  {}  {}", c("38;5;215", "API docs "), c("4", &format!("http://{host}/docs")));
    eprintln!();
    eprintln!("  {}  {}", c("2", "dit      "), file("dit"));
    eprintln!("  {}  {}", c("2", "encoder  "), file("text_encoder"));
    eprintln!("  {}  {} steps{}", c("2", "defaults "), info["default_steps"], lora.map(|l| format!(", lora {l}")).unwrap_or_default());
    eprintln!();
}

#[ntex::main(name = "h3", signals = true)]
async fn serve(jobs: std_mpsc::Sender<Job>, pending: Arc<AtomicUsize>, addr: String, info: serde_json::Value, loras_dir: PathBuf) -> std::io::Result<()> {
    banner(&addr, &info);
    HttpServer::new(async move |_| {
        let (j1, j2, p1, p2, p3, p4) = (jobs.clone(), jobs.clone(), pending.clone(), pending.clone(), pending.clone(), pending.clone());
        let info = info.clone();
        let loras_dir = loras_dir.clone();
        let q_models = loras_dir.parent().unwrap_or(&loras_dir).to_path_buf();
        // keyframes and reference media arrive base64-encoded in the JSON body
        let cfg = web::WebAppConfig::new().set_state(web::types::PayloadConfig::new(512 << 20));
        App::new()
            .with_config(cfg)
            .service(web::resource("/health").to(async || "ok\n"))
            .service(web::resource("/openapi.json").to(async || HttpResponse::Ok().content_type("application/json").body(openapi())))
            .service(web::resource("/docs").to(async || HttpResponse::Ok().content_type("text/html; charset=utf-8").body(DOCS_HTML)))
            .service(web::resource("/v1/info").route(web::get().to(move || {
                let mut i = info.clone();
                i["queued"] = serde_json::json!(p2.load(Ordering::Relaxed));
                let loras = list_loras(&loras_dir);
                let ratings: serde_json::Map<String, serde_json::Value> =
                    loras.iter().filter_map(|n| crate::lora::rating(n).map(|r| (n.clone(), serde_json::json!(r.to_string())))).collect();
                i["loras"] = serde_json::json!(loras);
                i["lora_ratings"] = serde_json::Value::Object(ratings);
                i["controlnets"] = serde_json::json!(list_loras(&loras_dir.with_file_name("model_patches")));
                let models_dir = loras_dir.parent().unwrap_or(&loras_dir);
                i["free_disk_gb"] = serde_json::json!(
                    crate::download::available_disk_bytes(models_dir)
                        .map(|b| (b as f64 / (1u64 << 30) as f64 * 10.0).round() / 10.0)
                );
                i["has_h3_int4"] = serde_json::json!(models_dir.join("diffusion_models/minimax_h3_fl2va_int4_svdquant.safetensors").is_file());
                i["has_vae_int4"] = serde_json::json!(models_dir.join("vae/minimax_h3_video_vae_int4_svdquant.safetensors").is_file());
                i["has_vae_fp16"] = serde_json::json!(models_dir.join("vae/minimax_h3_video_vae_fp16.safetensors").is_file());
                let qp = quantize_state().lock().unwrap().clone();
                let qpct = if qp.total > 0 { ((qp.done * 100) / qp.total).min(100) } else { 0 };
                i["quantize_state"] = serde_json::json!(qp.state);
                i["quantize_done"] = serde_json::json!(qp.done);
                i["quantize_total"] = serde_json::json!(qp.total);
                i["quantize_pct"] = serde_json::json!(qpct);
                #[cfg(feature = "mlx")]
                {
                    i["chip"] = serde_json::json!(crate::apple::chip_brand());
                    if let Ok(st) = crate::apple::memory_stats() {
                        let gib = |b: usize| (b as f64 / (1u64 << 30) as f64 * 100.0).round() / 100.0;
                        i["unified_memory_gb"] = serde_json::json!(gib(st.physical));
                        i["mlx_limit_gb"] = serde_json::json!(gib(st.limit));
                        i["mlx_active_gb"] = serde_json::json!(gib(st.active));
                        i["mlx_peak_gb"] = serde_json::json!(gib(st.peak));
                    }
                }
                async move { HttpResponse::Ok().json(&i) }
            })))
            .service(web::resource("/v1/status").route(web::get().to(move || {
                let s = status_json(&p3);
                async move { HttpResponse::Ok().header("cache-control", "no-store").json(&s) }
            })))
            .service(web::resource("/v1/cancel").route(web::post().to(async || {
                crate::progress::cancel_all();
                HttpResponse::Ok().content_type("text/plain; charset=utf-8").body("cancelled\n")
            })))
            .service(
                web::resource("/v1/generate").route(web::post().to(move |req: HttpRequest, body: Bytes| generate(j1.clone(), p1.clone(), req, body))),
            )
            .service(web::resource("/v1/quantize").route(web::post().to(move |body: Bytes| start_quantize(q_models.clone(), body))))
            .service(web::resource("/v1/jobs").route(web::get().to(job_state)).route(web::delete().to(delete_job)).route(web::post().to(move |req: HttpRequest, body: Bytes| create_job(j2.clone(), p4.clone(), req, body))))
            .service(web::resource("/v1/jobs/list").route(web::get().to(list_jobs)))
            .service(web::resource("/v1/jobs/result").route(web::get().to(job_result)))
            .default_service(web::get().to(ui))
    })
    .bind(addr.as_str(), ntex::SharedCfg::new("h3"))?
    .workers(1)
    .run()
    .await
}

#[cfg(test)]
mod tests {
    #[test]
    fn base64_roundtrip() {
        assert_eq!(super::decode_b64("aGVsbG8gd29ybGQ=").unwrap(), b"hello world");
        assert_eq!(super::decode_b64("data:image/png;base64,aGk=").unwrap(), b"hi");
    }
}
