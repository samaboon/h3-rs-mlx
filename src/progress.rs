//! Where the engine is in the current request. The pipeline reports into a few atomics as it works;
//! `h3 serve` publishes a [`snapshot`] at `GET /v1/status` so the web UI can draw a progress bar.
//!
//! One request runs at a time (the engine is single-tenant), so a process-wide state is enough.

use std::collections::HashSet;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicU8, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Stage {
    Idle = 0,
    /// Reading the prompt and any keyframes / references (text encoder, VAE encoders)
    Encoding = 1,
    /// The DiT denoising loop: `done` of `total` steps
    Sampling = 2,
    /// Video VAE decode: `done` of `total` chunks
    Decoding = 3,
    /// Audio decode and MP4 mux
    Muxing = 4,
    /// Latent upscaler between the two sampling passes of an upscaled request
    Upscaling = 5,
    /// Fetching a missing model file: `done` of `total` megabytes
    Downloading = 6,
}

impl Stage {
    pub fn name(self) -> &'static str {
        match self {
            Stage::Idle => "idle",
            Stage::Encoding => "encoding",
            Stage::Sampling => "sampling",
            Stage::Decoding => "decoding",
            Stage::Muxing => "muxing",
            Stage::Upscaling => "upscaling",
            Stage::Downloading => "downloading",
        }
    }
}

static STAGE: AtomicU8 = AtomicU8::new(0);
static DONE: AtomicU32 = AtomicU32::new(0);
static TOTAL: AtomicU32 = AtomicU32::new(0);
static SAMPLE_FIRST_DONE_MS: AtomicU64 = AtomicU64::new(0);
static JOB_START_MS: AtomicU64 = AtomicU64::new(0);

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn cancelled_ids() -> &'static Mutex<HashSet<String>> {
    static SET: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
    SET.get_or_init(Default::default)
}

fn current_job_slot() -> &'static Mutex<Option<String>> {
    static CUR: OnceLock<Mutex<Option<String>>> = OnceLock::new();
    CUR.get_or_init(Default::default)
}

/// Enter a stage that has no countable steps.
pub fn stage(s: Stage) {
    DONE.store(0, Relaxed);
    TOTAL.store(0, Relaxed);
    if s != Stage::Sampling {
        SAMPLE_FIRST_DONE_MS.store(0, Relaxed);
    }
    STAGE.store(s as u8, Relaxed);
}

/// Enter (or advance within) a stage that counts: `done` of `total` finished.
pub fn count(s: Stage, done: usize, total: usize) {
    if s == Stage::Sampling && done == 1 {
        SAMPLE_FIRST_DONE_MS.store(now_ms(), Relaxed);
    }
    if s != Stage::Sampling {
        SAMPLE_FIRST_DONE_MS.store(0, Relaxed);
    }
    DONE.store(done as u32, Relaxed);
    TOTAL.store(total as u32, Relaxed);
    STAGE.store(s as u8, Relaxed);
}

pub fn idle() {
    SAMPLE_FIRST_DONE_MS.store(0, Relaxed);
    JOB_START_MS.store(0, Relaxed);
    *current_job_slot().lock().unwrap_or_else(|e| e.into_inner()) = None;
    stage(Stage::Idle)
}

/// `(stage, done, total)`; `total` is 0 for stages that don't count.
pub fn snapshot() -> (Stage, u32, u32) {
    let s = match STAGE.load(Relaxed) {
        1 => Stage::Encoding,
        2 => Stage::Sampling,
        3 => Stage::Decoding,
        4 => Stage::Muxing,
        5 => Stage::Upscaling,
        6 => Stage::Downloading,
        _ => Stage::Idle,
    };
    (s, DONE.load(Relaxed), TOTAL.load(Relaxed))
}

/// Detailed snapshot including active `job_id`, `elapsed_s`, and step-based `eta_s` (when available).
pub fn snapshot_detailed() -> (Stage, u32, u32, Option<String>, f64, Option<f64>) {
    let (stage, done, total) = snapshot();
    let job_id = current_job_slot().lock().unwrap_or_else(|e| e.into_inner()).clone();
    let now = now_ms();
    let start = JOB_START_MS.load(Relaxed);
    let elapsed_s = if start > 0 && now >= start { (now - start) as f64 / 1000.0 } else { 0.0 };
    let eta_s = if stage == Stage::Sampling && done >= 2 && total > done {
        let first = SAMPLE_FIRST_DONE_MS.load(Relaxed);
        if first > 0 && now > first {
            let rate = ((now - first) as f64 / 1000.0) / (done - 1) as f64;
            Some((total - done) as f64 * rate)
        } else {
            None
        }
    } else {
        None
    };
    (stage, done, total, job_id, elapsed_s, eta_s)
}

// Cancellation: `cancel_all` bumps a generation; per-job cancellation records `job_id` in a set
// so queued or running jobs can be cancelled individually without affecting other queued work.
static GEN: AtomicU64 = AtomicU64::new(0);
static RUN: AtomicU64 = AtomicU64::new(0);

/// The generation to stamp a newly queued job with.
pub fn generation() -> u64 {
    GEN.load(Relaxed)
}

/// Cancel the running job and everything queued so far.
pub fn cancel_all() {
    GEN.fetch_add(1, Relaxed);
}

/// Mark a specific job id as cancelled (works whether it is currently queued or running).
pub fn cancel_job(id: &str) {
    cancelled_ids().lock().unwrap_or_else(|e| e.into_inner()).insert(id.to_string());
}

/// Whether a specific job id was individually cancelled.
pub fn is_job_cancelled(id: &str) -> bool {
    cancelled_ids().lock().unwrap_or_else(|e| e.into_inner()).contains(id)
}

/// Clear a finished/skipped job id from the cancellation set.
pub fn clear_job_cancelled(id: &str) {
    cancelled_ids().lock().unwrap_or_else(|e| e.into_inner()).remove(id);
}

/// Whether a job stamped with `gen` has been cancelled.
pub fn is_cancelled(gen: u64) -> bool {
    GEN.load(Relaxed) != gen
}

/// Mark `gen` as the job now using the engine.
pub fn begin(gen: u64) {
    RUN.store(gen, Relaxed);
    JOB_START_MS.store(now_ms(), Relaxed);
    SAMPLE_FIRST_DONE_MS.store(0, Relaxed);
}

/// Mark `gen` and `job_id` as the job currently executing on the engine.
pub fn begin_job(gen: u64, job_id: &str) {
    begin(gen);
    *current_job_slot().lock().unwrap_or_else(|e| e.into_inner()) = Some(job_id.to_string());
}

/// Bail out if the running job was cancelled (either globally or by job id).
pub fn check() -> anyhow::Result<()> {
    if is_cancelled(RUN.load(Relaxed)) {
        anyhow::bail!("cancelled");
    }
    if let Some(id) = current_job_slot().lock().unwrap_or_else(|e| e.into_inner()).as_deref() {
        if is_job_cancelled(id) {
            anyhow::bail!("cancelled");
        }
    }
    Ok(())
}
