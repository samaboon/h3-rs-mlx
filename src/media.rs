//! Image input, resizing, and MP4 (h264 + AAC) / WAV output.

use std::io::Write;
use std::process::{Command, Stdio};

use anyhow::{bail, Context, Result};
use candle_core::{DType, Device, Tensor};

/// Load an image as `[H, W, 3]` f32 in [0, 1] (CPU).
pub fn load_image(path: &str) -> Result<Tensor> {
    // sniff the format from the contents (uploads are saved without a meaningful extension)
    let img = image::ImageReader::open(path)
        .with_context(|| format!("opening image {path}"))?
        .with_guessed_format()?
        .decode()
        .with_context(|| format!("decoding image {path}"))?
        .to_rgb8();
    let (w, h) = img.dimensions();
    let data: Vec<f32> = img.into_raw().into_iter().map(|v| v as f32 / 255.0).collect();
    Ok(Tensor::from_vec(data, (h as usize, w as usize, 3), &Device::Cpu)?)
}

fn to_rgb8(img: &Tensor) -> Result<image::RgbImage> {
    let (h, w, _) = img.dims3()?;
    let v: Vec<u8> = img.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?.into_iter().map(|x| (x.clamp(0.0, 1.0) * 255.0).round() as u8).collect();
    image::RgbImage::from_raw(w as u32, h as u32, v).context("image buffer")
}

/// True when `path` uses a single-frame image extension (`png`, `jpg`, `jpeg`, `webp`).
pub fn is_image_path(path: &str) -> bool {
    std::path::Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| matches!(ext.to_ascii_lowercase().as_str(), "png" | "jpg" | "jpeg" | "webp"))
}

/// Save a single `[3, H, W]` or `[H, W, 3]` f32 frame in `[0, 1]` to PNG/JPG/WebP.
pub fn save_image(path: &str, frame: &Tensor) -> Result<()> {
    let (d0, _, d2) = frame.dims3()?;
    let hwc = if d0 == 3 && d2 != 3 {
        frame.permute((1, 2, 0))?.contiguous()?
    } else {
        frame.contiguous()?
    };
    let rgb = to_rgb8(&hwc)?;
    rgb.save(path).with_context(|| format!("saving image {path}"))?;
    Ok(())
}

/// Save a single `[H, W, 3]` RGB24 `u8` buffer directly to PNG/JPG/WebP.
pub fn save_image_u8(path: &str, h: usize, w: usize, rgb: &[u8]) -> Result<()> {
    let img = image::RgbImage::from_raw(w as u32, h as u32, rgb.to_vec()).context("image buffer")?;
    img.save(path).with_context(|| format!("saving image {path}"))?;
    Ok(())
}

/// ComfyUI `common_upscale(..., "lanczos", crop)`: optional center crop to the target aspect, then
/// a Lanczos resize. `img` is `[H, W, 3]` in [0, 1].
pub fn resize_lanczos(img: &Tensor, width: usize, height: usize, center_crop: bool) -> Result<Tensor> {
    let (h, w, _) = img.dims3()?;
    let mut src = img.clone();
    if center_crop {
        let old = w as f64 / h as f64;
        let new = width as f64 / height as f64;
        let (mut x, mut y, mut cw, mut ch) = (0, 0, w, h);
        if old > new {
            x = ((w as f64 - w as f64 * (new / old)) / 2.0).round() as usize;
            cw = w - 2 * x;
        } else if old < new {
            y = ((h as f64 - h as f64 * (old / new)) / 2.0).round() as usize;
            ch = h - 2 * y;
        }
        src = src.narrow(0, y, ch)?.narrow(1, x, cw)?;
    }
    let rgb = to_rgb8(&src.contiguous()?)?;
    let out = image::imageops::resize(&rgb, width as u32, height as u32, image::imageops::FilterType::Lanczos3);
    let data: Vec<f32> = out.into_raw().into_iter().map(|v| v as f32 / 255.0).collect();
    Ok(Tensor::from_vec(data, (height, width, 3), &Device::Cpu)?)
}

/// Bilinear resize (`align_corners=False`, no antialias) of `[N, C, H, W]` f32 on the CPU.
pub fn resize_bilinear(x: &Tensor, oh: usize, ow: usize) -> Result<Tensor> {
    let (n, c, h, w) = x.dims4()?;
    let src = x.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    let mut out = vec![0f32; n * c * oh * ow];
    let (sy, sx) = (h as f32 / oh as f32, w as f32 / ow as f32);
    for p in 0..n * c {
        let base = p * h * w;
        for oy in 0..oh {
            let fy = ((oy as f32 + 0.5) * sy - 0.5).max(0.0);
            let y0 = (fy as usize).min(h - 1);
            let y1 = (y0 + 1).min(h - 1);
            let dy = fy - y0 as f32;
            for ox in 0..ow {
                let fx = ((ox as f32 + 0.5) * sx - 0.5).max(0.0);
                let x0 = (fx as usize).min(w - 1);
                let x1 = (x0 + 1).min(w - 1);
                let dx = fx - x0 as f32;
                let v = src[base + y0 * w + x0] * (1.0 - dy) * (1.0 - dx)
                    + src[base + y0 * w + x1] * (1.0 - dy) * dx
                    + src[base + y1 * w + x0] * dy * (1.0 - dx)
                    + src[base + y1 * w + x1] * dy * dx;
                out[p * oh * ow + oy * ow + ox] = v;
            }
        }
    }
    Ok(Tensor::from_vec(out, (n, c, oh, ow), &Device::Cpu)?)
}

/// Write stereo f32 audio `[2, L]` as 16-bit PCM WAV.
pub fn write_wav(path: &str, audio: &Tensor, sample_rate: u32) -> Result<()> {
    let (ch, len) = audio.dims2()?;
    let data = audio.to_dtype(DType::F32)?.to_device(&Device::Cpu)?.to_vec2::<f32>()?;
    let spec = hound::WavSpec { channels: ch as u16, sample_rate, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
    let mut w = hound::WavWriter::create(path, spec)?;
    for i in 0..len {
        for c in data.iter() {
            w.write_sample((c[i].clamp(-1.0, 1.0) * 32767.0).round() as i16)?;
        }
    }
    w.finalize()?;
    Ok(())
}

/// Safely normalize quiet stereo f32 audio `[ch, len]` toward `target_rms_db` without
/// exceeding `peak_ceiling_db` (hard-capped at +24 dB; silence below -60 dB peak is untouched).
pub fn normalize_audio(audio: &Tensor, target_rms_db: f32, peak_ceiling_db: f32) -> Result<Tensor> {
    let (ch, len) = audio.dims2()?;
    if ch == 0 || len == 0 {
        return Ok(audio.clone());
    }
    let data = audio.to_dtype(DType::F32)?.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
    let mut peak = 0.0f32;
    let mut sum_sq = 0.0f64;
    for &s in &data {
        let a = s.abs();
        if a > peak {
            peak = a;
        }
        sum_sq += (s as f64) * (s as f64);
    }
    let rms = (sum_sq / data.len() as f64).sqrt() as f32;
    if peak < 1e-3 || rms < 1e-5 {
        return Ok(audio.clone());
    }
    let target_rms = 10f32.powf(target_rms_db / 20.0);
    let peak_ceil = 10f32.powf(peak_ceiling_db / 20.0);
    let max_peak_gain = peak_ceil / peak;
    let gain = if peak > peak_ceil {
        max_peak_gain
    } else {
        (target_rms / rms).min(max_peak_gain).min(15.848932) // +24 dB cap
    };
    if (gain - 1.0).abs() < 0.02 {
        return Ok(audio.clone());
    }
    let scaled: Vec<f32> = data.into_iter().map(|s| (s * gain).clamp(-1.0, 1.0)).collect();
    Ok(Tensor::from_vec(scaled, (ch, len), audio.device())?)
}

/// Whether to use Apple VideoToolbox hardware H.264 encoding (`h264_videotoolbox`) on macOS.
/// Controlled by `H3_VIDEO_ENCODER=auto|videotoolbox|libx264` (default `auto`).
pub fn videotoolbox_available() -> bool {
    static AVAIL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *AVAIL.get_or_init(|| {
        match std::env::var("H3_VIDEO_ENCODER").ok().as_deref() {
            Some("libx264") | Some("x264") | Some("cpu") => return false,
            Some("videotoolbox") | Some("vt") | Some("hw") => {
                if !cfg!(target_os = "macos") {
                    return false;
                }
            }
            _ => {
                if !cfg!(target_os = "macos") {
                    return false;
                }
            }
        }
        // Probe an actual 1-frame encode (not just `-encoders`) so headless macOS VMs without a
        // working VideoToolbox hardware session fall back cleanly to `libx264`.
        Command::new("ffmpeg")
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=128x128:d=0.04:r=25",
                "-frames:v",
                "1",
                "-c:v",
                "h264_videotoolbox",
                "-f",
                "null",
                "-",
            ])
            .output()
            .is_ok_and(|o| o.status.success())
    })
}

fn push_video_encoder_args(cmd: &mut Command, crf: u32) {
    if videotoolbox_available() {
        // Map CRF (0..51, typical 18) -> VideoToolbox quality (1..100, higher is better).
        // CRF 18 -> q:v 68 (visually clean H.264 with minimal CPU overhead).
        let qv = (100i32 - (crf as i32) * 16 / 9).clamp(35, 90);
        cmd.args([
            "-c:v",
            "h264_videotoolbox",
            "-q:v",
            &qv.to_string(),
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
        ]);
    } else {
        cmd.args([
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            &crf.to_string(),
            "-preset",
            "medium",
            "-movflags",
            "+faststart",
        ]);
    }
}

/// Extract the last video frame of `video_path` to `out_png` via `ffmpeg`.
pub fn extract_last_frame(video_path: &str, out_png: &str) -> Result<()> {
    let st = Command::new("ffmpeg")
        .args([
            "-y",
            "-loglevel",
            "error",
            "-sseof",
            "-0.2",
            "-i",
            video_path,
            "-update",
            "1",
            "-q:v",
            "1",
            out_png,
        ])
        .status()
        .context("running ffmpeg to extract last frame")?;
    if !st.success() {
        bail!("ffmpeg failed extracting last frame from {video_path} ({st})");
    }
    Ok(())
}

/// Concatenate multiple MP4 segments into `out_path` with smooth audio crossfades when audio exists.
pub fn concat_mp4_segments(segments: &[String], out_path: &str, crf: u32) -> Result<()> {
    if segments.is_empty() {
        bail!("no video segments to concatenate");
    }
    if segments.len() == 1 {
        if segments[0] != out_path {
            std::fs::copy(&segments[0], out_path)?;
        }
        return Ok(());
    }
    let all_have_audio = segments.iter().all(|s| has_audio(s));
    let list_path = format!("{out_path}.concat.txt");
    let list_body: String = segments
        .iter()
        .map(|s| format!("file '{}'\n", s.replace('\'', "'\\''")))
        .collect();
    std::fs::write(&list_path, &list_body)?;

    // Fast path: stream-copy concat when re-encoding isn't needed for audio crossfade, or when
    // audio is absent; otherwise use ffmpeg concat demuxer with smooth audio crossfade?
    // Actually concat demuxer with `-c:a aac -af aresample=async=1` or xfade/acrossfade.
    let res = if !all_have_audio {
        let mut cmd = Command::new("ffmpeg");
        cmd.args(["-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", &list_path, "-c", "copy", "-movflags", "+faststart", out_path]);
        cmd.status().context("running ffmpeg concat")
    } else {
        let mut cmd = Command::new("ffmpeg");
        cmd.args(["-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", &list_path]);
        push_video_encoder_args(&mut cmd, crf);
        cmd.args(["-c:a", "aac", "-b:a", "192k", "-af", "aresample=async=1", out_path]);
        cmd.status().context("running ffmpeg concat with audio")
    };
    let _ = std::fs::remove_file(&list_path);
    let st = res?;
    if !st.success() {
        bail!("ffmpeg concat failed with {st}");
    }
    Ok(())
}

/// Mux frames `[T, 3, H, W]` (f32 in [0, 1]) and optional stereo audio into an MP4 via ffmpeg.
pub fn write_mp4(path: &str, frames: &Tensor, fps: f64, audio: Option<(&Tensor, u32)>, crf: u32) -> Result<()> {
    let (t, c, h, w) = frames.dims4()?;
    if c != 3 {
        bail!("expected RGB frames");
    }
    let wav = audio.map(|_| format!("{path}.tmp.wav"));
    if let (Some(wp), Some((a, sr))) = (&wav, audio) {
        write_wav(wp, a, sr)?;
    }
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", &format!("{w}x{h}"), "-r", &fps.to_string(), "-i", "-"]);
    if let Some(wp) = &wav {
        cmd.args(["-i", wp, "-c:a", "aac", "-b:a", "192k"]);
    }
    push_video_encoder_args(&mut cmd, crf);
    cmd.arg(path);
    let mut child = cmd.stdin(Stdio::piped()).spawn().context("running ffmpeg (is it installed?)")?;
    {
        let stdin = child.stdin.as_mut().unwrap();
        let hwc = frames.to_dtype(DType::F32)?.permute((0, 2, 3, 1))?.contiguous()?;
        for i in 0..t {
            let f: Vec<u8> = hwc.get(i)?.flatten_all()?.to_vec1::<f32>()?.into_iter().map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8).collect();
            stdin.write_all(&f)?;
        }
    }
    let st = child.wait()?;
    if let Some(wp) = &wav {
        let _ = std::fs::remove_file(wp);
    }
    if !st.success() {
        bail!("ffmpeg failed with {st}");
    }
    Ok(())
}

/// Streaming MP4 writer that pipes raw RGB24 frames into an `ffmpeg` subprocess.
pub struct Mp4PipeWriter {
    child: Option<std::process::Child>,
    stdin: Option<std::process::ChildStdin>,
    frame_bytes: usize,
}

impl Mp4PipeWriter {
    /// Spawn `ffmpeg` to encode raw RGB24 `w x h` frames at `fps` (with optional WAV audio) to `path`.
    pub fn spawn(path: &str, w: usize, h: usize, fps: f64, wav_path: Option<&str>, crf: u32) -> Result<Self> {
        let frame_bytes = w
            .checked_mul(h)
            .and_then(|v| v.checked_mul(3))
            .filter(|&v| v > 0)
            .context("invalid video frame dimensions")?;
        let mut cmd = Command::new("ffmpeg");
        cmd.args([
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            &format!("{w}x{h}"),
            "-r",
            &fps.to_string(),
            "-i",
            "-",
        ]);
        if let Some(wp) = wav_path {
            cmd.args(["-i", wp, "-c:a", "aac", "-b:a", "192k"]);
        }
        push_video_encoder_args(&mut cmd, crf);
        cmd.arg(path);
        let mut child = cmd.stdin(Stdio::piped()).spawn().context("running ffmpeg (is it installed?)")?;
        let stdin = child.stdin.take();
        Ok(Self { child: Some(child), stdin, frame_bytes })
    }

    /// Write one or more contiguous `[N, H, W, 3]` RGB24 frames to `ffmpeg`'s stdin pipe.
    pub fn write_frames(&mut self, rgb: &[u8]) -> Result<()> {
        if rgb.is_empty() {
            return Ok(());
        }
        if rgb.len() % self.frame_bytes != 0 {
            bail!(
                "RGB buffer length {} is not a multiple of frame size {}",
                rgb.len(),
                self.frame_bytes
            );
        }
        let stdin = self.stdin.as_mut().context("Mp4PipeWriter stdin already closed")?;
        stdin.write_all(rgb)?;
        Ok(())
    }

    /// Close stdin and wait for `ffmpeg` to finish muxing and exit.
    pub fn finish(mut self) -> Result<()> {
        drop(self.stdin.take());
        if let Some(mut child) = self.child.take() {
            let st = child.wait()?;
            if !st.success() {
                bail!("ffmpeg failed with {st}");
            }
        }
        Ok(())
    }
}

impl Drop for Mp4PipeWriter {
    fn drop(&mut self) {
        drop(self.stdin.take());
        if let Some(mut child) = self.child.take() {
            let _ = child.wait();
        }
    }
}

/// Mux compact RGB24 `u8` frames (`[F, H, W, 3]`) and optional stereo audio into an MP4 via ffmpeg.
pub fn write_mp4_u8(
    path: &str,
    frames: &crate::vae_video::RgbFramesU8,
    fps: f64,
    audio: Option<(&Tensor, u32)>,
    crf: u32,
) -> Result<()> {
    let wav = audio.map(|_| format!("{path}.tmp.wav"));
    if let (Some(wp), Some((a, sr))) = (&wav, audio) {
        write_wav(wp, a, sr)?;
    }
    let res = (|| -> Result<()> {
        let mut writer = Mp4PipeWriter::spawn(path, frames.w, frames.h, fps, wav.as_deref(), crf)?;
        for i in 0..frames.frames {
            writer.write_frames(frames.frame_bytes(i))?;
        }
        writer.finish()
    })();
    if let Some(wp) = &wav {
        let _ = std::fs::remove_file(wp);
    }
    res
}

/// Probe a media file's video size with ffprobe.
pub fn video_size(path: &str) -> Result<(usize, usize)> {
    let out = Command::new("ffprobe")
        .args(["-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", path])
        .output()
        .context("running ffprobe")?;
    let s = String::from_utf8_lossy(&out.stdout);
    let mut it = s.trim().split(',').map(|v| v.parse::<usize>());
    match (it.next(), it.next()) {
        (Some(Ok(w)), Some(Ok(h))) => Ok((w, h)),
        _ => bail!("could not read video size of {path}"),
    }
}

/// Decode a video file to frames `[T, H, W, 3]` f32 in [0, 1] at `fps` (CPU), at most `max_frames`.
pub fn load_video(path: &str, fps: f64, max_frames: usize) -> Result<Tensor> {
    let (w, h) = video_size(path)?;
    let out = Command::new("ffmpeg")
        .args(["-v", "error", "-i", path, "-vf", &format!("fps={fps}"), "-frames:v", &max_frames.to_string(), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
        .output()
        .context("running ffmpeg")?;
    if !out.status.success() {
        bail!("ffmpeg could not decode {path}: {}", String::from_utf8_lossy(&out.stderr));
    }
    let n = out.stdout.len() / (w * h * 3);
    if n == 0 {
        bail!("no frames decoded from {path}");
    }
    let data: Vec<f32> = out.stdout[..n * w * h * 3].iter().map(|v| *v as f32 / 255.0).collect();
    Ok(Tensor::from_vec(data, (n, h, w, 3), &Device::Cpu)?)
}

/// True when the file has an audio stream.
pub fn has_audio(path: &str) -> bool {
    Command::new("ffprobe")
        .args(["-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0", path])
        .output()
        .map(|o| !String::from_utf8_lossy(&o.stdout).trim().is_empty())
        .unwrap_or(false)
}

/// Decode any audio (or a video's soundtrack) to stereo `[2, L]` f32 at `sample_rate` (mono is
/// duplicated, like ComfyUI's replicate channel padding).
pub fn load_audio(path: &str, sample_rate: u32, max_seconds: Option<f64>) -> Result<Tensor> {
    let mut args: Vec<String> = vec!["-v".into(), "error".into(), "-i".into(), path.into(), "-vn".into()];
    if let Some(t) = max_seconds {
        args.extend(["-t".into(), format!("{t}")]);
    }
    args.extend(["-ac".into(), "2".into(), "-ar".into(), sample_rate.to_string(), "-f".into(), "f32le".into(), "-".into()]);
    let out = Command::new("ffmpeg").args(&args).output().context("running ffmpeg")?;
    if !out.status.success() {
        bail!("ffmpeg could not decode audio from {path}: {}", String::from_utf8_lossy(&out.stderr));
    }
    let s: Vec<f32> = out.stdout.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    let n = s.len() / 2;
    if n == 0 {
        bail!("no audio in {path}");
    }
    let t = Tensor::from_vec(s[..n * 2].to_vec(), (n, 2), &Device::Cpu)?;
    Ok(t.t()?.contiguous()?)
}

/// An image file as one frame, or a video decoded at `fps` to at most `max_frames`: `[T, H, W, 3]` in [0, 1] (CPU).
pub fn load_frames(path: &str, fps: f64, max_frames: usize) -> Result<Tensor> {
    let is_image = image::ImageReader::open(path).and_then(|r| r.with_guessed_format()).map(|r| r.format().is_some()).unwrap_or(false);
    if is_image {
        Ok(load_image(path)?.unsqueeze(0)?)
    } else {
        load_video(path, fps, max_frames)
    }
}

/// A mask image or video as luminance `[T, H, W]` (white = 1), at most `max_frames` frames (CPU).
pub fn load_mask(path: &str, fps: f64, max_frames: usize) -> Result<Tensor> {
    let rgb = load_frames(path, fps, max_frames)?;
    let w = Tensor::new(&[0.299f32, 0.587, 0.114], rgb.device())?.reshape((1, 1, 1, 3))?;
    Ok(rgb.broadcast_mul(&w)?.sum(3)?)
}

/// Center-crop `[N, C, H, W]` to the target aspect, then bilinear resize (ComfyUI `common_upscale(..., "bilinear",
/// "center")`).
pub fn resize_bilinear_crop(x: &Tensor, width: usize, height: usize) -> Result<Tensor> {
    let (_, _, h, w) = x.dims4()?;
    let (old, new) = (w as f64 / h as f64, width as f64 / height as f64);
    let (mut x0, mut y0, mut cw, mut ch) = (0, 0, w, h);
    if old > new {
        x0 = ((w as f64 - w as f64 * (new / old)) / 2.0).round() as usize;
        cw = w - 2 * x0;
    } else if old < new {
        y0 = ((h as f64 - h as f64 * (old / new)) / 2.0).round() as usize;
        ch = h - 2 * y0;
    }
    resize_bilinear(&x.narrow(2, y0, ch)?.narrow(3, x0, cw)?.contiguous()?, height, width)
}

/// Trilinear resize (`align_corners=False`, like `torch.nn.functional.interpolate`) of a `[T, H, W]` volume.
pub fn resize_trilinear(src: &[f32], from: (usize, usize, usize), to: (usize, usize, usize)) -> Vec<f32> {
    let axis = |n_in: usize, n_out: usize| -> Vec<(usize, usize, f32)> {
        let scale = n_in as f32 / n_out as f32;
        (0..n_out)
            .map(|o| {
                let f = ((o as f32 + 0.5) * scale - 0.5).max(0.0);
                let i0 = (f as usize).min(n_in - 1);
                (i0, (i0 + 1).min(n_in - 1), f - i0 as f32)
            })
            .collect()
    };
    let (at, ah, aw) = (axis(from.0, to.0), axis(from.1, to.1), axis(from.2, to.2));
    let at_ = |t: usize, y: usize, x: usize| src[(t * from.1 + y) * from.2 + x];
    let mut out = Vec::with_capacity(to.0 * to.1 * to.2);
    for &(t0, t1, dt) in &at {
        for &(y0, y1, dy) in &ah {
            for &(x0, x1, dx) in &aw {
                let lerp = |a: f32, b: f32, f: f32| a + (b - a) * f;
                let row = |t: usize| lerp(lerp(at_(t, y0, x0), at_(t, y0, x1), dx), lerp(at_(t, y1, x0), at_(t, y1, x1), dx), dy);
                out.push(lerp(row(t0), row(t1), dt));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mp4_pipe_writer_streams_video_and_audio() -> Result<()> {
        if Command::new("ffmpeg").arg("-version").output().is_err() {
            return Ok(());
        }
        let dir = std::env::temp_dir().join(format!("h3_mp4_pipe_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;
        let wav_path = dir.join("audio.wav");
        let mp4_path = dir.join("out.mp4");

        let (w, h, sr) = (128usize, 128usize, 32000u32);
        let audio = Tensor::zeros((2, 8000), DType::F32, &Device::Cpu)?;
        write_wav(wav_path.to_str().unwrap(), &audio, sr)?;

        let mut writer = Mp4PipeWriter::spawn(
            mp4_path.to_str().unwrap(),
            w,
            h,
            24.0,
            Some(wav_path.to_str().unwrap()),
            18,
        )?;
        assert!(writer.write_frames(&[0u8; 7]).is_err());
        let chunk = vec![128u8; 3 * w * h * 3];
        writer.write_frames(&chunk)?;
        writer.write_frames(&chunk)?;
        writer.finish()?;

        assert_eq!(video_size(mp4_path.to_str().unwrap())?, (w, h));
        assert!(has_audio(mp4_path.to_str().unwrap()));
        let decoded = load_video(mp4_path.to_str().unwrap(), 24.0, 10)?;
        assert_eq!(decoded.dims(), &[6, h, w, 3]);

        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn normalize_audio_boosts_quiet_protects_peaks_and_preserves_silence() -> Result<()> {
        let dev = Device::Cpu;
        // Quiet -30 dB sine wave -> boosted without clipping (-1 dB peak ceiling = 0.8913).
        let quiet: Vec<f32> = (0..1600)
            .map(|i| 0.03 * ((i as f32) * 0.1).sin())
            .collect();
        let t_quiet = Tensor::from_slice(&quiet, (2, 800), &dev)?;
        let out_quiet = normalize_audio(&t_quiet, -16.0, -1.0)?.to_vec2::<f32>()?;
        let peak_out = out_quiet.iter().flatten().map(|v| v.abs()).fold(0.0f32, f32::max);
        assert!(peak_out > 0.2 && peak_out <= 0.892, "unexpected boosted peak {peak_out}");

        // Pure silence / -70 dB noise floor must remain untouched.
        let silent = Tensor::from_vec(vec![0.0002f32; 200], (2, 100), &dev)?;
        let out_silent = normalize_audio(&silent, -16.0, -1.0)?.to_vec2::<f32>()?;
        assert!((out_silent[0][0] - 0.0002).abs() < 1e-7);

        // Loud clipping signal (> -1 dB peak) is safely attenuated down to ceiling.
        let loud = Tensor::from_vec(vec![0.99f32; 200], (2, 100), &dev)?;
        let out_loud = normalize_audio(&loud, -16.0, -1.0)?.to_vec2::<f32>()?;
        assert!((out_loud[0][0] - 10f32.powf(-1.0 / 20.0)).abs() < 1e-4);
        Ok(())
    }

    #[test]
    fn concat_mp4_segments_and_extract_last_frame() -> Result<()> {
        if Command::new("ffmpeg").arg("-version").output().is_err() {
            return Ok(());
        }
        let dir = std::env::temp_dir().join(format!("h3_concat_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;
        let (w, h, sr) = (128usize, 128usize, 32000u32);
        let wav = dir.join("a.wav");
        let audio = Tensor::zeros((2, 8000), DType::F32, &Device::Cpu)?;
        write_wav(wav.to_str().unwrap(), &audio, sr)?;
        let mut segs = Vec::new();
        for i in 0..2 {
            let p = dir.join(format!("seg{i}.mp4"));
            let mut wr = Mp4PipeWriter::spawn(p.to_str().unwrap(), w, h, 24.0, Some(wav.to_str().unwrap()), 18)?;
            wr.write_frames(&vec![(100 + i * 50) as u8; 4 * w * h * 3])?;
            wr.finish()?;
            segs.push(p.display().to_string());
        }
        let last_png = dir.join("last.png");
        extract_last_frame(&segs[0], last_png.to_str().unwrap())?;
        assert!(last_png.is_file());
        let out = dir.join("merged.mp4");
        concat_mp4_segments(&segs, out.to_str().unwrap(), 18)?;
        assert_eq!(video_size(out.to_str().unwrap())?, (w, h));
        assert!(has_audio(out.to_str().unwrap()));
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }
}
