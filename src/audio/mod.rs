use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{Device, FromSample, Sample, SampleFormat, SizedSample, StreamConfig};
use crossbeam_channel::{Receiver, Sender, unbounded};
use ringbuf::HeapRb;
use ringbuf::traits::{Consumer, Observer, Producer, Split};
use rubato::{FftFixedIn, Resampler};

use crate::engine::{EngineConfig, EngineKind, EngineProcessor, INTERNAL_SAMPLE_RATE};

#[derive(Debug, Clone)]
pub struct AudioDeviceInfo {
    pub id_str: String,
    pub name: String,
    pub is_default: bool,
    pub is_virtual_cable: bool,
    pub default_sample_rate: u32,
    pub channels: u16,
}

#[derive(Debug, Clone)]
pub struct TelemetrySnapshot {
    pub running: bool,
    pub active_engine: EngineKind,
    pub provider_info: String,
    pub input_device_name: String,
    pub output_device_name: String,
    pub input_rate_hz: u32,
    pub output_rate_hz: u32,
    pub input_dbfs: f32,
    pub output_dbfs: f32,
    pub inference_ms: f32,
    pub frame_ms: f32,
    pub rtf: f32,
    pub lsnr_db: Option<f32>,
    pub frames_processed: u64,
    pub input_history: Vec<f32>,
    pub output_history: Vec<f32>,
    pub last_error: Option<String>,
}

impl Default for TelemetrySnapshot {
    fn default() -> Self {
        Self {
            running: false,
            active_engine: EngineKind::DeepFilterNet3,
            provider_info: String::new(),
            input_device_name: String::new(),
            output_device_name: String::new(),
            input_rate_hz: 48_000,
            output_rate_hz: 48_000,
            input_dbfs: -90.0,
            output_dbfs: -90.0,
            inference_ms: 0.0,
            frame_ms: 10.0,
            rtf: 0.0,
            lsnr_db: None,
            frames_processed: 0,
            input_history: vec![-90.0; 120],
            output_history: vec![-90.0; 120],
            last_error: None,
        }
    }
}

pub enum AudioCommand {
    SwitchEngine(EngineKind),
    UpdateConfig(EngineConfig),
    SetInputGainDb(f32),
    SetOutputGainDb(f32),
}

fn is_virtual_cable_name(name: &str) -> bool {
    let low = name.to_ascii_lowercase();
    low.contains("cable")
        || low.contains("vb-audio")
        || low.contains("virtual")
        || low.contains("voicemeeter")
}

pub fn list_input_devices() -> Result<Vec<AudioDeviceInfo>> {
    let host = cpal::default_host();
    let default_id = host.default_input_device().and_then(|d| d.id().ok());
    let mut out = Vec::new();
    for dev in host.input_devices()? {
        let name = dev.to_string();
        let id = dev.id().ok();
        let is_default = id.is_some() && id == default_id;
        let cfg = dev.default_input_config().ok();
        out.push(AudioDeviceInfo {
            id_str: id.map(|x| x.to_string()).unwrap_or_else(|| name.clone()),
            is_virtual_cable: is_virtual_cable_name(&name),
            name,
            is_default,
            default_sample_rate: cfg.as_ref().map(|c| c.sample_rate()).unwrap_or(48_000),
            channels: cfg.as_ref().map(|c| c.channels()).unwrap_or(1),
        });
    }
    Ok(out)
}

pub fn list_output_devices() -> Result<Vec<AudioDeviceInfo>> {
    let host = cpal::default_host();
    let default_id = host.default_output_device().and_then(|d| d.id().ok());
    let mut out = Vec::new();
    for dev in host.output_devices()? {
        let name = dev.to_string();
        let id = dev.id().ok();
        let is_default = id.is_some() && id == default_id;
        let cfg = dev.default_output_config().ok();
        out.push(AudioDeviceInfo {
            id_str: id.map(|x| x.to_string()).unwrap_or_else(|| name.clone()),
            is_virtual_cable: is_virtual_cable_name(&name),
            name,
            is_default,
            default_sample_rate: cfg.as_ref().map(|c| c.sample_rate()).unwrap_or(48_000),
            channels: cfg.as_ref().map(|c| c.channels()).unwrap_or(2),
        });
    }
    Ok(out)
}

fn find_input_device(name_or_id: Option<&str>) -> Result<Device> {
    let host = cpal::default_host();
    if let Some(target) = name_or_id {
        let target_low = target.to_ascii_lowercase();
        for dev in host.input_devices()? {
            let name = dev.to_string();
            let id_match = dev
                .id()
                .ok()
                .is_some_and(|id| id.to_string() == target);
            if id_match || name.to_ascii_lowercase().contains(&target_low) {
                return Ok(dev);
            }
        }
        bail!("Input audio device matching '{}' not found", target);
    }
    host.default_input_device()
        .context("No default input audio device found")
}

fn find_output_device(name_or_id: Option<&str>) -> Result<Device> {
    let host = cpal::default_host();
    if let Some(target) = name_or_id {
        let target_low = target.to_ascii_lowercase();
        for dev in host.output_devices()? {
            let name = dev.to_string();
            let id_match = dev
                .id()
                .ok()
                .is_some_and(|id| id.to_string() == target);
            if id_match || name.to_ascii_lowercase().contains(&target_low) {
                return Ok(dev);
            }
        }
        bail!("Output audio device matching '{}' not found", target);
    }
    host.default_output_device()
        .context("No default output audio device found")
}

pub struct MonoResampler {
    resampler: Option<FftFixedIn<f32>>,
    in_buf: Vec<f32>,
    chunk_in: usize,
    in_scratch: [Vec<f32>; 1],
    out_scratch: [Vec<f32>; 1],
}

impl MonoResampler {
    pub fn new(from_sr: usize, to_sr: usize) -> Result<Self> {
        if from_sr == to_sr {
            return Ok(Self {
                resampler: None,
                in_buf: Vec::new(),
                chunk_in: 0,
                in_scratch: [Vec::new()],
                out_scratch: [Vec::new()],
            });
        }
        let chunk_in = 480;
        let resampler = FftFixedIn::<f32>::new(from_sr, to_sr, chunk_in, 2, 1)
            .with_context(|| format!("Failed to initialize resampler {} -> {}", from_sr, to_sr))?;
        let max_out = resampler.output_frames_max();
        Ok(Self {
            resampler: Some(resampler),
            in_buf: Vec::with_capacity(chunk_in * 4),
            chunk_in,
            in_scratch: [vec![0.0; chunk_in]],
            out_scratch: [vec![0.0; max_out]],
        })
    }

    pub fn process(&mut self, input: &[f32], output: &mut Vec<f32>) -> Result<()> {
        let Some(resampler) = &mut self.resampler else {
            output.extend_from_slice(input);
            return Ok(());
        };
        self.in_buf.extend_from_slice(input);
        while self.in_buf.len() >= self.chunk_in {
            self.in_scratch[0].copy_from_slice(&self.in_buf[..self.chunk_in]);
            self.in_buf.drain(..self.chunk_in);
            let (_in_frames, out_frames) =
                resampler.process_into_buffer(&self.in_scratch, &mut self.out_scratch, None)?;
            output.extend_from_slice(&self.out_scratch[0][..out_frames]);
        }
        Ok(())
    }

    /// Flush remaining buffered samples by zero-padding the final chunk (for offline WAV decoding).
    pub fn flush(&mut self, output: &mut Vec<f32>) -> Result<()> {
        let Some(resampler) = &mut self.resampler else {
            return Ok(());
        };
        if self.in_buf.is_empty() {
            return Ok(());
        }
        let rem = self.in_buf.len();
        self.in_scratch[0][..rem].copy_from_slice(&self.in_buf);
        self.in_scratch[0][rem..].fill(0.0);
        self.in_buf.clear();
        let (_in_frames, out_frames) =
            resampler.process_into_buffer(&self.in_scratch, &mut self.out_scratch, None)?;
        let expected = ((rem as f64 / self.chunk_in as f64) * out_frames as f64).round() as usize;
        let take = expected.min(out_frames);
        output.extend_from_slice(&self.out_scratch[0][..take]);
        Ok(())
    }
}

fn rms_dbfs(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return -90.0;
    }
    let sum_sq: f32 = samples.iter().map(|&x| x * x).sum();
    let rms = (sum_sq / samples.len() as f32).sqrt();
    if rms <= 1e-5 {
        -90.0
    } else {
        (20.0 * rms.log10()).clamp(-90.0, 0.0)
    }
}

fn db_to_linear(db: f32) -> f32 {
    10f32.powf(db / 20.0)
}

fn soft_clip(x: f32) -> f32 {
    if x.abs() <= 0.95 {
        x
    } else {
        0.95 * (x / 0.95).tanh()
    }
}

pub struct LiveAudioSession {
    stop_flag: Arc<AtomicBool>,
    cmd_tx: Sender<AudioCommand>,
    telemetry: Arc<Mutex<TelemetrySnapshot>>,
    worker: Option<JoinHandle<()>>,
}

impl LiveAudioSession {
    pub fn start(
        input_device_query: Option<String>,
        output_device_query: Option<String>,
        engine_kind: EngineKind,
        config: EngineConfig,
        input_gain_db: f32,
        output_gain_db: f32,
    ) -> Result<Self> {
        let input_dev = find_input_device(input_device_query.as_deref())?;
        let output_dev = find_output_device(output_device_query.as_deref())?;

        let input_name = input_dev.to_string();
        let output_name = output_dev.to_string();

        let in_supported = input_dev
            .default_input_config()
            .context("Failed to query default input config")?;
        let out_supported = output_dev
            .default_output_config()
            .context("Failed to query default output config")?;

        let in_rate = in_supported.sample_rate();
        let out_rate = out_supported.sample_rate();
        let in_channels = in_supported.channels() as usize;
        let out_channels = out_supported.channels() as usize;
        let in_format = in_supported.sample_format();
        let out_format = out_supported.sample_format();

        let in_cfg: StreamConfig = in_supported.into();
        let out_cfg: StreamConfig = out_supported.into();

        // Pre-build the AI processor on the calling thread so initialization errors surface immediately
        let mut processor = EngineProcessor::new(engine_kind, config)?;
        let initial_provider = processor.provider_info().to_string();

        let rb_cap = INTERNAL_SAMPLE_RATE * 2; // 2 seconds safety capacity
        let in_rb = HeapRb::<f32>::new(rb_cap);
        let (mut in_prod, mut in_cons) = in_rb.split();

        let out_rb = HeapRb::<f32>::new(rb_cap);
        let (mut out_prod, mut out_cons) = out_rb.split();

        let stop_flag = Arc::new(AtomicBool::new(false));
        let stop_worker = Arc::clone(&stop_flag);

        let (cmd_tx, cmd_rx): (Sender<AudioCommand>, Receiver<AudioCommand>) = unbounded();

        let telemetry = Arc::new(Mutex::new(TelemetrySnapshot {
            running: true,
            active_engine: engine_kind,
            provider_info: initial_provider,
            input_device_name: input_name,
            output_device_name: output_name,
            input_rate_hz: in_rate,
            output_rate_hz: out_rate,
            ..Default::default()
        }));
        let telemetry_worker = Arc::clone(&telemetry);

        let mut in_resampler = MonoResampler::new(in_rate as usize, INTERNAL_SAMPLE_RATE)?;
        let mut out_resampler = MonoResampler::new(INTERNAL_SAMPLE_RATE, out_rate as usize)?;

        let err_tel_in = Arc::clone(&telemetry);
        let err_tel_out = Arc::clone(&telemetry);

        let input_stream = build_input_stream(
            &input_dev,
            &in_cfg,
            in_format,
            in_channels,
            move |mono_chunk| {
                let _ = in_prod.push_slice(mono_chunk);
            },
            move |err| {
                if let Ok(mut t) = err_tel_in.lock() {
                    t.last_error = Some(format!("Input audio error: {}", err));
                }
            },
        )?;

        let output_stream = build_output_stream(
            &output_dev,
            &out_cfg,
            out_format,
            out_channels,
            move |dst_mono| {
                let read = out_cons.pop_slice(dst_mono);
                if read < dst_mono.len() {
                    dst_mono[read..].fill(0.0);
                }
            },
            move |err| {
                if let Ok(mut t) = err_tel_out.lock() {
                    t.last_error = Some(format!("Output audio error: {}", err));
                }
            },
        )?;

        // Prime a tiny silence buffer in output ringbuf to absorb OS callback jitter
        let prime = vec![0.0f32; (out_rate as usize / 100) * 2]; // 20 ms
        let _ = out_prod.push_slice(&prime);

        input_stream.play().context("Failed to start input stream")?;
        output_stream.play().context("Failed to start output stream")?;

        let worker = thread::Builder::new()
            .name("ai-dsp-worker".to_string())
            .spawn(move || {
                // Keep streams alive for the lifetime of the worker thread
                let _in_stream = input_stream;
                let _out_stream = output_stream;

                let mut raw_chunk = vec![0.0f32; 512];
                let mut resampled_48k = Vec::with_capacity(2048);
                let mut processed_48k = Vec::with_capacity(2048);
                let mut out_device_buf = Vec::with_capacity(2048);

                let mut in_gain_db = input_gain_db;
                let mut out_gain_db = output_gain_db;
                let mut frames_processed: u64 = 0;
                let mut last_tel_push = Instant::now();

                while !stop_worker.load(Ordering::Relaxed) {
                    while let Ok(cmd) = cmd_rx.try_recv() {
                        match cmd {
                            AudioCommand::SwitchEngine(kind) => {
                                match processor.switch_engine(kind) {
                                    Ok(()) => {
                                        let stats = processor.last_stats();
                                        if let Ok(mut t) = telemetry_worker.lock() {
                                            t.active_engine = processor.engine_kind();
                                            t.provider_info = processor.provider_info().to_string();
                                            t.inference_ms = stats.inference_ms;
                                            t.frame_ms = stats.frame_ms;
                                            t.rtf = 0.0;
                                            t.lsnr_db = None;
                                            t.last_error = None;
                                        }
                                    }
                                    Err(e) => {
                                        if let Ok(mut t) = telemetry_worker.lock() {
                                            t.last_error = Some(format!(
                                                "Engine switch to {} failed: {}",
                                                kind, e
                                            ));
                                        }
                                    }
                                }
                            }
                            AudioCommand::UpdateConfig(cfg) => {
                                processor.update_config(cfg);
                            }
                            AudioCommand::SetInputGainDb(g) => in_gain_db = g,
                            AudioCommand::SetOutputGainDb(g) => out_gain_db = g,
                        }
                    }

                    let avail = in_cons.occupied_len();
                    if avail == 0 {
                        thread::sleep(Duration::from_millis(2));
                        continue;
                    }

                    let to_read = avail.min(raw_chunk.len());
                    let n = in_cons.pop_slice(&mut raw_chunk[..to_read]);
                    if n == 0 {
                        continue;
                    }

                    let in_gain = db_to_linear(in_gain_db);
                    if (in_gain - 1.0).abs() > 1e-4 {
                        for s in &mut raw_chunk[..n] {
                            *s *= in_gain;
                        }
                    }

                    resampled_48k.clear();
                    if let Err(e) = in_resampler.process(&raw_chunk[..n], &mut resampled_48k) {
                        if let Ok(mut t) = telemetry_worker.lock() {
                            t.last_error = Some(format!("Input resample error: {}", e));
                        }
                        continue;
                    }
                    if resampled_48k.is_empty() {
                        continue;
                    }

                    let in_db = rms_dbfs(&resampled_48k);

                    processed_48k.clear();
                    if let Err(e) = processor.push_and_process(&resampled_48k, &mut processed_48k) {
                        if let Ok(mut t) = telemetry_worker.lock() {
                            t.last_error = Some(format!("Engine process error: {}", e));
                        }
                        continue;
                    }

                    if !processed_48k.is_empty() {
                        frames_processed += 1;
                        let out_gain = db_to_linear(out_gain_db);
                        for s in &mut processed_48k {
                            *s = soft_clip(*s * out_gain);
                        }
                        let out_db = rms_dbfs(&processed_48k);

                        out_device_buf.clear();
                        if let Err(e) = out_resampler.process(&processed_48k, &mut out_device_buf) {
                            if let Ok(mut t) = telemetry_worker.lock() {
                                t.last_error = Some(format!("Output resample error: {}", e));
                            }
                            continue;
                        }

                        if !out_device_buf.is_empty() {
                            // Keep output queue bounded so latency never grows unbounded
                            let max_queued = out_rate as usize / 10; // 100 ms max
                            if out_cons_near_full(&out_prod, max_queued) {
                                // Drop stale backlog by skipping push if severely backed up
                            } else {
                                let _ = out_prod.push_slice(&out_device_buf);
                            }
                        }

                        if last_tel_push.elapsed() >= Duration::from_millis(33) {
                            last_tel_push = Instant::now();
                            let stats = processor.last_stats();
                            if let Ok(mut t) = telemetry_worker.lock() {
                                t.input_dbfs = in_db;
                                t.output_dbfs = out_db;
                                t.inference_ms = stats.inference_ms;
                                t.frame_ms = stats.frame_ms;
                                t.rtf = if stats.frame_ms > 0.0 {
                                    stats.inference_ms / stats.frame_ms
                                } else {
                                    0.0
                                };
                                t.lsnr_db = stats.lsnr_db;
                                t.frames_processed = frames_processed;
                                t.input_history.remove(0);
                                t.input_history.push(in_db);
                                t.output_history.remove(0);
                                t.output_history.push(out_db);
                            }
                        }
                    }
                }

                if let Ok(mut t) = telemetry_worker.lock() {
                    t.running = false;
                }
            })
            .context("Failed to spawn DSP worker thread")?;

        Ok(Self {
            stop_flag,
            cmd_tx,
            telemetry,
            worker: Some(worker),
        })
    }

    pub fn switch_engine(&self, kind: EngineKind) {
        let _ = self.cmd_tx.send(AudioCommand::SwitchEngine(kind));
    }

    pub fn update_config(&self, config: EngineConfig) {
        let _ = self.cmd_tx.send(AudioCommand::UpdateConfig(config));
    }

    pub fn set_input_gain_db(&self, db: f32) {
        let _ = self.cmd_tx.send(AudioCommand::SetInputGainDb(db));
    }

    pub fn set_output_gain_db(&self, db: f32) {
        let _ = self.cmd_tx.send(AudioCommand::SetOutputGainDb(db));
    }

    pub fn snapshot(&self) -> TelemetrySnapshot {
        self.telemetry
            .lock()
            .map(|t| t.clone())
            .unwrap_or_default()
    }

    pub fn take_error(&self) -> Option<String> {
        self.telemetry
            .lock()
            .ok()
            .and_then(|mut t| t.last_error.take())
    }

    pub fn stop(&mut self) {
        self.stop_flag.store(true, Ordering::Relaxed);
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for LiveAudioSession {
    fn drop(&mut self) {
        self.stop();
    }
}

fn out_cons_near_full<T: Producer>(prod: &T, max_occupied: usize) -> bool {
    prod.occupied_len() > max_occupied
}

fn build_input_stream<F, E>(
    dev: &Device,
    cfg: &StreamConfig,
    fmt: SampleFormat,
    channels: usize,
    mut on_mono: F,
    on_err: E,
) -> Result<cpal::Stream>
where
    F: FnMut(&[f32]) + Send + 'static,
    E: FnMut(cpal::Error) + Send + 'static,
{
    let mut mono_buf = Vec::<f32>::with_capacity(4096);
    match fmt {
        SampleFormat::F32 => Ok(dev.build_input_stream(
            *cfg,
            move |data: &[f32], _| {
                downsample_to_mono(data, channels, &mut mono_buf);
                on_mono(&mono_buf);
            },
            on_err,
            None,
        )?),
        SampleFormat::I16 => Ok(dev.build_input_stream(
            *cfg,
            move |data: &[i16], _| {
                downsample_to_mono(data, channels, &mut mono_buf);
                on_mono(&mono_buf);
            },
            on_err,
            None,
        )?),
        SampleFormat::U16 => Ok(dev.build_input_stream(
            *cfg,
            move |data: &[u16], _| {
                downsample_to_mono(data, channels, &mut mono_buf);
                on_mono(&mono_buf);
            },
            on_err,
            None,
        )?),
        other => bail!("Unsupported input sample format: {:?}", other),
    }
}

fn build_output_stream<F, E>(
    dev: &Device,
    cfg: &StreamConfig,
    fmt: SampleFormat,
    channels: usize,
    mut fill_mono: F,
    on_err: E,
) -> Result<cpal::Stream>
where
    F: FnMut(&mut [f32]) + Send + 'static,
    E: FnMut(cpal::Error) + Send + 'static,
{
    let mut mono_buf = Vec::<f32>::with_capacity(4096);
    match fmt {
        SampleFormat::F32 => Ok(dev.build_output_stream(
            *cfg,
            move |data: &mut [f32], _| {
                let frames = data.len() / channels.max(1);
                mono_buf.resize(frames, 0.0);
                fill_mono(&mut mono_buf);
                expand_from_mono(&mono_buf, channels, data);
            },
            on_err,
            None,
        )?),
        SampleFormat::I16 => Ok(dev.build_output_stream(
            *cfg,
            move |data: &mut [i16], _| {
                let frames = data.len() / channels.max(1);
                mono_buf.resize(frames, 0.0);
                fill_mono(&mut mono_buf);
                expand_from_mono(&mono_buf, channels, data);
            },
            on_err,
            None,
        )?),
        SampleFormat::U16 => Ok(dev.build_output_stream(
            *cfg,
            move |data: &mut [u16], _| {
                let frames = data.len() / channels.max(1);
                mono_buf.resize(frames, 0.0);
                fill_mono(&mut mono_buf);
                expand_from_mono(&mono_buf, channels, data);
            },
            on_err,
            None,
        )?),
        other => bail!("Unsupported output sample format: {:?}", other),
    }
}

fn downsample_to_mono<T: Sample>(data: &[T], channels: usize, out: &mut Vec<f32>)
where
    f32: FromSample<T>,
{
    out.clear();
    let ch = channels.max(1);
    if ch == 1 {
        out.extend(data.iter().map(|&s| f32::from_sample(s)));
        return;
    }
    let inv = 1.0 / ch as f32;
    for frame in data.chunks_exact(ch) {
        let sum: f32 = frame.iter().map(|&s| f32::from_sample(s)).sum();
        out.push(sum * inv);
    }
}

fn expand_from_mono<T: SizedSample + FromSample<f32>>(mono: &[f32], channels: usize, dst: &mut [T]) {
    let ch = channels.max(1);
    if ch == 1 {
        for (o, &s) in dst.iter_mut().zip(mono.iter()) {
            *o = T::from_sample(s);
        }
        return;
    }
    for (frame, &s) in dst.chunks_exact_mut(ch).zip(mono.iter()) {
        let sample = T::from_sample(s);
        for o in frame.iter_mut() {
            *o = sample;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mono_resampler_flush_preserves_tail() {
        // 44.1 kHz -> 48 kHz with non-multiple length (1000 samples)
        let input = vec![0.25f32; 1000];
        let mut resampler = MonoResampler::new(44_100, 48_000).expect("resampler init");
        let mut out = Vec::new();
        resampler.process(&input, &mut out).unwrap();
        let before_flush = out.len();
        resampler.flush(&mut out).unwrap();
        assert!(
            out.len() > before_flush,
            "Expected flush to emit remaining tail samples: before={before_flush}, after={}",
            out.len()
        );
    }
}
