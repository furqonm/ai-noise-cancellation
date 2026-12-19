use std::f32::consts::PI;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use hound::{SampleFormat as WavSampleFormat, WavReader, WavSpec, WavWriter};

use crate::audio::MonoResampler;
use crate::engine::{EngineConfig, EngineKind, EngineProcessor, INTERNAL_SAMPLE_RATE};

#[derive(Debug, Clone)]
pub struct WavProcessReport {
    pub engine: EngineKind,
    pub provider_info: String,
    pub audio_duration_sec: f32,
    pub total_process_ms: f32,
    pub mean_frame_ms: f32,
    pub max_frame_ms: f32,
    pub frame_ms: f32,
    pub rtf: f32,
    pub input_rms_dbfs: f32,
    pub output_rms_dbfs: f32,
    pub avg_lsnr_db: Option<f32>,
}

fn calc_rms_db(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return -90.0;
    }
    let e: f32 = samples.iter().map(|&x| x * x).sum();
    let rms = (e / samples.len() as f32).sqrt();
    if rms <= 1e-6 {
        -90.0
    } else {
        (20.0 * rms.log10()).clamp(-90.0, 0.0)
    }
}

pub fn read_wav_mono_48k(path: &Path) -> Result<Vec<f32>> {
    let mut reader =
        WavReader::open(path).with_context(|| format!("Failed to open WAV {}", path.display()))?;
    let spec = reader.spec();
    let channels = spec.channels as usize;
    if channels == 0 {
        bail!("WAV file has 0 channels");
    }

    let raw: Vec<f32> = match spec.sample_format {
        WavSampleFormat::Float => reader
            .samples::<f32>()
            .collect::<std::result::Result<Vec<_>, _>>()?,
        WavSampleFormat::Int => {
            let max_val = (1i64 << (spec.bits_per_sample.saturating_sub(1).min(31))) as f32;
            reader
                .samples::<i32>()
                .map(|r| r.map(|v| (v as f32 / max_val).clamp(-1.0, 1.0)))
                .collect::<std::result::Result<Vec<_>, _>>()?
        }
    };

    let mono: Vec<f32> = if channels == 1 {
        raw
    } else {
        let inv = 1.0 / channels as f32;
        raw.chunks_exact(channels)
            .map(|c| c.iter().sum::<f32>() * inv)
            .collect()
    };

    if spec.sample_rate as usize == INTERNAL_SAMPLE_RATE {
        return Ok(mono);
    }

    let mut resampler = MonoResampler::new(spec.sample_rate as usize, INTERNAL_SAMPLE_RATE)?;
    let mut out = Vec::with_capacity(
        (mono.len() as f64 * INTERNAL_SAMPLE_RATE as f64 / spec.sample_rate as f64) as usize + 1024,
    );
    for chunk in mono.chunks(1024) {
        resampler.process(chunk, &mut out)?;
    }
    resampler.flush(&mut out)?;
    Ok(out)
}

pub fn write_wav_mono_48k(path: &Path, samples: &[f32]) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let spec = WavSpec {
        channels: 1,
        sample_rate: INTERNAL_SAMPLE_RATE as u32,
        bits_per_sample: 32,
        sample_format: WavSampleFormat::Float,
    };
    let mut writer = WavWriter::create(path, spec)
        .with_context(|| format!("Failed to create WAV {}", path.display()))?;
    for &s in samples {
        writer.write_sample(s.clamp(-1.0, 1.0))?;
    }
    writer.finalize()?;
    Ok(())
}

/// Generates a 3-second synthetic noisy speech-like test signal at 48 kHz:
/// - 0.0..0.8s: pure fan/white+hum background noise
/// - 0.8..2.4s: harmonic speech-like formants + background noise
/// - 2.4..3.0s: background noise tail
pub fn generate_synthetic_noisy_wav(duration_sec: f32) -> Vec<f32> {
    let n = (duration_sec * INTERNAL_SAMPLE_RATE as f32) as usize;
    let mut out = Vec::with_capacity(n);
    let mut rng_state: u32 = 0x1234_5678;
    let sr = INTERNAL_SAMPLE_RATE as f32;

    for i in 0..n {
        let t = i as f32 / sr;
        // Simple deterministic xorshift noise + 120 Hz hum (fan/electrical buzz)
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 17;
        rng_state ^= rng_state << 5;
        let white = ((rng_state as f32 / u32::MAX as f32) * 2.0 - 1.0) * 0.04;
        let hum = 0.03 * (2.0 * PI * 120.0 * t).sin() + 0.015 * (2.0 * PI * 240.0 * t).sin();
        let noise = white + hum;

        // Speech-like modulated harmonic signal between 0.8s and 2.4s
        let speech = if (0.8..=2.4).contains(&t) {
            let env = ((t - 0.8) / 0.1).min(1.0) * ((2.4 - t) / 0.1).min(1.0);
            let syllabic = 0.5 + 0.5 * (2.0 * PI * 3.5 * t).sin();
            let f0 = 145.0 + 25.0 * (2.0 * PI * 1.2 * t).sin();
            let harm = 0.25 * (2.0 * PI * f0 * t).sin()
                + 0.16 * (2.0 * PI * 2.0 * f0 * t).sin()
                + 0.10 * (2.0 * PI * 3.0 * f0 * t).sin()
                + 0.06 * (2.0 * PI * 5.0 * f0 * t).sin();
            harm * env * syllabic
        } else {
            0.0
        };

        out.push((speech + noise).clamp(-1.0, 1.0));
    }
    out
}

pub fn process_samples_with_engine(
    samples_48k: &[f32],
    kind: EngineKind,
    config: EngineConfig,
) -> Result<(Vec<f32>, WavProcessReport)> {
    let mut proc = EngineProcessor::new(kind, config)?;
    let hop = match kind {
        EngineKind::OnnxRuntimeCpu | EngineKind::OnnxRuntimeDirectMl => 768,
        EngineKind::DeepFilterNet3 | EngineKind::Bypass => 480,
    };

    let mut out = Vec::with_capacity(samples_48k.len() + hop);
    let mut frame_times = Vec::with_capacity(samples_48k.len() / hop + 1);
    let mut lsnr_sum = 0.0f32;
    let mut lsnr_count = 0usize;
    let mut frame_ms = hop as f32 / (INTERNAL_SAMPLE_RATE as f32 / 1000.0);

    let t_total = Instant::now();
    for chunk in samples_48k.chunks(hop) {
        let prev_len = out.len();
        proc.push_and_process(chunk, &mut out)?;
        if out.len() > prev_len {
            let st = proc.last_stats();
            frame_times.push(st.inference_ms);
            frame_ms = st.frame_ms;
            if let Some(lsnr) = st.lsnr_db {
                lsnr_sum += lsnr;
                lsnr_count += 1;
            }
        }
    }
    proc.flush(&mut out)?;
    out.truncate(samples_48k.len());
    let total_process_ms = t_total.elapsed().as_secs_f32() * 1000.0;

    let mean_frame_ms = if frame_times.is_empty() {
        0.0
    } else {
        frame_times.iter().sum::<f32>() / frame_times.len() as f32
    };
    let max_frame_ms = frame_times.iter().copied().fold(0.0f32, f32::max);
    let audio_duration_sec = samples_48k.len() as f32 / INTERNAL_SAMPLE_RATE as f32;
    let rtf = if audio_duration_sec > 0.0 {
        (total_process_ms / 1000.0) / audio_duration_sec
    } else {
        0.0
    };

    let report = WavProcessReport {
        engine: kind,
        provider_info: proc.provider_info().to_string(),
        audio_duration_sec,
        total_process_ms,
        mean_frame_ms,
        max_frame_ms,
        frame_ms,
        rtf,
        input_rms_dbfs: calc_rms_db(samples_48k),
        output_rms_dbfs: calc_rms_db(&out),
        avg_lsnr_db: if lsnr_count > 0 {
            Some(lsnr_sum / lsnr_count as f32)
        } else {
            None
        },
    };

    Ok((out, report))
}

pub fn denoise_wav_file(
    input_path: &Path,
    output_path: &Path,
    kind: EngineKind,
    config: EngineConfig,
) -> Result<WavProcessReport> {
    let samples = read_wav_mono_48k(input_path)?;
    let (cleaned, report) = process_samples_with_engine(&samples, kind, config)?;
    write_wav_mono_48k(output_path, &cleaned)?;
    Ok(report)
}

pub fn benchmark_all_engines(
    samples_48k: &[f32],
    config: &EngineConfig,
) -> Vec<(EngineKind, Result<WavProcessReport>)> {
    let engines = [
        EngineKind::DeepFilterNet3,
        EngineKind::OnnxRuntimeCpu,
        EngineKind::OnnxRuntimeDirectMl,
    ];
    engines
        .into_iter()
        .map(|kind| {
            let res = process_samples_with_engine(samples_48k, kind, config.clone())
                .map(|(_, report)| report);
            (kind, res)
        })
        .collect()
}
