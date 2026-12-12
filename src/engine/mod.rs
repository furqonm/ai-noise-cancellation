pub mod dfnet;
pub mod gtcrn_onnx;

use std::fmt;
use std::path::PathBuf;

use anyhow::Result;
use serde::{Deserialize, Serialize};

use self::dfnet::DeepFilterNetEngine;
use self::gtcrn_onnx::{ExecutionBackend, GtcrnOnnxEngine};

pub const INTERNAL_SAMPLE_RATE: usize = 48_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EngineKind {
    DeepFilterNet3,
    OnnxRuntimeCpu,
    OnnxRuntimeDirectMl,
    Bypass,
}

impl EngineKind {
    pub const ALL: [EngineKind; 4] = [
        EngineKind::DeepFilterNet3,
        EngineKind::OnnxRuntimeCpu,
        EngineKind::OnnxRuntimeDirectMl,
        EngineKind::Bypass,
    ];

    pub fn display_name(self) -> &'static str {
        match self {
            EngineKind::DeepFilterNet3 => "DeepFilterNet3 (Tract CPU)",
            EngineKind::OnnxRuntimeCpu => "ONNX Runtime (CPU - GTCRN)",
            EngineKind::OnnxRuntimeDirectMl => "ONNX Runtime (DirectML GPU - GTCRN)",
            EngineKind::Bypass => "Bypass (Raw Mic / No AI)",
        }
    }

    pub fn short_name(self) -> &'static str {
        match self {
            EngineKind::DeepFilterNet3 => "dfnet3",
            EngineKind::OnnxRuntimeCpu => "ort-cpu",
            EngineKind::OnnxRuntimeDirectMl => "ort-dml",
            EngineKind::Bypass => "bypass",
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            EngineKind::DeepFilterNet3 => {
                "Pure Rust Tract engine • 48 kHz Full-Band • Embedded DeepFilterNet3 weights"
            }
            EngineKind::OnnxRuntimeCpu => {
                "ONNX Runtime CPUExecutionProvider • GTCRN streaming model • Ultra-low CPU load"
            }
            EngineKind::OnnxRuntimeDirectMl => {
                "ONNX Runtime DmlExecutionProvider • DirectX 12 GPU acceleration (AMD/Intel/NVIDIA)"
            }
            EngineKind::Bypass => {
                "Raw audio passthrough without noise suppression (for live A/B comparison)"
            }
        }
    }

    pub fn from_cli_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "dfnet3" | "deepfilternet" | "deepfilternet3" | "df" | "tract" => {
                Some(EngineKind::DeepFilterNet3)
            }
            "ort-cpu" | "onnx-cpu" | "cpu" | "gtcrn-cpu" => Some(EngineKind::OnnxRuntimeCpu),
            "ort-dml" | "onnx-dml" | "directml" | "dml" | "gpu" | "gtcrn-dml" => {
                Some(EngineKind::OnnxRuntimeDirectMl)
            }
            "bypass" | "raw" | "off" | "none" => Some(EngineKind::Bypass),
            _ => None,
        }
    }
}

impl fmt::Display for EngineKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.display_name())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineConfig {
    /// Noise attenuation limit in dB (0 = no suppression, 100 = full suppression).
    pub atten_lim_db: f32,
    /// DeepFilterNet3 post-filter beta (0.0 disables, 0.02 default).
    pub post_filter_beta: f32,
    /// Optional explicit path to gtcrn_simple.onnx.
    pub onnx_model_path: Option<PathBuf>,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            atten_lim_db: 100.0,
            post_filter_beta: 0.02,
            onnx_model_path: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ProcessStats {
    pub inference_ms: f32,
    pub frame_ms: f32,
    pub lsnr_db: Option<f32>,
}

pub trait NoiseEngine: Send {
    fn kind(&self) -> EngineKind;
    fn provider_info(&self) -> &str;
    /// Fixed number of 48 kHz mono samples expected per `process_frame_48k` call.
    fn frame_samples_48k(&self) -> usize;
    fn process_frame_48k(&mut self, input: &[f32], output: &mut [f32]) -> Result<ProcessStats>;
    fn update_config(&mut self, config: &EngineConfig);
}

pub struct BypassEngine {
    info: String,
}

impl BypassEngine {
    pub fn new() -> Self {
        Self {
            info: "Direct Passthrough (48 kHz, 0 dB suppression)".to_string(),
        }
    }
}

impl NoiseEngine for BypassEngine {
    fn kind(&self) -> EngineKind {
        EngineKind::Bypass
    }

    fn provider_info(&self) -> &str {
        &self.info
    }

    fn frame_samples_48k(&self) -> usize {
        480
    }

    fn process_frame_48k(&mut self, input: &[f32], output: &mut [f32]) -> Result<ProcessStats> {
        output.copy_from_slice(input);
        Ok(ProcessStats {
            inference_ms: 0.0,
            frame_ms: 10.0,
            lsnr_db: None,
        })
    }

    fn update_config(&mut self, _config: &EngineConfig) {}
}

pub fn create_engine(kind: EngineKind, config: &EngineConfig) -> Result<Box<dyn NoiseEngine>> {
    match kind {
        EngineKind::DeepFilterNet3 => Ok(Box::new(DeepFilterNetEngine::new(config)?)),
        EngineKind::OnnxRuntimeCpu => Ok(Box::new(GtcrnOnnxEngine::new(
            ExecutionBackend::Cpu,
            config,
        )?)),
        EngineKind::OnnxRuntimeDirectMl => Ok(Box::new(GtcrnOnnxEngine::new(
            ExecutionBackend::DirectMl,
            config,
        )?)),
        EngineKind::Bypass => Ok(Box::new(BypassEngine::new())),
    }
}

/// Adapts arbitrary chunk sizes at 48 kHz mono to an engine's native fixed frame size.
pub struct EngineProcessor {
    engine: Box<dyn NoiseEngine>,
    config: EngineConfig,
    in_fifo: Vec<f32>,
    out_fifo: Vec<f32>,
    frame_in: Vec<f32>,
    frame_out: Vec<f32>,
    last_stats: ProcessStats,
}

impl EngineProcessor {
    pub fn new(kind: EngineKind, config: EngineConfig) -> Result<Self> {
        let engine = create_engine(kind, &config)?;
        let hop = engine.frame_samples_48k();
        Ok(Self {
            engine,
            config,
            in_fifo: Vec::with_capacity(hop * 4),
            out_fifo: Vec::with_capacity(hop * 4),
            frame_in: vec![0.0; hop],
            frame_out: vec![0.0; hop],
            last_stats: ProcessStats {
                inference_ms: 0.0,
                frame_ms: hop as f32 / (INTERNAL_SAMPLE_RATE as f32 / 1000.0),
                lsnr_db: None,
            },
        })
    }

    pub fn engine_kind(&self) -> EngineKind {
        self.engine.kind()
    }

    pub fn provider_info(&self) -> &str {
        self.engine.provider_info()
    }

    pub fn switch_engine(&mut self, kind: EngineKind) -> Result<()> {
        if self.engine.kind() == kind {
            return Ok(());
        }
        let next = create_engine(kind, &self.config)?;
        let hop = next.frame_samples_48k();
        self.engine = next;
        self.frame_in.resize(hop, 0.0);
        self.frame_out.resize(hop, 0.0);
        self.in_fifo.clear();
        self.out_fifo.clear();
        self.last_stats = ProcessStats {
            inference_ms: 0.0,
            frame_ms: hop as f32 / (INTERNAL_SAMPLE_RATE as f32 / 1000.0),
            lsnr_db: None,
        };
        Ok(())
    }

    pub fn update_config(&mut self, config: EngineConfig) {
        self.config = config;
        self.engine.update_config(&self.config);
    }

    /// Push 48 kHz mono samples into the engine and drain any newly produced output samples.
    pub fn push_and_process(&mut self, input: &[f32], output_dest: &mut Vec<f32>) -> Result<()> {
        self.in_fifo.extend_from_slice(input);
        let hop = self.engine.frame_samples_48k();
        while self.in_fifo.len() >= hop {
            self.frame_in[..hop].copy_from_slice(&self.in_fifo[..hop]);
            self.in_fifo.drain(..hop);
            self.last_stats = self
                .engine
                .process_frame_48k(&self.frame_in[..hop], &mut self.frame_out[..hop])?;
            self.out_fifo.extend_from_slice(&self.frame_out[..hop]);
        }
        if !self.out_fifo.is_empty() {
            output_dest.extend_from_slice(&self.out_fifo);
            self.out_fifo.clear();
        }
        Ok(())
    }

    /// Flush remaining buffered input with zero-padding (for offline WAV processing).
    pub fn flush(&mut self, output_dest: &mut Vec<f32>) -> Result<()> {
        if !self.in_fifo.is_empty() {
            let hop = self.engine.frame_samples_48k();
            let rem = self.in_fifo.len();
            self.frame_in[..rem].copy_from_slice(&self.in_fifo);
            self.frame_in[rem..hop].fill(0.0);
            self.in_fifo.clear();
            self.last_stats = self
                .engine
                .process_frame_48k(&self.frame_in[..hop], &mut self.frame_out[..hop])?;
            output_dest.extend_from_slice(&self.frame_out[..rem]);
        }
        Ok(())
    }

    pub fn last_stats(&self) -> &ProcessStats {
        &self.last_stats
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn white_noise_48k(samples: usize, amp: f32) -> Vec<f32> {
        let mut s = 0x9E37_79B9_u32;
        (0..samples)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                ((s as f32 / u32::MAX as f32) * 2.0 - 1.0) * amp
            })
            .collect()
    }

    fn rms(slice: &[f32]) -> f32 {
        let sum_sq: f32 = slice.iter().map(|&x| x * x).sum();
        (sum_sq / slice.len().max(1) as f32).sqrt()
    }

    #[test]
    fn cli_engine_parsing() {
        assert_eq!(EngineKind::from_cli_str("dfnet3"), Some(EngineKind::DeepFilterNet3));
        assert_eq!(EngineKind::from_cli_str("ort-cpu"), Some(EngineKind::OnnxRuntimeCpu));
        assert_eq!(EngineKind::from_cli_str("ort-dml"), Some(EngineKind::OnnxRuntimeDirectMl));
        assert_eq!(EngineKind::from_cli_str("bypass"), Some(EngineKind::Bypass));
        assert_eq!(EngineKind::from_cli_str("invalid"), None);
    }

    #[test]
    fn dfnet3_suppresses_noise() {
        let mut proc = EngineProcessor::new(EngineKind::DeepFilterNet3, EngineConfig::default())
            .expect("DFNet3 init");
        let noise = white_noise_48k(INTERNAL_SAMPLE_RATE, 0.08);
        let mut out = Vec::new();
        for chunk in noise.chunks(480) {
            proc.push_and_process(chunk, &mut out).unwrap();
        }
        assert_eq!(out.len(), noise.len());
        let tail_in_rms = rms(&noise[INTERNAL_SAMPLE_RATE / 2..]);
        let tail_out_rms = rms(&out[INTERNAL_SAMPLE_RATE / 2..]);
        assert!(
            tail_out_rms < tail_in_rms * 0.35,
            "Expected DFNet3 to suppress noise significantly: in_rms={tail_in_rms}, out_rms={tail_out_rms}"
        );
    }

    #[test]
    fn ort_cpu_suppresses_noise() {
        let mut proc = EngineProcessor::new(EngineKind::OnnxRuntimeCpu, EngineConfig::default())
            .expect("ORT CPU init");
        let noise = white_noise_48k(768 * 60, 0.08);
        let mut out = Vec::new();
        for chunk in noise.chunks(768) {
            proc.push_and_process(chunk, &mut out).unwrap();
        }
        assert_eq!(out.len(), noise.len());
        let tail_in_rms = rms(&noise[noise.len() / 2..]);
        let tail_out_rms = rms(&out[out.len() / 2..]);
        assert!(
            tail_out_rms < tail_in_rms * 0.5,
            "Expected ORT CPU GTCRN to suppress noise: in_rms={tail_in_rms}, out_rms={tail_out_rms}"
        );
    }

    #[test]
    fn ort_directml_initializes_and_processes() {
        let mut proc = EngineProcessor::new(EngineKind::OnnxRuntimeDirectMl, EngineConfig::default())
            .expect("ORT DirectML init");
        let noise = white_noise_48k(768 * 20, 0.05);
        let mut out = Vec::new();
        for chunk in noise.chunks(768) {
            proc.push_and_process(chunk, &mut out).unwrap();
        }
        assert_eq!(out.len(), noise.len());
        assert!(out.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn live_engine_switching_works() {
        let mut proc = EngineProcessor::new(EngineKind::DeepFilterNet3, EngineConfig::default())
            .expect("DFNet3 init");
        let chunk = white_noise_48k(1920, 0.04);
        let mut out = Vec::new();

        proc.push_and_process(&chunk, &mut out).unwrap();
        assert_eq!(proc.engine_kind(), EngineKind::DeepFilterNet3);

        proc.switch_engine(EngineKind::OnnxRuntimeCpu).unwrap();
        assert_eq!(proc.engine_kind(), EngineKind::OnnxRuntimeCpu);
        out.clear();
        proc.push_and_process(&chunk, &mut out).unwrap();
        assert!(!out.is_empty());

        proc.switch_engine(EngineKind::OnnxRuntimeDirectMl).unwrap();
        assert_eq!(proc.engine_kind(), EngineKind::OnnxRuntimeDirectMl);
        out.clear();
        proc.push_and_process(&chunk, &mut out).unwrap();
        assert!(!out.is_empty());

        proc.switch_engine(EngineKind::Bypass).unwrap();
        assert_eq!(proc.engine_kind(), EngineKind::Bypass);
        out.clear();
        proc.push_and_process(&chunk, &mut out).unwrap();
        assert_eq!(out, chunk);
    }
}
