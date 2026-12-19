use std::collections::VecDeque;
use std::f32::consts::PI;
use std::fs;
use std::path::Path;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use anyhow::{Context, Result};
use ndarray::{Array4, Array5};
use ort::environment::Environment;
use ort::ep;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::TensorRef;
use realfft::num_complex::Complex32;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use rubato::{FftFixedIn, Resampler};

use super::{EngineConfig, EngineKind, NoiseEngine, ProcessStats};

const EMBEDDED_GTCRN_ONNX: &[u8] = include_bytes!("../../models/gtcrn_simple.onnx");

const GTCRN_SR: usize = 16_000;
const GTCRN_NFFT: usize = 512;
const GTCRN_HOP: usize = 256; // 16 ms @ 16 kHz
const GTCRN_FREQS: usize = GTCRN_NFFT / 2 + 1; // 257
const HOP_48K: usize = 768; // 16 ms @ 48 kHz (exact 3x of 256)

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionBackend {
    Cpu,
    DirectMl,
}

static ORT_ENV: OnceLock<Environment> = OnceLock::new();

fn ort_env() -> Result<&'static Environment> {
    if let Some(env) = ORT_ENV.get() {
        return Ok(env);
    }
    let env = ort::init()
        .with_name("ai-noise-suppressor")
        .build()?;
    let _ = ORT_ENV.set(env);
    Ok(ORT_ENV.get().expect("ORT_ENV initialized"))
}

fn load_model_bytes(explicit_path: Option<&Path>) -> Result<(Vec<u8>, String)> {
    if let Some(path) = explicit_path {
        let bytes = fs::read(path)
            .with_context(|| format!("Failed to read ONNX model at {}", path.display()))?;
        return Ok((bytes, format!("{}", path.display())));
    }

    let candidates = [
        Path::new("models/gtcrn_simple.onnx").to_path_buf(),
        std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(|d| d.join("models").join("gtcrn_simple.onnx")))
            .unwrap_or_default(),
    ];

    for c in candidates {
        if !c.as_os_str().is_empty() && c.exists() {
            if let Ok(bytes) = fs::read(&c) {
                return Ok((bytes, format!("{}", c.display())));
            }
        }
    }

    Ok((
        EMBEDDED_GTCRN_ONNX.to_vec(),
        "embedded gtcrn_simple.onnx".to_string(),
    ))
}

pub struct GtcrnOnnxEngine {
    backend: ExecutionBackend,
    session: Session,
    provider_info: String,
    atten_lim_db: f32,

    // 48 kHz <-> 16 kHz resamplers (768 <-> 256 samples exact)
    downsampler: FftFixedIn<f32>,
    upsampler: FftFixedIn<f32>,
    down_in: [Vec<f32>; 1],
    down_out: [Vec<f32>; 1],
    up_in: [Vec<f32>; 1],
    up_out: [Vec<f32>; 1],

    // 512-pt STFT / iSTFT with hop 256 and sqrt(periodic_hann)
    fft_fwd: Arc<dyn RealToComplex<f32>>,
    fft_inv: Arc<dyn ComplexToReal<f32>>,
    sqrt_hann: Vec<f32>,
    analysis_mem: Vec<f32>,
    synthesis_mem: Vec<f32>,
    time_buf: Vec<f32>,
    spec_buf: Vec<Complex32>,
    scratch_fwd: Vec<Complex32>,
    scratch_inv: Vec<Complex32>,

    // Tensors & streaming caches
    mix_tensor: Array4<f32>,
    conv_cache: Array5<f32>,
    tra_cache: Array5<f32>,
    inter_cache: Array4<f32>,

    // Delay-aligned dry buffer for wet/dry mixing when atten_lim_db < 100
    dry_delay_16k: VecDeque<f32>,
}

impl GtcrnOnnxEngine {
    pub fn new(backend: ExecutionBackend, config: &EngineConfig) -> Result<Self> {
        let env = ort_env()?;
        let (model_bytes, model_src) = load_model_bytes(config.onnx_model_path.as_deref())?;

        let builder = Session::builder(env)?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow::anyhow!("ORT optimization level error: {e}"))?
            .with_intra_threads(1)
            .map_err(|e| anyhow::anyhow!("ORT intra_threads error: {e}"))?;

        let (session, provider_info) = match backend {
            ExecutionBackend::Cpu => {
                let s = builder
                    .with_execution_providers([ep::CPU::default().build()])
                    .map_err(|e| anyhow::anyhow!("ORT CPU EP error: {e}"))?
                    .commit_from_memory(&model_bytes)
                    .context("Failed to initialize ONNX Runtime CPU session")?;
                (
                    s,
                    format!(
                        "ONNX Runtime CPUExecutionProvider (GTCRN 16kHz • {})",
                        model_src
                    ),
                )
            }
            ExecutionBackend::DirectMl => {
                let s = builder
                    .with_execution_providers([ep::DirectML::default()
                        .with_performance_preference(ep::directml::PerformancePreference::HighPerformance)
                        .build()])
                    .map_err(|e| anyhow::anyhow!("ORT DirectML EP error: {e}"))?
                    .commit_from_memory(&model_bytes)
                    .context("Failed to initialize ONNX Runtime DirectML GPU session")?;
                (
                    s,
                    format!(
                        "ONNX Runtime DmlExecutionProvider (DirectML GPU • GTCRN 16kHz • {})",
                        model_src
                    ),
                )
            }
        };

        let downsampler = FftFixedIn::<f32>::new(48_000, GTCRN_SR, HOP_48K, 1, 1)
            .context("Failed to create 48k->16k resampler")?;
        let upsampler = FftFixedIn::<f32>::new(GTCRN_SR, 48_000, GTCRN_HOP, 1, 1)
            .context("Failed to create 16k->48k resampler")?;

        let mut planner = RealFftPlanner::<f32>::new();
        let fft_fwd = planner.plan_fft_forward(GTCRN_NFFT);
        let fft_inv = planner.plan_fft_inverse(GTCRN_NFFT);
        let scratch_fwd = fft_fwd.make_scratch_vec();
        let scratch_inv = fft_inv.make_scratch_vec();

        // Periodic Hann window matching torch.hann_window(512).pow(0.5)
        let sqrt_hann: Vec<f32> = (0..GTCRN_NFFT)
            .map(|n| {
                let h = 0.5 * (1.0 - (2.0 * PI * n as f32 / GTCRN_NFFT as f32).cos());
                h.max(0.0).sqrt()
            })
            .collect();

        let mut dry_delay_16k = VecDeque::with_capacity(GTCRN_HOP * 2);
        dry_delay_16k.resize(GTCRN_HOP, 0.0);

        Ok(Self {
            backend,
            session,
            provider_info,
            atten_lim_db: config.atten_lim_db,
            downsampler,
            upsampler,
            down_in: [vec![0.0; HOP_48K]],
            down_out: [vec![0.0; GTCRN_HOP]],
            up_in: [vec![0.0; GTCRN_HOP]],
            up_out: [vec![0.0; HOP_48K]],
            fft_fwd,
            fft_inv,
            sqrt_hann,
            analysis_mem: vec![0.0; GTCRN_NFFT - GTCRN_HOP],
            synthesis_mem: vec![0.0; GTCRN_NFFT - GTCRN_HOP],
            time_buf: vec![0.0; GTCRN_NFFT],
            spec_buf: vec![Complex32::default(); GTCRN_FREQS],
            scratch_fwd,
            scratch_inv,
            mix_tensor: Array4::<f32>::zeros((1, GTCRN_FREQS, 1, 2)),
            conv_cache: Array5::<f32>::zeros((2, 1, 16, 16, 33)),
            tra_cache: Array5::<f32>::zeros((2, 3, 1, 1, 16)),
            inter_cache: Array4::<f32>::zeros((2, 1, 33, 16)),
            dry_delay_16k,
        })
    }

    fn process_frame_16k(&mut self) -> Result<f32> {
        let in_16k = &self.down_out[0];
        debug_assert_eq!(in_16k.len(), GTCRN_HOP);

        // 1. Assemble 512-sample windowed frame: [prev 256, new 256]
        let mem_len = GTCRN_NFFT - GTCRN_HOP;
        self.time_buf[..mem_len].copy_from_slice(&self.analysis_mem);
        self.time_buf[mem_len..].copy_from_slice(in_16k);
        self.analysis_mem.copy_from_slice(in_16k);

        for (t, &w) in self.time_buf.iter_mut().zip(self.sqrt_hann.iter()) {
            *t *= w;
        }

        // 2. Forward STFT
        self.fft_fwd
            .process_with_scratch(&mut self.time_buf, &mut self.spec_buf, &mut self.scratch_fwd)?;

        if let Some(slc) = self.mix_tensor.as_slice_mut() {
            for (k, c) in self.spec_buf.iter().enumerate() {
                slc[k * 2] = c.re;
                slc[k * 2 + 1] = c.im;
            }
        }

        // 3. ONNX Runtime Inference
        let t0 = Instant::now();
        {
            let outputs = self.session.run(ort::inputs![
                "mix" => TensorRef::from_array_view(&self.mix_tensor)?,
                "conv_cache" => TensorRef::from_array_view(&self.conv_cache)?,
                "tra_cache" => TensorRef::from_array_view(&self.tra_cache)?,
                "inter_cache" => TensorRef::from_array_view(&self.inter_cache)?,
            ])?;

            let enh_view = outputs["enh"].try_extract_array::<f32>()?;
            if let Some(enh_slc) = enh_view.as_slice() {
                for (k, c) in self.spec_buf.iter_mut().enumerate() {
                    c.re = enh_slc[k * 2];
                    c.im = enh_slc[k * 2 + 1];
                }
            } else {
                for (k, c) in self.spec_buf.iter_mut().enumerate() {
                    c.re = enh_view[[0, k, 0, 0]];
                    c.im = enh_view[[0, k, 0, 1]];
                }
            }

            // Update streaming hidden state caches
            let conv_out = outputs["conv_cache_out"].try_extract_array::<f32>()?;
            if conv_out.shape() != self.conv_cache.shape() {
                anyhow::bail!(
                    "Unexpected conv_cache_out shape {:?}, expected {:?}",
                    conv_out.shape(),
                    self.conv_cache.shape()
                );
            }
            if let (Some(dst), Some(src)) = (self.conv_cache.as_slice_mut(), conv_out.as_slice()) {
                dst.copy_from_slice(src);
            } else {
                self.conv_cache.assign(&conv_out);
            }

            let tra_out = outputs["tra_cache_out"].try_extract_array::<f32>()?;
            if tra_out.shape() != self.tra_cache.shape() {
                anyhow::bail!(
                    "Unexpected tra_cache_out shape {:?}, expected {:?}",
                    tra_out.shape(),
                    self.tra_cache.shape()
                );
            }
            if let (Some(dst), Some(src)) = (self.tra_cache.as_slice_mut(), tra_out.as_slice()) {
                dst.copy_from_slice(src);
            } else {
                self.tra_cache.assign(&tra_out);
            }

            let inter_out = outputs["inter_cache_out"].try_extract_array::<f32>()?;
            if inter_out.shape() != self.inter_cache.shape() {
                anyhow::bail!(
                    "Unexpected inter_cache_out shape {:?}, expected {:?}",
                    inter_out.shape(),
                    self.inter_cache.shape()
                );
            }
            if let (Some(dst), Some(src)) = (self.inter_cache.as_slice_mut(), inter_out.as_slice()) {
                dst.copy_from_slice(src);
            } else {
                self.inter_cache.assign(&inter_out);
            }
        }
        let inference_ms = t0.elapsed().as_secs_f32() * 1000.0;

        // RealFFT requires DC and Nyquist bins to have 0 imaginary part
        self.spec_buf[0].im = 0.0;
        self.spec_buf[GTCRN_FREQS - 1].im = 0.0;

        // 4. Inverse STFT & Overlap-Add
        self.fft_inv
            .process_with_scratch(&mut self.spec_buf, &mut self.time_buf, &mut self.scratch_inv)?;

        let inv_norm = 1.0 / GTCRN_NFFT as f32;
        for (t, &w) in self.time_buf.iter_mut().zip(self.sqrt_hann.iter()) {
            *t *= inv_norm * w;
        }

        let out_16k = &mut self.up_in[0];
        for i in 0..GTCRN_HOP {
            out_16k[i] = self.synthesis_mem[i] + self.time_buf[i];
            self.synthesis_mem[i] = self.time_buf[GTCRN_HOP + i];
        }

        // 5. Optional Attenuation Limit (wet/dry blend aligned with 1-hop STFT framing delay)
        for &s in &self.down_out[0] {
            self.dry_delay_16k.push_back(s);
        }
        let lim = self.atten_lim_db.abs();
        if lim < 100.0 {
            let dry_ratio = if lim < 0.01 {
                1.0
            } else {
                10f32.powf(-lim / 20.0)
            };
            let wet_ratio = 1.0 - dry_ratio;
            for o in out_16k.iter_mut() {
                let dry = self.dry_delay_16k.pop_front().unwrap_or(0.0);
                *o = *o * wet_ratio + dry * dry_ratio;
            }
        } else {
            for _ in 0..GTCRN_HOP {
                self.dry_delay_16k.pop_front();
            }
        }

        Ok(inference_ms)
    }
}

impl NoiseEngine for GtcrnOnnxEngine {
    fn kind(&self) -> EngineKind {
        match self.backend {
            ExecutionBackend::Cpu => EngineKind::OnnxRuntimeCpu,
            ExecutionBackend::DirectMl => EngineKind::OnnxRuntimeDirectMl,
        }
    }

    fn provider_info(&self) -> &str {
        &self.provider_info
    }

    fn frame_samples_48k(&self) -> usize {
        HOP_48K
    }

    fn process_frame_48k(&mut self, input: &[f32], output: &mut [f32]) -> Result<ProcessStats> {
        debug_assert_eq!(input.len(), HOP_48K);
        debug_assert_eq!(output.len(), HOP_48K);

        self.down_in[0].copy_from_slice(input);
        let (_in_frames, down_frames) =
            self.downsampler
                .process_into_buffer(&self.down_in, &mut self.down_out, None)?;
        debug_assert_eq!(down_frames, GTCRN_HOP);

        let inference_ms = self.process_frame_16k()?;

        let (_up_in_frames, up_frames) =
            self.upsampler
                .process_into_buffer(&self.up_in, &mut self.up_out, None)?;
        debug_assert_eq!(up_frames, HOP_48K);

        output.copy_from_slice(&self.up_out[0]);

        Ok(ProcessStats {
            inference_ms,
            frame_ms: 16.0,
            lsnr_db: None,
        })
    }

    fn update_config(&mut self, config: &EngineConfig) {
        self.atten_lim_db = config.atten_lim_db;
    }
}
