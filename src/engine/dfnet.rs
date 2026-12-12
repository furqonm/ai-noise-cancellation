use std::time::Instant;

use anyhow::Result;
use deep_filter_rt::tract::{DfParams, DfTract, RuntimeParams};
use ndarray::Array2;

use super::{EngineConfig, EngineKind, NoiseEngine, ProcessStats};

pub struct DeepFilterNetEngine {
    df: DfTract,
    noisy_buf: Array2<f32>,
    enh_buf: Array2<f32>,
    provider_info: String,
}

impl DeepFilterNetEngine {
    pub fn new(config: &EngineConfig) -> Result<Self> {
        let mut rp = RuntimeParams::default_with_ch(1).with_atten_lim(config.atten_lim_db);
        if config.post_filter_beta > 0.0 {
            rp = rp.with_post_filter(config.post_filter_beta);
        }
        let df = DfTract::new(DfParams::default(), &rp)?;
        let hop = df.hop_size;
        Ok(Self {
            df,
            noisy_buf: Array2::<f32>::zeros((1, hop)),
            enh_buf: Array2::<f32>::zeros((1, hop)),
            provider_info: "Tract Pure-Rust CPU (DeepFilterNet3 • 48 kHz • 10 ms frame)".to_string(),
        })
    }
}

impl NoiseEngine for DeepFilterNetEngine {
    fn kind(&self) -> EngineKind {
        EngineKind::DeepFilterNet3
    }

    fn provider_info(&self) -> &str {
        &self.provider_info
    }

    fn frame_samples_48k(&self) -> usize {
        self.df.hop_size
    }

    fn process_frame_48k(&mut self, input: &[f32], output: &mut [f32]) -> Result<ProcessStats> {
        let hop = self.df.hop_size;
        debug_assert_eq!(input.len(), hop);
        debug_assert_eq!(output.len(), hop);

        if let Some(slc) = self.noisy_buf.as_slice_mut() {
            slc.copy_from_slice(input);
        }

        let t0 = Instant::now();
        let lsnr = self
            .df
            .process(self.noisy_buf.view(), self.enh_buf.view_mut())?;
        let inference_ms = t0.elapsed().as_secs_f32() * 1000.0;

        if let Some(slc) = self.enh_buf.as_slice() {
            output.copy_from_slice(slc);
        }

        Ok(ProcessStats {
            inference_ms,
            frame_ms: 10.0,
            lsnr_db: Some(lsnr),
        })
    }

    fn update_config(&mut self, config: &EngineConfig) {
        self.df.set_atten_lim(config.atten_lim_db);
        self.df.set_pf_beta(config.post_filter_beta.max(0.0));
    }
}
