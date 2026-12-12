use std::io::{self, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::Duration;

use anyhow::{Result, bail};
use clap::{Parser, Subcommand};

use crate::audio::{LiveAudioSession, list_input_devices, list_output_devices};
use crate::engine::{EngineConfig, EngineKind};
use crate::ui::run_gui;
use crate::wav::{
    benchmark_all_engines, denoise_wav_file, generate_synthetic_noisy_wav, read_wav_mono_48k,
};

#[derive(Parser, Debug)]
#[command(
    name = "ai-noise-suppressor",
    version,
    about = "Real-time AI Noise Suppression Engine with selectable DeepFilterNet3 (Tract) & ONNX Runtime (CPU / DirectML GPU)"
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Option<Commands>,

    /// Default engine to preselect when launching GUI (dfnet3, ort-cpu, ort-dml, bypass)
    #[arg(long, default_value = "dfnet3")]
    pub engine: String,

    /// Optional custom path to gtcrn_simple.onnx
    #[arg(long)]
    pub onnx_model: Option<PathBuf>,
}

#[derive(Subcommand, Debug)]
pub enum Commands {
    /// Launch desktop GUI (default)
    Gui,
    /// List available input and output audio devices
    Devices,
    /// Run real-time microphone noise suppression in terminal mode
    Run {
        /// Engine: dfnet3 | ort-cpu | ort-dml | bypass
        #[arg(short, long, default_value = "dfnet3")]
        engine: String,
        /// Input device name substring or ID (default: system default mic)
        #[arg(short, long)]
        input: Option<String>,
        /// Output device name substring or ID (default: system default output)
        #[arg(short, long)]
        output: Option<String>,
        /// Attenuation limit in dB (0..100, 100 = full suppression)
        #[arg(long, default_value_t = 100.0)]
        atten_lim: f32,
        /// DeepFilterNet3 post-filter beta (0.0 disables, 0.02 default)
        #[arg(long, default_value_t = 0.02)]
        post_filter: f32,
        /// Input gain in dB
        #[arg(long, default_value_t = 0.0)]
        in_gain: f32,
        /// Output gain in dB
        #[arg(long, default_value_t = 0.0)]
        out_gain: f32,
    },
    /// Denoise a WAV file using the selected engine
    Wav {
        /// Engine: dfnet3 | ort-cpu | ort-dml | bypass
        #[arg(short, long, default_value = "dfnet3")]
        engine: String,
        /// Input WAV path
        #[arg(short, long)]
        r#in: PathBuf,
        /// Output WAV path
        #[arg(short, long)]
        out: PathBuf,
        /// Attenuation limit in dB (0..100)
        #[arg(long, default_value_t = 100.0)]
        atten_lim: f32,
        /// DeepFilterNet3 post-filter beta
        #[arg(long, default_value_t = 0.02)]
        post_filter: f32,
    },
    /// Benchmark all engines (DeepFilterNet3, ONNX Runtime CPU, ONNX Runtime DirectML)
    Bench {
        /// Optional WAV file to benchmark on (otherwise uses a 3s synthetic noisy speech signal)
        #[arg(short, long)]
        r#in: Option<PathBuf>,
    },
}

fn parse_engine(s: &str) -> Result<EngineKind> {
    EngineKind::from_cli_str(s).ok_or_else(|| {
        anyhow::anyhow!(
            "Unknown engine '{}'. Valid choices: dfnet3, ort-cpu, ort-dml, bypass",
            s
        )
    })
}

pub fn execute() -> Result<()> {
    let cli = Cli::parse();
    let default_engine = parse_engine(&cli.engine)?;
    let base_config = EngineConfig {
        onnx_model_path: cli.onnx_model.clone(),
        ..Default::default()
    };

    match cli.command {
        None | Some(Commands::Gui) => run_gui(default_engine, base_config),
        Some(Commands::Devices) => {
            println!("=== Input Microphones ===");
            for d in list_input_devices()? {
                println!(
                    "  {}{}{} ({} Hz, {} ch) [id={}]",
                    if d.is_default { "* " } else { "  " },
                    d.name,
                    if d.is_virtual_cable { " [VIRTUAL]" } else { "" },
                    d.default_sample_rate,
                    d.channels,
                    d.id_str
                );
            }
            println!("\n=== Output Devices ===");
            for d in list_output_devices()? {
                println!(
                    "  {}{}{} ({} Hz, {} ch) [id={}]",
                    if d.is_default { "* " } else { "  " },
                    d.name,
                    if d.is_virtual_cable { " [VIRTUAL]" } else { "" },
                    d.default_sample_rate,
                    d.channels,
                    d.id_str
                );
            }
            Ok(())
        }
        Some(Commands::Run {
            engine,
            input,
            output,
            atten_lim,
            post_filter,
            in_gain,
            out_gain,
        }) => {
            let kind = parse_engine(&engine)?;
            let cfg = EngineConfig {
                atten_lim_db: atten_lim,
                post_filter_beta: post_filter,
                onnx_model_path: cli.onnx_model,
            };
            let mut session =
                LiveAudioSession::start(input, output, kind, cfg, in_gain, out_gain)?;
            let tel = session.snapshot();
            println!("Engine     : {}", tel.provider_info);
            println!("Input Mic  : {} ({} Hz)", tel.input_device_name, tel.input_rate_hz);
            println!("Output Dev : {} ({} Hz)", tel.output_device_name, tel.output_rate_hz);
            println!("Tekan Ctrl+C untuk berhenti...\n");

            let running = Arc::new(AtomicBool::new(true));
            while running.load(Ordering::Relaxed) {
                let s = session.snapshot();
                let lsnr = s
                    .lsnr_db
                    .map(|v| format!(" | LSNR {:+5.1} dB", v))
                    .unwrap_or_default();
                print!(
                    "\r[{}] In {:>5.1} dBFS -> Out {:>5.1} dBFS | Infer {:.2} ms/{:.0} ms (RTF {:.3}x){}   ",
                    s.active_engine.short_name(),
                    s.input_dbfs,
                    s.output_dbfs,
                    s.inference_ms,
                    s.frame_ms,
                    s.rtf,
                    lsnr
                );
                let _ = io::stdout().flush();
                if let Some(err) = s.last_error {
                    eprintln!("\nWarning: {}", err);
                }
                thread::sleep(Duration::from_millis(120));
            }
            session.stop();
            Ok(())
        }
        Some(Commands::Wav {
            engine,
            r#in,
            out,
            atten_lim,
            post_filter,
        }) => {
            let kind = parse_engine(&engine)?;
            if !r#in.exists() {
                bail!("Input WAV not found: {}", r#in.display());
            }
            let cfg = EngineConfig {
                atten_lim_db: atten_lim,
                post_filter_beta: post_filter,
                onnx_model_path: cli.onnx_model,
            };
            let report = denoise_wav_file(&r#in, &out, kind, cfg)?;
            println!("Engine         : {}", report.provider_info);
            println!("Audio Duration : {:.2} s", report.audio_duration_sec);
            println!("Total Time     : {:.1} ms", report.total_process_ms);
            println!(
                "Inference/Frame: {:.2} ms mean / {:.2} ms max (frame {:.0} ms)",
                report.mean_frame_ms, report.max_frame_ms, report.frame_ms
            );
            println!("RTF            : {:.4}x", report.rtf);
            println!(
                "RMS Level      : {:.1} dBFS -> {:.1} dBFS",
                report.input_rms_dbfs, report.output_rms_dbfs
            );
            if let Some(lsnr) = report.avg_lsnr_db {
                println!("Avg Local SNR  : {:.1} dB", lsnr);
            }
            println!("Saved Output   : {}", out.display());
            Ok(())
        }
        Some(Commands::Bench { r#in }) => {
            let samples = match r#in {
                Some(path) => {
                    println!("Benchmarking on WAV: {}", path.display());
                    read_wav_mono_48k(&path)?
                }
                None => {
                    println!("Benchmarking on 3.0s synthetic 48 kHz noisy speech signal...");
                    generate_synthetic_noisy_wav(3.0)
                }
            };
            let results = benchmark_all_engines(&samples, &base_config);
            println!(
                "\n{:<36} | {:>8} | {:>10} | {:>10} | {:>8} | {:>12}",
                "Engine", "Frame", "Mean ms", "Max ms", "RTF", "Out RMS"
            );
            println!("{}", "-".repeat(98));
            for (kind, res) in results {
                match res {
                    Ok(r) => {
                        println!(
                            "{:<36} | {:>5.0} ms | {:>7.2} ms | {:>7.2} ms | {:>7.4}x | {:>7.1} dBFS",
                            kind.display_name(),
                            r.frame_ms,
                            r.mean_frame_ms,
                            r.max_frame_ms,
                            r.rtf,
                            r.output_rms_dbfs
                        );
                    }
                    Err(e) => {
                        println!("{:<36} | ERROR: {}", kind.display_name(), e);
                    }
                }
            }
            Ok(())
        }
    }
}
