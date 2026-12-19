use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver};
use std::thread;

use eframe::egui::{self, Color32, CornerRadius, Pos2, Rect, RichText, Stroke, Vec2};

use crate::audio::{
    AudioDeviceInfo, LiveAudioSession, TelemetrySnapshot, list_input_devices, list_output_devices,
};
use crate::engine::{EngineConfig, EngineKind};
use crate::wav::{
    WavProcessReport, benchmark_all_engines, denoise_wav_file, generate_synthetic_noisy_wav,
    write_wav_mono_48k,
};

enum BackgroundResult {
    WavDone(Result<WavProcessReport, String>),
    BenchDone(Vec<(EngineKind, Result<WavProcessReport, String>)>),
}

pub struct NoiseSuppressorApp {
    // Engine & DSP config
    selected_engine: EngineKind,
    config: EngineConfig,
    input_gain_db: f32,
    output_gain_db: f32,

    // Audio devices
    input_devices: Vec<AudioDeviceInfo>,
    output_devices: Vec<AudioDeviceInfo>,
    selected_input_idx: usize,
    selected_output_idx: usize,

    // Live audio session
    live_session: Option<LiveAudioSession>,
    last_telemetry: TelemetrySnapshot,
    status_banner: Option<(bool, String)>, // (is_error, msg)

    // Offline WAV & Benchmark panel
    show_offline_panel: bool,
    wav_input_path: String,
    wav_output_path: String,
    offline_busy: bool,
    offline_rx: Option<Receiver<BackgroundResult>>,
    last_wav_report: Option<WavProcessReport>,
    bench_results: Vec<(EngineKind, Result<WavProcessReport, String>)>,
}

impl NoiseSuppressorApp {
    pub fn new(initial_engine: EngineKind, config: EngineConfig) -> Self {
        let mut app = Self {
            selected_engine: initial_engine,
            config,
            input_gain_db: 0.0,
            output_gain_db: 0.0,
            input_devices: Vec::new(),
            output_devices: Vec::new(),
            selected_input_idx: 0,
            selected_output_idx: 0,
            live_session: None,
            last_telemetry: TelemetrySnapshot::default(),
            status_banner: None,
            show_offline_panel: false,
            wav_input_path: "samples/noisy_test.wav".to_string(),
            wav_output_path: "samples/cleaned_out.wav".to_string(),
            offline_busy: false,
            offline_rx: None,
            last_wav_report: None,
            bench_results: Vec::new(),
        };
        app.refresh_devices();
        app
    }

    fn refresh_devices(&mut self) {
        let prev_in_id = self
            .input_devices
            .get(self.selected_input_idx)
            .map(|d| d.id_str.clone());
        let prev_out_id = self
            .output_devices
            .get(self.selected_output_idx)
            .map(|d| d.id_str.clone());

        match list_input_devices() {
            Ok(devs) => {
                let pref_idx = prev_in_id
                    .as_deref()
                    .and_then(|id| devs.iter().position(|d| d.id_str == id))
                    .or_else(|| devs.iter().position(|d| d.is_default))
                    .unwrap_or(0);
                self.input_devices = devs;
                self.selected_input_idx =
                    pref_idx.min(self.input_devices.len().saturating_sub(1));
            }
            Err(e) => {
                self.status_banner = Some((true, format!("Gagal membaca daftar mic: {}", e)));
            }
        }
        match list_output_devices() {
            Ok(devs) => {
                // Preserve previous selection if still connected; otherwise prefer virtual cable or default output
                let pref_idx = prev_out_id
                    .as_deref()
                    .and_then(|id| devs.iter().position(|d| d.id_str == id))
                    .or_else(|| devs.iter().position(|d| d.is_virtual_cable))
                    .or_else(|| devs.iter().position(|d| d.is_default))
                    .unwrap_or(0);
                self.output_devices = devs;
                self.selected_output_idx =
                    pref_idx.min(self.output_devices.len().saturating_sub(1));
            }
            Err(e) => {
                self.status_banner = Some((true, format!("Gagal membaca daftar output: {}", e)));
            }
        }
    }

    fn toggle_live(&mut self) {
        if let Some(mut session) = self.live_session.take() {
            session.stop();
            self.last_telemetry.running = false;
            self.status_banner = Some((false, "Audio stream dihentikan.".to_string()));
            return;
        }

        let in_id = self
            .input_devices
            .get(self.selected_input_idx)
            .map(|d| d.id_str.clone());
        let out_id = self
            .output_devices
            .get(self.selected_output_idx)
            .map(|d| d.id_str.clone());

        match LiveAudioSession::start(
            in_id,
            out_id,
            self.selected_engine,
            self.config.clone(),
            self.input_gain_db,
            self.output_gain_db,
        ) {
            Ok(session) => {
                self.last_telemetry = session.snapshot();
                self.live_session = Some(session);
                self.status_banner = Some((
                    false,
                    format!("Aktif dengan engine: {}", self.selected_engine.display_name()),
                ));
            }
            Err(e) => {
                self.status_banner = Some((true, format!("Gagal memulai audio stream: {}", e)));
            }
        }
    }

    fn select_engine(&mut self, kind: EngineKind) {
        self.selected_engine = kind;
        if let Some(session) = &self.live_session {
            session.switch_engine(kind);
            self.status_banner = Some((
                false,
                format!("Engine diganti live ke: {}", kind.display_name()),
            ));
        }
    }

    fn push_config_live(&self) {
        if let Some(session) = &self.live_session {
            session.update_config(self.config.clone());
        }
    }

    fn start_wav_denoise(&mut self) {
        if self.offline_busy {
            return;
        }
        let in_str = self.wav_input_path.trim();
        let out_str = self.wav_output_path.trim();
        if in_str.is_empty() || out_str.is_empty() {
            self.status_banner = Some((
                true,
                "Path Input WAV dan Output WAV tidak boleh kosong.".to_string(),
            ));
            return;
        }
        let in_path = PathBuf::from(in_str);
        let out_path = PathBuf::from(out_str);
        let engine = self.selected_engine;
        let cfg = self.config.clone();

        let (tx, rx) = mpsc::channel();
        self.offline_rx = Some(rx);
        self.offline_busy = true;
        self.status_banner = Some((false, format!("Memproses WAV dengan {}...", engine)));

        thread::spawn(move || {
            let res = denoise_wav_file(&in_path, &out_path, engine, cfg).map_err(|e| e.to_string());
            let _ = tx.send(BackgroundResult::WavDone(res));
        });
    }

    fn start_benchmark(&mut self) {
        if self.offline_busy {
            return;
        }
        let cfg = self.config.clone();
        let in_path = PathBuf::from(self.wav_input_path.trim());
        let (tx, rx) = mpsc::channel();
        self.offline_rx = Some(rx);
        self.offline_busy = true;
        self.status_banner = Some((
            false,
            "Menjalankan benchmark semua engine (DeepFilterNet3, ORT CPU, ORT DirectML)..."
                .to_string(),
        ));

        thread::spawn(move || {
            let samples = if in_path.exists() {
                crate::wav::read_wav_mono_48k(&in_path)
                    .unwrap_or_else(|_| generate_synthetic_noisy_wav(3.0))
            } else {
                generate_synthetic_noisy_wav(3.0)
            };
            let raw_res = benchmark_all_engines(&samples, &cfg);
            let mapped = raw_res
                .into_iter()
                .map(|(k, r)| (k, r.map_err(|e| e.to_string())))
                .collect();
            let _ = tx.send(BackgroundResult::BenchDone(mapped));
        });
    }
}

impl eframe::App for NoiseSuppressorApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        // Poll live telemetry
        if let Some(session) = &self.live_session {
            self.last_telemetry = session.snapshot();
            if let Some(err) = session.take_error() {
                self.status_banner = Some((true, err));
            }
            ctx.request_repaint_after(std::time::Duration::from_millis(33));
        }

        // Poll offline background jobs
        if let Some(rx) = &self.offline_rx {
            match rx.try_recv() {
                Ok(msg) => {
                    self.offline_busy = false;
                    self.offline_rx = None;
                    match msg {
                        BackgroundResult::WavDone(Ok(report)) => {
                            self.status_banner = Some((
                                false,
                                format!(
                                    "WAV selesai ({}) -> {:.2} ms/frame (RTF {:.3}x)",
                                    report.engine, report.mean_frame_ms, report.rtf
                                ),
                            ));
                            self.last_wav_report = Some(report);
                        }
                        BackgroundResult::WavDone(Err(e)) => {
                            self.status_banner = Some((true, format!("Gagal proses WAV: {}", e)));
                        }
                        BackgroundResult::BenchDone(res) => {
                            self.bench_results = res;
                            self.status_banner = Some((false, "Benchmark selesai.".to_string()));
                        }
                    }
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {
                    ctx.request_repaint_after(std::time::Duration::from_millis(50));
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    self.offline_busy = false;
                    self.offline_rx = None;
                    self.status_banner = Some((
                        true,
                        "Proses background terhenti secara tidak terduga.".to_string(),
                    ));
                }
            }
        }

        egui::CentralPanel::default().show(ctx, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                // Header
                ui.horizontal(|ui| {
                    ui.vertical(|ui| {
                        ui.heading(
                            RichText::new("AI Noise Suppression Engine")
                                .size(22.0)
                                .strong(),
                        );
                        ui.label(
                            RichText::new("Selectable DeepFilterNet3 (Tract) & ONNX Runtime (CPU / DirectML GPU)")
                                .weak()
                                .size(12.0),
                        );
                    });
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let is_running = self.live_session.is_some();
                        let btn_text = if is_running {
                            "Stop Live Mic"
                        } else {
                            "Start Live Mic"
                        };
                        let btn_color = if is_running {
                            Color32::from_rgb(190, 50, 50)
                        } else {
                            Color32::from_rgb(35, 135, 85)
                        };
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new(btn_text).color(Color32::WHITE).strong(),
                                )
                                .fill(btn_color)
                                .min_size(Vec2::new(130.0, 34.0)),
                            )
                            .clicked()
                        {
                            self.toggle_live();
                        }
                    });
                });

                if let Some((is_err, msg)) = &self.status_banner {
                    ui.add_space(6.0);
                    let fill = if *is_err {
                        Color32::from_rgba_unmultiplied(180, 40, 40, 45)
                    } else {
                        Color32::from_rgba_unmultiplied(40, 140, 90, 40)
                    };
                    egui::Frame::new()
                        .fill(fill)
                        .corner_radius(CornerRadius::same(6))
                        .inner_margin(8.0)
                        .show(ui, |ui| {
                            ui.label(msg);
                        });
                }

                ui.add_space(10.0);

                // Section 1: Engine Selector
                egui::Frame::group(ui.style()).inner_margin(10.0).show(ui, |ui| {
                    ui.label(RichText::new("1. Pilih AI Engine").strong().size(15.0));
                    ui.add_space(6.0);

                    for kind in EngineKind::ALL {
                        let selected = self.selected_engine == kind;
                        let stroke = if selected {
                            Stroke::new(1.5_f32, Color32::from_rgb(70, 165, 255))
                        } else {
                            Stroke::new(1.0_f32, Color32::from_gray(60))
                        };
                        let fill = if selected {
                            Color32::from_rgba_unmultiplied(60, 140, 230, 35)
                        } else {
                            Color32::TRANSPARENT
                        };
                        let resp = egui::Frame::new()
                            .fill(fill)
                            .stroke(stroke)
                            .corner_radius(CornerRadius::same(6))
                            .inner_margin(8.0)
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    let mut checked = selected;
                                    let radio_clicked = ui.radio_value(&mut checked, true, "").clicked();
                                    let label_clicked = ui
                                        .add(
                                            egui::Label::new(
                                                RichText::new(kind.display_name()).strong(),
                                            )
                                            .sense(egui::Sense::click()),
                                        )
                                        .clicked();
                                    radio_clicked || label_clicked
                                })
                                .inner
                            });

                        // Make full card clickable via overlay sense or label below
                        let mut clicked = resp.inner;
                        if resp.response.interact(egui::Sense::click()).clicked() {
                            clicked = true;
                        }
                        ui.indent(kind.short_name(), |ui| {
                            ui.label(RichText::new(kind.description()).weak().size(11.5));
                        });
                        ui.add_space(4.0);

                        if clicked {
                            self.select_engine(kind);
                        }
                    }

                    if self.last_telemetry.running {
                        ui.add_space(4.0);
                        ui.label(
                            RichText::new(format!(
                                "Backend aktif: {}",
                                self.last_telemetry.provider_info
                            ))
                            .color(Color32::from_rgb(130, 210, 150))
                            .size(12.0),
                        );
                    }
                });

                ui.add_space(10.0);

                // Section 2: Audio Routing & DSP Controls
                ui.columns(2, |cols| {
                    cols[0].group(|ui| {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("2. Perangkat Audio").strong().size(15.0));
                            if ui.small_button("Refresh").clicked() {
                                self.refresh_devices();
                            }
                        });
                        ui.add_space(6.0);

                        ui.label("Input Microphone:");
                        let in_label = self
                            .input_devices
                            .get(self.selected_input_idx)
                            .map(|d| {
                                format!(
                                    "{}{} ({} Hz)",
                                    if d.is_default { "[Default] " } else { "" },
                                    d.name,
                                    d.default_sample_rate
                                )
                            })
                            .unwrap_or_else(|| "Tidak ada mic".to_string());
                        egui::ComboBox::from_id_salt("input_dev")
                            .selected_text(in_label)
                            .width(ui.available_width())
                            .show_ui(ui, |ui| {
                                for (i, d) in self.input_devices.iter().enumerate() {
                                    let txt = format!(
                                        "{}{} ({} Hz)",
                                        if d.is_default { "[Default] " } else { "" },
                                        d.name,
                                        d.default_sample_rate
                                    );
                                    ui.selectable_value(&mut self.selected_input_idx, i, txt);
                                }
                            });

                        ui.add_space(6.0);
                        ui.label("Output Device (Virtual Cable / Monitor):");
                        let out_label = self
                            .output_devices
                            .get(self.selected_output_idx)
                            .map(|d| {
                                format!(
                                    "{}{} ({} Hz)",
                                    if d.is_virtual_cable { "[Virtual] " } else if d.is_default { "[Default] " } else { "" },
                                    d.name,
                                    d.default_sample_rate
                                )
                            })
                            .unwrap_or_else(|| "Tidak ada output".to_string());
                        egui::ComboBox::from_id_salt("output_dev")
                            .selected_text(out_label)
                            .width(ui.available_width())
                            .show_ui(ui, |ui| {
                                for (i, d) in self.output_devices.iter().enumerate() {
                                    let txt = format!(
                                        "{}{} ({} Hz)",
                                        if d.is_virtual_cable { "[Virtual] " } else if d.is_default { "[Default] " } else { "" },
                                        d.name,
                                        d.default_sample_rate
                                    );
                                    ui.selectable_value(&mut self.selected_output_idx, i, txt);
                                }
                            });

                        let has_virtual = self.output_devices.iter().any(|d| d.is_virtual_cable);
                        ui.add_space(4.0);
                        if !has_virtual {
                            ui.label(
                                RichText::new("Tips: Gunakan headphone saat monitoring speaker agar tidak feedback. Untuk dipakai di Discord/Zoom/OBS, pasang VB-Audio Virtual Cable lalu pilih 'CABLE Input' sebagai Output.")
                                    .weak()
                                    .size(11.0),
                            );
                        } else {
                            ui.label(
                                RichText::new("Virtual Audio Cable terdeteksi! Pilih 'CABLE Output' di Discord/Zoom/OBS.")
                                    .color(Color32::from_rgb(130, 210, 150))
                                    .size(11.0),
                            );
                        }
                    });

                    cols[1].group(|ui| {
                        ui.label(RichText::new("3. Tuning DSP").strong().size(15.0));
                        ui.add_space(6.0);

                        let mut cfg_changed = false;
                        ui.label("Attenuation Limit (dB) [100 = Maksimal]:");
                        if ui
                            .add(egui::Slider::new(&mut self.config.atten_lim_db, 0.0..=100.0).suffix(" dB"))
                            .changed()
                        {
                            cfg_changed = true;
                        }

                        ui.add_enabled_ui(self.selected_engine == EngineKind::DeepFilterNet3, |ui| {
                            ui.label("DeepFilterNet Post-Filter Beta:");
                            if ui
                                .add(egui::Slider::new(&mut self.config.post_filter_beta, 0.0..=0.05).step_by(0.005))
                                .changed()
                            {
                                cfg_changed = true;
                            }
                        });
                        if cfg_changed {
                            self.push_config_live();
                        }

                        ui.label("Input Gain (dB):");
                        if ui
                            .add(egui::Slider::new(&mut self.input_gain_db, -12.0..=18.0).suffix(" dB"))
                            .changed()
                        {
                            if let Some(s) = &self.live_session {
                                s.set_input_gain_db(self.input_gain_db);
                            }
                        }

                        ui.label("Output Gain (dB):");
                        if ui
                            .add(egui::Slider::new(&mut self.output_gain_db, -12.0..=18.0).suffix(" dB"))
                            .changed()
                        {
                            if let Some(s) = &self.live_session {
                                s.set_output_gain_db(self.output_gain_db);
                            }
                        }
                    });
                });

                ui.add_space(10.0);

                // Section 3: Live Telemetry & Level Meters
                egui::Frame::group(ui.style()).inner_margin(10.0).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("4. Live Telemetry & Level Meter").strong().size(15.0));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if self.last_telemetry.running {
                                let lsnr_str = self
                                    .last_telemetry
                                    .lsnr_db
                                    .map(|v| format!(" | LSNR: {:+.1} dB", v))
                                    .unwrap_or_default();
                                ui.label(
                                    RichText::new(format!(
                                        "Inference: {:.2} ms / {:.0} ms (RTF {:.3}x){}",
                                        self.last_telemetry.inference_ms,
                                        self.last_telemetry.frame_ms,
                                        self.last_telemetry.rtf,
                                        lsnr_str
                                    ))
                                    .monospace()
                                    .size(12.0),
                                );
                            } else {
                                ui.label(RichText::new("Idle — klik Start Live Mic untuk memulai").weak());
                            }
                        });
                    });

                    ui.add_space(6.0);
                    draw_db_meter(ui, "Raw Mic (Input)", self.last_telemetry.input_dbfs, Color32::from_rgb(230, 165, 65));
                    ui.add_space(4.0);
                    draw_db_meter(ui, "Cleaned (Output)", self.last_telemetry.output_dbfs, Color32::from_rgb(70, 200, 130));
                    ui.add_space(6.0);
                    draw_history_plot(
                        ui,
                        &self.last_telemetry.input_history,
                        &self.last_telemetry.output_history,
                    );
                });

                ui.add_space(10.0);

                // Section 4: Offline WAV Denoiser & Engine Benchmark
                egui::Frame::group(ui.style()).inner_margin(10.0).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("5. Tes File WAV & Benchmark Engine").strong().size(15.0));
                        let toggle_txt = if self.show_offline_panel { "Sembunyikan" } else { "Buka Panel Tes" };
                        if ui.small_button(toggle_txt).clicked() {
                            self.show_offline_panel = !self.show_offline_panel;
                        }
                    });

                    if self.show_offline_panel {
                        ui.add_space(6.0);
                        ui.horizontal(|ui| {
                            ui.label("Input WAV:");
                            ui.text_edit_singleline(&mut self.wav_input_path);
                            if ui.button("Buat WAV Tes Sintetis").clicked() {
                                let p = PathBuf::from(self.wav_input_path.trim());
                                let sig = generate_synthetic_noisy_wav(3.0);
                                match write_wav_mono_48k(&p, &sig) {
                                    Ok(()) => {
                                        self.status_banner = Some((
                                            false,
                                            format!("WAV tes sintetis dibuat di {}", p.display()),
                                        ));
                                    }
                                    Err(e) => {
                                        self.status_banner = Some((true, format!("Gagal membuat WAV: {}", e)));
                                    }
                                }
                            }
                        });
                        ui.horizontal(|ui| {
                            ui.label("Output WAV:");
                            ui.text_edit_singleline(&mut self.wav_output_path);
                        });
                        ui.add_space(6.0);
                        ui.horizontal(|ui| {
                            ui.add_enabled_ui(!self.offline_busy, |ui| {
                                if ui.button("Proses WAV dengan Engine Terpilih").clicked() {
                                    self.start_wav_denoise();
                                }
                                if ui.button("Benchmark Semua Engine").clicked() {
                                    self.start_benchmark();
                                }
                            });
                            if self.offline_busy {
                                ui.spinner();
                                ui.label("Memproses...");
                            }
                        });

                        if let Some(r) = &self.last_wav_report {
                            ui.add_space(6.0);
                            ui.label(
                                RichText::new(format!(
                                    "Hasil WAV ({}) — Durasi: {:.2}s | Total: {:.1} ms | Mean: {:.2} ms/frame | Max: {:.2} ms | RTF: {:.4}x | Input RMS: {:.1} dBFS -> Output RMS: {:.1} dBFS",
                                    r.engine,
                                    r.audio_duration_sec,
                                    r.total_process_ms,
                                    r.mean_frame_ms,
                                    r.max_frame_ms,
                                    r.rtf,
                                    r.input_rms_dbfs,
                                    r.output_rms_dbfs
                                ))
                                .monospace()
                                .size(11.5),
                            );
                        }

                        if !self.bench_results.is_empty() {
                            ui.add_space(8.0);
                            egui::Grid::new("bench_grid")
                                .striped(true)
                                .spacing([14.0, 4.0])
                                .show(ui, |ui| {
                                    ui.label(RichText::new("Engine").strong());
                                    ui.label(RichText::new("Frame").strong());
                                    ui.label(RichText::new("Mean Inference").strong());
                                    ui.label(RichText::new("Max").strong());
                                    ui.label(RichText::new("RTF (<1.0 = Real-Time)").strong());
                                    ui.end_row();

                                    for (kind, res) in &self.bench_results {
                                        ui.label(kind.display_name());
                                        match res {
                                            Ok(r) => {
                                                ui.label(format!("{:.0} ms", r.frame_ms));
                                                ui.label(format!("{:.2} ms", r.mean_frame_ms));
                                                ui.label(format!("{:.2} ms", r.max_frame_ms));
                                                ui.label(format!("{:.4}x", r.rtf));
                                            }
                                            Err(e) => {
                                                ui.label("-");
                                                ui.label(RichText::new(format!("Error: {}", e)).color(Color32::LIGHT_RED));
                                                ui.label("-");
                                                ui.label("-");
                                            }
                                        }
                                        ui.end_row();
                                    }
                                });
                        }
                    }
                });
            });
        });
    }
}

fn draw_db_meter(ui: &mut egui::Ui, label: &str, dbfs: f32, color: Color32) {
    ui.horizontal(|ui| {
        ui.allocate_ui(Vec2::new(130.0, 16.0), |ui| {
            ui.label(label);
        });
        let norm = ((dbfs + 90.0) / 90.0).clamp(0.0, 1.0);
        let desired_size = Vec2::new((ui.available_width() - 75.0).max(100.0), 14.0);
        let (rect, _) = ui.allocate_exact_size(desired_size, egui::Sense::hover());
        let painter = ui.painter();
        painter.rect_filled(rect, CornerRadius::same(3), Color32::from_gray(32));
        let fill_rect = Rect::from_min_size(rect.min, Vec2::new(rect.width() * norm, rect.height()));
        painter.rect_filled(fill_rect, CornerRadius::same(3), color);
        ui.label(RichText::new(format!("{:>5.1} dBFS", dbfs)).monospace().size(11.5));
    });
}

fn draw_history_plot(ui: &mut egui::Ui, input_hist: &[f32], output_hist: &[f32]) {
    let desired = Vec2::new(ui.available_width(), 64.0);
    let (rect, _) = ui.allocate_exact_size(desired, egui::Sense::hover());
    let painter = ui.painter();
    painter.rect_filled(rect, CornerRadius::same(4), Color32::from_gray(24));

    let draw_series = |hist: &[f32], color: Color32| {
        if hist.len() < 2 {
            return;
        }
        let n = hist.len();
        let pts: Vec<Pos2> = hist
            .iter()
            .enumerate()
            .map(|(i, &db)| {
                let x = rect.left() + (i as f32 / (n - 1) as f32) * rect.width();
                let norm = ((db + 90.0) / 90.0).clamp(0.0, 1.0);
                let y = rect.bottom() - norm * (rect.height() - 6.0) - 3.0;
                Pos2::new(x, y)
            })
            .collect();
        painter.add(egui::Shape::line(pts, Stroke::new(1.6_f32, color)));
    };

    draw_series(input_hist, Color32::from_rgb(230, 165, 65));
    draw_series(output_hist, Color32::from_rgb(70, 200, 130));
}

pub fn run_gui(initial_engine: EngineKind, config: EngineConfig) -> anyhow::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("AI Noise Suppression Engine")
            .with_inner_size([820.0, 680.0])
            .with_min_inner_size([640.0, 520.0]),
        ..Default::default()
    };

    eframe::run_native(
        "AI Noise Suppression Engine",
        options,
        Box::new(move |_cc| Ok(Box::new(NoiseSuppressorApp::new(initial_engine, config)))),
    )
    .map_err(|e| anyhow::anyhow!("GUI error: {}", e))
}
