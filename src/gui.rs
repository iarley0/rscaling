use std::time::Instant;

use eframe::egui::{self, Color32, ColorImage, RichText, TextureHandle, TextureOptions, Vec2};

use crate::capture::{CaptureBackend, CapturedFrame, SyntheticCapture};
use crate::config::Config;
use crate::engine::LosslessEngine;
use crate::frame::RgbaFrame;
use crate::linux_capture::{self, DisplayInfo, WindowInfo};
use crate::profiles::ProfileStore;
use crate::settings::{
    Anime4kTier, CaptureApi, FrameGenVersion, LsfgMode, ScalingFitMode, ScalingMode, ScalingType,
    SyncMode,
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum ActiveTab {
    Scale,
    Preview,
    Config,
    System,
}

pub struct RscalingApp {
    engine: LosslessEngine,
    store: ProfileStore,
    store_path: std::path::PathBuf,
    config_path: std::path::PathBuf,
    active_tab: ActiveTab,
    new_profile_name: String,
    windows: Vec<WindowInfo>,
    selected_window: Option<usize>,
    displays: Vec<DisplayInfo>,
    adapters: Vec<String>,
    use_synthetic: bool,
    synthetic_cap: SyntheticCapture,
    live_running: bool,
    fullscreen_overlay: bool,
    preview_tex: Option<TextureHandle>,
    last_frame_ms: f64,
    last_output_size: (usize, usize),
    last_frame_time: Instant,
    status_line: String,
    bench_results: Vec<(String, f64, f64)>,
    config_text: String,
}

impl RscalingApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        configure_theme(&cc.egui_ctx);

        let store_path = ProfileStore::default_path();
        let config_path = ProfileStore::default_config_dir().join("config.ini");
        let store = ProfileStore::load_or_default(&store_path);
        let config = Config::load_from_file(&config_path).unwrap_or_default();
        let config_text = config.to_ini();

        let mut engine = LosslessEngine::new(config);
        engine.init(None);
        engine.apply_settings(store.active().to_settings());

        let mut status_line = "Pronto".to_string();
        if store.use_gpu {
            match engine.enable_gpu() {
                Ok(name) => status_line = format!("GPU ativa: {name}"),
                Err(e) => status_line = format!("Modo CPU (GPU indisponível: {e})"),
            }
        }

        let windows = linux_capture::list_windows();
        let displays = linux_capture::list_displays();
        let adapters = engine.get_adapter_names();

        Self {
            engine,
            store,
            store_path,
            config_path,
            active_tab: ActiveTab::Scale,
            new_profile_name: String::new(),
            windows,
            selected_window: None,
            displays,
            adapters,
            use_synthetic: true,
            synthetic_cap: SyntheticCapture::new(320, 180, 60.0, None),
            live_running: false,
            fullscreen_overlay: false,
            preview_tex: None,
            last_frame_ms: 0.0,
            last_output_size: (0, 0),
            last_frame_time: Instant::now(),
            status_line,
            bench_results: Vec::new(),
            config_text,
        }
    }

    fn save_active_profile(&mut self) {
        self.store.active_mut().apply_settings(&self.engine.settings);
        self.store.use_gpu = self.engine.use_gpu;
        match self.store.save(&self.store_path) {
            Ok(()) => self.status_line = format!("Perfil salvo em {}", self.store_path.display()),
            Err(e) => self.status_line = format!("Erro ao salvar perfil: {e}"),
        }
    }

    fn refresh_system(&mut self) {
        self.windows = linux_capture::list_windows();
        self.displays = linux_capture::list_displays();
        self.adapters = self.engine.get_adapter_names();
        self.status_line = format!(
            "{} janelas, {} monitores, {} adaptadores",
            self.windows.len(),
            self.displays.len(),
            self.adapters.len()
        );
    }

    fn toggle_live(&mut self, ctx: &egui::Context) {
        self.live_running = !self.live_running;
        self.engine.activate(0);
        if self.live_running {
            self.active_tab = ActiveTab::Preview;
            self.status_line = "Escalonamento em tempo real ativo".to_string();
        } else {
            self.fullscreen_overlay = false;
            ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(false));
            self.status_line = "Escalonamento pausado".to_string();
        }
    }

    fn step_pipeline(&mut self, ctx: &egui::Context) {
        let cap_frame = if self.use_synthetic {
            self.synthetic_cap.acquire_next_frame()
        } else {
            let target = self.selected_window.and_then(|i| self.windows.get(i));
            linux_capture::capture_once(target).ok().map(|frame| CapturedFrame {
                frame,
                timestamp_s: self.last_frame_time.elapsed().as_secs_f64(),
            })
        };

        let Some(captured) = cap_frame else {
            self.status_line = "Falha na captura de frame".to_string();
            return;
        };

        let t0 = Instant::now();
        let outputs = self.engine.process_frame(captured);
        self.last_frame_ms = t0.elapsed().as_secs_f64() * 1000.0;

        if let Some(frame) = outputs.last() {
            self.last_output_size = (frame.width, frame.height);
            self.upload_preview(ctx, frame);
        }
    }

    fn upload_preview(&mut self, ctx: &egui::Context, frame: &RgbaFrame) {
        let img = ColorImage::from_rgba_unmultiplied([frame.width, frame.height], &frame.data);
        match &mut self.preview_tex {
            Some(tex) => tex.set(img, TextureOptions::LINEAR),
            None => {
                self.preview_tex = Some(ctx.load_texture(
                    "rscaling-preview",
                    img,
                    TextureOptions::LINEAR,
                ));
            }
        }
    }

    fn run_quick_bench(&mut self) {
        let src = RgbaFrame::synthetic_scene(320, 180, 0);
        let algos = [
            ScalingType::NearestNeighbor,
            ScalingType::Bilinear,
            ScalingType::SharpBilinear,
            ScalingType::Sgsr,
            ScalingType::BicubicCas,
            ScalingType::Fsr,
            ScalingType::Nis,
            ScalingType::Ls1,
            ScalingType::Anime4k,
            ScalingType::Xbr,
        ];
        let mut results = Vec::new();
        for algo in algos {
            let t0 = Instant::now();
            let params = crate::scalers::ScaleParams {
                out_width: 640,
                out_height: 360,
                sharpness: 0.5,
                performance: false,
                anime4k_tier: Anime4kTier::Small,
            };
            let _ = crate::scalers::scale_frame(&src, algo, &params);
            let cpu_ms = t0.elapsed().as_secs_f64() * 1000.0;

            let gpu_ms = {
                #[cfg(feature = "gpu")]
                {
                    if let Ok(ctx) = crate::gpu::GpuContext::new() {
                        let gt0 = Instant::now();
                        let _ = ctx.scale_frame(&src, algo, 640, 360, 0.5, false);
                        gt0.elapsed().as_secs_f64() * 1000.0
                    } else {
                        -1.0
                    }
                }
                #[cfg(not(feature = "gpu"))]
                {
                    -1.0
                }
            };
            results.push((algo.display_name().to_string(), cpu_ms, gpu_ms));
        }
        self.bench_results = results;
        self.status_line = "Benchmark 320x180 -> 640x360 concluído".to_string();
    }
}

impl eframe::App for RscalingApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        // Hotkey: F11 toggles fullscreen preview overlay
        if ctx.input(|i| i.key_pressed(egui::Key::F11)) {
            self.fullscreen_overlay = !self.fullscreen_overlay;
            ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(self.fullscreen_overlay));
        }
        // Hotkey: Ctrl+Alt+S toggles live scaling
        if ctx.input(|i| i.modifiers.ctrl && i.modifiers.alt && i.key_pressed(egui::Key::S)) {
            self.toggle_live(ctx);
        }

        if self.live_running {
            self.step_pipeline(ctx);
            ctx.request_repaint();
        }

        if !self.fullscreen_overlay {
            egui::TopBottomPanel::top("top_bar").show(ctx, |ui| {
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("rscaling")
                            .size(18.0)
                            .strong()
                            .color(Color32::from_rgb(110, 205, 255)),
                    );
                    ui.separator();
                    ui.selectable_value(&mut self.active_tab, ActiveTab::Scale, "Configurações");
                    ui.selectable_value(&mut self.active_tab, ActiveTab::Preview, "Preview");
                    ui.selectable_value(&mut self.active_tab, ActiveTab::Config, "config.ini");
                    ui.selectable_value(&mut self.active_tab, ActiveTab::System, "Sistema");

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let btn_text = if self.live_running { "⏹ Parar" } else { "▶ Escalonar" };
                        let btn_color = if self.live_running {
                            Color32::from_rgb(185, 65, 65)
                        } else {
                            Color32::from_rgb(45, 145, 95)
                        };
                        if ui
                            .add(egui::Button::new(RichText::new(btn_text).strong()).fill(btn_color))
                            .clicked()
                        {
                            self.toggle_live(ctx);
                        }
                        if ui.button("Salvar Perfil").clicked() {
                            self.save_active_profile();
                        }
                        let gpu_badge = if self.engine.use_gpu { "GPU" } else { "CPU" };
                        ui.label(
                            RichText::new(format!("[{gpu_badge}] {:.1} ms", self.last_frame_ms))
                                .monospace()
                                .color(Color32::from_rgb(160, 230, 175)),
                        );
                    });
                });
                ui.add_space(4.0);
            });

            egui::SidePanel::left("profiles_panel")
                .default_width(210.0)
                .show(ctx, |ui| {
                    ui.add_space(6.0);
                    ui.heading("Perfis");
                    ui.separator();

                    let mut new_active = self.store.active_index;
                    for (i, p) in self.store.profiles.iter().enumerate() {
                        if ui
                            .selectable_label(i == self.store.active_index, &p.name)
                            .clicked()
                        {
                            new_active = i;
                        }
                    }
                    if new_active != self.store.active_index {
                        self.store.active_index = new_active;
                        self.engine.apply_settings(self.store.active().to_settings());
                    }

                    ui.add_space(8.0);
                    ui.horizontal(|ui| {
                        ui.add(
                            egui::TextEdit::singleline(&mut self.new_profile_name)
                                .hint_text("Novo perfil...")
                                .desired_width(125.0),
                        );
                        if ui.button("+").clicked() && !self.new_profile_name.trim().is_empty() {
                            let name = self.new_profile_name.trim().to_string();
                            self.new_profile_name.clear();
                            self.store.add_profile(name, &self.engine.settings);
                        }
                    });
                    if ui.button("Remover ativo").clicked() {
                        if self.store.remove_active() {
                            self.engine.apply_settings(self.store.active().to_settings());
                        }
                    }

                    ui.add_space(14.0);
                    ui.heading("Alvo de Captura");
                    ui.separator();
                    ui.checkbox(&mut self.use_synthetic, "Cena sintética (demo)");
                    if !self.use_synthetic {
                        if ui.button("↻ Atualizar janelas").clicked() {
                            self.refresh_system();
                        }
                        egui::ScrollArea::vertical()
                            .max_height(220.0)
                            .show(ui, |ui| {
                                if ui
                                    .selectable_label(self.selected_window.is_none(), "Tela inteira")
                                    .clicked()
                                {
                                    self.selected_window = None;
                                }
                                for (i, win) in self.windows.iter().enumerate() {
                                    let label = if win.title.chars().count() > 26 {
                                        let s: String = win.title.chars().take(24).collect();
                                        format!("{s}..")
                                    } else {
                                        win.title.clone()
                                    };
                                    if ui
                                        .selectable_label(self.selected_window == Some(i), label)
                                        .on_hover_text(format!(
                                            "{} ({}x{} - {})",
                                            win.app_class, win.width, win.height, win.backend
                                        ))
                                        .clicked()
                                    {
                                        self.selected_window = Some(i);
                                    }
                                }
                            });
                    }
                    ui.add_space(12.0);
                    ui.label(
                        RichText::new("Atalhos:\nCtrl+Alt+S — Escalonar\nF11 — Tela cheia")
                            .small()
                            .color(Color32::GRAY),
                    );
                });

            egui::TopBottomPanel::bottom("status_bar").show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(&self.status_line);
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(format!(
                            "Saída: {}x{} | {:.1} FPS base",
                            self.last_output_size.0,
                            self.last_output_size.1,
                            self.engine.base_fps()
                        ));
                    });
                });
            });
        }

        egui::CentralPanel::default().show(ctx, |ui| match self.active_tab {
            ActiveTab::Scale => self.ui_scale_tab(ui),
            ActiveTab::Preview => self.ui_preview_tab(ui, ctx),
            ActiveTab::Config => self.ui_config_tab(ui),
            ActiveTab::System => self.ui_system_tab(ui),
        });
    }
}

impl RscalingApp {
    fn ui_scale_tab(&mut self, ui: &mut egui::Ui) {
        let mut s = self.engine.settings.clone();
        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.columns(2, |cols| {
                // Scaling card
                cols[0].group(|ui| {
                    ui.set_min_width(ui.available_width());
                    ui.heading("Scaling");
                    ui.separator();

                    egui::ComboBox::from_label("Modo")
                        .selected_text(format!("{:?}", s.scaling_mode))
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut s.scaling_mode, ScalingMode::Auto, "Auto");
                            ui.selectable_value(&mut s.scaling_mode, ScalingMode::Custom, "Custom");
                        });

                    egui::ComboBox::from_label("Ajuste")
                        .selected_text(format!("{:?}", s.scaling_fit_mode))
                        .show_ui(ui, |ui| {
                            ui.selectable_value(
                                &mut s.scaling_fit_mode,
                                ScalingFitMode::AspectRatio,
                                "Aspect Ratio",
                            );
                            ui.selectable_value(
                                &mut s.scaling_fit_mode,
                                ScalingFitMode::Fullscreen,
                                "Fullscreen",
                            );
                        });

                    egui::ComboBox::from_label("Algoritmo")
                        .selected_text(s.scaling_type.display_name())
                        .show_ui(ui, |ui| {
                            for algo in [
                                ScalingType::Off,
                                ScalingType::Ls1,
                                ScalingType::Fsr,
                                ScalingType::Nis,
                                ScalingType::Sgsr,
                                ScalingType::BicubicCas,
                                ScalingType::Anime4k,
                                ScalingType::NearestNeighbor,
                                ScalingType::Xbr,
                                ScalingType::SharpBilinear,
                                ScalingType::Bilinear,
                            ] {
                                ui.selectable_value(
                                    &mut s.scaling_type,
                                    algo,
                                    algo.display_name(),
                                );
                            }
                        });

                    ui.add(egui::Slider::new(&mut s.scale_factor, 1.0..=4.0).text("Fator"));
                    ui.add(egui::Slider::new(&mut s.sharpness, 0.0..=1.0).text("Nitidez"));
                    ui.checkbox(&mut s.performance_mode, "Modo Performance (ex.: LS1_P)");

                    if s.scaling_type == ScalingType::Anime4k {
                        egui::ComboBox::from_label("Anime4K Tier")
                            .selected_text(format!("{:?}", s.anime4k_tier))
                            .show_ui(ui, |ui| {
                                ui.selectable_value(&mut s.anime4k_tier, Anime4kTier::Small, "S");
                                ui.selectable_value(&mut s.anime4k_tier, Anime4kTier::Medium, "M");
                                ui.selectable_value(&mut s.anime4k_tier, Anime4kTier::Large, "L");
                                ui.selectable_value(
                                    &mut s.anime4k_tier,
                                    Anime4kTier::VeryLarge,
                                    "VL",
                                );
                                ui.selectable_value(
                                    &mut s.anime4k_tier,
                                    Anime4kTier::UltraLarge,
                                    "UL",
                                );
                            });
                    }
                    ui.checkbox(&mut s.resize_before_scaling, "Redimensionar antes de escalar");
                });

                // Frame Generation card
                cols[1].group(|ui| {
                    ui.set_min_width(ui.available_width());
                    ui.heading("Frame Generation (LSFG)");
                    ui.separator();

                    egui::ComboBox::from_label("Versão")
                        .selected_text(format!("{:?}", s.frame_gen_version))
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut s.frame_gen_version, FrameGenVersion::Off, "Off");
                            ui.selectable_value(
                                &mut s.frame_gen_version,
                                FrameGenVersion::Lsfg1,
                                "LSFG 1",
                            );
                            ui.selectable_value(
                                &mut s.frame_gen_version,
                                FrameGenVersion::Lsfg2,
                                "LSFG 2",
                            );
                            ui.selectable_value(
                                &mut s.frame_gen_version,
                                FrameGenVersion::Lsfg3,
                                "LSFG 3",
                            );
                            ui.selectable_value(
                                &mut s.frame_gen_version,
                                FrameGenVersion::Lsfg4,
                                "LSFG 4",
                            );
                        });

                    egui::ComboBox::from_label("Modo LSFG")
                        .selected_text(format!("{:?}", s.lsfg_mode))
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut s.lsfg_mode, LsfgMode::Fixed, "Fixed");
                            ui.selectable_value(&mut s.lsfg_mode, LsfgMode::Adaptive, "Adaptive");
                        });

                    if s.lsfg_mode == LsfgMode::Fixed {
                        ui.add(
                            egui::Slider::new(&mut s.lsfg_multiplier, 2..=8).text("Multiplicador"),
                        );
                    } else {
                        ui.add(
                            egui::Slider::new(&mut s.lsfg_target_fps, 30.0..=240.0)
                                .text("Target FPS"),
                        );
                    }
                    ui.add(egui::Slider::new(&mut s.lsfg_flow_scale, 0.25..=1.0).text("Flow Scale"));
                    ui.checkbox(&mut s.lsfg_performance, "Performance Mode");
                });
            });

            ui.add_space(10.0);
            ui.columns(2, |cols| {
                cols[0].group(|ui| {
                    ui.set_min_width(ui.available_width());
                    ui.heading("Captura & Sincronização");
                    ui.separator();

                    egui::ComboBox::from_label("API de Captura")
                        .selected_text(format!("{:?}", s.capture_api))
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut s.capture_api, CaptureApi::Dxgi, "DXGI / Wayland");
                            ui.selectable_value(&mut s.capture_api, CaptureApi::Wgc, "WGC / X11");
                            ui.selectable_value(&mut s.capture_api, CaptureApi::Gdi, "GDI / Fallback");
                        });
                    egui::ComboBox::from_label("Sync Mode")
                        .selected_text(format!("{:?}", s.sync_mode))
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut s.sync_mode, SyncMode::Off, "Off");
                            ui.selectable_value(&mut s.sync_mode, SyncMode::Default, "Default");
                            ui.selectable_value(&mut s.sync_mode, SyncMode::Vsync1, "VSync 1");
                            ui.selectable_value(&mut s.sync_mode, SyncMode::Vsync2, "VSync 2");
                        });
                    ui.add(egui::Slider::new(&mut s.queue_target, 0..=4).text("Queue Target"));
                    ui.add(
                        egui::Slider::new(&mut s.max_frame_latency, 1..=10)
                            .text("Max Frame Latency"),
                    );
                    ui.checkbox(&mut s.show_fps, "Mostrar contador de FPS");
                    ui.checkbox(&mut s.hdr_support, "Suporte HDR");
                    ui.checkbox(&mut s.gsync_support, "Suporte VRR / G-Sync");
                });

                cols[1].group(|ui| {
                    ui.set_min_width(ui.available_width());
                    ui.heading("Cursor & Aceleração");
                    ui.separator();
                    ui.checkbox(&mut s.clip_cursor, "Clip cursor");
                    ui.checkbox(&mut s.hide_cursor, "Ocultar cursor");
                    ui.checkbox(&mut s.scale_cursor, "Escalonar cursor");
                    ui.checkbox(&mut s.adjust_cursor_speed, "Ajustar velocidade");
                    ui.checkbox(&mut s.multi_display_mode, "Modo multi-monitor");
                    ui.separator();
                    let mut want_gpu = self.engine.use_gpu;
                    if ui.checkbox(&mut want_gpu, "Usar GPU Compute (wgpu / Vulkan)").changed() {
                        if want_gpu {
                            match self.engine.enable_gpu() {
                                Ok(name) => self.status_line = format!("GPU ativa: {name}"),
                                Err(e) => self.status_line = format!("Erro GPU: {e}"),
                            }
                        } else {
                            self.engine.use_gpu = false;
                            self.status_line = "Modo CPU selecionado".to_string();
                        }
                    }
                });
            });
        });
        if s != self.engine.settings {
            self.engine.apply_settings(s);
        }
    }

    fn ui_preview_tab(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        if !self.fullscreen_overlay {
            ui.horizontal(|ui| {
                if ui.button("Capturar 1 frame agora").clicked() {
                    self.step_pipeline(ctx);
                }
                if ui.button("Tela cheia (F11)").clicked() {
                    self.fullscreen_overlay = true;
                    ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(true));
                }
            });
            ui.separator();
        }

        if let Some(tex) = &self.preview_tex {
            let avail = ui.available_size();
            let tex_sz = tex.size_vec2();
            let scale = (avail.x / tex_sz.x).min(avail.y / tex_sz.y).max(0.1);
            let draw_size = Vec2::new(tex_sz.x * scale, tex_sz.y * scale);
            ui.centered_and_justified(|ui| {
                ui.image((tex.id(), draw_size));
            });
        } else {
            ui.centered_and_justified(|ui| {
                ui.label("Clique em '▶ Escalonar' ou 'Capturar 1 frame agora' para iniciar o preview.");
            });
        }
    }

    fn ui_config_tab(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            if ui.button("Aplicar e salvar config.ini").clicked() {
                let parsed = Config::parse_ini(&self.config_text);
                self.engine.config = parsed.clone();
                self.config_text = parsed.to_ini();
                if let Some(parent) = self.config_path.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                match parsed.save_to_file(&self.config_path) {
                    Ok(()) => self.status_line = format!("Salvo {}", self.config_path.display()),
                    Err(e) => self.status_line = format!("Erro: {e}"),
                }
            }
            if ui.button("Restaurar padrões").clicked() {
                let def = Config::default();
                self.config_text = def.to_ini();
                self.engine.config = def;
            }
        });
        ui.separator();
        ui.add(
            egui::TextEdit::multiline(&mut self.config_text)
                .font(egui::TextStyle::Monospace)
                .desired_width(f32::INFINITY)
                .desired_rows(22),
        );
    }

    fn ui_system_tab(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            if ui.button("↻ Atualizar hardware").clicked() {
                self.refresh_system();
            }
            if ui.button("Executar benchmark (CPU vs GPU)").clicked() {
                self.run_quick_bench();
            }
        });
        ui.separator();

        ui.heading("Adaptadores de GPU (wgpu)");
        for a in &self.adapters {
            ui.label(format!("• {a}"));
        }

        ui.add_space(8.0);
        ui.heading("Monitores");
        for d in &self.displays {
            ui.label(format!("• {} — {}x{} @ {:.1} Hz", d.name, d.width, d.height, d.refresh_hz));
        }

        if !self.bench_results.is_empty() {
            ui.add_space(10.0);
            ui.heading("Benchmark 320x180 → 640x360");
            egui::Grid::new("bench_grid").striped(true).show(ui, |ui| {
                ui.strong("Algoritmo");
                ui.strong("CPU (ms)");
                ui.strong("GPU wgpu (ms)");
                ui.end_row();
                for (name, cpu, gpu) in &self.bench_results {
                    ui.label(name);
                    ui.label(format!("{cpu:.2}"));
                    if *gpu >= 0.0 {
                        ui.label(format!("{gpu:.2}"));
                    } else {
                        ui.label("N/A");
                    }
                    ui.end_row();
                }
            });
        }
    }
}

fn configure_theme(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.window_fill = Color32::from_rgb(20, 22, 28);
    visuals.panel_fill = Color32::from_rgb(24, 27, 34);
    visuals.widgets.noninteractive.bg_fill = Color32::from_rgb(32, 36, 46);
    ctx.set_visuals(visuals);
}

/// Launch the native desktop GUI (`eframe`/`egui`).
pub fn run_gui() -> Result<(), String> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("rscaling — Lossless Scaling (Rust)")
            .with_inner_size([1060.0, 680.0])
            .with_min_inner_size([760.0, 500.0]),
        ..Default::default()
    };
    eframe::run_native(
        "rscaling",
        options,
        Box::new(|cc| Ok(Box::new(RscalingApp::new(cc)))),
    )
    .map_err(|e| format!("GUI error: {e}"))
}
