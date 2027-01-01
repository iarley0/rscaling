mod tabs;

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver};
use std::time::{Duration, Instant};

use eframe::egui::{
    self, Align2, Color32, ColorImage, FontId, Pos2, TextureHandle, TextureId, TextureOptions, Vec2,
};

use crate::capture::{CapturedFrame, FrametimeBuffer};
use crate::capture_stream::{CaptureSource, CaptureStream, ZeroCopyCapabilities};
use crate::config::Config;
use crate::cursor;
use crate::engine::LosslessEngine;
use crate::frame::RgbaFrame;
use crate::gpu::{GpuContext, GpuLsfgConfig, GpuOutputTarget, GpuScaleConfig};
use crate::hotkey::{ControlCommand, HotkeyServer};
use crate::linux_capture::{self, DisplayInfo, WindowInfo};
use crate::lsfg::LsfgGenerator;
use crate::pipewire_portal::ScreenCastPortalStatus;
use crate::profiles::ProfileStore;
use crate::settings::{Anime4kTier, FrameGenVersion, ScalingFitMode, ScalingType};
use crate::tray::{TrayGuard, TrayStatus};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ActiveTab {
    Scale,
    Preview,
    Config,
    System,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum PreviewSource {
    None,
    ZeroCopyGpu,
    CpuImage,
}

pub(crate) enum DialogResult {
    OpenedImage(PathBuf),
    SavedImage(Result<PathBuf, String>),
}

pub struct RscalingApp {
    pub(crate) engine: LosslessEngine,
    pub(crate) store: ProfileStore,
    pub(crate) store_path: PathBuf,
    pub(crate) config_path: PathBuf,
    pub(crate) active_tab: ActiveTab,
    pub(crate) new_profile_name: String,
    pub(crate) windows: Vec<WindowInfo>,
    pub(crate) selected_window_id: Option<String>,
    pub(crate) pipewire_node_input: String,
    pub(crate) use_pipewire_node: bool,
    pub(crate) displays: Vec<DisplayInfo>,
    pub(crate) adapters: Vec<String>,
    pub(crate) caps: ZeroCopyCapabilities,
    pub(crate) portal_status: ScreenCastPortalStatus,
    pub(crate) use_synthetic: bool,
    pub(crate) capture_stream: Option<CaptureStream>,
    pub(crate) hotkey_server: Option<HotkeyServer>,
    pub(crate) _tray_guard: Option<TrayGuard>,
    pub(crate) tray_status: TrayStatus,
    pub(crate) live_running: bool,
    pub(crate) overlay_open: bool,
    pub(crate) fullscreen_overlay: bool,
    pub(crate) preview_source: PreviewSource,
    pub(crate) preview_tex: Option<TextureHandle>,
    pub(crate) last_cpu_frame: Option<RgbaFrame>,
    pub(crate) zero_copy_gpu: Option<GpuContext>,
    pub(crate) zero_copy_target: Option<GpuOutputTarget>,
    pub(crate) zero_copy_tex_id: Option<TextureId>,
    pub(crate) pending_lsfg_ts: VecDeque<f32>,
    pub(crate) live_frametimes: FrametimeBuffer,
    pub(crate) last_cap_ts: Option<f64>,
    pub(crate) last_output_mult: f64,
    pub(crate) last_frame_ms: f64,
    pub(crate) last_output_size: (usize, usize),
    pub(crate) last_autoscale_check: Instant,
    pub(crate) dialog_rx: Option<Receiver<DialogResult>>,
    pub(crate) status_line: String,
    pub(crate) bench_results: Vec<(String, f64, f64)>,
    pub(crate) config_text: String,
    pub(crate) vk_layer_status: Result<crate::vk_layer::VkLayerStatus, String>,
    pub(crate) flatpak_sober_cmd: String,
}

impl std::fmt::Debug for RscalingApp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RscalingApp")
            .field("live_running", &self.live_running)
            .field("overlay_open", &self.overlay_open)
            .finish_non_exhaustive()
    }
}

impl RscalingApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        configure_theme(&cc.egui_ctx);

        let store_path = ProfileStore::default_path();
        let config_path = ProfileStore::default_config_dir().join("config.ini");
        let store = ProfileStore::load_or_default(&store_path);
        let config = Config::load_from_file(&config_path).unwrap_or_default();
        let config_text = config.to_ini();
        let live_frametimes = FrametimeBuffer::from_config(&config.capture);

        let mut engine = LosslessEngine::new(config);
        engine.init(None);
        engine.apply_settings(store.active().to_settings());

        let mut zero_copy_gpu = None;
        let mut status_line = "Pronto".to_string();
        if let Some(rs) = &cc.wgpu_render_state {
            let info = rs.adapter.get_info();
            let shared = GpuContext::from_device(
                rs.device.clone(),
                rs.queue.clone(),
                info.name.clone(),
                format!("{:?}", info.backend),
            );
            status_line = format!(
                "GPU zero-readback ativa: {} ({:?})",
                info.name, info.backend
            );
            zero_copy_gpu = Some(shared);
            engine.use_gpu = store.use_gpu;
        } else if store.use_gpu {
            match engine.enable_gpu() {
                Ok(name) => status_line = format!("GPU ativa: {name}"),
                Err(e) => status_line = format!("Modo CPU (GPU indisponível: {e})"),
            }
        }

        // Wake the reactive egui event loop whenever an IPC or tray command arrives.
        let wake_ctx = cc.egui_ctx.clone();
        let wakeup = Arc::new(move || wake_ctx.request_repaint());
        let mut tray_guard = None;
        let hotkey_server = match HotkeyServer::start_with_wakeup(Some(wakeup)) {
            Ok(s) => {
                tray_guard = crate::tray::spawn_tray_icon();
                Some(s)
            }
            Err(e) => {
                status_line = format!("{status_line} | IPC off: {e}");
                None
            }
        };

        let windows = linux_capture::list_windows();
        let displays = linux_capture::list_displays();
        let adapters = engine.get_adapter_names();
        let caps = ZeroCopyCapabilities::probe();
        let portal_status = ScreenCastPortalStatus::probe();
        let vk_layer_status = crate::vk_layer::status();
        let flatpak_sober_cmd = crate::vk_layer::flatpak_sober_command();

        Self {
            engine,
            store,
            store_path,
            config_path,
            active_tab: ActiveTab::Scale,
            new_profile_name: String::new(),
            windows,
            selected_window_id: None,
            pipewire_node_input: String::new(),
            use_pipewire_node: false,
            displays,
            adapters,
            caps,
            portal_status,
            use_synthetic: true,
            capture_stream: None,
            hotkey_server,
            _tray_guard: tray_guard,
            tray_status: TrayStatus::default(),
            live_running: false,
            overlay_open: false,
            fullscreen_overlay: false,
            preview_source: PreviewSource::None,
            preview_tex: None,
            last_cpu_frame: None,
            zero_copy_gpu,
            zero_copy_target: None,
            zero_copy_tex_id: None,
            pending_lsfg_ts: VecDeque::new(),
            live_frametimes,
            last_cap_ts: None,
            last_output_mult: 1.0,
            last_frame_ms: 0.0,
            last_output_size: (0, 0),
            last_autoscale_check: Instant::now(),
            dialog_rx: None,
            status_line,
            bench_results: Vec::new(),
            config_text,
            vk_layer_status,
            flatpak_sober_cmd,
        }
    }

    pub(crate) fn selected_window(&self) -> Option<&WindowInfo> {
        let id = self.selected_window_id.as_deref()?;
        self.windows.iter().find(|w| w.id == id)
    }

    pub(crate) fn save_active_profile(&mut self) {
        self.store
            .active_mut()
            .apply_settings(&self.engine.settings);
        self.store.use_gpu = self.engine.use_gpu;
        match self.store.save(&self.store_path) {
            Ok(()) => self.status_line = format!("Perfil salvo em {}", self.store_path.display()),
            Err(e) => self.status_line = format!("Erro ao salvar perfil: {e}"),
        }
    }

    pub(crate) fn refresh_system(&mut self) {
        self.windows = linux_capture::list_windows();
        if let Some(id) = &self.selected_window_id
            && !self.windows.iter().any(|w| &w.id == id)
        {
            self.selected_window_id = None;
        }
        self.displays = linux_capture::list_displays();
        self.adapters = self.engine.get_adapter_names();
        self.caps = ZeroCopyCapabilities::probe();
        self.portal_status = ScreenCastPortalStatus::probe();
        self.vk_layer_status = crate::vk_layer::status();
        self.flatpak_sober_cmd = crate::vk_layer::flatpak_sober_command();
        self.status_line = format!(
            "{} janelas, {} monitores, {} adaptadores",
            self.windows.len(),
            self.displays.len(),
            self.adapters.len()
        );
    }

    pub(crate) fn start_capture_stream(&mut self) -> bool {
        self.pending_lsfg_ts.clear();
        self.last_cap_ts = None;
        let source = if self.use_synthetic {
            CaptureSource::Synthetic
        } else if self.use_pipewire_node {
            match self.pipewire_node_input.trim().parse::<u32>() {
                Ok(node_id) => CaptureSource::PipeWireNode(node_id),
                Err(_) => {
                    self.capture_stream = None;
                    self.status_line =
                        "Node ID PipeWire inválido (use inteiro positivo)".to_string();
                    return false;
                }
            }
        } else {
            CaptureSource::Desktop(self.selected_window().cloned())
        };
        self.capture_stream = Some(CaptureStream::start_source(source));
        true
    }

    pub(crate) fn toggle_live(&mut self, ctx: &egui::Context) {
        if !self.live_running {
            if !self.start_capture_stream() {
                return;
            }
            self.live_running = true;
            self.engine.activate(0);
            self.active_tab = ActiveTab::Preview;
            self.status_line = "Escalonamento em tempo real ativo (stream assíncrono)".to_string();
            self.tray_status.update(true, self.overlay_open, "Ativo");
            self.tray_status.notify("rscaling", "Escalonamento ativado");
        } else {
            self.live_running = false;
            self.engine.activate(0);
            self.capture_stream = None;
            self.pending_lsfg_ts.clear();
            self.fullscreen_overlay = false;
            self.overlay_open = false;
            ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(false));
            self.status_line = "Escalonamento pausado".to_string();
            self.tray_status.update(false, false, "Pausado");
        }
        cursor::apply_cursor_settings(
            ctx,
            self.engine.settings.hide_cursor,
            self.engine.settings.clip_cursor,
            self.live_running,
        );
    }

    fn handle_ipc(&mut self, ctx: &egui::Context) {
        let Some(server) = &self.hotkey_server else {
            return;
        };
        for cmd in server.poll() {
            match cmd {
                ControlCommand::Toggle => self.toggle_live(ctx),
                ControlCommand::Start => {
                    if !self.live_running {
                        self.toggle_live(ctx);
                    }
                }
                ControlCommand::Stop => {
                    if self.live_running {
                        self.toggle_live(ctx);
                    }
                }
                ControlCommand::Overlay => {
                    self.overlay_open = !self.overlay_open;
                    self.tray_status.update(
                        self.live_running,
                        self.overlay_open,
                        "Overlay alternado",
                    );
                    self.status_line = if self.overlay_open {
                        "Overlay borderless click-through aberto".to_string()
                    } else {
                        "Overlay fechado".to_string()
                    };
                }
                ControlCommand::Quit => {
                    ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                }
            }
        }
    }

    fn poll_dialogs(&mut self, ctx: &egui::Context) {
        let Some(rx) = &self.dialog_rx else {
            return;
        };
        match rx.try_recv() {
            Ok(result) => {
                self.dialog_rx = None;
                match result {
                    DialogResult::OpenedImage(path) => match RgbaFrame::load_image(&path) {
                        Ok(img) => {
                            let outs = self.engine.process_frame(CapturedFrame {
                                frame: img,
                                timestamp_s: 0.0,
                            });
                            if let Some(last) = outs.last() {
                                self.last_output_size = (last.width, last.height);
                                self.last_cpu_frame = Some(last.clone());
                                self.upload_preview(ctx, last);
                                self.preview_source = PreviewSource::CpuImage;
                                self.status_line = format!("Escalado {}", path.display());
                            }
                        }
                        Err(e) => self.status_line = format!("Erro ao abrir imagem: {e}"),
                    },
                    DialogResult::SavedImage(res) => match res {
                        Ok(p) => self.status_line = format!("Salvo em {}", p.display()),
                        Err(e) => self.status_line = format!("Erro ao salvar imagem: {e}"),
                    },
                }
            }
            Err(mpsc::TryRecvError::Disconnected) => {
                self.dialog_rx = None;
            }
            Err(mpsc::TryRecvError::Empty) => {}
        }
    }

    fn poll_autoscale(&mut self, ctx: &egui::Context) {
        if self.live_running {
            return;
        }
        let has_autoscale = self.store.profiles.iter().any(|p| p.auto_scale);
        if !has_autoscale {
            return;
        }
        // Keep polling while idle in background when an auto-scale profile is enabled.
        ctx.request_repaint_after(Duration::from_millis(750));
        if self.last_autoscale_check.elapsed() < Duration::from_millis(750) {
            return;
        }
        self.last_autoscale_check = Instant::now();
        let Some(active) = linux_capture::active_window() else {
            return;
        };
        let match_idx = self.store.profiles.iter().position(|p| {
            if !p.auto_scale {
                return false;
            }
            let by_exe = p
                .executable
                .as_deref()
                .filter(|s| !s.is_empty())
                .is_some_and(|e| {
                    active
                        .app_class
                        .to_ascii_lowercase()
                        .contains(&e.to_ascii_lowercase())
                });
            let by_title = p
                .window_title_hint
                .as_deref()
                .filter(|s| !s.is_empty())
                .is_some_and(|t| {
                    active
                        .title
                        .to_ascii_lowercase()
                        .contains(&t.to_ascii_lowercase())
                });
            by_exe || by_title
        });
        if let Some(idx) = match_idx {
            self.store.active_index = idx;
            self.engine
                .apply_settings(self.store.active().to_settings());
            self.use_synthetic = false;
            self.use_pipewire_node = false;
            if let Some(existing) = self.windows.iter_mut().find(|w| w.id == active.id) {
                *existing = active.clone();
            } else {
                self.windows.push(active.clone());
            }
            self.selected_window_id = Some(active.id);
            self.toggle_live(ctx);
        }
    }

    pub(crate) fn step_pipeline(&mut self, ctx: &egui::Context, eframe_frame: &mut eframe::Frame) {
        let scale_cfg = GpuScaleConfig {
            algo: self.engine.settings.scaling_type,
            sharpness: self.engine.settings.sharpness,
            performance: self.engine.settings.performance_mode,
            anime4k_tier: self.engine.settings.anime4k_tier,
        };
        let lsfg_enabled = self.engine.settings.frame_gen_version != FrameGenVersion::Off;

        // If GPU LSFG already queued intermediate frames (t < 1.0) + real frame (1.0), pace them out!
        if self.engine.use_gpu
            && let (Some(gpu), Some(target)) = (&self.zero_copy_gpu, &self.zero_copy_target)
            && let Some(t) = self.pending_lsfg_ts.pop_front()
        {
            let t0 = Instant::now();
            let lsfg_cfg = GpuLsfgConfig {
                enabled: lsfg_enabled,
                t,
                flow_scale: self.engine.settings.lsfg_flow_scale,
                performance: self.engine.settings.lsfg_performance,
                ui_rate: self.engine.config.lsfg.ui_detection_rate,
                ui_threshold: self.engine.config.lsfg.ui_detection_threshold,
            };
            gpu.present_from_target(target, &scale_cfg, &lsfg_cfg);
            self.last_frame_ms = t0.elapsed().as_secs_f64() * 1000.0;
            self.preview_source = PreviewSource::ZeroCopyGpu;
            return;
        }

        let cap_frame = if let Some(stream) = &self.capture_stream {
            stream.try_take_latest()
        } else if self.use_pipewire_node {
            // Never fall back to blocking grim/X11 capture when PipeWire Node ID mode is selected.
            return;
        } else {
            let frame_res = if self.use_synthetic {
                Ok(RgbaFrame::synthetic_scene(320, 180, 0))
            } else {
                linux_capture::capture_once(self.selected_window())
            };
            frame_res.ok().map(|frame| CapturedFrame {
                frame,
                timestamp_s: 0.0,
            })
        };

        let Some(captured) = cap_frame else {
            return;
        };

        if let Some(prev_ts) = self.last_cap_ts {
            self.live_frametimes.push(captured.timestamp_s - prev_ts);
        }
        self.last_cap_ts = Some(captured.timestamp_s);

        let t0 = Instant::now();
        let cropped = crate::scalers::crop_frame(
            &captured.frame,
            self.engine.settings.crop_top,
            self.engine.settings.crop_bottom,
            self.engine.settings.crop_left,
            self.engine.settings.crop_right,
        );
        let in_w = cropped.width as u32;
        let in_h = cropped.height as u32;
        let (out_w, out_h) = if self.engine.settings.scaling_type == ScalingType::Off {
            (in_w.max(1), in_h.max(1))
        } else {
            let f = self.engine.settings.scale_factor.max(0.1);
            (
                ((cropped.width as f32 * f).round() as u32).max(1),
                ((cropped.height as f32 * f).round() as u32).max(1),
            )
        };

        if self.engine.use_gpu
            && let (Some(gpu), Some(rs)) = (&self.zero_copy_gpu, eframe_frame.wgpu_render_state())
        {
            let need_realloc = self.zero_copy_target.as_ref().is_none_or(|t| {
                t.in_w != in_w || t.in_h != in_h || t.width != out_w || t.height != out_h
            });
            if need_realloc {
                let target = gpu.create_output_target(in_w, in_h, out_w, out_h);
                let mut renderer = rs.renderer.write();
                let tex_id = match self.zero_copy_tex_id {
                    Some(id) => {
                        renderer.update_egui_texture_from_wgpu_texture(
                            &rs.device,
                            &target.view,
                            wgpu::FilterMode::Linear,
                            id,
                        );
                        id
                    }
                    None => renderer.register_native_texture(
                        &rs.device,
                        &target.view,
                        wgpu::FilterMode::Linear,
                    ),
                };
                self.zero_copy_target = Some(target);
                self.zero_copy_tex_id = Some(tex_id);
                self.pending_lsfg_ts.clear();
            }

            if let Some(target) = &mut self.zero_copy_target {
                let mut lsfg_cfg = GpuLsfgConfig {
                    enabled: lsfg_enabled,
                    t: 1.0,
                    flow_scale: self.engine.settings.lsfg_flow_scale,
                    performance: self.engine.settings.lsfg_performance,
                    ui_rate: self.engine.config.lsfg.ui_detection_rate,
                    ui_threshold: self.engine.config.lsfg.ui_detection_threshold,
                };
                if !gpu.ingest_frame(target, &cropped, &lsfg_cfg) {
                    return;
                }

                // Queue intermediate fractions only once optical flow is ready (avoids duplicating frame 0).
                let ts = if target.flow_ready {
                    let mut sched = LsfgGenerator::new(
                        self.engine.settings.frame_gen_version,
                        self.engine.settings.lsfg_mode,
                        self.engine.config.lsfg.clone(),
                    );
                    sched.multiplier = self.engine.settings.lsfg_multiplier;
                    sched.target_fps = self.engine.settings.lsfg_target_fps;
                    let base_fps = self.live_frametimes.fps();
                    sched.schedule_fractions(base_fps)
                } else {
                    Vec::new()
                };

                self.pending_lsfg_ts.clear();
                for frac in &ts {
                    self.pending_lsfg_ts.push_back(*frac);
                }
                self.pending_lsfg_ts.push_back(1.0);
                self.last_output_mult = (ts.len() + 1) as f64;

                let first_t = self.pending_lsfg_ts.pop_front().unwrap_or(1.0);
                lsfg_cfg.t = first_t;
                gpu.present_from_target(target, &scale_cfg, &lsfg_cfg);
                self.last_frame_ms = t0.elapsed().as_secs_f64() * 1000.0;
                self.last_output_size = (out_w as usize, out_h as usize);
                self.preview_source = PreviewSource::ZeroCopyGpu;
                return;
            }
        }

        // CPU fallback pipeline
        let outputs = self.engine.process_frame(captured);
        self.last_frame_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.last_output_mult = outputs.len().max(1) as f64;
        if let Some(frame) = outputs.last() {
            self.last_output_size = (frame.width, frame.height);
            self.last_cpu_frame = Some(frame.clone());
            self.upload_preview(ctx, frame);
            self.preview_source = PreviewSource::CpuImage;
        }
    }

    pub(crate) fn upload_preview(&mut self, ctx: &egui::Context, frame: &RgbaFrame) {
        let img = ColorImage::from_rgba_unmultiplied([frame.width, frame.height], &frame.data);
        match &mut self.preview_tex {
            Some(tex) => tex.set(img, TextureOptions::LINEAR),
            None => {
                self.preview_tex =
                    Some(ctx.load_texture("rscaling-preview", img, TextureOptions::LINEAR));
            }
        }
    }

    pub(crate) fn active_preview_texture(&self) -> Option<(TextureId, Vec2)> {
        match self.preview_source {
            PreviewSource::ZeroCopyGpu => {
                if let (Some(id), Some(target)) = (self.zero_copy_tex_id, &self.zero_copy_target) {
                    return Some((id, Vec2::new(target.width as f32, target.height as f32)));
                }
                None
            }
            PreviewSource::CpuImage => self.preview_tex.as_ref().map(|t| (t.id(), t.size_vec2())),
            PreviewSource::None => None,
        }
    }

    pub(crate) fn paint_fps_badge(&self, ui: &egui::Ui, origin: Pos2) {
        // CPU frames already bake `draw_fps_overlay` into pixels; only draw egui badge on GPU zero-readback.
        if !self.engine.settings.show_fps || self.preview_source != PreviewSource::ZeroCopyGpu {
            return;
        }
        let cfg = &self.engine.config.fps_counter;
        let base_fps = if self.live_frametimes.is_empty() {
            self.engine.base_fps()
        } else {
            self.live_frametimes.fps()
        };
        let out_fps = base_fps * self.last_output_mult;
        let text = if cfg.show_captured {
            format!("{base_fps:.0}/{out_fps:.0} FPS")
        } else {
            format!("{out_fps:.0} FPS")
        };
        let color = Color32::from_rgb(
            ((cfg.color >> 16) & 0xFF) as u8,
            ((cfg.color >> 8) & 0xFF) as u8,
            (cfg.color & 0xFF) as u8,
        );
        let pos = Pos2::new(
            origin.x + 12.0 + cfg.offset_x as f32,
            origin.y + 12.0 + cfg.offset_y as f32,
        );
        let size = (15.0 * cfg.scale).clamp(10.0, 48.0);
        let painter = ui.painter();
        painter.text(
            pos + Vec2::splat(1.0),
            Align2::LEFT_TOP,
            &text,
            FontId::monospace(size),
            Color32::BLACK,
        );
        painter.text(pos, Align2::LEFT_TOP, text, FontId::monospace(size), color);
    }

    pub(crate) fn start_open_image_dialog(&mut self, ctx: &egui::Context) {
        let (tx, rx) = mpsc::sync_channel(1);
        let wake_ctx = ctx.clone();
        self.dialog_rx = Some(rx);
        std::thread::spawn(move || {
            if let Some(p) = crate::desktop::pick_open_image()
                && let Err(e) = tx.send(DialogResult::OpenedImage(p))
            {
                eprintln!("open dialog result dropped: {e}");
            }
            wake_ctx.request_repaint();
        });
    }

    pub(crate) fn start_save_image_dialog(&mut self, ctx: &egui::Context) {
        if self.preview_source != PreviewSource::CpuImage {
            self.status_line =
                "Salvar imagem requer um frame em CPU (use 'Abrir imagem...' ou desative GPU Zero-Readback)"
                    .to_string();
            return;
        }
        let Some(frame) = self.last_cpu_frame.clone() else {
            self.status_line = "Nenhum frame CPU disponível para salvar".to_string();
            return;
        };
        let (tx, rx) = mpsc::sync_channel(1);
        let wake_ctx = ctx.clone();
        self.dialog_rx = Some(rx);
        std::thread::spawn(move || {
            if let Some(p) = crate::desktop::pick_save_image() {
                let res = frame.save_image(&p).map(|()| p);
                if let Err(e) = tx.send(DialogResult::SavedImage(res)) {
                    eprintln!("save dialog result dropped: {e}");
                }
            }
            wake_ctx.request_repaint();
        });
    }

    pub(crate) fn run_quick_bench(&mut self) {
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

            let gpu_ms = if let Some(ctx) = &self.zero_copy_gpu {
                let gt0 = Instant::now();
                let _ = ctx.scale_frame_with_tier(
                    &src,
                    &GpuScaleConfig {
                        algo,
                        sharpness: 0.5,
                        performance: false,
                        anime4k_tier: Anime4kTier::Small,
                    },
                    640,
                    360,
                );
                gt0.elapsed().as_secs_f64() * 1000.0
            } else {
                -1.0
            };
            results.push((algo.display_name().to_string(), cpu_ms, gpu_ms));
        }
        self.bench_results = results;
        self.status_line = "Benchmark 320x180 -> 640x360 concluído".to_string();
    }
}

impl eframe::App for RscalingApp {
    fn update(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        self.handle_ipc(ctx);
        self.poll_dialogs(ctx);
        self.poll_autoscale(ctx);

        if ctx.input(|i| i.key_pressed(egui::Key::F11)) {
            self.fullscreen_overlay = !self.fullscreen_overlay;
            ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(self.fullscreen_overlay));
        }
        if ctx.input(|i| i.modifiers.ctrl && i.modifiers.alt && i.key_pressed(egui::Key::S)) {
            self.toggle_live(ctx);
        }

        if self.live_running {
            // Re-apply cursor settings every frame because egui resets cursor icon each frame.
            cursor::apply_cursor_settings(
                ctx,
                self.engine.settings.hide_cursor,
                self.engine.settings.clip_cursor,
                true,
            );
            self.step_pipeline(ctx, frame);
            ctx.request_repaint();
        }

        // Dedicated borderless click-through overlay viewport sized to the primary monitor.
        if self.overlay_open {
            let tex_info = self.active_preview_texture();
            let fit_mode = self.engine.settings.scaling_fit_mode;
            let disp = self
                .displays
                .first()
                .map(|d| [d.width as f32, d.height as f32])
                .unwrap_or([1280.0, 720.0]);
            let overlay_id = egui::ViewportId::from_hash_of("rscaling-overlay-viewport");
            let builder = egui::ViewportBuilder::default()
                .with_title("rscaling Overlay")
                .with_decorations(false)
                .with_always_on_top()
                .with_transparent(true)
                .with_mouse_passthrough(true)
                .with_inner_size(disp);
            ctx.show_viewport_immediate(overlay_id, builder, |vctx, _class| {
                egui::CentralPanel::default()
                    .frame(egui::Frame::NONE.fill(Color32::TRANSPARENT))
                    .show(vctx, |ui| {
                        let origin = ui.max_rect().min;
                        if let Some((id, sz)) = tex_info {
                            let avail = ui.available_size();
                            let draw_sz = match fit_mode {
                                ScalingFitMode::Fullscreen => avail,
                                ScalingFitMode::AspectRatio => {
                                    let s = (avail.x / sz.x).min(avail.y / sz.y).max(0.1);
                                    sz * s
                                }
                            };
                            ui.centered_and_justified(|ui| {
                                ui.image((id, draw_sz));
                            });
                        }
                        self.paint_fps_badge(ui, origin);
                    });
            });
        }

        if !self.fullscreen_overlay {
            self.ui_chrome(ctx);
        }

        egui::CentralPanel::default().show(ctx, |ui| match self.active_tab {
            ActiveTab::Scale => self.ui_scale_tab(ui),
            ActiveTab::Preview => self.ui_preview_tab(ui, ctx, frame),
            ActiveTab::Config => self.ui_config_tab(ui),
            ActiveTab::System => self.ui_system_tab(ui),
        });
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
    let title = format!(
        "rscaling v{} — Lossless Scaling (Rust)",
        env!("CARGO_PKG_VERSION")
    );
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title(title)
            .with_inner_size([1080.0, 700.0])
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
