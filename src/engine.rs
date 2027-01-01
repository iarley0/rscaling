use crate::capture::{CapturedFrame, FrameQueue, FrametimeBuffer};
use crate::config::Config;
use crate::fps::draw_fps_overlay;
use crate::frame::RgbaFrame;
#[cfg(feature = "gpu")]
use crate::gpu::GpuContext;
use crate::linux_capture;
use crate::lsfg::LsfgGenerator;
use crate::scalers::{ScaleParams, crop_frame, scale_frame};
use crate::settings::Settings;

/// Status callback matching `Lossless.dll`'s `Init(callback)` pattern.
pub type StatusCallback = Box<dyn Fn(&str) + Send + Sync>;

/// High-level orchestration engine mirroring `Lossless.dll`'s 11 exported entry points,
/// with optional `wgpu`/Vulkan compute acceleration and real Linux display/adapter discovery.
impl std::fmt::Debug for LosslessEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LosslessEngine")
            .field("initialized", &self.initialized)
            .field("active", &self.active)
            .field("use_gpu", &self.use_gpu)
            .finish_non_exhaustive()
    }
}

pub struct LosslessEngine {
    initialized: bool,
    active: bool,
    pub config: Config,
    pub settings: Settings,
    pub use_gpu: bool,
    frametimes: FrametimeBuffer,
    queue: FrameQueue,
    lsfg: LsfgGenerator,
    last_timestamp_s: Option<f64>,
    status_cb: Option<StatusCallback>,
    #[cfg(feature = "gpu")]
    gpu: Option<GpuContext>,
}

impl Default for LosslessEngine {
    fn default() -> Self {
        Self::new(Config::default())
    }
}

impl LosslessEngine {
    pub fn new(config: Config) -> Self {
        let frametimes = FrametimeBuffer::from_config(&config.capture);
        let queue = FrameQueue::new(4, config.capture.queue_draining_momentum);
        let settings = Settings::default();
        let lsfg = LsfgGenerator::new(
            settings.frame_gen_version,
            settings.lsfg_mode,
            config.lsfg.clone(),
        );
        Self {
            initialized: false,
            active: false,
            config,
            settings,
            use_gpu: false,
            frametimes,
            queue,
            lsfg,
            last_timestamp_s: None,
            status_cb: None,
            #[cfg(feature = "gpu")]
            gpu: None,
        }
    }

    /// Initialize GPU compute context (`wgpu`/Vulkan) if compiled with `gpu` feature.
    pub fn enable_gpu(&mut self) -> Result<String, String> {
        #[cfg(feature = "gpu")]
        {
            let ctx = GpuContext::new()?;
            let name = format!("{} ({})", ctx.adapter_name, ctx.backend_name);
            self.gpu = Some(ctx);
            self.use_gpu = true;
            Ok(name)
        }
        #[cfg(not(feature = "gpu"))]
        {
            Err("GPU feature is not enabled in this build".to_string())
        }
    }

    pub fn gpu_adapter_label(&self) -> Option<String> {
        #[cfg(feature = "gpu")]
        {
            self.gpu
                .as_ref()
                .map(|g| format!("{} ({})", g.adapter_name, g.backend_name))
        }
        #[cfg(not(feature = "gpu"))]
        {
            None
        }
    }

    /// Mirrors `Init`.
    pub fn init(&mut self, callback: Option<StatusCallback>) -> bool {
        self.status_cb = callback;
        self.initialized = true;
        self.emit("Init");
        true
    }

    /// Mirrors `UnInit`.
    pub fn uninit(&mut self) {
        if self.active {
            self.activate(0);
        }
        self.lsfg.reset();
        self.initialized = false;
        self.emit("UnInit");
    }

    /// Update runtime `config.ini` values across engine, LSFG, frametime buffer, and frame queue.
    pub fn apply_config(&mut self, config: Config) {
        self.frametimes = FrametimeBuffer::from_config(&config.capture);
        self.queue = FrameQueue::new(
            self.settings.queue_target.max(1) as usize + 2,
            config.capture.queue_draining_momentum,
        );
        self.lsfg.ini = config.lsfg.clone();
        self.config = config;
    }

    /// Mirrors `ApplySettings`.
    pub fn apply_settings(&mut self, settings: Settings) {
        self.settings = settings.clone();
        self.lsfg.version = settings.frame_gen_version;
        self.lsfg.mode = settings.lsfg_mode;
        self.lsfg.multiplier = settings.lsfg_multiplier;
        self.lsfg.target_fps = settings.lsfg_target_fps;
        self.lsfg.flow_scale = settings.lsfg_flow_scale;
        self.lsfg.performance = settings.lsfg_performance;
        self.queue = FrameQueue::new(
            settings.queue_target.max(1) as usize + 2,
            self.config.capture.queue_draining_momentum,
        );
    }

    /// Mirrors `Activate(hwnd)` — toggles scaling on/off.
    pub fn activate(&mut self, _window_handle: usize) -> bool {
        if self.active {
            self.active = false;
            self.lsfg.reset();
            self.emit("Status: Disabled");
        } else {
            self.active = true;
            self.emit("Status: Active");
        }
        self.active
    }

    pub fn is_initialized(&self) -> bool {
        self.initialized
    }

    pub fn is_active(&self) -> bool {
        self.active
    }

    /// Mirrors `GetAdapterNames` (queries real `wgpu` adapters when enabled).
    pub fn get_adapter_names(&self) -> Vec<String> {
        #[cfg(feature = "gpu")]
        {
            GpuContext::list_adapters()
        }
        #[cfg(not(feature = "gpu"))]
        {
            vec!["CPU Software Adapter".to_string()]
        }
    }

    /// Mirrors `GetDisplayNames` (queries real Hyprland / X11 RandR displays).
    pub fn get_display_names(&self) -> Vec<String> {
        linux_capture::list_displays()
            .into_iter()
            .map(|d| {
                format!(
                    "{} ({}x{} @ {:.0}Hz)",
                    d.name, d.width, d.height, d.refresh_hz
                )
            })
            .collect()
    }

    /// Mirrors `GetDwmRefreshRate` (queries real primary display refresh rate).
    pub fn get_dwm_refresh_rate(&self) -> f32 {
        linux_capture::list_displays()
            .first()
            .map(|d| d.refresh_hz)
            .unwrap_or(60.0)
    }

    /// Mirrors `GetForegroundWindowEx`.
    pub fn get_foreground_window(&self) -> usize {
        0
    }

    /// Mirrors `IsWindowsBuildAtLeast`.
    pub fn is_windows_build_at_least(&self, _build: u32) -> bool {
        cfg!(target_os = "windows")
    }

    /// Mirrors `SetDriverSettings`.
    pub fn set_driver_settings(&self) -> bool {
        true
    }

    /// Mirrors `SetWindowsSettings`.
    pub fn set_windows_settings(&self, _gpu_preference: u32) -> bool {
        true
    }

    /// Run the full capture -> crop -> frame-gen -> scale -> FPS overlay pipeline on one frame.
    /// Uses GPU compute (`wgpu`/WGSL) when enabled, with automatic CPU fallback.
    pub fn process_frame(&mut self, captured: CapturedFrame) -> Vec<RgbaFrame> {
        if let Some(prev_ts) = self.last_timestamp_s {
            let dt = captured.timestamp_s - prev_ts;
            self.frametimes.push(dt);
        }
        self.last_timestamp_s = Some(captured.timestamp_s);

        self.queue.push(captured);
        let Some(item) = self.queue.pop() else {
            return Vec::new();
        };

        let cropped = crop_frame(
            &item.frame,
            self.settings.crop_top,
            self.settings.crop_bottom,
            self.settings.crop_left,
            self.settings.crop_right,
        );

        let base_fps = self.frametimes.fps();
        let generated = self.generate_intermediate_frames(&cropped, base_fps);

        let out_w =
            ((cropped.width as f32 * self.settings.scale_factor.max(0.1)).round() as usize).max(1);
        let out_h =
            ((cropped.height as f32 * self.settings.scale_factor.max(0.1)).round() as usize).max(1);
        let scale_params = ScaleParams {
            out_width: out_w,
            out_height: out_h,
            sharpness: self.settings.sharpness,
            performance: self.settings.performance_mode,
            anime4k_tier: self.settings.anime4k_tier,
        };

        let output_mult = (generated.len() + 1) as f64;
        let out_fps = base_fps * output_mult;

        let mut outputs = Vec::with_capacity(generated.len() + 1);
        for f in generated.into_iter().chain(std::iter::once(cropped)) {
            let mut scaled = self.scale_dispatch(&f, &scale_params);
            if self.settings.show_fps {
                draw_fps_overlay(&mut scaled, base_fps, out_fps, &self.config.fps_counter);
            }
            outputs.push(scaled);
        }

        outputs
    }

    fn generate_intermediate_frames(&mut self, curr: &RgbaFrame, base_fps: f64) -> Vec<RgbaFrame> {
        #[cfg(feature = "gpu")]
        if self.use_gpu
            && let Some(gpu) = &self.gpu
        {
            let ts = self.lsfg.schedule_fractions(base_fps);
            if !ts.is_empty()
                && let Some(prev) = self.lsfg.prev_frame_ref().cloned()
                && prev.width == curr.width
                && prev.height == curr.height
            {
                let bs = ((16.0 / self.settings.lsfg_flow_scale.clamp(0.25, 1.0)).round() as u32)
                    .clamp(8, 32);
                let mut out = Vec::with_capacity(ts.len());
                let mut all_ok = true;
                for t in ts {
                    match gpu.lsfg_full_gpu(
                        &prev,
                        curr,
                        bs,
                        self.config.lsfg.ui_detection_threshold,
                        t,
                    ) {
                        Ok(synth) => out.push(synth),
                        Err(_) => {
                            all_ok = false;
                            break;
                        }
                    }
                }
                if all_ok {
                    self.lsfg.advance_prev_only(curr);
                    return out;
                }
            }
        }
        let (generated, _flow) = self.lsfg.process(curr, base_fps);
        generated
    }

    fn scale_dispatch(&self, src: &RgbaFrame, params: &ScaleParams) -> RgbaFrame {
        #[cfg(feature = "gpu")]
        if self.use_gpu
            && let Some(gpu) = &self.gpu
            && let Ok(out) = gpu.scale_frame_with_tier(
                src,
                &crate::gpu::GpuScaleConfig {
                    algo: self.settings.scaling_type,
                    sharpness: params.sharpness,
                    performance: params.performance,
                    anime4k_tier: params.anime4k_tier,
                },
                params.out_width,
                params.out_height,
            )
        {
            return out;
        }
        scale_frame(src, self.settings.scaling_type, params)
    }

    pub fn base_fps(&self) -> f64 {
        self.frametimes.fps()
    }

    pub fn lsfg_config(&self) -> &crate::config::LsfgIniConfig {
        &self.lsfg.ini
    }

    fn emit(&self, msg: &str) {
        if let Some(cb) = &self.status_cb {
            cb(msg);
        }
    }
}
