//! C ABI exports mirroring the 11 functions exported by `Lossless.dll` (3.3.0.0).
#![allow(
    unsafe_code,
    reason = "C ABI exports require #[unsafe(no_mangle)] to match Lossless.dll symbols"
)]

use std::ffi::{CString, c_void};
use std::sync::{Mutex, OnceLock};

use crate::engine::LosslessEngine;
use crate::settings::{
    Anime4kTier, CaptureApi, FrameGenVersion, LsfgMode, ScalingFitMode, ScalingMode, ScalingType,
    Settings, SyncMode,
};

fn global_engine() -> &'static Mutex<LosslessEngine> {
    static ENGINE: OnceLock<Mutex<LosslessEngine>> = OnceLock::new();
    ENGINE.get_or_init(|| Mutex::new(LosslessEngine::default()))
}

#[unsafe(no_mangle)]
pub extern "C" fn Init(_callback: *const c_void) -> bool {
    global_engine()
        .lock()
        .map(|mut e| e.init(None))
        .unwrap_or(false)
}

#[unsafe(no_mangle)]
pub extern "C" fn UnInit() {
    if let Ok(mut e) = global_engine().lock() {
        e.uninit();
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn Activate(window_handle: usize) -> bool {
    global_engine()
        .lock()
        .map(|mut e| e.activate(window_handle))
        .unwrap_or(false)
}

#[allow(
    clippy::too_many_arguments,
    reason = "matches Lossless.dll 32-parameter ApplySettings C ABI"
)]
#[unsafe(no_mangle)]
pub extern "C" fn ApplySettings(
    scaling_mode: i32,
    scaling_fit_mode: i32,
    scaling_type: i32,
    scaling_variant: i32,
    scale_factor: f32,
    resize_before_scaling: bool,
    sharpness: f32,
    performance_mode: bool,
    frame_gen_version: i32,
    lsfg_mode: i32,
    lsfg_multiplier: u32,
    lsfg_target_fps: f32,
    lsfg_flow_scale: f32,
    lsfg_performance: bool,
    show_fps: bool,
    hdr_support: bool,
    gsync_support: bool,
    multi_display_mode: bool,
    capture_api: i32,
    queue_target: u32,
    sync_mode: i32,
    max_frame_latency: u32,
    hide_cursor: bool,
    scale_cursor: bool,
    clip_cursor: bool,
    adjust_cursor_speed: bool,
    preferred_adapter: i32,
    preferred_display: i32,
    crop_top: i32,
    crop_bottom: i32,
    crop_left: i32,
    crop_right: i32,
) {
    let settings = Settings {
        scaling_mode: if scaling_mode == 1 {
            ScalingMode::Custom
        } else {
            ScalingMode::Auto
        },
        scaling_fit_mode: if scaling_fit_mode == 1 {
            ScalingFitMode::Fullscreen
        } else {
            ScalingFitMode::AspectRatio
        },
        scaling_type: ScalingType::from_id(scaling_type),
        scaling_variant,
        scale_factor,
        resize_before_scaling,
        sharpness,
        performance_mode,
        anime4k_tier: Anime4kTier::from_id(scaling_variant),
        frame_gen_version: FrameGenVersion::from_id(frame_gen_version),
        lsfg_mode: if lsfg_mode == 1 {
            LsfgMode::Adaptive
        } else {
            LsfgMode::Fixed
        },
        lsfg_multiplier,
        lsfg_target_fps,
        lsfg_flow_scale,
        lsfg_performance,
        show_fps,
        hdr_support,
        gsync_support,
        capture_api: match capture_api {
            1 => CaptureApi::Wgc,
            2 => CaptureApi::Gdi,
            _ => CaptureApi::Dxgi,
        },
        queue_target,
        sync_mode: match sync_mode {
            1 => SyncMode::Default,
            2 => SyncMode::Vsync1,
            3 => SyncMode::Vsync2,
            4 => SyncMode::Vsync3,
            5 => SyncMode::Vsync4,
            _ => SyncMode::Off,
        },
        max_frame_latency,
        hide_cursor,
        scale_cursor,
        clip_cursor,
        adjust_cursor_speed,
        preferred_adapter,
        preferred_display,
        crop_top,
        crop_bottom,
        crop_left,
        crop_right,
        multi_display_mode,
    };

    if let Ok(mut e) = global_engine().lock() {
        e.apply_settings(settings);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn GetAdapterNames() -> *const u8 {
    static ADAPTERS: OnceLock<CString> = OnceLock::new();
    let s = ADAPTERS.get_or_init(|| {
        let joined = global_engine()
            .lock()
            .map(|e| e.get_adapter_names().join(";"))
            .unwrap_or_else(|_| "CPU Software Adapter".to_string());
        CString::new(joined).unwrap_or_default()
    });
    s.as_ptr().cast::<u8>()
}

#[unsafe(no_mangle)]
pub extern "C" fn GetDisplayNames() -> *const u8 {
    static DISPLAYS: OnceLock<CString> = OnceLock::new();
    let s = DISPLAYS.get_or_init(|| {
        let joined = global_engine()
            .lock()
            .map(|e| e.get_display_names().join(";"))
            .unwrap_or_else(|_| "Primary Display".to_string());
        CString::new(joined).unwrap_or_default()
    });
    s.as_ptr().cast::<u8>()
}

#[unsafe(no_mangle)]
pub extern "C" fn GetDwmRefreshRate() -> f32 {
    global_engine()
        .lock()
        .map(|e| e.get_dwm_refresh_rate())
        .unwrap_or(60.0)
}

#[unsafe(no_mangle)]
pub extern "C" fn GetForegroundWindowEx() -> usize {
    global_engine()
        .lock()
        .map(|e| e.get_foreground_window())
        .unwrap_or(0)
}

#[unsafe(no_mangle)]
pub extern "C" fn IsWindowsBuildAtLeast(build: u32) -> bool {
    global_engine()
        .lock()
        .map(|e| e.is_windows_build_at_least(build))
        .unwrap_or(false)
}

#[unsafe(no_mangle)]
pub extern "C" fn SetDriverSettings() -> bool {
    global_engine()
        .lock()
        .map(|e| e.set_driver_settings())
        .unwrap_or(false)
}

#[unsafe(no_mangle)]
pub extern "C" fn SetWindowsSettings(gpu_preference: u32) -> bool {
    global_engine()
        .lock()
        .map(|e| e.set_windows_settings(gpu_preference))
        .unwrap_or(false)
}
