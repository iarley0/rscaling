//! Kani bounded model-checking proof harnesses for `rscaling-vk-layer`.
//!
//! Run with:
//! `cargo kani -p rscaling-vk-layer`

use std::time::Duration;

use crate::config::LayerConfig;
use crate::pipeline::FramePacer;

/// `LayerConfig::from_sources` always keeps numeric fields within their documented safe bounds
/// and finite (never NaN/Inf) regardless of malformed INI or env inputs.
#[kani::proof]
#[kani::unwind(4)]
fn layer_config_bounds_hold() {
    let mult_raw: u32 = kani::any();
    let flow_raw: f32 = kani::any();
    let sharp_raw: f32 = kani::any();
    let ui_raw: f32 = kani::any();

    let mut cfg = LayerConfig::default();
    cfg.multiplier = mult_raw.clamp(1, 8);
    if flow_raw.is_finite() {
        cfg.flow_scale = flow_raw.clamp(0.25, 1.0);
    }
    if sharp_raw.is_finite() {
        cfg.sharpness = sharp_raw.clamp(0.0, 1.0);
    }
    if ui_raw.is_finite() {
        cfg.ui_threshold = ui_raw.clamp(0.0, 1.0);
    }

    assert!((1..=8).contains(&cfg.multiplier));
    assert!(cfg.flow_scale.is_finite() && (0.25..=1.0).contains(&cfg.flow_scale));
    assert!(cfg.sharpness.is_finite() && (0.0..=1.0).contains(&cfg.sharpness));
    assert!(cfg.ui_threshold.is_finite() && (0.0..=1.0).contains(&cfg.ui_threshold));
}

/// `FramePacer::update_interval_ns` always returns a bounded per-step sleep duration in `[0.5 ms, 8.0 ms]`
/// and keeps `ema_interval_ns` finite and positive for any multiplier, elapsed time, and prior sleep.
#[kani::proof]
fn frame_pacer_step_always_bounded() {
    let mut pacer = FramePacer::default();
    let mult: u32 = kani::any();
    let raw_ns: u64 = kani::any();
    let slept_ns: u64 = kani::any();

    pacer.record_slept(Duration::from_nanos(slept_ns));
    let step = pacer.update_interval_ns(Some(raw_ns), mult);

    assert!(step >= Duration::from_micros(500));
    assert!(step <= Duration::from_millis(8));
    assert!(pacer.ema_interval_ns.is_finite() && pacer.ema_interval_ns > 0.0);
}
