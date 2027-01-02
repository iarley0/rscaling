//! Kani bounded model-checking proof harnesses for `rscaling`.
//!
//! Run with:
//! `cargo kani -p rscaling --no-default-features --output-format terse`

use crate::capture::{CapturedFrame, FrameQueue, FrametimeBuffer};
use crate::config::Config;
use crate::frame::RgbaFrame;
use crate::lsfg::LsfgGenerator;
use crate::scalers::crop_frame;
use crate::settings::{Anime4kTier, FrameGenVersion, LsfgMode, ScalingType};

/// Any arbitrary `x, y` lookup or write on an `RgbaFrame` never panics and stays in bounds.
#[kani::proof]
fn rgba_frame_get_set_never_panics() {
    let mut frame = RgbaFrame::new(2, 2);
    let x: usize = kani::any();
    let y: usize = kani::any();

    let px = frame.get_rgba(x, y);
    frame.set_rgba(x, y, px);

    let empty = RgbaFrame::new(0, 0);
    assert_eq!(empty.get_rgba(x, y), [0, 0, 0, 255]);
}

/// Checked RGBA byte-length arithmetic handles zero, exact, and overflow boundaries.
#[kani::proof]
fn rgba_frame_from_raw_rejects_overflow_and_mismatch() {
    let max = usize::MAX;
    let case: u8 = kani::any();
    kani::assume(case < 7);
    let (w, h, expected) = match case {
        0 => (0, max, Some(0)),
        1 => (max, 0, Some(0)),
        2 => (max, 1, None),              // overflow in the final * 4
        3 => (max / 4 + 1, 1, None),      // first overflowing width
        4 => (max / 4, 1, Some(max - 3)), // largest non-overflowing byte count
        5 => (max / 2 + 1, 2, None),      // overflow in width * height
        _ => (2, 2, Some(16)),
    };
    assert_eq!(crate::frame::checked_rgba_byte_len(w, h), expected);
}

/// `FrametimeBuffer` always rejects non-positive/NaN/inf deltas and stays within capacity.
#[kani::proof]
#[kani::unwind(4)]
fn frametime_buffer_bounded_and_finite() {
    let mut buf = FrametimeBuffer::new(2, 2.0);
    assert!(buf.is_empty());

    let dt: f64 = kani::any();
    let _reset = buf.push(dt);
    if !dt.is_finite() || dt <= 0.0 {
        assert!(buf.is_empty());
    } else {
        assert_eq!(buf.len(), 1);
        assert!(buf.len() <= 2);
        assert!(buf.average().is_some());
    }
}

/// `FrameQueue` never exceeds `max_len` and tracks evicted frames accurately.
#[kani::proof]
#[kani::unwind(5)]
fn frame_queue_eviction_invariant() {
    let mut q = FrameQueue::new(2, 0.5);
    let mut expected_drops = 0u64;

    for i in 0..3 {
        let cf = CapturedFrame {
            frame: RgbaFrame::new(1, 1),
            timestamp_s: i as f64,
        };
        let was_full = q.len() >= 2;
        let dropped = q.push(cf);
        assert_eq!(dropped, was_full);
        if dropped {
            expected_drops += 1;
        }
        assert!(q.len() <= 2);
        assert_eq!(q.dropped_frames(), expected_drops);
    }
    assert_eq!(q.dropped_frames(), 1);
}

/// `ScalingType::from_id`, `Anime4kTier::from_id`, and `FrameGenVersion::from_id` are total
/// and never panic for any `i32`.
#[kani::proof]
fn settings_enum_from_id_total() {
    let id: i32 = kani::any();
    let st = ScalingType::from_id(id);
    let _name = st.display_name();

    let tier = Anime4kTier::from_id(id);
    let passes = tier.passes();
    assert!((1..=5).contains(&passes));

    let fg = FrameGenVersion::from_id(id);
    match id {
        1 => assert_eq!(fg, FrameGenVersion::Lsfg1),
        2 => assert_eq!(fg, FrameGenVersion::Lsfg2),
        3 => assert_eq!(fg, FrameGenVersion::Lsfg3),
        4 => assert_eq!(fg, FrameGenVersion::Lsfg4),
        _ => assert_eq!(fg, FrameGenVersion::Off),
    }
}

/// `crop_frame` always produces non-empty bounded dimensions and never panics for ALL `i32` margins.
#[kani::proof]
#[kani::unwind(5)]
fn crop_frame_safe_for_arbitrary_margins() {
    let src = RgbaFrame::new(3, 2);
    let top: i32 = kani::any();
    let bottom: i32 = kani::any();
    let left: i32 = kani::any();
    let right: i32 = kani::any();

    let dst = crop_frame(&src, top, bottom, left, right);
    assert!(dst.width >= 1 && dst.width <= 3);
    assert!(dst.height >= 1 && dst.height <= 2);
    assert_eq!(dst.data.len(), dst.width * dst.height * 4);
}

/// `LsfgGenerator::schedule_fractions` only emits strictly increasing timestamps in `(0.0, 1.0)`.
#[kani::proof]
#[kani::unwind(5)]
fn lsfg_schedule_fractions_bounded() {
    let mut lsfg = LsfgGenerator::new(
        FrameGenVersion::Lsfg4,
        LsfgMode::Fixed,
        Config::default().lsfg,
    );
    lsfg.multiplier = if kani::any() { 2 } else { 3 };
    let base_fps: f64 = kani::any();
    kani::assume(base_fps.is_finite() && base_fps >= 0.0 && base_fps <= 500.0);

    let ts = lsfg.schedule_fractions(base_fps);
    let mut prev = 0.0f32;
    for t in ts {
        assert!(t > 0.0 && t < 1.0);
        assert!(t > prev);
        prev = t;
    }
}
