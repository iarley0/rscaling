use std::collections::VecDeque;

use crate::config::CaptureConfig;
use crate::frame::RgbaFrame;

/// Captured frame paired with a monotonic timestamp (seconds).
#[derive(Clone, Debug)]
pub struct CapturedFrame {
    pub frame: RgbaFrame,
    pub timestamp_s: f64,
}

/// Abstract frame capture backend (mirrors `DXGI`, `WGC`, and `GDI` capture paths).
pub trait CaptureBackend {
    fn name(&self) -> &'static str;
    fn acquire_next_frame(&mut self) -> Option<CapturedFrame>;
}

/// Rolling frametime estimator matching `config.ini`'s `[capture]` parameters.
#[derive(Clone, Debug)]
pub struct FrametimeBuffer {
    samples: VecDeque<f64>,
    capacity: usize,
    reset_multiplier: f64,
}

impl FrametimeBuffer {
    pub fn new(capacity: usize, reset_multiplier: f64) -> Self {
        Self {
            samples: VecDeque::with_capacity(capacity.max(1)),
            capacity: capacity.max(1),
            reset_multiplier: reset_multiplier.max(1.0),
        }
    }

    pub fn from_config(cfg: &CaptureConfig) -> Self {
        Self::new(
            cfg.frametime_buffer_size,
            cfg.frametime_buffer_reset_multiplier,
        )
    }

    /// Record a frame delta (seconds). If the delta spikes beyond
    /// `average * reset_multiplier`, reset the buffer to adapt rapidly.
    pub fn push(&mut self, dt_s: f64) -> bool {
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return false;
        }
        let mut reset = false;
        if let Some(avg) = self.average()
            && dt_s > avg * self.reset_multiplier
        {
            self.samples.clear();
            reset = true;
        }
        if self.samples.len() == self.capacity {
            self.samples.pop_front();
        }
        self.samples.push_back(dt_s);
        reset
    }

    pub fn average(&self) -> Option<f64> {
        if self.samples.is_empty() {
            return None;
        }
        let sum: f64 = self.samples.iter().sum();
        Some(sum / self.samples.len() as f64)
    }

    pub fn fps(&self) -> f64 {
        self.average()
            .filter(|&dt| dt > 0.0)
            .map(|dt| 1.0 / dt)
            .unwrap_or(0.0)
    }

    pub fn len(&self) -> usize {
        self.samples.len()
    }

    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }
}

/// Bounded frame queue with overflow eviction and momentum-smoothed draining rate,
/// matching the `"The queue is full. Remove the old frame."` and `queue_draining_momentum` logic.
#[derive(Clone, Debug)]
pub struct FrameQueue {
    frames: VecDeque<CapturedFrame>,
    max_len: usize,
    draining_momentum: f64,
    smoothed_drain_rate: f64,
    dropped_frames: u64,
}

impl FrameQueue {
    pub fn new(max_len: usize, draining_momentum: f64) -> Self {
        Self {
            frames: VecDeque::with_capacity(max_len.max(1)),
            max_len: max_len.max(1),
            draining_momentum: draining_momentum.clamp(0.0, 1.0),
            smoothed_drain_rate: 1.0,
            dropped_frames: 0,
        }
    }

    /// Push a newly captured frame. Drops the oldest frame if full (matching Lossless.dll behavior).
    pub fn push(&mut self, frame: CapturedFrame) -> bool {
        let mut dropped = false;
        while self.frames.len() >= self.max_len {
            self.frames.pop_front();
            self.dropped_frames += 1;
            dropped = true;
        }
        self.frames.push_back(frame);
        self.update_drain_rate();
        dropped
    }

    pub fn pop(&mut self) -> Option<CapturedFrame> {
        let item = self.frames.pop_front();
        self.update_drain_rate();
        item
    }

    fn update_drain_rate(&mut self) {
        let target = if self.frames.len() > 1 {
            1.0 + (self.frames.len() as f64 - 1.0) * 0.1
        } else {
            1.0
        };
        let m = self.draining_momentum;
        self.smoothed_drain_rate = self.smoothed_drain_rate * (1.0 - m) + target * m;
    }

    pub fn len(&self) -> usize {
        self.frames.len()
    }

    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    pub fn drain_rate(&self) -> f64 {
        self.smoothed_drain_rate
    }

    pub fn dropped_frames(&self) -> u64 {
        self.dropped_frames
    }
}

/// Deterministic synthetic capture backend for headless Linux testing and benchmarks.
#[derive(Debug)]
pub struct SyntheticCapture {
    width: usize,
    height: usize,
    fps: f64,
    frame_index: u64,
    max_frames: Option<u64>,
}

impl SyntheticCapture {
    pub fn new(width: usize, height: usize, fps: f64, max_frames: Option<u64>) -> Self {
        Self {
            width,
            height,
            fps: fps.max(1.0),
            frame_index: 0,
            max_frames,
        }
    }
}

impl CaptureBackend for SyntheticCapture {
    fn name(&self) -> &'static str {
        "Synthetic"
    }

    fn acquire_next_frame(&mut self) -> Option<CapturedFrame> {
        if let Some(limit) = self.max_frames
            && self.frame_index >= limit
        {
            return None;
        }
        let motion = (self.frame_index as i32 * 4) % ((self.width / 2).max(16) as i32);
        let frame = RgbaFrame::synthetic_scene(self.width, self.height, motion);
        let timestamp_s = self.frame_index as f64 / self.fps;
        self.frame_index += 1;
        Some(CapturedFrame { frame, timestamp_s })
    }
}
