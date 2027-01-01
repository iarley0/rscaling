use crate::config::LsfgIniConfig;
use crate::frame::RgbaFrame;
use crate::settings::{FrameGenVersion, LsfgMode};

/// 2D motion vector in pixels (from previous frame -> current frame).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MotionVector {
    pub dx: f32,
    pub dy: f32,
    pub sad: f32,
}

/// Coarse grid optical flow field estimated between two consecutive frames,
/// mirroring the `InputFrame1`/`InputFrame2`/`OutputFlow` shader topology in `Lossless.dll`.
#[derive(Clone, Debug)]
pub struct OpticalFlowField {
    pub grid_w: usize,
    pub grid_h: usize,
    pub block_size: usize,
    pub vectors: Vec<MotionVector>,
}

impl OpticalFlowField {
    pub fn sample_at(&self, px: usize, py: usize) -> MotionVector {
        let gx = (px / self.block_size).min(self.grid_w.saturating_sub(1));
        let gy = (py / self.block_size).min(self.grid_h.saturating_sub(1));
        self.vectors[gy * self.grid_w + gx]
    }

    /// Estimate motion field using block-matching SAD (Sum of Absolute Differences) on luma.
    pub fn estimate(
        prev: &RgbaFrame,
        curr: &RgbaFrame,
        block_size: usize,
        search_radius: i32,
    ) -> Self {
        let bs = block_size.max(4);
        let w = prev.width.min(curr.width);
        let h = prev.height.min(curr.height);
        let grid_w = w.div_ceil(bs).max(1);
        let grid_h = h.div_ceil(bs).max(1);

        let prev_luma = build_luma_plane(prev);
        let curr_luma = build_luma_plane(curr);

        let mut vectors = vec![MotionVector::default(); grid_w * grid_h];

        // Subsample stride inside blocks for fast real-time estimation
        let step = if bs >= 16 { 2 } else { 1 };

        for gy in 0..grid_h {
            let y0 = gy * bs;
            let y1 = (y0 + bs).min(h);
            for gx in 0..grid_w {
                let x0 = gx * bs;
                let x1 = (x0 + bs).min(w);

                let mut best_dx = 0i32;
                let mut best_dy = 0i32;
                let mut best_sad = f32::INFINITY;

                // Two-stage diamond/grid search: coarse step 2, then fine step 1
                for dy in (-search_radius..=search_radius).step_by(2) {
                    for dx in (-search_radius..=search_radius).step_by(2) {
                        let sad = block_sad(
                            &prev_luma,
                            &curr_luma,
                            prev.width,
                            prev.height,
                            curr.width,
                            curr.height,
                            x0,
                            y0,
                            x1,
                            y1,
                            dx,
                            dy,
                            step,
                        );
                        if sad < best_sad {
                            best_sad = sad;
                            best_dx = dx;
                            best_dy = dy;
                        }
                    }
                }

                let cx = best_dx;
                let cy = best_dy;
                for dy in (cy - 1)..=(cy + 1) {
                    for dx in (cx - 1)..=(cx + 1) {
                        if dx.abs() > search_radius || dy.abs() > search_radius {
                            continue;
                        }
                        let sad = block_sad(
                            &prev_luma,
                            &curr_luma,
                            prev.width,
                            prev.height,
                            curr.width,
                            curr.height,
                            x0,
                            y0,
                            x1,
                            y1,
                            dx,
                            dy,
                            step,
                        );
                        if sad < best_sad {
                            best_sad = sad;
                            best_dx = dx;
                            best_dy = dy;
                        }
                    }
                }

                vectors[gy * grid_w + gx] = MotionVector {
                    dx: best_dx as f32,
                    dy: best_dy as f32,
                    sad: best_sad,
                };
            }
        }

        Self {
            grid_w,
            grid_h,
            block_size: bs,
            vectors,
        }
    }
}

/// Static UI detection mask mirroring `InputUiMask` / `ui_detection_rate` / `ui_detection_threshold`.
#[derive(Clone, Debug)]
pub struct UiMask {
    pub width: usize,
    pub height: usize,
    /// Confidence in `[0.0, 1.0]` that each pixel belongs to static HUD/UI.
    pub confidence: Vec<f32>,
}

impl UiMask {
    pub fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            confidence: vec![0.0; width * height],
        }
    }

    pub fn update(&mut self, prev: &RgbaFrame, curr: &RgbaFrame, rate: u32) {
        if prev.width != curr.width || prev.height != curr.height {
            *self = Self::new(curr.width, curr.height);
            return;
        }
        if curr.width != self.width || curr.height != self.height {
            *self = Self::new(curr.width, curr.height);
        }
        let alpha = (0.15 * rate.max(1) as f32).clamp(0.05, 0.9);
        for i in 0..(self.width * self.height) {
            let o = i * 4;
            let dr = (prev.data[o] as f32 - curr.data[o] as f32).abs();
            let dg = (prev.data[o + 1] as f32 - curr.data[o + 1] as f32).abs();
            let db = (prev.data[o + 2] as f32 - curr.data[o + 2] as f32).abs();
            let diff = (dr + dg + db) / (3.0 * 255.0);
            let is_static = if diff < 0.015 { 1.0 } else { 0.0 };
            self.confidence[i] = self.confidence[i] * (1.0 - alpha) + is_static * alpha;
        }
    }

    #[inline]
    pub fn is_ui(&self, x: usize, y: usize, threshold: f32) -> bool {
        if x >= self.width || y >= self.height {
            return false;
        }
        self.confidence[y * self.width + x] >= threshold
    }

    pub fn ui_pixel_ratio(&self, threshold: f32) -> f32 {
        if self.confidence.is_empty() {
            return 0.0;
        }
        let count = self.confidence.iter().filter(|&&c| c >= threshold).count();
        count as f32 / self.confidence.len() as f32
    }
}

/// Clean-room LSFG frame generator modeling Lossless Scaling 3.3.0.0's LSFG 1–4 pipeline.
#[derive(Clone, Debug)]
pub struct LsfgGenerator {
    pub version: FrameGenVersion,
    pub mode: LsfgMode,
    pub multiplier: u32,
    pub target_fps: f32,
    pub flow_scale: f32,
    pub performance: bool,
    pub ini: LsfgIniConfig,
    prev_frame: Option<RgbaFrame>,
    ui_mask: Option<UiMask>,
    frame_counter: u64,
}

impl LsfgGenerator {
    pub fn new(version: FrameGenVersion, mode: LsfgMode, ini: LsfgIniConfig) -> Self {
        Self {
            version,
            mode,
            multiplier: 2,
            target_fps: 60.0,
            flow_scale: 0.5,
            performance: false,
            ini,
            prev_frame: None,
            ui_mask: None,
            frame_counter: 0,
        }
    }

    pub fn reset(&mut self) {
        self.prev_frame = None;
        self.ui_mask = None;
        self.frame_counter = 0;
    }

    /// Compute interpolation fractions `t ∈ (0, 1)` for the current frame interval.
    pub fn schedule_fractions(&self, base_fps: f64) -> Vec<f32> {
        if self.version == FrameGenVersion::Off {
            return Vec::new();
        }
        if base_fps > 0.0 && base_fps < self.ini.base_framerate_threshold {
            return Vec::new();
        }

        let mult = match self.mode {
            LsfgMode::Fixed => self.multiplier.clamp(2, 20),
            LsfgMode::Adaptive => {
                if base_fps <= 0.0 {
                    2
                } else {
                    ((self.target_fps as f64 / base_fps).round() as u32).clamp(1, 20)
                }
            }
        };

        if mult <= 1 {
            return Vec::new();
        }

        let count = mult - 1;
        let mut ts = Vec::with_capacity(count as usize);
        for i in 1..=count {
            let t = i as f64 / mult as f64;
            if t > self.ini.real_timestamp_tolerance
                && (1.0 - t) > self.ini.real_timestamp_tolerance
            {
                ts.push(t as f32);
            }
        }
        ts
    }

    /// Process a new real frame and return `(generated_frames, optical_flow)`.
    /// Generated frames are ordered chronologically before `curr`.
    pub fn process(
        &mut self,
        curr: &RgbaFrame,
        base_fps: f64,
    ) -> (Vec<RgbaFrame>, Option<OpticalFlowField>) {
        self.frame_counter += 1;
        let Some(prev) = self.prev_frame.take() else {
            self.prev_frame = Some(curr.clone());
            self.ui_mask = Some(UiMask::new(curr.width, curr.height));
            return (Vec::new(), None);
        };

        // Reset temporal state cleanly on resolution changes instead of reading mismatched strides.
        if prev.width != curr.width || prev.height != curr.height {
            self.prev_frame = Some(curr.clone());
            self.ui_mask = Some(UiMask::new(curr.width, curr.height));
            return (Vec::new(), None);
        }

        let ts = self.schedule_fractions(base_fps);
        if ts.is_empty() {
            self.prev_frame = Some(curr.clone());
            return (Vec::new(), None);
        }

        // Update UI mask according to `ui_detection_rate`
        if self.ini.ui_detection_rate > 0
            && self
                .frame_counter
                .is_multiple_of(self.ini.ui_detection_rate as u64)
        {
            let mask = self
                .ui_mask
                .get_or_insert_with(|| UiMask::new(curr.width, curr.height));
            mask.update(&prev, curr, self.ini.ui_detection_rate);
        }

        // Block size scales inversely with flow_scale (lower flow_scale => coarser/faster flow)
        let block_size = ((16.0 / self.flow_scale.clamp(0.25, 1.0)).round() as usize).clamp(8, 32);
        let search_radius = if self.performance { 6 } else { 12 };
        let flow = OpticalFlowField::estimate(&prev, curr, block_size, search_radius);

        let ui_thresh = self.ini.ui_detection_threshold;
        let mut generated = Vec::with_capacity(ts.len());
        for t in ts {
            let synth = synthesize_frame(&prev, curr, &flow, self.ui_mask.as_ref(), ui_thresh, t);
            generated.push(synth);
        }

        self.prev_frame = Some(curr.clone());
        (generated, Some(flow))
    }

    pub fn ui_mask(&self) -> Option<&UiMask> {
        self.ui_mask.as_ref()
    }

    pub fn prev_frame_ref(&self) -> Option<&RgbaFrame> {
        self.prev_frame.as_ref()
    }

    pub fn advance_prev_only(&mut self, curr: &RgbaFrame) {
        self.frame_counter += 1;
        self.prev_frame = Some(curr.clone());
    }
}

/// Bidirectional motion-compensated frame synthesis with static UI preservation.
pub fn synthesize_frame(
    prev: &RgbaFrame,
    curr: &RgbaFrame,
    flow: &OpticalFlowField,
    ui_mask: Option<&UiMask>,
    ui_threshold: f32,
    t: f32,
) -> RgbaFrame {
    let w = prev.width.min(curr.width);
    let h = prev.height.min(curr.height);
    let t = t.clamp(0.0, 1.0);
    let inv_t = 1.0 - t;
    let mut out = RgbaFrame::new(w, h);

    for y in 0..h {
        let fy = y as f32;
        for x in 0..w {
            // Preserve crisp static HUD/UI pixels directly from the latest frame
            if let Some(mask) = ui_mask
                && mask.is_ui(x, y, ui_threshold)
            {
                out.set_rgba(x, y, curr.get_rgba(x, y));
                continue;
            }

            let mv = flow.sample_at(x, y);
            let fx = x as f32;

            // Backward warp from prev and forward warp from curr along estimated motion
            let p_prev = prev.sample_bilinear(fx - mv.dx * t, fy - mv.dy * t);
            let p_curr = curr.sample_bilinear(fx + mv.dx * inv_t, fy + mv.dy * inv_t);

            // Disocclusion / warp inconsistency fallback to temporal blend
            let d0 = p_prev[0] - p_curr[0];
            let d1 = p_prev[1] - p_curr[1];
            let d2 = p_prev[2] - p_curr[2];
            let consistency = (d0 * d0 + d1 * d1 + d2 * d2).sqrt();
            let occ_w = ((consistency - 0.35) * 2.0).clamp(0.0, 0.65);

            let prev_c = prev.get_rgba_clamped(x as isize, y as isize);
            let curr_c = curr.get_rgba_clamped(x as isize, y as isize);
            let mut rgb = [0.0f32; 3];
            for c in 0..3 {
                let warped = p_prev[c] * inv_t + p_curr[c] * t;
                let fallback = prev_c[c] * inv_t + curr_c[c] * t;
                rgb[c] = warped * (1.0 - occ_w) + fallback * occ_w;
            }
            out.set_rgb_f32(x, y, rgb, 255);
        }
    }

    out
}

fn build_luma_plane(frame: &RgbaFrame) -> Vec<f32> {
    let mut out = Vec::with_capacity(frame.pixel_count());
    let (pixels, _) = frame.data.as_chunks::<4>();
    for px in pixels {
        out.push(0.299 * px[0] as f32 + 0.587 * px[1] as f32 + 0.114 * px[2] as f32);
    }
    out
}

#[allow(
    clippy::too_many_arguments,
    reason = "hot-loop SAD block kernel avoids struct construction overhead"
)]
fn block_sad(
    prev: &[f32],
    curr: &[f32],
    pw: usize,
    ph: usize,
    cw: usize,
    ch: usize,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
    dx: i32,
    dy: i32,
    step: usize,
) -> f32 {
    let mut sad = 0.0f32;
    let mut count = 0u32;
    let max_cx = cw.saturating_sub(1) as i32;
    let max_cy = ch.saturating_sub(1) as i32;

    let mut y = y0;
    while y < y1 {
        let cy = (y as i32 + dy).clamp(0, max_cy) as usize;
        let py = y.min(ph.saturating_sub(1));
        let mut x = x0;
        while x < x1 {
            let cx = (x as i32 + dx).clamp(0, max_cx) as usize;
            let px = x.min(pw.saturating_sub(1));
            sad += (prev[py * pw + px] - curr[cy * cw + cx]).abs();
            count += 1;
            x += step;
        }
        y += step;
    }

    if count == 0 {
        f32::INFINITY
    } else {
        sad / count as f32
    }
}
