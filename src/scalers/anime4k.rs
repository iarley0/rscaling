use crate::frame::{RgbaFrame, luma};
use crate::scalers::nearest::scale_bilinear;
use crate::settings::Anime4kTier;

/// Clean-room Anime4K-style gradient push-pull line enhancer with S/M/L/VL/UL tiers,
/// matching the 5 tiers discovered in `Lossless.dll` (`FUN_1800109b0`).
pub fn scale_anime4k(
    src: &RgbaFrame,
    out_w: usize,
    out_h: usize,
    sharpness: f32,
    tier: Anime4kTier,
) -> RgbaFrame {
    let mut current = scale_bilinear(src, out_w, out_h);
    let passes = tier.passes();
    let strength = (0.25 + 0.55 * sharpness.clamp(0.0, 1.0)).clamp(0.0, 1.0);

    for _ in 0..passes {
        let grad = compute_luma_gradient(&current);
        let mut next = RgbaFrame::new(out_w, out_h);

        for y in 0..out_h {
            let yi = y as isize;
            for x in 0..out_w {
                let xi = x as isize;
                let center = current.get_rgba_clamped(xi, yi);
                let g = grad[y * out_w + x];

                // Push toward the steepest-gradient neighbor (line thinning for cel-shaded art)
                let mut best = [center[0], center[1], center[2]];
                let mut best_g = g;
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let nx = (xi + dx).clamp(0, out_w.saturating_sub(1) as isize) as usize;
                        let ny = (yi + dy).clamp(0, out_h.saturating_sub(1) as isize) as usize;
                        let ng = grad[ny * out_w + nx];
                        if ng > best_g {
                            best_g = ng;
                            let nc = current.get_rgba_clamped(nx as isize, ny as isize);
                            best = [nc[0], nc[1], nc[2]];
                        }
                    }
                }

                let blend = (strength * (best_g - g).max(0.0)).clamp(0.0, 0.65);
                let out = [
                    center[0] + (best[0] - center[0]) * blend,
                    center[1] + (best[1] - center[1]) * blend,
                    center[2] + (best[2] - center[2]) * blend,
                ];
                next.set_rgb_f32(x, y, out, 255);
            }
        }
        current = next;
    }

    current
}

fn compute_luma_gradient(frame: &RgbaFrame) -> Vec<f32> {
    let mut grad = vec![0.0f32; frame.pixel_count()];
    for y in 0..frame.height {
        let yi = y as isize;
        for x in 0..frame.width {
            let xi = x as isize;
            let l = frame.luma_at(xi - 1, yi);
            let r = frame.luma_at(xi + 1, yi);
            let u = frame.luma_at(xi, yi - 1);
            let d = frame.luma_at(xi, yi + 1);
            let dx = r - l;
            let dy = d - u;
            grad[y * frame.width + x] = (dx * dx + dy * dy).sqrt() + 0.0 * luma(0.0, 0.0, 0.0);
        }
    }
    grad
}
