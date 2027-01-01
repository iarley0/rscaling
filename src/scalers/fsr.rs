use crate::frame::{RgbaFrame, luma};

/// Clean-room two-pass spatial upscaler modeled after AMD FSR 1.0 (EASU + RCAS),
/// matching `Lossless.dll`'s `FSR::vftable` (`FUN_18001cfb0` / `FUN_18001d6b0`).
pub fn scale_fsr(src: &RgbaFrame, out_w: usize, out_h: usize, sharpness: f32) -> RgbaFrame {
    let easu = easu_pass(src, out_w, out_h);
    rcas_pass(&easu, sharpness)
}

/// Edge-Adaptive Spatial Upsampling (EASU) using local gradient direction and Lanczos2-like weighting.
fn easu_pass(src: &RgbaFrame, out_w: usize, out_h: usize) -> RgbaFrame {
    let mut dst = RgbaFrame::new(out_w, out_h);
    let sx_ratio = src.width as f32 / out_w as f32;
    let sy_ratio = src.height as f32 / out_h as f32;

    for y in 0..out_h {
        let fy = (y as f32 + 0.5) * sy_ratio - 0.5;
        let y0 = fy.floor() as isize;
        for x in 0..out_w {
            let fx = (x as f32 + 0.5) * sx_ratio - 0.5;
            let x0 = fx.floor() as isize;

            // Compute local directional edge vector and anisotropy from cross neighborhood luma
            let lb = src.luma_at(x0, y0);
            let lc = src.luma_at(x0 + 1, y0);
            let lg = src.luma_at(x0, y0 + 1);
            let lh = src.luma_at(x0 + 1, y0 + 1);

            let dx = (lc - lb) + (lh - lg);
            let dy = (lg - lb) + (lh - lc);
            let grad_len = (dx * dx + dy * dy).sqrt();

            let (dir_x, dir_y, aniso) = if grad_len > 1e-4 {
                (dx / grad_len, dy / grad_len, grad_len.min(1.0))
            } else {
                (1.0, 0.0, 0.0)
            };

            // Stretch kernel slightly along the edge direction (orthogonal to gradient)
            let edge_x = -dir_y;
            let edge_y = dir_x;
            let stretch_along = 1.0 + 0.85 * aniso;
            let stretch_across = 1.0 - 0.25 * aniso;

            let mut acc = [0.0f32; 3];
            let mut wsum = 0.0f32;
            let mut mn = [1.0f32; 3];
            let mut mx = [0.0f32; 3];

            for oy in -1..=2 {
                for ox in -1..=2 {
                    let sx = x0 + ox;
                    let sy = y0 + oy;
                    let px = sx as f32 - fx;
                    let py = sy as f32 - fy;

                    let along = (px * edge_x + py * edge_y) / stretch_along;
                    let across = (px * dir_x + py * dir_y) / stretch_across;
                    let d2 = along * along + across * across;
                    // Approximated FSR Lanczos-windowed lobe (no trig for speed)
                    let t = (1.0 - d2 * 0.25).max(0.0);
                    let w = (1.0 - d2 * 0.5).max(0.0) * t * t;

                    if w > 0.0 {
                        let c = src.get_rgba_clamped(sx, sy);
                        for ch in 0..3 {
                            acc[ch] += c[ch] * w;
                            if (0..=1).contains(&ox) && (0..=1).contains(&oy) {
                                mn[ch] = mn[ch].min(c[ch]);
                                mx[ch] = mx[ch].max(c[ch]);
                            }
                        }
                        wsum += w;
                    }
                }
            }

            let mut out = if wsum > 1e-6 {
                [acc[0] / wsum, acc[1] / wsum, acc[2] / wsum]
            } else {
                src.sample_bilinear(fx, fy)
            };

            // Anti-ringing clamp to the 2x2 neighborhood min/max
            for ch in 0..3 {
                out[ch] = out[ch].clamp(mn[ch], mx[ch]);
            }
            dst.set_rgb_f32(x, y, out, 255);
        }
    }
    dst
}

/// Robust Contrast Adaptive Sharpening (RCAS) with lobe limiting and noise resilience.
fn rcas_pass(src: &RgbaFrame, sharpness: f32) -> RgbaFrame {
    let mut dst = RgbaFrame::new(src.width, src.height);
    let sharp = sharpness.clamp(0.0, 1.0);
    // AMD FidelityFX RCAS limit is 0.25 - 1/16 = 0.1875; staying <= 0.20 guarantees 1 + 4*lobe >= 0.20.
    let lobe_max = (0.1875 * sharp).clamp(0.0, 0.20);

    for y in 0..src.height {
        let yi = y as isize;
        for x in 0..src.width {
            let xi = x as isize;
            let e = src.get_rgba_clamped(xi, yi);
            let b = src.get_rgba_clamped(xi, yi - 1);
            let h = src.get_rgba_clamped(xi, yi + 1);
            let d = src.get_rgba_clamped(xi - 1, yi);
            let f = src.get_rgba_clamped(xi + 1, yi);

            let lb = luma(b[0], b[1], b[2]);
            let ld = luma(d[0], d[1], d[2]);
            let le = luma(e[0], e[1], e[2]);
            let lf = luma(f[0], f[1], f[2]);
            let lh = luma(h[0], h[1], h[2]);

            let mn_l = lb.min(ld).min(lf).min(lh).min(le);
            let mx_l = lb.max(ld).max(lf).max(lh).max(le);
            let headroom = mn_l.min(1.0 - mx_l).max(0.0);
            let lobe = -(headroom / (mx_l + 1e-4)).clamp(0.0, lobe_max);
            let rcp = 1.0 / (1.0 + 4.0 * lobe);

            let out = [
                ((b[0] + d[0] + f[0] + h[0]) * lobe + e[0]) * rcp,
                ((b[1] + d[1] + f[1] + h[1]) * lobe + e[1]) * rcp,
                ((b[2] + d[2] + f[2] + h[2]) * lobe + e[2]) * rcp,
            ];
            dst.set_rgb_f32(x, y, out, 255);
        }
    }
    dst
}
