use crate::frame::{RgbaFrame, cubic_weight};

/// Clean-room NVIDIA Image Scaling (NIS)-style directional upscaler + adaptive sharpening,
/// mirroring `Lossless.dll`'s `NIS::vftable`.
pub fn scale_nis(src: &RgbaFrame, out_w: usize, out_h: usize, sharpness: f32) -> RgbaFrame {
    let mut dst = RgbaFrame::new(out_w, out_h);
    let sx_ratio = src.width as f32 / out_w as f32;
    let sy_ratio = src.height as f32 / out_h as f32;
    let sharp = sharpness.clamp(0.0, 1.0);

    for y in 0..out_h {
        let fy = (y as f32 + 0.5) * sy_ratio - 0.5;
        let y0 = fy.floor() as isize;
        for x in 0..out_w {
            let fx = (x as f32 + 0.5) * sx_ratio - 0.5;
            let x0 = fx.floor() as isize;

            // Directional edge detection (Sobel-like on 3x3 luma)
            let gx = (src.luma_at(x0 + 1, y0 - 1) - src.luma_at(x0 - 1, y0 - 1))
                + 2.0 * (src.luma_at(x0 + 1, y0) - src.luma_at(x0 - 1, y0))
                + (src.luma_at(x0 + 1, y0 + 1) - src.luma_at(x0 - 1, y0 + 1));
            let gy = (src.luma_at(x0 - 1, y0 + 1) - src.luma_at(x0 - 1, y0 - 1))
                + 2.0 * (src.luma_at(x0, y0 + 1) - src.luma_at(x0, y0 - 1))
                + (src.luma_at(x0 + 1, y0 + 1) - src.luma_at(x0 + 1, y0 - 1));
            let edge_mag = (gx * gx + gy * gy).sqrt().min(1.0);

            // Base 4x4 bicubic sample
            let mut base = [0.0f32; 3];
            let mut wsum = 0.0f32;
            for oy in -1..=2 {
                let wy = cubic_weight(fy - (y0 + oy) as f32);
                for ox in -1..=2 {
                    let wx = cubic_weight(fx - (x0 + ox) as f32);
                    let w = wx * wy;
                    let c = src.get_rgba_clamped(x0 + ox, y0 + oy);
                    base[0] += c[0] * w;
                    base[1] += c[1] * w;
                    base[2] += c[2] * w;
                    wsum += w;
                }
            }
            if wsum.abs() > 1e-6 {
                base[0] /= wsum;
                base[1] /= wsum;
                base[2] /= wsum;
            }

            // Directional sharpening along gradient normal
            let (nx, ny) = if edge_mag > 1e-3 {
                (
                    gx / (gx * gx + gy * gy).sqrt(),
                    gy / (gx * gx + gy * gy).sqrt(),
                )
            } else {
                (1.0, 0.0)
            };
            let pos = src.sample_bilinear(fx + nx * 0.75, fy + ny * 0.75);
            let neg = src.sample_bilinear(fx - nx * 0.75, fy - ny * 0.75);
            let gain = sharp * (0.25 + 0.75 * edge_mag);
            let out = [
                base[0] + (base[0] - 0.5 * (pos[0] + neg[0])) * gain,
                base[1] + (base[1] - 0.5 * (pos[1] + neg[1])) * gain,
                base[2] + (base[2] - 0.5 * (pos[2] + neg[2])) * gain,
            ];
            dst.set_rgb_f32(x, y, out, 255);
        }
    }
    dst
}
