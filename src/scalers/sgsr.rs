use crate::frame::{RgbaFrame, luma};

/// Clean-room Snapdragon Game Super Resolution (SGSR) single-pass edge-aware upscaler,
/// matching `Lossless.dll`'s `SinglePass` case `4`.
pub fn scale_sgsr(src: &RgbaFrame, out_w: usize, out_h: usize, sharpness: f32) -> RgbaFrame {
    let mut dst = RgbaFrame::new(out_w, out_h);
    let sx_ratio = src.width as f32 / out_w as f32;
    let sy_ratio = src.height as f32 / out_h as f32;
    let edge_sharpness = 1.0 + sharpness.clamp(0.0, 1.0) * 1.5;

    for y in 0..out_h {
        let fy = (y as f32 + 0.5) * sy_ratio - 0.5;
        let y0 = fy.floor() as isize;
        let ty = fy - y0 as f32;
        for x in 0..out_w {
            let fx = (x as f32 + 0.5) * sx_ratio - 0.5;
            let x0 = fx.floor() as isize;
            let tx = fx - x0 as f32;

            let c00 = src.get_rgba_clamped(x0, y0);
            let c10 = src.get_rgba_clamped(x0 + 1, y0);
            let c01 = src.get_rgba_clamped(x0, y0 + 1);
            let c11 = src.get_rgba_clamped(x0 + 1, y0 + 1);

            let l00 = luma(c00[0], c00[1], c00[2]);
            let l10 = luma(c10[0], c10[1], c10[2]);
            let l01 = luma(c01[0], c01[1], c01[2]);
            let l11 = luma(c11[0], c11[1], c11[2]);

            let min_l = l00.min(l10).min(l01).min(l11);
            let max_l = l00.max(l10).max(l01).max(l11);
            let contrast = (max_l - min_l).clamp(0.0, 1.0);

            // Remap bilinear weights using edge steepness derived from local contrast
            let rx = 0.5 + (tx - 0.5) * (1.0 + contrast * edge_sharpness);
            let ry = 0.5 + (ty - 0.5) * (1.0 + contrast * edge_sharpness);
            let wx = rx.clamp(0.0, 1.0);
            let wy = ry.clamp(0.0, 1.0);

            let mut out = [0.0f32; 3];
            for ch in 0..3 {
                let top = c00[ch] + (c10[ch] - c00[ch]) * wx;
                let bot = c01[ch] + (c11[ch] - c01[ch]) * wx;
                let val = top + (bot - top) * wy;
                let mn = c00[ch].min(c10[ch]).min(c01[ch]).min(c11[ch]);
                let mx = c00[ch].max(c10[ch]).max(c01[ch]).max(c11[ch]);
                out[ch] = val.clamp(mn, mx);
            }
            dst.set_rgb_f32(x, y, out, 255);
        }
    }
    dst
}
