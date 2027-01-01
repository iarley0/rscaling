use crate::frame::{RgbaFrame, cubic_weight};

/// Bicubic Catmull-Rom upscale followed by Contrast Adaptive Sharpening (CAS),
/// mirroring the two-pass structure of `Bicubic_CAS` in `Lossless.dll` (`FUN_18000af80`).
pub fn scale_bicubic_cas(src: &RgbaFrame, out_w: usize, out_h: usize, sharpness: f32) -> RgbaFrame {
    let mut upscaled = RgbaFrame::new(out_w, out_h);
    let sx_ratio = src.width as f32 / out_w as f32;
    let sy_ratio = src.height as f32 / out_h as f32;

    // Pass 1: 4x4 Catmull-Rom bicubic interpolation
    for y in 0..out_h {
        let fy = (y as f32 + 0.5) * sy_ratio - 0.5;
        let y0 = fy.floor() as isize;
        let wy = [
            cubic_weight(fy - (y0 - 1) as f32),
            cubic_weight(fy - y0 as f32),
            cubic_weight(fy - (y0 + 1) as f32),
            cubic_weight(fy - (y0 + 2) as f32),
        ];
        for x in 0..out_w {
            let fx = (x as f32 + 0.5) * sx_ratio - 0.5;
            let x0 = fx.floor() as isize;
            let wx = [
                cubic_weight(fx - (x0 - 1) as f32),
                cubic_weight(fx - x0 as f32),
                cubic_weight(fx - (x0 + 1) as f32),
                cubic_weight(fx - (x0 + 2) as f32),
            ];

            let mut acc = [0.0f32; 3];
            let mut wsum = 0.0f32;
            for (j, &w_y) in wy.iter().enumerate() {
                let sy = y0 + j as isize - 1;
                for (i, &w_x) in wx.iter().enumerate() {
                    let sx = x0 + i as isize - 1;
                    let w = w_x * w_y;
                    let p = src.get_rgba_clamped(sx, sy);
                    acc[0] += p[0] * w;
                    acc[1] += p[1] * w;
                    acc[2] += p[2] * w;
                    wsum += w;
                }
            }
            if wsum.abs() > 1e-6 {
                acc[0] /= wsum;
                acc[1] /= wsum;
                acc[2] /= wsum;
            }
            upscaled.set_rgb_f32(x, y, acc, 255);
        }
    }

    if sharpness <= 0.001 {
        return upscaled;
    }

    // Pass 2: Contrast Adaptive Sharpening (CAS)
    apply_cas(&upscaled, sharpness)
}

/// Apply AMD-style Contrast Adaptive Sharpening (CAS) on a frame.
pub fn apply_cas(src: &RgbaFrame, sharpness: f32) -> RgbaFrame {
    let mut dst = RgbaFrame::new(src.width, src.height);
    let peak = -1.0 / (8.0 - 3.0 * sharpness.clamp(0.0, 1.0));

    for y in 0..src.height {
        let yi = y as isize;
        for x in 0..src.width {
            let xi = x as isize;
            let c = src.get_rgba_clamped(xi, yi);
            let n = src.get_rgba_clamped(xi, yi - 1);
            let s = src.get_rgba_clamped(xi, yi + 1);
            let w = src.get_rgba_clamped(xi - 1, yi);
            let e = src.get_rgba_clamped(xi + 1, yi);

            let mut out = [0.0f32; 3];
            for ch in 0..3 {
                let mn = n[ch].min(s[ch]).min(w[ch]).min(e[ch]).min(c[ch]);
                let mx = n[ch].max(s[ch]).max(w[ch]).max(e[ch]).max(c[ch]);
                let amp = (mn.min(1.0 - mx) / mx.max(1e-5)).clamp(0.0, 1.0).sqrt();
                let weight = amp * peak;
                let rcp_w = 1.0 / (1.0 + 4.0 * weight);
                out[ch] = ((n[ch] + s[ch] + w[ch] + e[ch]) * weight + c[ch]) * rcp_w;
            }
            dst.set_rgb_f32(x, y, out, 255);
        }
    }
    dst
}
