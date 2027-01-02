use crate::frame::{RgbaFrame, luma};
use crate::scalers::bicubic_cas::apply_cas;
use crate::scalers::fsr::scale_fsr;

#[derive(Clone, Copy, Debug)]
pub enum Ls1Mode {
    Standard,
    Performance,
}

/// Clean-room LS1-inspired adaptive upscaler with standard (`LS1`) and performance (`LS1_P`) modes,
/// mirroring `Lossless.dll`'s `LS1::vftable` and `LS1_P::vftable`.
pub fn scale_ls1(
    src: &RgbaFrame,
    out_w: usize,
    out_h: usize,
    sharpness: f32,
    performance: bool,
) -> RgbaFrame {
    let mode = if performance {
        Ls1Mode::Performance
    } else {
        Ls1Mode::Standard
    };
    scale_ls1_with_mode(src, out_w, out_h, sharpness, mode)
}

/// Clean-room LS1-inspired adaptive upscaler parameterized by [`Ls1Mode`].
pub fn scale_ls1_with_mode(
    src: &RgbaFrame,
    out_w: usize,
    out_h: usize,
    sharpness: f32,
    mode: Ls1Mode,
) -> RgbaFrame {
    if matches!(mode, Ls1Mode::Performance) {
        // LS1_P: fast edge-preserving upscale + lightweight unsharp pass
        let fast = scale_fsr(src, out_w, out_h, sharpness * 0.65);
        return fast;
    }

    // Standard LS1: multi-tap edge-guided reconstruction + contrast-adaptive refinement
    let base = scale_fsr(src, out_w, out_h, sharpness * 0.4);
    let mut refined = RgbaFrame::new(out_w, out_h);

    for y in 0..out_h {
        let yi = y as isize;
        for x in 0..out_w {
            let xi = x as isize;
            let c = base.get_rgba_clamped(xi, yi);
            let n = base.get_rgba_clamped(xi, yi - 1);
            let s = base.get_rgba_clamped(xi, yi + 1);
            let w = base.get_rgba_clamped(xi - 1, yi);
            let e = base.get_rgba_clamped(xi + 1, yi);

            let gx = luma(e[0] - w[0], e[1] - w[1], e[2] - w[2]);
            let gy = luma(s[0] - n[0], s[1] - n[1], s[2] - n[2]);
            let edge = (gx * gx + gy * gy).sqrt().clamp(0.0, 1.0);

            // Soft line-thinning / detail boost stronger along crisp edges
            let boost = (0.15 + 0.35 * sharpness.clamp(0.0, 1.0)) * edge;
            let mut out = [0.0f32; 3];
            for ch in 0..3 {
                let avg = 0.25 * (n[ch] + s[ch] + w[ch] + e[ch]);
                let v = c[ch] + (c[ch] - avg) * boost;
                let mn = c[ch].min(n[ch]).min(s[ch]).min(w[ch]).min(e[ch]);
                let mx = c[ch].max(n[ch]).max(s[ch]).max(w[ch]).max(e[ch]);
                out[ch] = v.clamp(mn, mx);
            }
            refined.set_rgb_f32(x, y, out, 255);
        }
    }

    if sharpness > 0.2 {
        apply_cas(&refined, (sharpness - 0.1).clamp(0.0, 1.0))
    } else {
        refined
    }
}
