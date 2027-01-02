pub mod anime4k;
pub mod bicubic_cas;
pub mod fsr;
pub mod ls1;
pub mod nearest;
pub mod nis;
pub mod sgsr;
pub mod xbr;

use crate::frame::RgbaFrame;
use crate::settings::{Anime4kTier, ScalingType};

/// Parameters passed to a scaling pass.
#[derive(Clone, Copy, Debug)]
pub struct ScaleParams {
    pub out_width: usize,
    pub out_height: usize,
    /// Normalized sharpness in `[0.0, 1.0]`.
    pub sharpness: f32,
    /// Performance mode (e.g. `LS1_P` vs `LS1`).
    pub performance: bool,
    /// Anime4K tier (`S`, `M`, `L`, `VL`, `UL`).
    pub anime4k_tier: Anime4kTier,
}

impl ScaleParams {
    pub fn from_factor(src: &RgbaFrame, factor: f32, sharpness: f32) -> Self {
        let f = factor.max(0.1);
        Self {
            out_width: ((src.width as f32 * f).round() as usize).max(1),
            out_height: ((src.height as f32 * f).round() as usize).max(1),
            sharpness: sharpness.clamp(0.0, 1.0),
            performance: false,
            anime4k_tier: Anime4kTier::Medium,
        }
    }
}

/// Dispatch a frame to the selected scaling algorithm (mirroring `FUN_1800109b0`).
pub fn scale_frame(src: &RgbaFrame, algo: ScalingType, params: &ScaleParams) -> RgbaFrame {
    let w = params.out_width.max(1);
    let h = params.out_height.max(1);
    match algo {
        ScalingType::Off => src.clone(),
        ScalingType::NearestNeighbor => nearest::scale_nearest(src, w, h),
        ScalingType::Bilinear => nearest::scale_bilinear(src, w, h),
        ScalingType::SharpBilinear => nearest::scale_sharp_bilinear(src, w, h),
        ScalingType::BicubicCas => bicubic_cas::scale_bicubic_cas(src, w, h, params.sharpness),
        ScalingType::Fsr => fsr::scale_fsr(src, w, h, params.sharpness),
        ScalingType::Nis => nis::scale_nis(src, w, h, params.sharpness),
        ScalingType::Sgsr => sgsr::scale_sgsr(src, w, h, params.sharpness),
        ScalingType::Ls1 => ls1::scale_ls1_with_mode(
            src,
            w,
            h,
            params.sharpness,
            if params.performance {
                ls1::Ls1Mode::Performance
            } else {
                ls1::Ls1Mode::Standard
            },
        ),
        ScalingType::Anime4k => {
            anime4k::scale_anime4k(src, w, h, params.sharpness, params.anime4k_tier)
        }
        ScalingType::Xbr => xbr::scale_xbr(src, w, h),
    }
}

/// Apply optional crop margins before scaling.
pub fn crop_frame(src: &RgbaFrame, top: i32, bottom: i32, left: i32, right: i32) -> RgbaFrame {
    let t = top.max(0) as usize;
    let b = bottom.max(0) as usize;
    let l = left.max(0) as usize;
    let r = right.max(0) as usize;
    if t == 0 && b == 0 && l == 0 && r == 0 {
        return src.clone();
    }
    let w = src.width.saturating_sub(l + r).max(1);
    let h = src.height.saturating_sub(t + b).max(1);
    let mut dst = RgbaFrame::new(w, h);
    for y in 0..h {
        let sy = (y + t).min(src.height.saturating_sub(1));
        for x in 0..w {
            let sx = (x + l).min(src.width.saturating_sub(1));
            dst.set_rgba(x, y, src.get_rgba(sx, sy));
        }
    }
    dst
}
