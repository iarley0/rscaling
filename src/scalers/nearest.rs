use crate::frame::RgbaFrame;

pub fn scale_nearest(src: &RgbaFrame, out_w: usize, out_h: usize) -> RgbaFrame {
    let mut dst = RgbaFrame::new(out_w, out_h);
    let sx_ratio = src.width as f32 / out_w as f32;
    let sy_ratio = src.height as f32 / out_h as f32;
    for y in 0..out_h {
        let sy = ((y as f32 + 0.5) * sy_ratio).floor() as usize;
        let sy = sy.min(src.height.saturating_sub(1));
        for x in 0..out_w {
            let sx = ((x as f32 + 0.5) * sx_ratio).floor() as usize;
            let sx = sx.min(src.width.saturating_sub(1));
            dst.set_rgba(x, y, src.get_rgba(sx, sy));
        }
    }
    dst
}

pub fn scale_bilinear(src: &RgbaFrame, out_w: usize, out_h: usize) -> RgbaFrame {
    let mut dst = RgbaFrame::new(out_w, out_h);
    let sx_ratio = src.width as f32 / out_w as f32;
    let sy_ratio = src.height as f32 / out_h as f32;
    for y in 0..out_h {
        let fy = (y as f32 + 0.5) * sy_ratio - 0.5;
        for x in 0..out_w {
            let fx = (x as f32 + 0.5) * sx_ratio - 0.5;
            let rgb = src.sample_bilinear(fx, fy);
            dst.set_rgb_f32(x, y, rgb, 255);
        }
    }
    dst
}

/// Sharp-bilinear preserves crisp pixel blocks while avoiding uneven integer scaling shimmer.
pub fn scale_sharp_bilinear(src: &RgbaFrame, out_w: usize, out_h: usize) -> RgbaFrame {
    let mut dst = RgbaFrame::new(out_w, out_h);
    let scale_x = (out_w as f32 / src.width.max(1) as f32).max(1.0);
    let scale_y = (out_h as f32 / src.height.max(1) as f32).max(1.0);
    let inv_scale_x = src.width as f32 / out_w as f32;
    let inv_scale_y = src.height as f32 / out_h as f32;

    let prescale_x = scale_x.floor().max(1.0);
    let prescale_y = scale_y.floor().max(1.0);
    let sharpness_x = scale_x / prescale_x;
    let sharpness_y = scale_y / prescale_y;

    for y in 0..out_h {
        let sy = (y as f32 + 0.5) * inv_scale_y;
        let iy = sy.floor();
        let fy = ((sy - iy) - 0.5) * sharpness_y + 0.5;
        let sample_y = iy + fy.clamp(0.0, 1.0) - 0.5;
        for x in 0..out_w {
            let sx = (x as f32 + 0.5) * inv_scale_x;
            let ix = sx.floor();
            let fx = ((sx - ix) - 0.5) * sharpness_x + 0.5;
            let sample_x = ix + fx.clamp(0.0, 1.0) - 0.5;
            let rgb = src.sample_bilinear(sample_x, sample_y);
            dst.set_rgb_f32(x, y, rgb, 255);
        }
    }
    dst
}
