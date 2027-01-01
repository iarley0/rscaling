use crate::frame::RgbaFrame;

/// Clean-room xBR-inspired edge-directed pixel-art scaler (2x edge reconstruction + resample).
pub fn scale_xbr(src: &RgbaFrame, out_w: usize, out_h: usize) -> RgbaFrame {
    let doubled = xbr_2x(src);
    if out_w == doubled.width && out_h == doubled.height {
        return doubled;
    }
    crate::scalers::nearest::scale_bilinear(&doubled, out_w, out_h)
}

#[inline]
fn color_dist(a: [u8; 4], b: [u8; 4]) -> f32 {
    let dr = (a[0] as f32 - b[0] as f32).abs();
    let dg = (a[1] as f32 - b[1] as f32).abs();
    let db = (a[2] as f32 - b[2] as f32).abs();
    // Weighted YUV-like perceptual distance
    0.299 * dr + 0.587 * dg + 0.114 * db
}

fn xbr_2x(src: &RgbaFrame) -> RgbaFrame {
    let mut dst = RgbaFrame::new(src.width * 2, src.height * 2);
    let get = |x: isize, y: isize| -> [u8; 4] {
        let cx = x.clamp(0, src.width.saturating_sub(1) as isize) as usize;
        let cy = y.clamp(0, src.height.saturating_sub(1) as isize) as usize;
        src.get_rgba(cx, cy)
    };

    for y in 0..src.height {
        let yi = y as isize;
        for x in 0..src.width {
            let xi = x as isize;
            let e = get(xi, yi);
            let b = get(xi, yi - 1);
            let h = get(xi, yi + 1);
            let d = get(xi - 1, yi);
            let f = get(xi + 1, yi);

            let mut e0 = e;
            let mut e1 = e;
            let mut e2 = e;
            let mut e3 = e;

            let blend = |p: [u8; 4], q: [u8; 4]| -> [u8; 4] {
                [
                    ((p[0] as u16 + q[0] as u16) / 2) as u8,
                    ((p[1] as u16 + q[1] as u16) / 2) as u8,
                    ((p[2] as u16 + q[2] as u16) / 2) as u8,
                    255,
                ]
            };

            let thresh = 18.0;
            if color_dist(b, d) < thresh && color_dist(b, f) > thresh && color_dist(d, h) > thresh {
                e0 = blend(e, b);
            }
            if color_dist(b, f) < thresh && color_dist(b, d) > thresh && color_dist(f, h) > thresh {
                e1 = blend(e, f);
            }
            if color_dist(h, d) < thresh && color_dist(h, f) > thresh && color_dist(d, b) > thresh {
                e2 = blend(e, d);
            }
            if color_dist(h, f) < thresh && color_dist(h, d) > thresh && color_dist(f, b) > thresh {
                e3 = blend(e, h);
            }

            dst.set_rgba(x * 2, y * 2, e0);
            dst.set_rgba(x * 2 + 1, y * 2, e1);
            dst.set_rgba(x * 2, y * 2 + 1, e2);
            dst.set_rgba(x * 2 + 1, y * 2 + 1, e3);
        }
    }
    dst
}
