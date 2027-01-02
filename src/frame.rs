use std::fs;
use std::io::{self, Write};
use std::path::Path;

pub(crate) fn checked_rgba_byte_len(width: usize, height: usize) -> Option<usize> {
    width.checked_mul(height)?.checked_mul(4)
}

/// Packed RGBA8 image buffer used across all capture, scaling, and frame-generation stages.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RgbaFrame {
    pub width: usize,
    pub height: usize,
    /// Row-major tightly packed `[r, g, b, a]` bytes of length `width * height * 4`.
    pub data: Vec<u8>,
}

impl RgbaFrame {
    pub fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            data: vec![0; width.saturating_mul(height).saturating_mul(4)],
        }
    }

    pub fn from_raw(width: usize, height: usize, data: Vec<u8>) -> Result<Self, String> {
        let expected = checked_rgba_byte_len(width, height)
            .ok_or_else(|| "frame dimensions overflow".to_string())?;
        if data.len() != expected {
            return Err(format!(
                "invalid RGBA buffer length: got {}, expected {} for {}x{}",
                data.len(),
                expected,
                width,
                height
            ));
        }
        Ok(Self {
            width,
            height,
            data,
        })
    }

    #[inline]
    pub fn pixel_count(&self) -> usize {
        self.width * self.height
    }

    #[inline]
    pub fn get_rgba(&self, x: usize, y: usize) -> [u8; 4] {
        if self.width == 0 || self.height == 0 {
            return [0, 0, 0, 255];
        }
        let cx = x.min(self.width - 1);
        let cy = y.min(self.height - 1);
        let idx = (cy * self.width + cx) * 4;
        [
            self.data[idx],
            self.data[idx + 1],
            self.data[idx + 2],
            self.data[idx + 3],
        ]
    }

    #[inline]
    pub fn get_rgba_clamped(&self, x: isize, y: isize) -> [f32; 4] {
        let cx = x.clamp(0, self.width.saturating_sub(1) as isize) as usize;
        let cy = y.clamp(0, self.height.saturating_sub(1) as isize) as usize;
        let p = self.get_rgba(cx, cy);
        [
            p[0] as f32 / 255.0,
            p[1] as f32 / 255.0,
            p[2] as f32 / 255.0,
            p[3] as f32 / 255.0,
        ]
    }

    #[inline]
    pub fn set_rgba(&mut self, x: usize, y: usize, rgba: [u8; 4]) {
        if x >= self.width || y >= self.height {
            return;
        }
        let idx = (y * self.width + x) * 4;
        self.data[idx..idx + 4].copy_from_slice(&rgba);
    }

    #[inline]
    pub fn set_rgb_f32(&mut self, x: usize, y: usize, rgb: [f32; 3], a: u8) {
        if x >= self.width || y >= self.height {
            return;
        }
        let idx = (y * self.width + x) * 4;
        self.data[idx] = to_u8(rgb[0]);
        self.data[idx + 1] = to_u8(rgb[1]);
        self.data[idx + 2] = to_u8(rgb[2]);
        self.data[idx + 3] = a;
    }

    /// Bilinear sample at normalized-ish continuous pixel coordinates `(fx, fy)`.
    #[inline]
    pub fn sample_bilinear(&self, fx: f32, fy: f32) -> [f32; 3] {
        let max_x = self.width.saturating_sub(1) as f32;
        let max_y = self.height.saturating_sub(1) as f32;
        let x = fx.clamp(0.0, max_x);
        let y = fy.clamp(0.0, max_y);
        let x0 = x.floor() as isize;
        let y0 = y.floor() as isize;
        let tx = x - x0 as f32;
        let ty = y - y0 as f32;

        let p00 = self.get_rgba_clamped(x0, y0);
        let p10 = self.get_rgba_clamped(x0 + 1, y0);
        let p01 = self.get_rgba_clamped(x0, y0 + 1);
        let p11 = self.get_rgba_clamped(x0 + 1, y0 + 1);

        let mut out = [0.0f32; 3];
        for c in 0..3 {
            let top = p00[c] + (p10[c] - p00[c]) * tx;
            let bot = p01[c] + (p11[c] - p01[c]) * tx;
            out[c] = top + (bot - top) * ty;
        }
        out
    }

    #[inline]
    pub fn luma_at(&self, x: isize, y: isize) -> f32 {
        let c = self.get_rgba_clamped(x, y);
        luma(c[0], c[1], c[2])
    }

    /// Save as binary PPM (P6) for dependency-free inspection and tooling.
    pub fn save_ppm(&self, path: impl AsRef<Path>) -> io::Result<()> {
        let mut file = fs::File::create(path)?;
        write!(file, "P6\n{} {}\n255\n", self.width, self.height)?;
        let mut rgb = Vec::with_capacity(self.pixel_count() * 3);
        let (pixels, _) = self.data.as_chunks::<4>();
        for px in pixels {
            rgb.push(px[0]);
            rgb.push(px[1]);
            rgb.push(px[2]);
        }
        file.write_all(&rgb)
    }

    /// Load a binary PPM (P6) image from raw bytes into an opaque RGBA frame.
    pub fn from_ppm_bytes(bytes: &[u8]) -> Result<Self, String> {
        let mut idx = 0;

        let next_token = |data: &[u8], pos: &mut usize| -> Result<String, String> {
            while *pos < data.len() {
                let b = data[*pos];
                if b.is_ascii_whitespace() {
                    *pos += 1;
                } else if b == b'#' {
                    while *pos < data.len() && data[*pos] != b'\n' {
                        *pos += 1;
                    }
                } else {
                    break;
                }
            }
            let start = *pos;
            while *pos < data.len() && !data[*pos].is_ascii_whitespace() {
                *pos += 1;
            }
            if start == *pos {
                return Err("unexpected EOF in PPM header".to_string());
            }
            String::from_utf8(data[start..*pos].to_vec())
                .map_err(|_| "invalid UTF-8 in PPM header".to_string())
        };

        let magic = next_token(bytes, &mut idx)?;
        if magic != "P6" {
            return Err(format!("unsupported PPM magic '{magic}' (expected P6)"));
        }
        let width: usize = next_token(bytes, &mut idx)?
            .parse()
            .map_err(|_| "invalid PPM width".to_string())?;
        let height: usize = next_token(bytes, &mut idx)?
            .parse()
            .map_err(|_| "invalid PPM height".to_string())?;
        if width == 0 || height == 0 {
            return Err("invalid PPM dimensions (zero width or height)".to_string());
        }
        let maxval: usize = next_token(bytes, &mut idx)?
            .parse()
            .map_err(|_| "invalid PPM maxval".to_string())?;
        if maxval != 255 {
            return Err(format!("unsupported PPM maxval {maxval} (expected 255)"));
        }
        if idx < bytes.len() && bytes[idx].is_ascii_whitespace() {
            idx += 1;
        }
        let expected_rgb = width
            .checked_mul(height)
            .and_then(|px| px.checked_mul(3))
            .ok_or_else(|| "PPM dimensions overflow".to_string())?;
        if bytes.len() - idx < expected_rgb {
            return Err(format!(
                "truncated PPM payload: got {}, expected {}",
                bytes.len() - idx,
                expected_rgb
            ));
        }
        let mut frame = Self::new(width, height);
        let (triples, _) = bytes[idx..idx + expected_rgb].as_chunks::<3>();
        for (i, rgb) in triples.iter().enumerate() {
            let o = i * 4;
            frame.data[o] = rgb[0];
            frame.data[o + 1] = rgb[1];
            frame.data[o + 2] = rgb[2];
            frame.data[o + 3] = 255;
        }
        Ok(frame)
    }

    /// Load a binary PPM (P6) image into an opaque RGBA frame.
    pub fn load_ppm(path: impl AsRef<Path>) -> Result<Self, String> {
        let bytes = fs::read(path).map_err(|e| format!("failed to read PPM: {e}"))?;
        Self::from_ppm_bytes(&bytes)
    }

    /// Load any supported image format (PNG, JPEG, WebP, BMP, or PPM P6).
    pub fn load_image(path: impl AsRef<Path>) -> Result<Self, String> {
        let p = path.as_ref();
        if p.extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("ppm"))
        {
            return Self::load_ppm(p);
        }
        let img =
            image::open(p).map_err(|e| format!("failed to load image {}: {e}", p.display()))?;
        let rgba = img.to_rgba8();
        let (w, h) = rgba.dimensions();
        Self::from_raw(w as usize, h as usize, rgba.into_raw())
    }

    /// Save to any supported image format (PNG, JPEG, WebP, BMP, or PPM P6) inferred from extension.
    pub fn save_image(&self, path: impl AsRef<Path>) -> Result<(), String> {
        let p = path.as_ref();
        if p.extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("ppm"))
        {
            return self
                .save_ppm(p)
                .map_err(|e| format!("failed to save PPM {}: {e}", p.display()));
        }
        let img = image::ImageBuffer::<image::Rgba<u8>, &[u8]>::from_raw(
            self.width as u32,
            self.height as u32,
            &self.data,
        )
        .ok_or_else(|| "invalid RGBA dimensions for image save".to_string())?;
        img.save(p)
            .map_err(|e| format!("failed to save image {}: {e}", p.display()))
    }

    /// Compute RGB PSNR (dB) between two frames of equal dimensions.
    pub fn psnr(&self, other: &Self) -> Result<f64, String> {
        if self.width != other.width || self.height != other.height {
            return Err("frame dimensions do not match for PSNR".to_string());
        }
        let mut mse = 0.0f64;
        let channels = (self.pixel_count() * 3) as f64;
        let (a_px, _) = self.data.as_chunks::<4>();
        let (b_px, _) = other.data.as_chunks::<4>();
        for (a, b) in a_px.iter().zip(b_px.iter()) {
            for c in 0..3 {
                let d = a[c] as f64 - b[c] as f64;
                mse += d * d;
            }
        }
        mse /= channels;
        if mse == 0.0 {
            return Ok(f64::INFINITY);
        }
        Ok(10.0 * ((255.0 * 255.0) / mse).log10())
    }

    /// Deterministic synthetic scene with moving high-contrast geometry and a static HUD box.
    pub fn synthetic_scene(width: usize, height: usize, motion_px: i32) -> Self {
        let mut frame = Self::new(width, height);
        let sq_size = (width.min(height) / 5).max(8) as i32;
        let cx = (width as i32 / 3) + motion_px;
        let cy = height as i32 / 2;

        for y in 0..height {
            for x in 0..width {
                // Smooth diagonal background gradient + subtle checkerboard texture
                let u = x as f32 / width.max(1) as f32;
                let v = y as f32 / height.max(1) as f32;
                let checker = if ((x / 16) + (y / 16)) % 2 == 0 {
                    12u8
                } else {
                    0u8
                };
                let mut r = (24.0 + 70.0 * u) as u8;
                let mut g = (30.0 + 90.0 * v) as u8;
                let mut b = (60.0 + 110.0 * (1.0 - u)) as u8;
                r = r.saturating_add(checker);
                g = g.saturating_add(checker);
                b = b.saturating_add(checker);

                // Moving textured square (for optical flow / scaling edge tests)
                let dx = x as i32 - cx;
                let dy = y as i32 - cy;
                if dx.abs() <= sq_size / 2 && dy.abs() <= sq_size / 2 {
                    r = 240;
                    g = 180;
                    b = 50;
                    if (dx.abs() >= sq_size / 2 - 2) || (dy.abs() >= sq_size / 2 - 2) {
                        r = 255;
                        g = 255;
                        b = 255;
                    } else if (dx + dy).rem_euclid(12) < 3 {
                        r = 40;
                        g = 40;
                        b = 45;
                    }
                }

                // Static top-left HUD bar (tests LSFG UI detection mask)
                if (8..(width / 4).max(40)).contains(&x) && (8..28).contains(&y) {
                    r = 20;
                    g = 20;
                    b = 20;
                    if x == 8 || y == 8 || x == (width / 4).max(40) - 1 || y == 27 {
                        r = 80;
                        g = 220;
                        b = 140;
                    }
                }

                frame.set_rgba(x, y, [r, g, b, 255]);
            }
        }
        frame
    }
}

#[inline]
pub fn luma(r: f32, g: f32, b: f32) -> f32 {
    0.299 * r + 0.587 * g + 0.114 * b
}

#[inline]
pub fn to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

#[inline]
pub fn cubic_weight(x: f32) -> f32 {
    // Catmull-Rom cubic kernel (a = -0.5)
    let x = x.abs();
    if x < 1.0 {
        (1.5 * x - 2.5) * x * x + 1.0
    } else if x < 2.0 {
        ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0
    } else {
        0.0
    }
}
