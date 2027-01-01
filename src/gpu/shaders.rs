//! Clean-room WGSL compute shaders for GPU-accelerated multi-pass scaling
//! and 4-level pyramid LSFG frame generation with temporal UI mask.

/// Unified spatial scaling compute shader supporting all algorithms discovered in `FUN_1800109b0`.
///
/// Mode IDs (`params.algo`):
/// 0 = Off/Copy, 1 = LS1 (pass 1), 2 = FSR EASU (pass 1), 3 = NIS, 4 = SGSR,
/// 5 = Bicubic+CAS, 6 = Anime4K (upscale base), 7 = Nearest, 8 = xBR,
/// 9 = Sharp Bilinear, 10 = Bilinear.
pub const SCALE_CS_WGSL: &str = r#"
struct ScaleParams {
    in_w: u32,
    in_h: u32,
    out_w: u32,
    out_h: u32,
    algo: u32,
    performance: u32,
    sharpness: f32,
    out_stride: u32,
};

@group(0) @binding(0) var<uniform> params: ScaleParams;
@group(0) @binding(1) var<storage, read> src_buf: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst_buf: array<u32>;

fn unpack_rgba(p: u32) -> vec4<f32> {
    return vec4<f32>(
        f32(p & 0xFFu) / 255.0,
        f32((p >> 8u) & 0xFFu) / 255.0,
        f32((p >> 16u) & 0xFFu) / 255.0,
        f32((p >> 24u) & 0xFFu) / 255.0,
    );
}

fn pack_rgba(c: vec4<f32>) -> u32 {
    let r = u32(clamp(c.r, 0.0, 1.0) * 255.0 + 0.5);
    let g = u32(clamp(c.g, 0.0, 1.0) * 255.0 + 0.5);
    let b = u32(clamp(c.b, 0.0, 1.0) * 255.0 + 0.5);
    let a = u32(clamp(c.a, 0.0, 1.0) * 255.0 + 0.5);
    return r | (g << 8u) | (b << 16u) | (a << 24u);
}

fn load_clamped(x: i32, y: i32) -> vec3<f32> {
    let cx = u32(clamp(x, 0, i32(params.in_w) - 1));
    let cy = u32(clamp(y, 0, i32(params.in_h) - 1));
    return unpack_rgba(src_buf[cy * params.in_w + cx]).rgb;
}

fn luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.299, 0.587, 0.114));
}

fn sample_bilinear(fx: f32, fy: f32) -> vec3<f32> {
    let x = clamp(fx, 0.0, f32(params.in_w - 1u));
    let y = clamp(fy, 0.0, f32(params.in_h - 1u));
    let x0 = i32(floor(x));
    let y0 = i32(floor(y));
    let tx = x - f32(x0);
    let ty = y - f32(y0);
    return mix(
        mix(load_clamped(x0, y0), load_clamped(x0 + 1, y0), tx),
        mix(load_clamped(x0, y0 + 1), load_clamped(x0 + 1, y0 + 1), tx),
        ty
    );
}

fn cubic_w(x_in: f32) -> f32 {
    let x = abs(x_in);
    if (x < 1.0) {
        return (1.5 * x - 2.5) * x * x + 1.0;
    } else if (x < 2.0) {
        return ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0;
    }
    return 0.0;
}

fn sample_bicubic(fx: f32, fy: f32) -> vec3<f32> {
    let x0 = i32(floor(fx));
    let y0 = i32(floor(fy));
    var acc = vec3<f32>(0.0);
    var wsum = 0.0;
    for (var j: i32 = -1; j <= 2; j = j + 1) {
        let wy = cubic_w(fy - f32(y0 + j));
        for (var i: i32 = -1; i <= 2; i = i + 1) {
            let wx = cubic_w(fx - f32(x0 + i));
            let w = wx * wy;
            acc = acc + load_clamped(x0 + i, y0 + j) * w;
            wsum = wsum + w;
        }
    }
    return acc / max(wsum, 1e-5);
}

fn sample_cas(fx: f32, fy: f32, sharp: f32) -> vec3<f32> {
    let c = sample_bicubic(fx, fy);
    let n = sample_bilinear(fx, fy - 0.75);
    let s = sample_bilinear(fx, fy + 0.75);
    let w = sample_bilinear(fx - 0.75, fy);
    let e = sample_bilinear(fx + 0.75, fy);
    let mn = min(c, min(min(n, s), min(w, e)));
    let mx = max(c, max(max(n, s), max(w, e)));
    let amp = sqrt(clamp(min(mn, 1.0 - mx) / max(mx, vec3<f32>(1e-5)), vec3<f32>(0.0), vec3<f32>(1.0)));
    let peak = -1.0 / (8.0 - 3.0 * clamp(sharp, 0.0, 1.0));
    let wt = amp * peak;
    return ((n + s + w + e) * wt + c) / (vec3<f32>(1.0) + 4.0 * wt);
}

fn sample_easu(fx: f32, fy: f32) -> vec3<f32> {
    let x0 = i32(floor(fx));
    let y0 = i32(floor(fy));
    let lb = luma(load_clamped(x0, y0));
    let lc = luma(load_clamped(x0 + 1, y0));
    let lg = luma(load_clamped(x0, y0 + 1));
    let lh = luma(load_clamped(x0 + 1, y0 + 1));
    let g = vec2<f32>((lc - lb) + (lh - lg), (lg - lb) + (lh - lc));
    let glen = length(g);
    let dir = select(vec2<f32>(1.0, 0.0), g / glen, glen > 1e-4);
    let edge = vec2<f32>(-dir.y, dir.x);
    let aniso = min(glen, 1.0);
    let s_along = 1.0 + 0.85 * aniso;
    let s_across = 1.0 - 0.25 * aniso;

    var acc = vec3<f32>(0.0);
    var wsum = 0.0;
    var mn = vec3<f32>(1.0);
    var mx = vec3<f32>(0.0);
    for (var j: i32 = -1; j <= 2; j = j + 1) {
        for (var i: i32 = -1; i <= 2; i = i + 1) {
            let p = vec2<f32>(f32(x0 + i) - fx, f32(y0 + j) - fy);
            let a = dot(p, edge) / s_along;
            let b = dot(p, dir) / s_across;
            let d2 = a * a + b * b;
            let t = max(1.0 - d2 * 0.25, 0.0);
            let w = max(1.0 - d2 * 0.5, 0.0) * t * t;
            let col = load_clamped(x0 + i, y0 + j);
            acc = acc + col * w;
            wsum = wsum + w;
            if (i >= 0 && i <= 1 && j >= 0 && j <= 1) {
                mn = min(mn, col);
                mx = max(mx, col);
            }
        }
    }
    return clamp(acc / max(wsum, 1e-5), mn, mx);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.out_w || gid.y >= params.out_h) {
        return;
    }

    let rx = f32(params.in_w) / f32(params.out_w);
    let ry = f32(params.in_h) / f32(params.out_h);
    let fx = (f32(gid.x) + 0.5) * rx - 0.5;
    let fy = (f32(gid.y) + 0.5) * ry - 0.5;

    var color = vec3<f32>(0.0);
    if (params.algo == 7u || params.algo == 0u) {
        color = load_clamped(i32(floor((f32(gid.x) + 0.5) * rx)), i32(floor((f32(gid.y) + 0.5) * ry)));
    } else if (params.algo == 10u || params.algo == 6u) {
        color = sample_bilinear(fx, fy);
    } else if (params.algo == 9u) {
        let sx = (f32(gid.x) + 0.5) * rx;
        let sy = (f32(gid.y) + 0.5) * ry;
        let ix = floor(sx);
        let iy = floor(sy);
        let scx = max(f32(params.out_w) / f32(params.in_w), 1.0);
        let scy = max(f32(params.out_h) / f32(params.in_h), 1.0);
        let reg_x = 0.5 - 0.5 / scx;
        let reg_y = 0.5 - 0.5 / scy;
        let dx = (sx - ix) - 0.5;
        let dy = (sy - iy) - 0.5;
        let u = ix + ((dx - clamp(dx, -reg_x, reg_x)) * scx + 0.5) - 0.5;
        let v = iy + ((dy - clamp(dy, -reg_y, reg_y)) * scy + 0.5) - 0.5;
        color = sample_bilinear(u, v);
    } else if (params.algo == 4u) {
        let x0 = i32(floor(fx));
        let y0 = i32(floor(fy));
        let tx = fx - f32(x0);
        let ty = fy - f32(y0);
        let c00 = load_clamped(x0, y0);
        let c10 = load_clamped(x0 + 1, y0);
        let c01 = load_clamped(x0, y0 + 1);
        let c11 = load_clamped(x0 + 1, y0 + 1);
        let l00 = luma(c00); let l10 = luma(c10); let l01 = luma(c01); let l11 = luma(c11);
        let contrast = clamp(max(max(l00, l10), max(l01, l11)) - min(min(l00, l10), min(l01, l11)), 0.0, 1.0);
        let es = 1.0 + params.sharpness * 1.5;
        let wx = clamp(0.5 + (tx - 0.5) * (1.0 + contrast * es), 0.0, 1.0);
        let wy = clamp(0.5 + (ty - 0.5) * (1.0 + contrast * es), 0.0, 1.0);
        color = mix(mix(c00, c10, wx), mix(c01, c11, wx), wy);
    } else if (params.algo == 5u) {
        color = sample_cas(fx, fy, params.sharpness);
    } else if (params.algo == 2u) {
        // FSR Pass 1: EASU (followed by dedicated RCAS pass)
        color = sample_easu(fx, fy);
    } else if (params.algo == 3u) {
        let base = sample_bicubic(fx, fy);
        let x0 = i32(floor(fx));
        let y0 = i32(floor(fy));
        let gx = luma(load_clamped(x0 + 1, y0)) - luma(load_clamped(x0 - 1, y0));
        let gy = luma(load_clamped(x0, y0 + 1)) - luma(load_clamped(x0, y0 - 1));
        let g = vec2<f32>(gx, gy);
        let mag = length(g);
        let n = select(vec2<f32>(1.0, 0.0), g / mag, mag > 1e-3);
        let pos = sample_bilinear(fx + n.x * 0.75, fy + n.y * 0.75);
        let neg = sample_bilinear(fx - n.x * 0.75, fy - n.y * 0.75);
        color = base + (base - 0.5 * (pos + neg)) * (params.sharpness * (0.25 + 0.75 * min(mag, 1.0)));
    } else if (params.algo == 1u) {
        // LS1 Pass 1 (followed by RCAS refinement when not in LS1_P mode)
        color = sample_easu(fx, fy);
    } else {
        let sx = i32(floor((f32(gid.x) + 0.5) * rx));
        let sy = i32(floor((f32(gid.y) + 0.5) * ry));
        let e = load_clamped(sx, sy);
        let b = load_clamped(sx, sy - 1);
        let h = load_clamped(sx, sy + 1);
        let d = load_clamped(sx - 1, sy);
        let f = load_clamped(sx + 1, sy);
        let sub_x = fract((f32(gid.x) + 0.5) * rx) >= 0.5;
        let sub_y = fract((f32(gid.y) + 0.5) * ry) >= 0.5;
        let thresh = 0.07;
        color = e;
        if (!sub_x && !sub_y && abs(luma(b) - luma(d)) < thresh && abs(luma(b) - luma(f)) > thresh) {
            color = 0.5 * (e + b);
        } else if (sub_x && !sub_y && abs(luma(b) - luma(f)) < thresh && abs(luma(b) - luma(d)) > thresh) {
            color = 0.5 * (e + f);
        } else if (!sub_x && sub_y && abs(luma(h) - luma(d)) < thresh && abs(luma(h) - luma(f)) > thresh) {
            color = 0.5 * (e + d);
        } else if (sub_x && sub_y && abs(luma(h) - luma(f)) < thresh && abs(luma(h) - luma(d)) > thresh) {
            color = 0.5 * (e + h);
        }
    }

    let dst_stride = select(params.out_w, params.out_stride, params.out_stride > 0u);
    dst_buf[gid.y * dst_stride + gid.x] = pack_rgba(vec4<f32>(color, 1.0));
}
"#;

/// Dedicated RCAS (Robust Contrast Adaptive Sharpening) pass for FSR and LS1 multi-pass pipelines.
pub const FSR_RCAS_CS_WGSL: &str = r#"
struct PostParams {
    w: u32,
    h: u32,
    sharpness: f32,
    strength: f32,
    src_stride: u32,
    dst_stride: u32,
    _p0: u32,
    _p1: u32,
};

@group(0) @binding(0) var<uniform> params: PostParams;
@group(0) @binding(1) var<storage, read> src_buf: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst_buf: array<u32>;

fn unpack_rgb(p: u32) -> vec3<f32> {
    return vec3<f32>(
        f32(p & 0xFFu) / 255.0,
        f32((p >> 8u) & 0xFFu) / 255.0,
        f32((p >> 16u) & 0xFFu) / 255.0,
    );
}

fn pack_rgba(c: vec3<f32>) -> u32 {
    let r = u32(clamp(c.r, 0.0, 1.0) * 255.0 + 0.5);
    let g = u32(clamp(c.g, 0.0, 1.0) * 255.0 + 0.5);
    let b = u32(clamp(c.b, 0.0, 1.0) * 255.0 + 0.5);
    return r | (g << 8u) | (b << 16u) | 0xFF000000u;
}

fn load_rgb(x: i32, y: i32) -> vec3<f32> {
    let cx = u32(clamp(x, 0, i32(params.w) - 1));
    let cy = u32(clamp(y, 0, i32(params.h) - 1));
    let stride = select(params.w, params.src_stride, params.src_stride > 0u);
    return unpack_rgb(src_buf[cy * stride + cx]);
}

fn luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.299, 0.587, 0.114));
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.w || gid.y >= params.h) {
        return;
    }
    let xi = i32(gid.x);
    let yi = i32(gid.y);
    let e = load_rgb(xi, yi);
    let b = load_rgb(xi, yi - 1);
    let h = load_rgb(xi, yi + 1);
    let d = load_rgb(xi - 1, yi);
    let f = load_rgb(xi + 1, yi);

    let mn_l = min(luma(e), min(min(luma(b), luma(h)), min(luma(d), luma(f))));
    let mx_l = max(luma(e), max(max(luma(b), luma(h)), max(luma(d), luma(f))));
    let headroom = max(min(mn_l, 1.0 - mx_l), 0.0);
    // Cap strictly below 0.25 (AMD FidelityFX RCAS limit = 0.1875) so 1 + 4*lobe >= 0.20 always.
    let lobe_max = clamp(0.1875 * clamp(params.sharpness, 0.0, 1.0) * params.strength, 0.0, 0.20);
    let lobe = -clamp(headroom / (mx_l + 1e-4), 0.0, lobe_max);
    let out = ((b + d + f + h) * lobe + e) / (1.0 + 4.0 * lobe);
    let dst_stride = select(params.w, params.dst_stride, params.dst_stride > 0u);
    dst_buf[gid.y * dst_stride + gid.x] = pack_rgba(out);
}
"#;

/// Multi-pass Anime4K gradient push-pull line enhancer shader (dispatched 1..=5 times for S/M/L/VL/UL).
pub const ANIME4K_PASS_CS_WGSL: &str = r#"
struct PostParams {
    w: u32,
    h: u32,
    sharpness: f32,
    strength: f32,
    src_stride: u32,
    dst_stride: u32,
    _p0: u32,
    _p1: u32,
};

@group(0) @binding(0) var<uniform> params: PostParams;
@group(0) @binding(1) var<storage, read> src_buf: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst_buf: array<u32>;

fn unpack_rgb(p: u32) -> vec3<f32> {
    return vec3<f32>(
        f32(p & 0xFFu) / 255.0,
        f32((p >> 8u) & 0xFFu) / 255.0,
        f32((p >> 16u) & 0xFFu) / 255.0,
    );
}

fn pack_rgba(c: vec3<f32>) -> u32 {
    let r = u32(clamp(c.r, 0.0, 1.0) * 255.0 + 0.5);
    let g = u32(clamp(c.g, 0.0, 1.0) * 255.0 + 0.5);
    let b = u32(clamp(c.b, 0.0, 1.0) * 255.0 + 0.5);
    return r | (g << 8u) | (b << 16u) | 0xFF000000u;
}

fn load_rgb(x: i32, y: i32) -> vec3<f32> {
    let cx = u32(clamp(x, 0, i32(params.w) - 1));
    let cy = u32(clamp(y, 0, i32(params.h) - 1));
    let stride = select(params.w, params.src_stride, params.src_stride > 0u);
    return unpack_rgb(src_buf[cy * stride + cx]);
}

fn grad_at(x: i32, y: i32) -> f32 {
    let l = dot(load_rgb(x - 1, y), vec3<f32>(0.299, 0.587, 0.114));
    let r = dot(load_rgb(x + 1, y), vec3<f32>(0.299, 0.587, 0.114));
    let u = dot(load_rgb(x, y - 1), vec3<f32>(0.299, 0.587, 0.114));
    let d = dot(load_rgb(x, y + 1), vec3<f32>(0.299, 0.587, 0.114));
    return length(vec2<f32>(r - l, d - u));
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.w || gid.y >= params.h) {
        return;
    }
    let xi = i32(gid.x);
    let yi = i32(gid.y);
    let center = load_rgb(xi, yi);
    let g0 = grad_at(xi, yi);
    var best = center;
    var best_g = g0;
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            if (dx == 0 && dy == 0) { continue; }
            let ng = grad_at(xi + dx, yi + dy);
            if (ng > best_g) {
                best_g = ng;
                best = load_rgb(xi + dx, yi + dy);
            }
        }
    }
    let blend = clamp((0.25 + 0.55 * params.sharpness) * max(best_g - g0, 0.0) * params.strength, 0.0, 0.65);
    let dst_stride = select(params.w, params.dst_stride, params.dst_stride > 0u);
    dst_buf[gid.y * dst_stride + gid.x] = pack_rgba(mix(center, best, blend));
}
"#;

/// GPU luma extraction + 2x pyramid downsample shader (4-level pyramid `OutputMip0..3`).
pub const LSFG_LUMA_PYRAMID_WGSL: &str = r#"
struct PyrParams {
    in_w: u32,
    in_h: u32,
    out_w: u32,
    out_h: u32,
    from_rgba: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
};

@group(0) @binding(0) var<uniform> params: PyrParams;
@group(0) @binding(1) var<storage, read> src_rgba: array<u32>;
@group(0) @binding(2) var<storage, read> src_luma: array<f32>;
@group(0) @binding(3) var<storage, read_write> dst_luma: array<f32>;

fn luma_from_rgba(p: u32) -> f32 {
    return 0.299 * f32(p & 0xFFu) + 0.587 * f32((p >> 8u) & 0xFFu) + 0.114 * f32((p >> 16u) & 0xFFu);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.out_w || gid.y >= params.out_h) {
        return;
    }
    if (params.from_rgba != 0u) {
        let sx = min(gid.x, params.in_w - 1u);
        let sy = min(gid.y, params.in_h - 1u);
        dst_luma[gid.y * params.out_w + gid.x] = luma_from_rgba(src_rgba[sy * params.in_w + sx]);
    } else {
        let x0 = min(gid.x * 2u, params.in_w - 1u);
        let y0 = min(gid.y * 2u, params.in_h - 1u);
        let x1 = min(x0 + 1u, params.in_w - 1u);
        let y1 = min(y0 + 1u, params.in_h - 1u);
        dst_luma[gid.y * params.out_w + gid.x] = 0.25 * (
            src_luma[y0 * params.in_w + x0] +
            src_luma[y0 * params.in_w + x1] +
            src_luma[y1 * params.in_w + x0] +
            src_luma[y1 * params.in_w + x1]
        );
    }
}
"#;

/// Temporal UI detection mask EMA update shader (mirrors `InputUiMask` / `OutputMask`).
pub const LSFG_UI_MASK_WGSL: &str = r#"
struct MaskParams {
    w: u32,
    h: u32,
    alpha: f32,
    diff_thresh: f32,
};

@group(0) @binding(0) var<uniform> params: MaskParams;
@group(0) @binding(1) var<storage, read> prev_buf: array<u32>;
@group(0) @binding(2) var<storage, read> curr_buf: array<u32>;
@group(0) @binding(3) var<storage, read_write> ui_mask: array<f32>;

fn unpack_rgb(p: u32) -> vec3<f32> {
    return vec3<f32>(
        f32(p & 0xFFu) / 255.0,
        f32((p >> 8u) & 0xFFu) / 255.0,
        f32((p >> 16u) & 0xFFu) / 255.0,
    );
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.w || gid.y >= params.h) {
        return;
    }
    let idx = gid.y * params.w + gid.x;
    let p = unpack_rgb(prev_buf[idx]);
    let c = unpack_rgb(curr_buf[idx]);
    let d = (abs(p.r - c.r) + abs(p.g - c.g) + abs(p.b - c.b)) / 3.0;
    let is_static = select(0.0, 1.0, d < params.diff_thresh);
    ui_mask[idx] = ui_mask[idx] * (1.0 - params.alpha) + is_static * params.alpha;
}
"#;

/// Full GPU coarse-to-fine block-matching optical flow shader (supports 4-level pyramid seeding).
pub const LSFG_OPTICAL_FLOW_WGSL: &str = r#"
struct FlowParams {
    w: u32,
    h: u32,
    grid_w: u32,
    grid_h: u32,
    coarse_w: u32,
    coarse_h: u32,
    block_size: u32,
    radius: i32,
    use_coarse: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
};

@group(0) @binding(0) var<uniform> params: FlowParams;
@group(0) @binding(1) var<storage, read> prev_luma: array<f32>;
@group(0) @binding(2) var<storage, read> curr_luma: array<f32>;
@group(0) @binding(3) var<storage, read> coarse_flow: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> out_flow: array<vec2<f32>>;

fn block_sad(x0: u32, y0: u32, x1: u32, y1: u32, dx: i32, dy: i32, step: u32) -> f32 {
    var sad = 0.0;
    var count = 0.0;
    let max_x = i32(params.w) - 1;
    let max_y = i32(params.h) - 1;
    for (var y = y0; y < y1; y = y + step) {
        let cy = u32(clamp(i32(y) + dy, 0, max_y));
        for (var x = x0; x < x1; x = x + step) {
            let cx = u32(clamp(i32(x) + dx, 0, max_x));
            sad = sad + abs(prev_luma[y * params.w + x] - curr_luma[cy * params.w + cx]);
            count = count + 1.0;
        }
    }
    return select(1e9, sad / count, count > 0.0);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.grid_w || gid.y >= params.grid_h) {
        return;
    }

    var seed_x: i32 = 0;
    var seed_y: i32 = 0;
    if (params.use_coarse != 0u) {
        let cgx = min((gid.x * params.coarse_w) / params.grid_w, params.coarse_w - 1u);
        let cgy = min((gid.y * params.coarse_h) / params.grid_h, params.coarse_h - 1u);
        let mv = coarse_flow[cgy * params.coarse_w + cgx];
        seed_x = i32(round(mv.x * 2.0));
        seed_y = i32(round(mv.y * 2.0));
    }

    let x0 = gid.x * params.block_size;
    let y0 = gid.y * params.block_size;
    let x1 = min(x0 + params.block_size, params.w);
    let y1 = min(y0 + params.block_size, params.h);
    let step = select(1u, 2u, params.block_size >= 16u);

    var best_dx = seed_x;
    var best_dy = seed_y;
    var best_sad = 1e9;
    let r = params.radius;

    for (var dy = -r; dy <= r; dy = dy + 1) {
        for (var dx = -r; dx <= r; dx = dx + 1) {
            let s = block_sad(x0, y0, x1, y1, seed_x + dx, seed_y + dy, step);
            if (s < best_sad) {
                best_sad = s;
                best_dx = seed_x + dx;
                best_dy = seed_y + dy;
            }
        }
    }

    // Sub-pixel parabolic refinement around the integer SAD minimum (smooth sub-pixel flow)
    let sx_l = block_sad(x0, y0, x1, y1, best_dx - 1, best_dy, step);
    let sx_r = block_sad(x0, y0, x1, y1, best_dx + 1, best_dy, step);
    let sy_u = block_sad(x0, y0, x1, y1, best_dx, best_dy - 1, step);
    let sy_d = block_sad(x0, y0, x1, y1, best_dx, best_dy + 1, step);
    let denom_x = (sx_l - 2.0 * best_sad + sx_r);
    let denom_y = (sy_u - 2.0 * best_sad + sy_d);
    let sub_x = select(0.0, clamp(0.5 * (sx_l - sx_r) / max(denom_x, 1e-3), -0.5, 0.5), denom_x > 1e-3);
    let sub_y = select(0.0, clamp(0.5 * (sy_u - sy_d) / max(denom_y, 1e-3), -0.5, 0.5), denom_y > 1e-3);

    out_flow[gid.y * params.grid_w + gid.x] = vec2<f32>(f32(best_dx) + sub_x, f32(best_dy) + sub_y);
}
"#;

/// GPU bidirectional motion-compensated frame synthesis with temporal UI mask and disocclusion blending.
pub const LSFG_SYNTH_WGSL: &str = r#"
struct LsfgParams {
    w: u32,
    h: u32,
    grid_w: u32,
    grid_h: u32,
    block_size: u32,
    t: f32,
    ui_threshold: f32,
    use_ui_mask_buf: u32,
};

@group(0) @binding(0) var<uniform> params: LsfgParams;
@group(0) @binding(1) var<storage, read> prev_buf: array<u32>;
@group(0) @binding(2) var<storage, read> curr_buf: array<u32>;
@group(0) @binding(3) var<storage, read> flow_buf: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read> ui_mask_buf: array<f32>;
@group(0) @binding(5) var<storage, read_write> out_buf: array<u32>;

fn unpack_rgb(p: u32) -> vec3<f32> {
    return vec3<f32>(
        f32(p & 0xFFu) / 255.0,
        f32((p >> 8u) & 0xFFu) / 255.0,
        f32((p >> 16u) & 0xFFu) / 255.0,
    );
}

fn pack_rgba(c: vec3<f32>) -> u32 {
    let r = u32(clamp(c.r, 0.0, 1.0) * 255.0 + 0.5);
    let g = u32(clamp(c.g, 0.0, 1.0) * 255.0 + 0.5);
    let b = u32(clamp(c.b, 0.0, 1.0) * 255.0 + 0.5);
    return r | (g << 8u) | (b << 16u) | 0xFF000000u;
}

fn sample_buf(buf_is_curr: bool, fx: f32, fy: f32) -> vec3<f32> {
    let x = clamp(fx, 0.0, f32(params.w - 1u));
    let y = clamp(fy, 0.0, f32(params.h - 1u));
    let x0 = u32(floor(x));
    let y0 = u32(floor(y));
    let x1 = min(x0 + 1u, params.w - 1u);
    let y1 = min(y0 + 1u, params.h - 1u);
    let tx = x - f32(x0);
    let ty = y - f32(y0);
    var p00: vec3<f32>; var p10: vec3<f32>; var p01: vec3<f32>; var p11: vec3<f32>;
    if (buf_is_curr) {
        p00 = unpack_rgb(curr_buf[y0 * params.w + x0]);
        p10 = unpack_rgb(curr_buf[y0 * params.w + x1]);
        p01 = unpack_rgb(curr_buf[y1 * params.w + x0]);
        p11 = unpack_rgb(curr_buf[y1 * params.w + x1]);
    } else {
        p00 = unpack_rgb(prev_buf[y0 * params.w + x0]);
        p10 = unpack_rgb(prev_buf[y0 * params.w + x1]);
        p01 = unpack_rgb(prev_buf[y1 * params.w + x0]);
        p11 = unpack_rgb(prev_buf[y1 * params.w + x1]);
    }
    return mix(mix(p00, p10, tx), mix(p01, p11, tx), ty);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.w || gid.y >= params.h) {
        return;
    }
    let idx = gid.y * params.w + gid.x;
    let prev_c = unpack_rgb(prev_buf[idx]);
    let curr_c = unpack_rgb(curr_buf[idx]);

    if (params.use_ui_mask_buf != 0u) {
        if (ui_mask_buf[idx] >= params.ui_threshold) {
            out_buf[idx] = pack_rgba(curr_c);
            return;
        }
    } else {
        let diff = abs(prev_c.r - curr_c.r) + abs(prev_c.g - curr_c.g) + abs(prev_c.b - curr_c.b);
        if (diff < params.ui_threshold * 0.04) {
            out_buf[idx] = pack_rgba(curr_c);
            return;
        }
    }

    let gx = min(gid.x / params.block_size, params.grid_w - 1u);
    let gy = min(gid.y / params.block_size, params.grid_h - 1u);
    let mv = flow_buf[gy * params.grid_w + gx];
    let fx = f32(gid.x);
    let fy = f32(gid.y);
    let t = params.t;
    let inv_t = 1.0 - t;
    let p_prev = sample_buf(false, fx - mv.x * t, fy - mv.y * t);
    let p_curr = sample_buf(true, fx + mv.x * inv_t, fy + mv.y * inv_t);

    // Disocclusion / warp inconsistency fallback to temporal blend
    let consistency = length(p_prev - p_curr);
    let warped = mix(p_prev, p_curr, t);
    let fallback = mix(prev_c, curr_c, t);
    let occ_w = clamp((consistency - 0.35) * 2.0, 0.0, 0.65);
    out_buf[idx] = pack_rgba(mix(warped, fallback, occ_w));
}
"#;
