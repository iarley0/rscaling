use crate::settings::{Anime4kTier, ScalingType};

/// Color precision mode for GPU output textures (SDR 8-bit or HDR 16-bit float).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuColorFormat {
    SdrRgba8,
    HdrRgba16Float,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuScaleMode {
    Quality,
    Performance,
}

impl GpuColorFormat {
    pub fn to_wgpu(self) -> wgpu::TextureFormat {
        match self {
            Self::SdrRgba8 => wgpu::TextureFormat::Rgba8Unorm,
            Self::HdrRgba16Float => wgpu::TextureFormat::Rgba16Float,
        }
    }
}

/// Configuration for GPU spatial scaling passes.
#[derive(Clone, Copy, Debug)]
pub struct GpuScaleConfig {
    pub algo: ScalingType,
    pub sharpness: f32,
    pub performance: bool,
    pub anime4k_tier: Anime4kTier,
}

/// Configuration for a GPU LSFG optical flow + synthesis pass.
#[derive(Clone, Copy, Debug)]
pub struct GpuLsfgConfig {
    pub enabled: bool,
    pub t: f32,
    pub flow_scale: f32,
    pub performance: bool,
    pub ui_rate: u32,
    pub ui_threshold: f32,
}

impl Default for GpuLsfgConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            t: 0.5,
            flow_scale: 0.5,
            performance: false,
            ui_rate: 1,
            ui_threshold: 0.5,
        }
    }
}

/// Persistent 4-level LSFG pyramid and optical flow buffers (allocated only on resize).
#[derive(Debug)]
pub(crate) struct GpuLsfgBuffers {
    pub block_size: u32,
    pub dims: [(u32, u32, u32); 4],
    pub grids: [(u32, u32); 4],
    pub prev_mips: [wgpu::Buffer; 4],
    pub curr_mips: [wgpu::Buffer; 4],
    pub flow_mips: [wgpu::Buffer; 4],
    pub out_buf: wgpu::Buffer,
    pub dummy_buf: wgpu::Buffer,
}

impl GpuLsfgBuffers {
    pub fn new(device: &wgpu::Device, w: u32, h: u32, block_size: u32) -> Self {
        let bs0 = block_size.clamp(8, 32);
        let dims = [
            (w, h, bs0),
            ((w / 2).max(1), (h / 2).max(1), (bs0 / 2).max(4)),
            ((w / 4).max(1), (h / 4).max(1), (bs0 / 4).max(4)),
            ((w / 8).max(1), (h / 8).max(1), (bs0 / 8).max(4)),
        ];
        let grids = [
            (
                dims[0].0.div_ceil(dims[0].2).max(1),
                dims[0].1.div_ceil(dims[0].2).max(1),
            ),
            (
                dims[1].0.div_ceil(dims[1].2).max(1),
                dims[1].1.div_ceil(dims[1].2).max(1),
            ),
            (
                dims[2].0.div_ceil(dims[2].2).max(1),
                dims[2].1.div_ceil(dims[2].2).max(1),
            ),
            (
                dims[3].0.div_ceil(dims[3].2).max(1),
                dims[3].1.div_ceil(dims[3].2).max(1),
            ),
        ];

        let mk = |label: &str, size: u64| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size.max(16),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };

        let prev_mips = [
            mk("lsfg-p0", u64::from(dims[0].0) * u64::from(dims[0].1) * 4),
            mk("lsfg-p1", u64::from(dims[1].0) * u64::from(dims[1].1) * 4),
            mk("lsfg-p2", u64::from(dims[2].0) * u64::from(dims[2].1) * 4),
            mk("lsfg-p3", u64::from(dims[3].0) * u64::from(dims[3].1) * 4),
        ];
        let curr_mips = [
            mk("lsfg-c0", u64::from(dims[0].0) * u64::from(dims[0].1) * 4),
            mk("lsfg-c1", u64::from(dims[1].0) * u64::from(dims[1].1) * 4),
            mk("lsfg-c2", u64::from(dims[2].0) * u64::from(dims[2].1) * 4),
            mk("lsfg-c3", u64::from(dims[3].0) * u64::from(dims[3].1) * 4),
        ];
        let flow_mips = [
            mk("lsfg-f0", u64::from(grids[0].0) * u64::from(grids[0].1) * 8),
            mk("lsfg-f1", u64::from(grids[1].0) * u64::from(grids[1].1) * 8),
            mk("lsfg-f2", u64::from(grids[2].0) * u64::from(grids[2].1) * 8),
            mk("lsfg-f3", u64::from(grids[3].0) * u64::from(grids[3].1) * 8),
        ];
        let out_buf = mk("lsfg-out", u64::from(w) * u64::from(h) * 4);
        let dummy_buf = mk("lsfg-dummy", 16);

        Self {
            block_size: bs0,
            dims,
            grids,
            prev_mips,
            curr_mips,
            flow_mips,
            out_buf,
            dummy_buf,
        }
    }
}

/// Persistent GPU output target + staging buffers (reallocated only when dimensions change).
#[derive(Debug)]
pub struct GpuOutputTarget {
    pub in_w: u32,
    pub in_h: u32,
    pub width: u32,
    pub height: u32,
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    pub(crate) src_buf: wgpu::Buffer,
    pub(crate) prev_buf: wgpu::Buffer,
    pub(crate) ui_mask_buf: wgpu::Buffer,
    pub(crate) has_prev: bool,
    pub(crate) flow_ready: bool,
    pub(crate) frame_counter: u64,
    pub(crate) scratch_a: wgpu::Buffer,
    pub(crate) scratch_b: wgpu::Buffer,
    pub(crate) lsfg: GpuLsfgBuffers,
}

impl GpuOutputTarget {
    pub fn new(device: &wgpu::Device, in_w: u32, in_h: u32, out_w: u32, out_h: u32) -> Self {
        let iw = in_w.max(1);
        let ih = in_h.max(1);
        let ow = out_w.max(1);
        let oh = out_h.max(1);

        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("rscaling-zero-readback-tex"),
            size: wgpu::Extent3d {
                width: ow,
                height: oh,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());

        let in_bytes = u64::from(iw) * u64::from(ih) * 4;
        let out_bytes = u64::from(align_256(ow * 4)) * u64::from(oh);
        let mk_buf = |label: &str, size: u64, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size.max(16),
                usage,
                mapped_at_creation: false,
            })
        };

        Self {
            in_w: iw,
            in_h: ih,
            width: ow,
            height: oh,
            texture,
            view,
            src_buf: mk_buf(
                "rscaling-persistent-src",
                in_bytes,
                wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
            ),
            prev_buf: mk_buf(
                "rscaling-persistent-prev",
                in_bytes,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            ),
            ui_mask_buf: mk_buf(
                "rscaling-persistent-uimask",
                in_bytes,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            ),
            has_prev: false,
            flow_ready: false,
            frame_counter: 0,
            scratch_a: mk_buf(
                "rscaling-scratch-a",
                out_bytes,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            ),
            scratch_b: mk_buf(
                "rscaling-scratch-b",
                out_bytes,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            ),
            lsfg: GpuLsfgBuffers::new(device, iw, ih, 16),
        }
    }

    pub fn ensure_lsfg_block_size(&mut self, device: &wgpu::Device, block_size: u32) {
        let bs = block_size.clamp(8, 32);
        if self.lsfg.block_size != bs {
            self.lsfg = GpuLsfgBuffers::new(device, self.in_w, self.in_h, bs);
            self.flow_ready = false;
        }
    }
}

#[inline]
pub(crate) fn align_256(n: u32) -> u32 {
    n.div_ceil(256) * 256
}
