pub mod shaders;
pub mod target;

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::frame::RgbaFrame;
use crate::lsfg::OpticalFlowField;
use crate::settings::{Anime4kTier, ScalingType};
pub use target::{GpuColorFormat, GpuLsfgConfig, GpuOutputTarget, GpuScaleConfig};
use target::{GpuLsfgBuffers, align_256};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ScaleUniforms {
    in_w: u32,
    in_h: u32,
    out_w: u32,
    out_h: u32,
    algo: u32,
    performance: u32,
    sharpness: f32,
    out_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PostUniforms {
    w: u32,
    h: u32,
    sharpness: f32,
    strength: f32,
    src_stride: u32,
    dst_stride: u32,
    _p0: u32,
    _p1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PyrUniforms {
    in_w: u32,
    in_h: u32,
    out_w: u32,
    out_h: u32,
    from_rgba: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MaskUniforms {
    w: u32,
    h: u32,
    alpha: f32,
    diff_thresh: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FlowUniforms {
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
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LsfgUniforms {
    w: u32,
    h: u32,
    grid_w: u32,
    grid_h: u32,
    block_size: u32,
    t: f32,
    ui_threshold: f32,
    use_ui_mask_buf: u32,
}

/// Real GPU compute backend powered by `wgpu` (Vulkan / GL fallback) with:
/// - Persistent staging & pyramid buffers (zero per-frame storage allocations)
/// - Zero-readback `wgpu::Texture` presentation
/// - Multi-pass `FSR` (EASU+RCAS), `LS1`, and `Anime4K` (`S/M/L/VL/UL`)
/// - 4-level pyramid (`mip0..3`) coarse-to-fine optical flow + temporal EMA UI mask
#[derive(Debug)]
pub struct GpuContext {
    pub adapter_name: String,
    pub backend_name: String,
    device: wgpu::Device,
    queue: wgpu::Queue,
    scale_pipeline: wgpu::ComputePipeline,
    rcas_pipeline: wgpu::ComputePipeline,
    anime4k_pipeline: wgpu::ComputePipeline,
    pyr_pipeline: wgpu::ComputePipeline,
    ui_mask_pipeline: wgpu::ComputePipeline,
    flow_pipeline: wgpu::ComputePipeline,
    lsfg_pipeline: wgpu::ComputePipeline,
}

impl GpuContext {
    pub fn new() -> Result<Self, String> {
        pollster::block_on(Self::new_async())
    }

    pub async fn new_async() -> Result<Self, String> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::GL,
            ..Default::default()
        });

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .ok_or_else(|| "no suitable GPU adapter found".to_string())?;

        let info = adapter.get_info();
        let adapter_name = info.name.clone();
        let backend_name = format!("{:?}", info.backend);

        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("rscaling-gpu"),
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::default(),
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await
            .map_err(|e| format!("failed to request GPU device: {e}"))?;

        Ok(Self::from_device(device, queue, adapter_name, backend_name))
    }

    pub fn from_device(
        device: wgpu::Device,
        queue: wgpu::Queue,
        adapter_name: String,
        backend_name: String,
    ) -> Self {
        let make = |label: &str, wgsl: &str| {
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(wgsl.into()),
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: None,
                module: &shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        Self {
            adapter_name,
            backend_name,
            scale_pipeline: make("rscaling-scale-cs", shaders::SCALE_CS_WGSL),
            rcas_pipeline: make("rscaling-rcas-cs", shaders::FSR_RCAS_CS_WGSL),
            anime4k_pipeline: make("rscaling-anime4k-cs", shaders::ANIME4K_PASS_CS_WGSL),
            pyr_pipeline: make("rscaling-pyr-cs", shaders::LSFG_LUMA_PYRAMID_WGSL),
            ui_mask_pipeline: make("rscaling-uimask-cs", shaders::LSFG_UI_MASK_WGSL),
            flow_pipeline: make("rscaling-flow-cs", shaders::LSFG_OPTICAL_FLOW_WGSL),
            lsfg_pipeline: make("rscaling-lsfg-cs", shaders::LSFG_SYNTH_WGSL),
            device,
            queue,
        }
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    pub fn create_hdr_texture(
        &self,
        width: u32,
        height: u32,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        let tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("rscaling-hdr-rgba16f"),
            size: wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: GpuColorFormat::HdrRgba16Float.to_wgpu(),
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        (tex, view)
    }

    pub fn create_output_target(
        &self,
        in_w: u32,
        in_h: u32,
        out_w: u32,
        out_h: u32,
    ) -> GpuOutputTarget {
        GpuOutputTarget::new(&self.device, in_w, in_h, out_w, out_h)
    }

    /// Ingest a new captured frame into `target`. When `lsfg.enabled` and a previous frame
    /// exists, computes the temporal UI mask and 4-level optical flow field once for the interval.
    pub fn ingest_frame(
        &self,
        target: &mut GpuOutputTarget,
        src: &RgbaFrame,
        lsfg: &GpuLsfgConfig,
    ) -> bool {
        let iw = target.in_w;
        let ih = target.in_h;
        if src.width as u32 != iw || src.height as u32 != ih {
            return false;
        }
        let byte_len = (u64::from(iw) * u64::from(ih) * 4) as usize;
        if src.data.len() < byte_len {
            return false;
        }

        let block_size = ((16.0 / lsfg.flow_scale.clamp(0.25, 1.0)).round() as u32).clamp(8, 32);
        target.ensure_lsfg_block_size(&self.device, block_size);

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("rscaling-ingest-encoder"),
            });

        // Rotate previous `src_buf` into `prev_buf` before uploading the new frame
        if target.has_prev {
            encoder.copy_buffer_to_buffer(&target.src_buf, 0, &target.prev_buf, 0, byte_len as u64);
        }
        self.queue.submit(Some(encoder.finish()));

        // Upload new frame directly into persistent `src_buf`
        self.queue
            .write_buffer(&target.src_buf, 0, &src.data[..byte_len]);
        target.frame_counter += 1;

        if !target.has_prev {
            target.has_prev = true;
            target.flow_ready = false;
            return true;
        }

        if lsfg.enabled {
            let mut flow_enc =
                self.device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("rscaling-flow-encoder"),
                    });

            if lsfg.ui_rate > 0 && target.frame_counter.is_multiple_of(u64::from(lsfg.ui_rate)) {
                let alpha = (0.15 * lsfg.ui_rate as f32).clamp(0.05, 0.9);
                self.encode_ui_mask(
                    &mut flow_enc,
                    iw,
                    ih,
                    alpha,
                    &target.prev_buf,
                    &target.src_buf,
                    &target.ui_mask_buf,
                );
            }

            let coarse_radius = if lsfg.performance { 3 } else { 4 };
            let fine_radius = if lsfg.performance { 1 } else { 2 };
            self.encode_pyramid_and_flow(
                &mut flow_enc,
                iw,
                ih,
                &target.prev_buf,
                &target.src_buf,
                &target.lsfg,
                coarse_radius,
                fine_radius,
            );
            self.queue.submit(Some(flow_enc.finish()));
            target.flow_ready = true;
        } else {
            target.flow_ready = false;
        }
        true
    }

    /// Render either an interpolated frame (`t < 0.999` using the cached 4-level optical flow)
    /// or the real latest frame (`t >= 0.999`) through the multi-pass scaler directly into `target.texture`.
    pub fn present_from_target(
        &self,
        target: &GpuOutputTarget,
        scale: &GpuScaleConfig,
        lsfg: &GpuLsfgConfig,
    ) {
        let iw = target.in_w;
        let ih = target.in_h;
        let ow = target.width;
        let oh = target.height;

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("rscaling-present-encoder"),
            });

        let use_interp = lsfg.enabled && target.flow_ready && lsfg.t > 0.001 && lsfg.t < 0.999;
        let ui_mask_ref = if lsfg.ui_rate > 0 {
            Some(&target.ui_mask_buf)
        } else {
            None
        };
        let scale_in_buf = if use_interp {
            self.encode_lsfg_synth(
                &mut encoder,
                iw,
                ih,
                &target.prev_buf,
                &target.src_buf,
                &target.lsfg.flow_mips[0],
                target.lsfg.grids[0],
                target.lsfg.dims[0].2,
                ui_mask_ref,
                lsfg.ui_threshold,
                lsfg.t,
                &target.lsfg.out_buf,
                &target.lsfg.dummy_buf,
            );
            &target.lsfg.out_buf
        } else {
            &target.src_buf
        };

        let aligned_row = align_256(ow * 4);
        let stride_px = aligned_row / 4;
        let final_is_a = self.encode_multipass_scale(
            &mut encoder,
            iw,
            ih,
            ow,
            oh,
            stride_px,
            scale,
            scale_in_buf,
            &target.scratch_a,
            &target.scratch_b,
        );

        let final_buf = if final_is_a {
            &target.scratch_a
        } else {
            &target.scratch_b
        };
        encoder.copy_buffer_to_texture(
            wgpu::TexelCopyBufferInfo {
                buffer: final_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(aligned_row),
                    rows_per_image: Some(oh),
                },
            },
            wgpu::TexelCopyTextureInfo {
                texture: &target.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: ow,
                height: oh,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit(Some(encoder.finish()));
    }

    /// Convenience one-shot helper: ingest `src` and present into `target.texture` (zero readback).
    pub fn process_into_texture(
        &self,
        target: &mut GpuOutputTarget,
        src: &RgbaFrame,
        scale: &GpuScaleConfig,
        lsfg: &GpuLsfgConfig,
    ) {
        if self.ingest_frame(target, src, lsfg) {
            self.present_from_target(target, scale, lsfg);
        }
    }

    pub fn list_adapters() -> Vec<String> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            ..Default::default()
        });
        let mut names: Vec<String> = instance
            .enumerate_adapters(wgpu::Backends::all())
            .into_iter()
            .map(|a| {
                let info = a.get_info();
                format!("{} ({:?})", info.name, info.backend)
            })
            .collect();
        names.dedup();
        if names.is_empty() {
            names.push("CPU Software Fallback".to_string());
        }
        names
    }

    /// Multi-pass GPU scaling with CPU readback (CLI, benchmarks, engine fallback).
    pub fn scale_frame_with_tier(
        &self,
        src: &RgbaFrame,
        scale: &GpuScaleConfig,
        out_w: usize,
        out_h: usize,
    ) -> Result<RgbaFrame, String> {
        if scale.algo == ScalingType::Off {
            return Ok(src.clone());
        }
        if src.width == 0 || src.height == 0 {
            return Err("cannot GPU-scale an empty 0x0 frame".to_string());
        }
        let iw = src.width as u32;
        let ih = src.height as u32;
        let ow = out_w.max(1) as u32;
        let oh = out_h.max(1) as u32;
        let dst_size = u64::from(ow) * u64::from(oh) * 4;

        let src_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("scale-src"),
                contents: &src.data,
                usage: wgpu::BufferUsages::STORAGE,
            });
        let scratch_a = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scale-a"),
            size: dst_size.max(16),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let scratch_b = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scale-b"),
            size: dst_size.max(16),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scale-readback"),
            size: dst_size.max(16),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("scale-encoder"),
            });
        let final_is_a = self.encode_multipass_scale(
            &mut encoder,
            iw,
            ih,
            ow,
            oh,
            ow,
            scale,
            &src_buf,
            &scratch_a,
            &scratch_b,
        );
        let final_buf = if final_is_a { &scratch_a } else { &scratch_b };
        encoder.copy_buffer_to_buffer(final_buf, 0, &readback_buf, 0, dst_size);
        self.queue.submit(Some(encoder.finish()));

        let data = self.readback_buffer(&readback_buf, dst_size as usize)?;
        RgbaFrame::from_raw(ow as usize, oh as usize, data)
    }

    pub fn scale_frame(
        &self,
        src: &RgbaFrame,
        algo: ScalingType,
        out_w: usize,
        out_h: usize,
        sharpness: f32,
        performance: bool,
    ) -> Result<RgbaFrame, String> {
        self.scale_frame_with_tier(
            src,
            &GpuScaleConfig {
                algo,
                sharpness,
                performance,
                anime4k_tier: Anime4kTier::Medium,
            },
            out_w,
            out_h,
        )
    }

    /// Full GPU 4-level pyramid (`mip0..3`) LSFG optical flow + synthesis (with CPU readback).
    pub fn lsfg_full_gpu(
        &self,
        prev: &RgbaFrame,
        curr: &RgbaFrame,
        block_size: u32,
        ui_threshold: f32,
        t: f32,
    ) -> Result<RgbaFrame, String> {
        if prev.width != curr.width || prev.height != curr.height {
            return Err(format!(
                "LSFG frame dimension mismatch: prev {}x{} vs curr {}x{}",
                prev.width, prev.height, curr.width, curr.height
            ));
        }
        if prev.width == 0 || prev.height == 0 {
            return Err("cannot run GPU LSFG on an empty 0x0 frame".to_string());
        }
        let w = prev.width as u32;
        let h = prev.height as u32;
        let byte_len = (u64::from(w) * u64::from(h) * 4) as usize;
        let prev_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("lsfg-full-prev"),
                contents: &prev.data[..byte_len],
                usage: wgpu::BufferUsages::STORAGE,
            });
        let curr_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("lsfg-full-curr"),
                contents: &curr.data[..byte_len],
                usage: wgpu::BufferUsages::STORAGE,
            });
        let lsfg_bufs = GpuLsfgBuffers::new(&self.device, w, h, block_size);
        let readback_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lsfg-full-readback"),
            size: byte_len as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("lsfg-4level-encoder"),
            });
        self.encode_pyramid_and_flow(&mut encoder, w, h, &prev_buf, &curr_buf, &lsfg_bufs, 4, 2);
        self.encode_lsfg_synth(
            &mut encoder,
            w,
            h,
            &prev_buf,
            &curr_buf,
            &lsfg_bufs.flow_mips[0],
            lsfg_bufs.grids[0],
            lsfg_bufs.dims[0].2,
            None,
            ui_threshold,
            t,
            &lsfg_bufs.out_buf,
            &lsfg_bufs.dummy_buf,
        );
        encoder.copy_buffer_to_buffer(&lsfg_bufs.out_buf, 0, &readback_buf, 0, byte_len as u64);
        self.queue.submit(Some(encoder.finish()));

        let data = self.readback_buffer(&readback_buf, byte_len)?;
        RgbaFrame::from_raw(w as usize, h as usize, data)
    }

    pub fn lsfg_synthesize(
        &self,
        prev: &RgbaFrame,
        curr: &RgbaFrame,
        flow: &OpticalFlowField,
        ui_threshold: f32,
        t: f32,
    ) -> Result<RgbaFrame, String> {
        if prev.width != curr.width || prev.height != curr.height {
            return Err(format!(
                "LSFG synthesize dimension mismatch: prev {}x{} vs curr {}x{}",
                prev.width, prev.height, curr.width, curr.height
            ));
        }
        if prev.width == 0 || prev.height == 0 {
            return Err("cannot synthesize GPU LSFG on an empty 0x0 frame".to_string());
        }
        let w = prev.width as u32;
        let h = prev.height as u32;
        let byte_len = (u64::from(w) * u64::from(h) * 4) as usize;
        let flow_vec2: Vec<[f32; 2]> = flow.vectors.iter().map(|v| [v.dx, v.dy]).collect();

        let prev_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("lsfg-prev"),
                contents: &prev.data[..byte_len],
                usage: wgpu::BufferUsages::STORAGE,
            });
        let curr_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("lsfg-curr"),
                contents: &curr.data[..byte_len],
                usage: wgpu::BufferUsages::STORAGE,
            });
        let flow_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("lsfg-flow"),
                contents: bytemuck::cast_slice(&flow_vec2),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let dummy = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lsfg-dummy"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lsfg-dst"),
            size: byte_len as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lsfg-readback"),
            size: byte_len as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("lsfg-encoder"),
            });
        self.encode_lsfg_synth(
            &mut encoder,
            w,
            h,
            &prev_buf,
            &curr_buf,
            &flow_buf,
            (flow.grid_w as u32, flow.grid_h as u32),
            flow.block_size as u32,
            None,
            ui_threshold,
            t,
            &out_buf,
            &dummy,
        );
        encoder.copy_buffer_to_buffer(&out_buf, 0, &readback_buf, 0, byte_len as u64);
        self.queue.submit(Some(encoder.finish()));

        let data = self.readback_buffer(&readback_buf, byte_len)?;
        RgbaFrame::from_raw(w as usize, h as usize, data)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "internal wgpu compute pass encoder"
    )]
    fn encode_multipass_scale(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        iw: u32,
        ih: u32,
        ow: u32,
        oh: u32,
        stride_px: u32,
        scale: &GpuScaleConfig,
        src_buf: &wgpu::Buffer,
        scratch_a: &wgpu::Buffer,
        scratch_b: &wgpu::Buffer,
    ) -> bool {
        let u = ScaleUniforms {
            in_w: iw,
            in_h: ih,
            out_w: ow,
            out_h: oh,
            algo: scale.algo as u32,
            performance: u32::from(scale.performance),
            sharpness: scale.sharpness.clamp(0.0, 1.0),
            out_stride: stride_px,
        };
        let u_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("scale-u"),
                contents: bytemuck::bytes_of(&u),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scale-bg"),
            layout: &self.scale_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: src_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: scratch_a.as_entire_binding(),
                },
            ],
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("scale-pass-1"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.scale_pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(ow.div_ceil(8), oh.div_ceil(8), 1);
        }

        let mut final_is_a = true;
        match scale.algo {
            ScalingType::Fsr => {
                self.encode_post_pass(
                    encoder,
                    &self.rcas_pipeline,
                    ow,
                    oh,
                    stride_px,
                    scale.sharpness,
                    1.0,
                    scratch_a,
                    scratch_b,
                );
                final_is_a = false;
            }
            ScalingType::Ls1 => {
                let strength = if scale.performance { 0.65 } else { 1.0 };
                self.encode_post_pass(
                    encoder,
                    &self.rcas_pipeline,
                    ow,
                    oh,
                    stride_px,
                    scale.sharpness,
                    strength,
                    scratch_a,
                    scratch_b,
                );
                final_is_a = false;
            }
            ScalingType::Anime4k => {
                for _ in 0..scale.anime4k_tier.passes() {
                    let (src, dst) = if final_is_a {
                        (scratch_a, scratch_b)
                    } else {
                        (scratch_b, scratch_a)
                    };
                    self.encode_post_pass(
                        encoder,
                        &self.anime4k_pipeline,
                        ow,
                        oh,
                        stride_px,
                        scale.sharpness,
                        1.0,
                        src,
                        dst,
                    );
                    final_is_a = !final_is_a;
                }
            }
            _ => {}
        }
        final_is_a
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "internal wgpu compute pass encoder"
    )]
    fn encode_ui_mask(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        w: u32,
        h: u32,
        alpha: f32,
        prev_buf: &wgpu::Buffer,
        curr_buf: &wgpu::Buffer,
        ui_mask_buf: &wgpu::Buffer,
    ) {
        let u = MaskUniforms {
            w,
            h,
            alpha,
            diff_thresh: 0.015,
        };
        let u_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("ui-mask-u"),
                contents: bytemuck::bytes_of(&u),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ui-mask-bg"),
            layout: &self.ui_mask_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: prev_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: curr_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: ui_mask_buf.as_entire_binding(),
                },
            ],
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("lsfg-ui-mask"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.ui_mask_pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "internal wgpu compute pass encoder"
    )]
    fn encode_pyramid_and_flow(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        w: u32,
        h: u32,
        prev_buf: &wgpu::Buffer,
        curr_buf: &wgpu::Buffer,
        bufs: &GpuLsfgBuffers,
        coarse_radius: i32,
        fine_radius: i32,
    ) {
        self.encode_pyramid(
            encoder,
            w,
            h,
            bufs.dims[0].0,
            bufs.dims[0].1,
            1,
            prev_buf,
            &bufs.dummy_buf,
            &bufs.prev_mips[0],
        );
        self.encode_pyramid(
            encoder,
            w,
            h,
            bufs.dims[0].0,
            bufs.dims[0].1,
            1,
            curr_buf,
            &bufs.dummy_buf,
            &bufs.curr_mips[0],
        );
        for lvl in 1..4 {
            self.encode_pyramid(
                encoder,
                bufs.dims[lvl - 1].0,
                bufs.dims[lvl - 1].1,
                bufs.dims[lvl].0,
                bufs.dims[lvl].1,
                0,
                prev_buf,
                &bufs.prev_mips[lvl - 1],
                &bufs.prev_mips[lvl],
            );
            self.encode_pyramid(
                encoder,
                bufs.dims[lvl - 1].0,
                bufs.dims[lvl - 1].1,
                bufs.dims[lvl].0,
                bufs.dims[lvl].1,
                0,
                curr_buf,
                &bufs.curr_mips[lvl - 1],
                &bufs.curr_mips[lvl],
            );
        }

        self.encode_flow(
            encoder,
            bufs.dims[3].0,
            bufs.dims[3].1,
            bufs.grids[3],
            bufs.grids[3],
            bufs.dims[3].2,
            coarse_radius,
            0,
            &bufs.prev_mips[3],
            &bufs.curr_mips[3],
            &bufs.dummy_buf,
            &bufs.flow_mips[3],
        );
        for lvl in (0..3).rev() {
            self.encode_flow(
                encoder,
                bufs.dims[lvl].0,
                bufs.dims[lvl].1,
                bufs.grids[lvl],
                bufs.grids[lvl + 1],
                bufs.dims[lvl].2,
                fine_radius,
                1,
                &bufs.prev_mips[lvl],
                &bufs.curr_mips[lvl],
                &bufs.flow_mips[lvl + 1],
                &bufs.flow_mips[lvl],
            );
        }
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "internal wgpu compute pass encoder"
    )]
    fn encode_lsfg_synth(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        w: u32,
        h: u32,
        prev_buf: &wgpu::Buffer,
        curr_buf: &wgpu::Buffer,
        flow_buf: &wgpu::Buffer,
        grid: (u32, u32),
        block_size: u32,
        ui_mask_opt: Option<&wgpu::Buffer>,
        ui_threshold: f32,
        t: f32,
        out_buf: &wgpu::Buffer,
        dummy_mask: &wgpu::Buffer,
    ) {
        let u = LsfgUniforms {
            w,
            h,
            grid_w: grid.0,
            grid_h: grid.1,
            block_size,
            t: t.clamp(0.0, 1.0),
            ui_threshold,
            use_ui_mask_buf: u32::from(ui_mask_opt.is_some()),
        };
        let u_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("lsfg-synth-u"),
                contents: bytemuck::bytes_of(&u),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("lsfg-synth-bg"),
            layout: &self.lsfg_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: prev_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: curr_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: flow_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: ui_mask_opt.unwrap_or(dummy_mask).as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: out_buf.as_entire_binding(),
                },
            ],
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("lsfg-synth-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.lsfg_pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "internal wgpu compute pass encoder"
    )]
    fn encode_post_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::ComputePipeline,
        w: u32,
        h: u32,
        stride_px: u32,
        sharpness: f32,
        strength: f32,
        src: &wgpu::Buffer,
        dst: &wgpu::Buffer,
    ) {
        let u = PostUniforms {
            w,
            h,
            sharpness: sharpness.clamp(0.0, 1.0),
            strength,
            src_stride: stride_px,
            dst_stride: stride_px,
            _p0: 0,
            _p1: 0,
        };
        let u_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("post-u"),
                contents: bytemuck::bytes_of(&u),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("post-bg"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: src.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: dst.as_entire_binding(),
                },
            ],
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("post-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "internal wgpu compute pass encoder"
    )]
    fn encode_pyramid(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        in_w: u32,
        in_h: u32,
        out_w: u32,
        out_h: u32,
        from_rgba: u32,
        src_rgba: &wgpu::Buffer,
        src_luma: &wgpu::Buffer,
        dst_luma: &wgpu::Buffer,
    ) {
        let u = PyrUniforms {
            in_w,
            in_h,
            out_w,
            out_h,
            from_rgba,
            _p0: 0,
            _p1: 0,
            _p2: 0,
        };
        let u_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("pyr-u"),
                contents: bytemuck::bytes_of(&u),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pyr-bg"),
            layout: &self.pyr_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: src_rgba.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: src_luma.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: dst_luma.as_entire_binding(),
                },
            ],
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("pyr-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pyr_pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(out_w.div_ceil(8), out_h.div_ceil(8), 1);
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "internal wgpu compute pass encoder"
    )]
    fn encode_flow(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        w: u32,
        h: u32,
        grid: (u32, u32),
        coarse_grid: (u32, u32),
        block_size: u32,
        radius: i32,
        use_coarse: u32,
        prev_luma: &wgpu::Buffer,
        curr_luma: &wgpu::Buffer,
        coarse_flow: &wgpu::Buffer,
        out_flow: &wgpu::Buffer,
    ) {
        let u = FlowUniforms {
            w,
            h,
            grid_w: grid.0,
            grid_h: grid.1,
            coarse_w: coarse_grid.0,
            coarse_h: coarse_grid.1,
            block_size,
            radius,
            use_coarse,
            _p0: 0,
            _p1: 0,
            _p2: 0,
        };
        let u_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("flow-u"),
                contents: bytemuck::bytes_of(&u),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("flow-bg"),
            layout: &self.flow_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: prev_luma.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: curr_luma.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: coarse_flow.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: out_flow.as_entire_binding(),
                },
            ],
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("flow-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.flow_pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(grid.0.div_ceil(8), grid.1.div_ceil(8), 1);
    }

    fn readback_buffer(
        &self,
        buffer: &wgpu::Buffer,
        expected_len: usize,
    ) -> Result<Vec<u8>, String> {
        let slice = buffer.slice(..);
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        slice.map_async(wgpu::MapMode::Read, move |res| {
            if let Err(e) = tx.send(res) {
                eprintln!("GPU readback signal dropped: {e}");
            }
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|_| "GPU readback channel closed".to_string())?
            .map_err(|e| format!("GPU buffer map failed: {e}"))?;
        let view = slice.get_mapped_range();
        let out = view[..expected_len].to_vec();
        drop(view);
        buffer.unmap();
        Ok(out)
    }
}
