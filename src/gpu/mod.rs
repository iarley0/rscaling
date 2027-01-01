pub mod shaders;

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::frame::RgbaFrame;
use crate::lsfg::OpticalFlowField;
use crate::settings::ScalingType;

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
    _pad: f32,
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
    _pad: f32,
}

/// Persistent GPU output texture target for zero-readback presentation in `egui`/`wgpu`.
pub struct GpuOutputTarget {
    pub width: u32,
    pub height: u32,
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    dst_buf: wgpu::Buffer,
}

/// Real GPU compute backend powered by `wgpu` (Vulkan / GL fallback) with:
/// - Zero-readback `wgpu::Texture` output target
/// - Full GPU multi-mip coarse-to-fine optical flow + LSFG synthesis
pub struct GpuContext {
    pub adapter_name: String,
    pub backend_name: String,
    device: wgpu::Device,
    queue: wgpu::Queue,
    scale_pipeline: wgpu::ComputePipeline,
    pyr_pipeline: wgpu::ComputePipeline,
    flow_pipeline: wgpu::ComputePipeline,
    lsfg_pipeline: wgpu::ComputePipeline,
}

impl GpuContext {
    /// Initialize a headless `wgpu` compute device targeting Vulkan first, with automatic fallback.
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

    /// Share an existing `wgpu::Device` and `wgpu::Queue` (e.g. from `eframe`) for zero-readback rendering.
    pub fn from_device(
        device: wgpu::Device,
        queue: wgpu::Queue,
        adapter_name: String,
        backend_name: String,
    ) -> Self {
        let scale_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rscaling-scale-cs"),
            source: wgpu::ShaderSource::Wgsl(shaders::SCALE_CS_WGSL.into()),
        });
        let scale_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("rscaling-scale-pipeline"),
            layout: None,
            module: &scale_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let pyr_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rscaling-pyr-cs"),
            source: wgpu::ShaderSource::Wgsl(shaders::LSFG_LUMA_PYRAMID_WGSL.into()),
        });
        let pyr_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("rscaling-pyr-pipeline"),
            layout: None,
            module: &pyr_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let flow_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rscaling-flow-cs"),
            source: wgpu::ShaderSource::Wgsl(shaders::LSFG_OPTICAL_FLOW_WGSL.into()),
        });
        let flow_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("rscaling-flow-pipeline"),
            layout: None,
            module: &flow_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let lsfg_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rscaling-lsfg-cs"),
            source: wgpu::ShaderSource::Wgsl(shaders::LSFG_SYNTH_WGSL.into()),
        });
        let lsfg_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("rscaling-lsfg-pipeline"),
            layout: None,
            module: &lsfg_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        Self {
            adapter_name,
            backend_name,
            device,
            queue,
            scale_pipeline,
            pyr_pipeline,
            flow_pipeline,
            lsfg_pipeline,
        }
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    /// Create or recreate a persistent GPU output texture target for zero-readback presentation.
    pub fn create_output_target(&self, width: u32, height: u32) -> GpuOutputTarget {
        let w = width.max(1);
        let h = height.max(1);
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("rscaling-zero-readback-tex"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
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
        let row_pitch = align_256(w * 4);
        let dst_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rscaling-zero-readback-buf"),
            size: (row_pitch * h) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        GpuOutputTarget {
            width: w,
            height: h,
            texture,
            view,
            dst_buf,
        }
    }

    /// Scale directly into a `GpuOutputTarget` texture with **zero CPU readback**.
    pub fn scale_into_texture(
        &self,
        target: &GpuOutputTarget,
        src: &RgbaFrame,
        algo: ScalingType,
        sharpness: f32,
        performance: bool,
    ) {
        let out_w = target.width;
        let out_h = target.height;
        let uniforms = ScaleUniforms {
            in_w: src.width as u32,
            in_h: src.height as u32,
            out_w,
            out_h,
            algo: algo as u32,
            performance: u32::from(performance),
            sharpness: sharpness.clamp(0.0, 1.0),
            _pad: 0.0,
        };

        let uniform_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("scale-tex-uniforms"),
                contents: bytemuck::bytes_of(&uniforms),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let src_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("scale-tex-src"),
                contents: &src.data,
                usage: wgpu::BufferUsages::STORAGE,
            });

        let bind_group_layout = self.scale_pipeline.get_bind_group_layout(0);
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scale-tex-bg"),
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: src_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: target.dst_buf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("scale-tex-encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("scale-tex-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.scale_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(out_w.div_ceil(8), out_h.div_ceil(8), 1);
        }

        // GPU-only copy from compute storage buffer directly to sampled texture
        let row_bytes = out_w * 4;
        if row_bytes.is_multiple_of(256) {
            encoder.copy_buffer_to_texture(
                wgpu::TexelCopyBufferInfo {
                    buffer: &target.dst_buf,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(row_bytes),
                        rows_per_image: Some(out_h),
                    },
                },
                wgpu::TexelCopyTextureInfo {
                    texture: &target.texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d {
                    width: out_w,
                    height: out_h,
                    depth_or_array_layers: 1,
                },
            );
        } else {
            // Fallback row-by-row copy when width*4 is not 256-byte aligned
            let aligned_row = align_256(row_bytes);
            encoder.copy_buffer_to_texture(
                wgpu::TexelCopyBufferInfo {
                    buffer: &target.dst_buf,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(aligned_row),
                        rows_per_image: Some(out_h),
                    },
                },
                wgpu::TexelCopyTextureInfo {
                    texture: &target.texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d {
                    width: out_w,
                    height: out_h,
                    depth_or_array_layers: 1,
                },
            );
        }

        self.queue.submit(Some(encoder.finish()));
    }

    /// List all available `wgpu` adapters on the host.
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

    /// Dispatch any scaling algorithm as a GPU WGSL compute shader (with CPU readback for CLI/tests).
    pub fn scale_frame(
        &self,
        src: &RgbaFrame,
        algo: ScalingType,
        out_w: usize,
        out_h: usize,
        sharpness: f32,
        performance: bool,
    ) -> Result<RgbaFrame, String> {
        let out_w = out_w.max(1);
        let out_h = out_h.max(1);
        let uniforms = ScaleUniforms {
            in_w: src.width as u32,
            in_h: src.height as u32,
            out_w: out_w as u32,
            out_h: out_h as u32,
            algo: algo as u32,
            performance: u32::from(performance),
            sharpness: sharpness.clamp(0.0, 1.0),
            _pad: 0.0,
        };

        let uniform_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("scale-uniforms"),
                contents: bytemuck::bytes_of(&uniforms),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let src_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("scale-src"),
                contents: &src.data,
                usage: wgpu::BufferUsages::STORAGE,
            });

        let dst_size = (out_w * out_h * 4) as u64;
        let dst_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scale-dst"),
            size: dst_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scale-readback"),
            size: dst_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group_layout = self.scale_pipeline.get_bind_group_layout(0);
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scale-bg"),
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: src_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: dst_buf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("scale-encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("scale-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.scale_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups((out_w as u32).div_ceil(8), (out_h as u32).div_ceil(8), 1);
        }
        encoder.copy_buffer_to_buffer(&dst_buf, 0, &readback_buf, 0, dst_size);
        self.queue.submit(Some(encoder.finish()));

        let data = self.readback_buffer(&readback_buf, dst_size as usize)?;
        RgbaFrame::from_raw(out_w, out_h, data)
    }

    /// Full GPU LSFG pipeline: 2-level luma pyramid downsample -> coarse-to-fine optical flow ->
    /// bidirectional motion-compensated frame synthesis, all dispatched in one command submission.
    pub fn lsfg_full_gpu(
        &self,
        prev: &RgbaFrame,
        curr: &RgbaFrame,
        block_size: u32,
        ui_threshold: f32,
        t: f32,
    ) -> Result<RgbaFrame, String> {
        let w = prev.width.min(curr.width) as u32;
        let h = prev.height.min(curr.height) as u32;
        let bs = block_size.max(8);

        let hw = (w / 2).max(1);
        let hh = (h / 2).max(1);
        let c_bs = (bs / 2).max(4);
        let c_gw = hw.div_ceil(c_bs).max(1);
        let c_gh = hh.div_ceil(c_bs).max(1);
        let f_gw = w.div_ceil(bs).max(1);
        let f_gh = h.div_ceil(bs).max(1);

        let prev_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("lsfg-full-prev"),
                contents: &prev.data[..(w * h * 4) as usize],
                usage: wgpu::BufferUsages::STORAGE,
            });
        let curr_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("lsfg-full-curr"),
                contents: &curr.data[..(w * h * 4) as usize],
                usage: wgpu::BufferUsages::STORAGE,
            });

        let dummy_luma = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lsfg-dummy-luma"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let prev_l0 = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lsfg-prev-l0"),
            size: (w * h * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let curr_l0 = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lsfg-curr-l0"),
            size: (w * h * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let prev_l1 = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lsfg-prev-l1"),
            size: (hw * hh * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let curr_l1 = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lsfg-curr-l1"),
            size: (hw * hh * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let flow_coarse = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lsfg-flow-coarse"),
            size: (c_gw * c_gh * 8) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let flow_fine = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lsfg-flow-fine"),
            size: (f_gw * f_gh * 8) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let dst_size = (w * h * 4) as u64;
        let out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lsfg-full-out"),
            size: dst_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lsfg-full-readback"),
            size: dst_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("lsfg-full-encoder"),
            });

        // 1. Extract luma mip0 for prev & curr
        self.encode_pyramid(&mut encoder, w, h, w, h, true, &prev_buf, &dummy_luma, &prev_l0);
        self.encode_pyramid(&mut encoder, w, h, w, h, true, &curr_buf, &dummy_luma, &curr_l0);

        // 2. Downsample to mip1
        self.encode_pyramid(&mut encoder, w, h, hw, hh, false, &prev_buf, &prev_l0, &prev_l1);
        self.encode_pyramid(&mut encoder, w, h, hw, hh, false, &curr_buf, &curr_l0, &curr_l1);

        // 3. Coarse optical flow on mip1
        self.encode_flow(
            &mut encoder,
            hw,
            hh,
            c_gw,
            c_gh,
            c_gw,
            c_gh,
            c_bs,
            6,
            false,
            &prev_l1,
            &curr_l1,
            &flow_coarse,
            &flow_coarse,
        );

        // 4. Fine optical flow on mip0 seeded from mip1
        self.encode_flow(
            &mut encoder,
            w,
            h,
            f_gw,
            f_gh,
            c_gw,
            c_gh,
            bs,
            3,
            true,
            &prev_l0,
            &curr_l0,
            &flow_coarse,
            &flow_fine,
        );

        // 5. Bidirectional motion-compensated synthesis
        let lsfg_u = LsfgUniforms {
            w,
            h,
            grid_w: f_gw,
            grid_h: f_gh,
            block_size: bs,
            t: t.clamp(0.0, 1.0),
            ui_threshold,
            _pad: 0.0,
        };
        let u_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("lsfg-synth-u"),
                contents: bytemuck::bytes_of(&lsfg_u),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("lsfg-synth-bg"),
            layout: &self.lsfg_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: prev_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: curr_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: flow_fine.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: out_buf.as_entire_binding() },
            ],
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("lsfg-full-synth"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.lsfg_pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
        }

        encoder.copy_buffer_to_buffer(&out_buf, 0, &readback_buf, 0, dst_size);
        self.queue.submit(Some(encoder.finish()));

        let data = self.readback_buffer(&readback_buf, dst_size as usize)?;
        RgbaFrame::from_raw(w as usize, h as usize, data)
    }

    /// Synthesize an intermediate frame on the GPU using a precomputed CPU optical flow field.
    pub fn lsfg_synthesize(
        &self,
        prev: &RgbaFrame,
        curr: &RgbaFrame,
        flow: &OpticalFlowField,
        ui_threshold: f32,
        t: f32,
    ) -> Result<RgbaFrame, String> {
        let w = prev.width.min(curr.width);
        let h = prev.height.min(curr.height);
        let uniforms = LsfgUniforms {
            w: w as u32,
            h: h as u32,
            grid_w: flow.grid_w as u32,
            grid_h: flow.grid_h as u32,
            block_size: flow.block_size as u32,
            t: t.clamp(0.0, 1.0),
            ui_threshold,
            _pad: 0.0,
        };
        let flow_vec2: Vec<[f32; 2]> = flow.vectors.iter().map(|v| [v.dx, v.dy]).collect();

        let uniform_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("lsfg-uniforms"),
                contents: bytemuck::bytes_of(&uniforms),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let prev_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("lsfg-prev"),
                contents: &prev.data[..w * h * 4],
                usage: wgpu::BufferUsages::STORAGE,
            });
        let curr_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("lsfg-curr"),
                contents: &curr.data[..w * h * 4],
                usage: wgpu::BufferUsages::STORAGE,
            });
        let flow_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("lsfg-flow"),
                contents: bytemuck::cast_slice(&flow_vec2),
                usage: wgpu::BufferUsages::STORAGE,
            });

        let dst_size = (w * h * 4) as u64;
        let dst_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lsfg-dst"),
            size: dst_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lsfg-readback"),
            size: dst_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group_layout = self.lsfg_pipeline.get_bind_group_layout(0);
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("lsfg-bg"),
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: prev_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: curr_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: flow_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: dst_buf.as_entire_binding() },
            ],
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("lsfg-encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("lsfg-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.lsfg_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups((w as u32).div_ceil(8), (h as u32).div_ceil(8), 1);
        }
        encoder.copy_buffer_to_buffer(&dst_buf, 0, &readback_buf, 0, dst_size);
        self.queue.submit(Some(encoder.finish()));

        let data = self.readback_buffer(&readback_buf, dst_size as usize)?;
        RgbaFrame::from_raw(w, h, data)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_pyramid(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        in_w: u32,
        in_h: u32,
        out_w: u32,
        out_h: u32,
        from_rgba: bool,
        src_rgba: &wgpu::Buffer,
        src_luma: &wgpu::Buffer,
        dst_luma: &wgpu::Buffer,
    ) {
        let u = PyrUniforms {
            in_w,
            in_h,
            out_w,
            out_h,
            from_rgba: u32::from(from_rgba),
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
                wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: src_rgba.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: src_luma.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: dst_luma.as_entire_binding() },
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

    #[allow(clippy::too_many_arguments)]
    fn encode_flow(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        w: u32,
        h: u32,
        grid_w: u32,
        grid_h: u32,
        coarse_w: u32,
        coarse_h: u32,
        block_size: u32,
        radius: i32,
        use_coarse: bool,
        prev_luma: &wgpu::Buffer,
        curr_luma: &wgpu::Buffer,
        coarse_flow: &wgpu::Buffer,
        out_flow: &wgpu::Buffer,
    ) {
        let u = FlowUniforms {
            w,
            h,
            grid_w,
            grid_h,
            coarse_w,
            coarse_h,
            block_size,
            radius,
            use_coarse: u32::from(use_coarse),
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
        // Avoid aliasing binding 3 (read) and 4 (read_write) on coarse pass
        let coarse_dummy;
        let binding_coarse = if use_coarse {
            coarse_flow
        } else {
            coarse_dummy = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("flow-coarse-dummy"),
                size: 16,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            &coarse_dummy
        };
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("flow-bg"),
            layout: &self.flow_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: prev_luma.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: curr_luma.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: binding_coarse.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: out_flow.as_entire_binding() },
            ],
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("flow-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.flow_pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(grid_w.div_ceil(8), grid_h.div_ceil(8), 1);
    }

    fn readback_buffer(&self, buffer: &wgpu::Buffer, expected_len: usize) -> Result<Vec<u8>, String> {
        let slice = buffer.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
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

#[inline]
fn align_256(n: u32) -> u32 {
    n.div_ceil(256) * 256
}
