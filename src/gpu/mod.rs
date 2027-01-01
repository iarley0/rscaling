pub mod shaders;

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::frame::RgbaFrame;
use crate::lsfg::OpticalFlowField;
use crate::settings::{Anime4kTier, ScalingType};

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

/// Color precision mode for GPU output textures (SDR 8-bit or HDR 16-bit float).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuColorFormat {
    SdrRgba8,
    HdrRgba16Float,
}

impl GpuColorFormat {
    pub fn to_wgpu(self) -> wgpu::TextureFormat {
        match self {
            Self::SdrRgba8 => wgpu::TextureFormat::Rgba8Unorm,
            Self::HdrRgba16Float => wgpu::TextureFormat::Rgba16Float,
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
    src_buf: wgpu::Buffer,
    prev_buf: wgpu::Buffer,
    ui_mask_buf: wgpu::Buffer,
    has_prev: bool,
    scratch_a: wgpu::Buffer,
    scratch_b: wgpu::Buffer,
}

/// Real GPU compute backend powered by `wgpu` (Vulkan / GL fallback) with:
/// - Persistent staging buffers & zero-readback `wgpu::Texture` presentation
/// - Multi-pass `FSR` (EASU+RCAS), `LS1`, and `Anime4K` (`S/M/L/VL/UL`)
/// - 4-level pyramid (`mip0..3`) coarse-to-fine optical flow + persistent EMA temporal UI mask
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

    /// Create an HDR (`Rgba16Float`) texture descriptor for wide-gamut / HDR presentation pipelines.
    pub fn create_hdr_texture(&self, width: u32, height: u32) -> (wgpu::Texture, wgpu::TextureView) {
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
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        (tex, view)
    }

    /// Create or recreate persistent GPU buffers + output texture target for zero-readback rendering.
    pub fn create_output_target(
        &self,
        in_w: u32,
        in_h: u32,
        out_w: u32,
        out_h: u32,
    ) -> GpuOutputTarget {
        let iw = in_w.max(1);
        let ih = in_h.max(1);
        let ow = out_w.max(1);
        let oh = out_h.max(1);

        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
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

        let in_bytes = (iw * ih * 4) as u64;
        let out_bytes = (align_256(ow * 4) * oh) as u64;
        let mk_buf = |label: &str, size: u64, usage: wgpu::BufferUsages| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size.max(16),
                usage,
                mapped_at_creation: false,
            })
        };

        GpuOutputTarget {
            in_w: iw,
            in_h: ih,
            width: ow,
            height: oh,
            texture,
            view,
            src_buf: mk_buf(
                "rscaling-persistent-src",
                in_bytes,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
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
        }
    }

    /// Full zero-readback GPU pipeline:
    /// persistent buffer upload -> optional temporal UI mask & 4-level LSFG synthesis ->
    /// multi-pass scaler (FSR EASU+RCAS / LS1 / Anime4K S..UL) -> `wgpu::Texture`.
    #[allow(clippy::too_many_arguments)]
    pub fn process_into_texture(
        &self,
        target: &mut GpuOutputTarget,
        src: &RgbaFrame,
        algo: ScalingType,
        sharpness: f32,
        performance: bool,
        anime4k_tier: Anime4kTier,
        use_lsfg: bool,
        lsfg_t: f32,
        ui_rate: u32,
        ui_threshold: f32,
    ) {
        let iw = target.in_w;
        let ih = target.in_h;
        let ow = target.width;
        let oh = target.height;
        let expected_in = (iw * ih * 4) as usize;
        if src.data.len() < expected_in {
            return;
        }

        // Upload straight into persistent GPU buffer (no per-frame allocation)
        self.queue
            .write_buffer(&target.src_buf, 0, &src.data[..expected_in]);

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("rscaling-live-encoder"),
            });

        // Optionally chain 4-level GPU LSFG optical flow + temporal UI mask before scaling
        let scale_input_buf = if use_lsfg && target.has_prev {
            let alpha = (0.15 * ui_rate.max(1) as f32).clamp(0.05, 0.9);
            let mask_u = MaskUniforms {
                w: iw,
                h: ih,
                alpha,
                diff_thresh: 0.015,
            };
            let mask_u_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("lsfg-mask-u"),
                    contents: bytemuck::bytes_of(&mask_u),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let mask_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("lsfg-mask-bg"),
                layout: &self.ui_mask_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: mask_u_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: target.prev_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: target.src_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: target.ui_mask_buf.as_entire_binding() },
                ],
            });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("lsfg-ui-mask"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.ui_mask_pipeline);
                pass.set_bind_group(0, &mask_bg, &[]);
                pass.dispatch_workgroups(iw.div_ceil(8), ih.div_ceil(8), 1);
            }

            let lsfg_out = self.encode_lsfg_4level(
                &mut encoder,
                iw,
                ih,
                16,
                &target.prev_buf,
                &target.src_buf,
                Some(&target.ui_mask_buf),
                ui_threshold,
                lsfg_t,
            );
            // Save current frame as next previous frame
            encoder.copy_buffer_to_buffer(&target.src_buf, 0, &target.prev_buf, 0, expected_in as u64);
            Some(lsfg_out)
        } else {
            encoder.copy_buffer_to_buffer(&target.src_buf, 0, &target.prev_buf, 0, expected_in as u64);
            target.has_prev = true;
            None
        };

        let active_in = scale_input_buf.as_ref().unwrap_or(&target.src_buf);

        // Pass 1: Base spatial scale into scratch_a with 256-byte aligned row stride
        let aligned_row = align_256(ow * 4);
        let stride_px = aligned_row / 4;
        let u = ScaleUniforms {
            in_w: iw,
            in_h: ih,
            out_w: ow,
            out_h: oh,
            algo: algo as u32,
            performance: u32::from(performance),
            sharpness: sharpness.clamp(0.0, 1.0),
            out_stride: stride_px,
        };
        let u_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("scale-tex-uniforms"),
                contents: bytemuck::bytes_of(&u),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scale-tex-bg"),
            layout: &self.scale_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: active_in.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: target.scratch_a.as_entire_binding() },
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

        // Pass 2+: Multi-pass refinement (FSR RCAS, LS1 RCAS, Anime4K S..UL iterations)
        let mut final_is_a = true;
        match algo {
            ScalingType::Fsr => {
                self.encode_post_pass(
                    &mut encoder,
                    &self.rcas_pipeline,
                    ow,
                    oh,
                    sharpness,
                    1.0,
                    &target.scratch_a,
                    &target.scratch_b,
                );
                final_is_a = false;
            }
            ScalingType::Ls1 if !performance => {
                self.encode_post_pass(
                    &mut encoder,
                    &self.rcas_pipeline,
                    ow,
                    oh,
                    sharpness,
                    1.2,
                    &target.scratch_a,
                    &target.scratch_b,
                );
                final_is_a = false;
            }
            ScalingType::Anime4k => {
                let passes = anime4k_tier.passes();
                for _ in 0..passes {
                    if final_is_a {
                        self.encode_post_pass(
                            &mut encoder,
                            &self.anime4k_pipeline,
                            ow,
                            oh,
                            sharpness,
                            1.0,
                            &target.scratch_a,
                            &target.scratch_b,
                        );
                    } else {
                        self.encode_post_pass(
                            &mut encoder,
                            &self.anime4k_pipeline,
                            ow,
                            oh,
                            sharpness,
                            1.0,
                            &target.scratch_b,
                            &target.scratch_a,
                        );
                    }
                    final_is_a = !final_is_a;
                }
            }
            _ => {}
        }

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

    /// Scale directly into a `GpuOutputTarget` texture with zero CPU readback.
    pub fn scale_into_texture(
        &self,
        target: &mut GpuOutputTarget,
        src: &RgbaFrame,
        algo: ScalingType,
        sharpness: f32,
        performance: bool,
    ) {
        self.process_into_texture(
            target,
            src,
            algo,
            sharpness,
            performance,
            Anime4kTier::Medium,
            false,
            0.5,
            1,
            0.5,
        );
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
            out_stride: out_w as u32,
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
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scale-bg"),
            layout: &self.scale_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: src_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: dst_buf.as_entire_binding() },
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

    /// Full GPU 4-level pyramid (`mip0..3`) LSFG optical flow + synthesis (with CPU readback).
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
        let byte_len = (w * h * 4) as usize;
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
        let out_buf = self.encode_lsfg_4level(
            &mut encoder,
            w,
            h,
            block_size,
            &prev_buf,
            &curr_buf,
            None,
            ui_threshold,
            t,
        );
        encoder.copy_buffer_to_buffer(&out_buf, 0, &readback_buf, 0, byte_len as u64);
        self.queue.submit(Some(encoder.finish()));

        let data = self.readback_buffer(&readback_buf, byte_len)?;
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
            use_ui_mask_buf: 0,
        };
        let flow_vec2: Vec<[f32; 2]> = flow.vectors.iter().map(|v| [v.dx, v.dy]).collect();
        let dummy_mask = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lsfg-dummy-mask"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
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
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("lsfg-bg"),
            layout: &self.lsfg_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: prev_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: curr_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: flow_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: dummy_mask.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: dst_buf.as_entire_binding() },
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
    fn encode_lsfg_4level(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        w: u32,
        h: u32,
        block_size: u32,
        prev_buf: &wgpu::Buffer,
        curr_buf: &wgpu::Buffer,
        ui_mask_opt: Option<&wgpu::Buffer>,
        ui_threshold: f32,
        t: f32,
    ) -> wgpu::Buffer {
        let bs0 = block_size.max(8);
        let dims = [
            (w, h, bs0),
            ((w / 2).max(1), (h / 2).max(1), (bs0 / 2).max(4)),
            ((w / 4).max(1), (h / 4).max(1), (bs0 / 4).max(4)),
            ((w / 8).max(1), (h / 8).max(1), (bs0 / 8).max(4)),
        ];

        let mk = |label: &str, size: u64| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size.max(16),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };

        let dummy_luma = mk("lsfg-dummy-luma", 16);
        let prev_mips = [
            mk("p-l0", (dims[0].0 * dims[0].1 * 4) as u64),
            mk("p-l1", (dims[1].0 * dims[1].1 * 4) as u64),
            mk("p-l2", (dims[2].0 * dims[2].1 * 4) as u64),
            mk("p-l3", (dims[3].0 * dims[3].1 * 4) as u64),
        ];
        let curr_mips = [
            mk("c-l0", (dims[0].0 * dims[0].1 * 4) as u64),
            mk("c-l1", (dims[1].0 * dims[1].1 * 4) as u64),
            mk("c-l2", (dims[2].0 * dims[2].1 * 4) as u64),
            mk("c-l3", (dims[3].0 * dims[3].1 * 4) as u64),
        ];

        // Build 4-level luma pyramid (mip0..3)
        self.encode_pyramid(encoder, w, h, dims[0].0, dims[0].1, true, prev_buf, &dummy_luma, &prev_mips[0]);
        self.encode_pyramid(encoder, w, h, dims[0].0, dims[0].1, true, curr_buf, &dummy_luma, &curr_mips[0]);
        for lvl in 1..4 {
            self.encode_pyramid(
                encoder,
                dims[lvl - 1].0,
                dims[lvl - 1].1,
                dims[lvl].0,
                dims[lvl].1,
                false,
                prev_buf,
                &prev_mips[lvl - 1],
                &prev_mips[lvl],
            );
            self.encode_pyramid(
                encoder,
                dims[lvl - 1].0,
                dims[lvl - 1].1,
                dims[lvl].0,
                dims[lvl].1,
                false,
                curr_buf,
                &curr_mips[lvl - 1],
                &curr_mips[lvl],
            );
        }

        // Coarse-to-fine optical flow from mip3 down to mip0
        let grids: [(u32, u32); 4] = [
            (dims[0].0.div_ceil(dims[0].2).max(1), dims[0].1.div_ceil(dims[0].2).max(1)),
            (dims[1].0.div_ceil(dims[1].2).max(1), dims[1].1.div_ceil(dims[1].2).max(1)),
            (dims[2].0.div_ceil(dims[2].2).max(1), dims[2].1.div_ceil(dims[2].2).max(1)),
            (dims[3].0.div_ceil(dims[3].2).max(1), dims[3].1.div_ceil(dims[3].2).max(1)),
        ];
        let flow_mips = [
            mk("f-l0", (grids[0].0 * grids[0].1 * 8) as u64),
            mk("f-l1", (grids[1].0 * grids[1].1 * 8) as u64),
            mk("f-l2", (grids[2].0 * grids[2].1 * 8) as u64),
            mk("f-l3", (grids[3].0 * grids[3].1 * 8) as u64),
        ];
        self.encode_flow(
            encoder, dims[3].0, dims[3].1, grids[3].0, grids[3].1, grids[3].0, grids[3].1,
            dims[3].2, 4, false, &prev_mips[3], &curr_mips[3], &flow_mips[3], &flow_mips[3],
        );
        for lvl in (0..3).rev() {
            self.encode_flow(
                encoder, dims[lvl].0, dims[lvl].1, grids[lvl].0, grids[lvl].1,
                grids[lvl + 1].0, grids[lvl + 1].1, dims[lvl].2, 2, true,
                &prev_mips[lvl], &curr_mips[lvl], &flow_mips[lvl + 1], &flow_mips[lvl],
            );
        }

        // Synthesis with optional temporal UI mask buffer
        let out_buf = mk("lsfg-4lvl-out", (w * h * 4) as u64);
        let dummy_mask = mk("lsfg-dummy-mask", 16);
        let mask_binding = ui_mask_opt.unwrap_or(&dummy_mask);
        let lsfg_u = LsfgUniforms {
            w,
            h,
            grid_w: grids[0].0,
            grid_h: grids[0].1,
            block_size: dims[0].2,
            t: t.clamp(0.0, 1.0),
            ui_threshold,
            use_ui_mask_buf: u32::from(ui_mask_opt.is_some()),
        };
        let u_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("lsfg-4lvl-u"),
                contents: bytemuck::bytes_of(&lsfg_u),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("lsfg-4lvl-bg"),
            layout: &self.lsfg_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: prev_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: curr_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: flow_mips[0].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: mask_binding.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: out_buf.as_entire_binding() },
            ],
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("lsfg-4lvl-synth"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.lsfg_pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
        out_buf
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_post_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::ComputePipeline,
        w: u32,
        h: u32,
        sharpness: f32,
        strength: f32,
        src: &wgpu::Buffer,
        dst: &wgpu::Buffer,
    ) {
        let stride_px = align_256(w * 4) / 4;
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
                wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: src.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: dst.as_entire_binding() },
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
