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

/// Real GPU compute backend powered by `wgpu` (Vulkan / GL fallback).
pub struct GpuContext {
    pub adapter_name: String,
    pub backend_name: String,
    device: wgpu::Device,
    queue: wgpu::Queue,
    scale_pipeline: wgpu::ComputePipeline,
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

        Ok(Self {
            adapter_name,
            backend_name,
            device,
            queue,
            scale_pipeline,
            lsfg_pipeline,
        })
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

    /// Dispatch any scaling algorithm as a GPU WGSL compute shader.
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

    /// Synthesize an intermediate frame on the GPU using the estimated optical flow field.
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
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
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
                    resource: dst_buf.as_entire_binding(),
                },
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
