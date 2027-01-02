use super::*;

impl GpuContext {
    #[allow(
        clippy::too_many_arguments,
        reason = "internal wgpu compute pass encoder keeps dimensions, config, and ping-pong buffers explicit"
    )]
    pub(super) fn encode_multipass_scale(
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
    pub(super) fn encode_ui_mask(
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
    pub(super) fn encode_pyramid_and_flow(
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
    pub(super) fn encode_lsfg_synth(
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
    pub(super) fn encode_post_pass(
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
    pub(super) fn encode_pyramid(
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
    pub(super) fn encode_flow(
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

    pub(super) fn readback_buffer(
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
