use super::*;

impl SwapchainFrameGen {
    #[allow(
        clippy::too_many_arguments,
        reason = "Synthesis submission passes flight slot, bank, swapchain image, wait/signal semaphores, t, and config"
    )]
    pub(super) fn submit_synth_and_blit(
        &mut self,
        dev: &ash::Device,
        queue: vk::Queue,
        slot_idx: usize,
        gen_idx: usize,
        bank: usize,
        gen_sc_img: vk::Image,
        wait_sems: &[vk::Semaphore],
        signal_sems: &[vk::Semaphore],
        t: f32,
        cfg: &LayerConfig,
    ) -> Result<(), String> {
        let prev_synth_layout = self.synth_img.layout;
        let cb = self.flights[slot_idx].cb_synth[gen_idx];
        let fence = self.flights[slot_idx].fence_synth[gen_idx];

        let res = (|| -> Result<(), String> {
            // SAFETY: `wait_flight_slot` ensured `cb` and `fence` are idle.
            unsafe {
                dev.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())
                    .map_err(|e| format!("reset synth cb: {e:?}"))?;
                dev.begin_command_buffer(
                    cb,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| format!("begin synth cb: {e:?}"))?;
            }

            barrier_gpu(dev, cb, &mut self.synth_img, vk::ImageLayout::GENERAL);
            let pc = SynthPush {
                w: self.synth_img.width,
                h: self.synth_img.height,
                t,
                ui_threshold: cfg.ui_threshold,
                sharpness: cfg.sharpness,
                flow_w: self.flow_b[0].width,
                flow_h: self.flow_b[0].height,
            };
            dispatch_kernel(
                dev,
                cb,
                &self.k_synth,
                self.ds_synth[bank],
                bytemuck::bytes_of(&pc),
                pc.w,
                pc.h,
            );

            barrier_gpu(
                dev,
                cb,
                &mut self.synth_img,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            );
            barrier_img(
                dev,
                cb,
                gen_sc_img,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            );

            let blit = [vk::ImageBlit {
                src_subresource: color_subresource(),
                src_offsets: [
                    vk::Offset3D { x: 0, y: 0, z: 0 },
                    vk::Offset3D {
                        x: self.synth_img.width as i32,
                        y: self.synth_img.height as i32,
                        z: 1,
                    },
                ],
                dst_subresource: color_subresource(),
                dst_offsets: [
                    vk::Offset3D { x: 0, y: 0, z: 0 },
                    vk::Offset3D {
                        x: self.extent.width as i32,
                        y: self.extent.height as i32,
                        z: 1,
                    },
                ],
            }];
            // SAFETY: `synth_img` and `gen_sc_img` have identical extents and valid transfer layouts.
            unsafe {
                dev.cmd_blit_image(
                    cb,
                    self.synth_img.image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    gen_sc_img,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &blit,
                    vk::Filter::NEAREST,
                );
            }
            barrier_img(
                dev,
                cb,
                gen_sc_img,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::PRESENT_SRC_KHR,
            );

            // SAFETY: end command buffer cleanly.
            unsafe {
                dev.end_command_buffer(cb)
                    .map_err(|e| format!("end synth cb: {e:?}"))?;
            }

            let stages = vec![vk::PipelineStageFlags::ALL_COMMANDS; wait_sems.len()];
            let cbs = [cb];
            let submit = [vk::SubmitInfo::default()
                .wait_semaphores(wait_sems)
                .wait_dst_stage_mask(&stages)
                .command_buffers(&cbs)
                .signal_semaphores(signal_sems)];
            // SAFETY: all handles in `submit` are valid on `dev` and `fence` is idle.
            unsafe {
                dev.reset_fences(&[fence])
                    .map_err(|e| format!("reset synth fence: {e:?}"))?;
                dev.queue_submit(queue, &submit, fence)
                    .map_err(|e| format!("queue_submit synth: {e:?}"))?;
            }
            Ok(())
        })();

        if res.is_err() {
            self.synth_img.layout = prev_synth_layout;
        } else {
            self.flights[slot_idx].synth_used = gen_idx + 1;
        }
        res
    }
}
