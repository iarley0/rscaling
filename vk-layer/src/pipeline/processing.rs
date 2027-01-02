use super::*;

impl SwapchainFrameGen {
    pub(super) fn snapshot_layouts(&self) -> LayoutSnapshot {
        LayoutSnapshot {
            frames: [self.frames[0].layout, self.frames[1].layout],
            synth_img: self.synth_img.layout,
            ui_mask: self.ui_mask.layout,
            dummy: self.dummy_rgba16f.layout,
            luma_pyr: [
                [
                    self.luma_pyr[0][0].layout,
                    self.luma_pyr[0][1].layout,
                    self.luma_pyr[0][2].layout,
                    self.luma_pyr[0][3].layout,
                ],
                [
                    self.luma_pyr[1][0].layout,
                    self.luma_pyr[1][1].layout,
                    self.luma_pyr[1][2].layout,
                    self.luma_pyr[1][3].layout,
                ],
            ],
            flow_a: [
                self.flow_a[0].layout,
                self.flow_a[1].layout,
                self.flow_a[2].layout,
                self.flow_a[3].layout,
            ],
            flow_b: [
                self.flow_b[0].layout,
                self.flow_b[1].layout,
                self.flow_b[2].layout,
                self.flow_b[3].layout,
            ],
        }
    }

    pub(super) fn restore_layouts(&mut self, snap: LayoutSnapshot) {
        self.frames[0].layout = snap.frames[0];
        self.frames[1].layout = snap.frames[1];
        self.synth_img.layout = snap.synth_img;
        self.ui_mask.layout = snap.ui_mask;
        self.dummy_rgba16f.layout = snap.dummy;
        for bank in 0..2 {
            for lvl in 0..4 {
                self.luma_pyr[bank][lvl].layout = snap.luma_pyr[bank][lvl];
            }
        }
        for lvl in 0..4 {
            self.flow_a[lvl].layout = snap.flow_a[lvl];
            self.flow_b[lvl].layout = snap.flow_b[lvl];
        }
    }

    /// Execute the async frame-generation cycle for one intercepted `vkQueuePresentKHR`.
    /// Never falls back to `Passthrough` after `wait_sems` have been consumed by `vkQueueSubmit`.
    #[allow(
        clippy::too_many_arguments,
        reason = "Vulkan present hook forwards device, swapchain dispatch table, queue, image index, semaphores, and config"
    )]
    pub fn process_present(
        &mut self,
        dev: &ash::Device,
        swapchain_fn: &ash::khr::swapchain::DeviceFn,
        queue: vk::Queue,
        swapchain: vk::SwapchainKHR,
        idx_real: u32,
        wait_sems: &[vk::Semaphore],
        cfg: &LayerConfig,
    ) -> PresentOutcome {
        let Some(&real_sc_img) = self.swapchain_images.get(idx_real as usize) else {
            return PresentOutcome::Passthrough;
        };
        let Some(&sem_real_present) = self.sem_present.get(idx_real as usize) else {
            return PresentOutcome::Passthrough;
        };

        let mult = cfg.multiplier.clamp(1, 8);
        let pace_step = self.pacer.on_arrival(Instant::now(), mult);
        let needs_soft_pace = self.present_mode != vk::PresentModeKHR::FIFO
            && self.present_mode != vk::PresentModeKHR::FIFO_RELAXED;

        // Cross-queue guard: if the app switched `VkQueue` within the same family, drain all flight fences
        // so submission-order barriers on shared images never race across queues.
        if self.last_queue.is_some_and(|q| q != queue) && self.wait_all_flights(dev).is_err() {
            return PresentOutcome::Passthrough;
        }
        self.last_queue = Some(queue);

        let slot_idx = self.flight_idx;
        if self.wait_flight_slot(dev, slot_idx).is_err() {
            return PresentOutcome::Passthrough;
        }

        // Acquire up to `mult - 1` extra swapchain images BEFORE submitting `cb_capture` so the exact
        // semaphore graph is known up front (zero orphaned signaled semaphores, per-image present sems!).
        let mut acquired: Vec<(u32, vk::Semaphore)> = Vec::new();
        if self.has_prev && mult > 1 {
            let max_extra = ((mult - 1) as usize).min(MAX_GEN);
            for i in 0..max_extra {
                let sem_acq = self.flights[slot_idx].sem_acq[i];
                let timeout_ns = if i == 0 { 5_000_000 } else { 1_000_000 };
                let mut idx_gen = 0u32;
                // SAFETY: `swapchain` and `sem_acq` are valid handles on `dev`.
                let acq = unsafe {
                    (swapchain_fn.acquire_next_image_khr)(
                        dev.handle(),
                        swapchain,
                        timeout_ns,
                        sem_acq,
                        vk::Fence::null(),
                        &mut idx_gen,
                    )
                };
                if acq != vk::Result::SUCCESS && acq != vk::Result::SUBOPTIMAL_KHR {
                    break;
                }
                let valid = idx_gen != idx_real
                    && (idx_gen as usize) < self.swapchain_images.len()
                    && !acquired.iter().any(|&(g, _)| g == idx_gen);
                if !valid {
                    // Drain `sem_acq` so it is never left signaled (`VUID-vkAcquireNextImageKHR-semaphore-01286`).
                    self.drain_semaphore(dev, queue, slot_idx, sem_acq);
                    break;
                }
                acquired.push((idx_gen, sem_acq));
            }
        }

        let bank = self.curr_bank;
        let cap_signal = if acquired.is_empty() {
            sem_real_present
        } else {
            self.flights[slot_idx].sem_flow
        };

        // 1. Capture `real_sc_img -> frames[bank]` + luma pyramid + dense flow + bilateral smooth + UI mask
        if self
            .submit_capture_and_flow(
                dev,
                queue,
                slot_idx,
                bank,
                real_sc_img,
                wait_sems,
                cap_signal,
                cfg,
            )
            .is_err()
        {
            // `queue_submit` did not succeed -> original `wait_sems` are untouched; safely recycle any acquired images.
            self.recycle_acquired(
                dev,
                swapchain_fn,
                queue,
                swapchain,
                slot_idx,
                &acquired,
                cfg,
            );
            return PresentOutcome::Passthrough;
        }
        self.image_presented[idx_real as usize] = true;

        // From this point on, `wait_sems` HAVE BEEN CONSUMED.
        let mut real_wait_sem = sem_real_present;
        let k = acquired.len();

        // 2. Synthesize & present each acquired intermediate frame `0..k`
        if k > 0 {
            let mut prev_chain = self.flights[slot_idx].sem_flow;
            for (i, &(idx_gen, sem_acq)) in acquired.iter().enumerate() {
                let is_last = i + 1 == k;
                let gen_sc_img = self.swapchain_images[idx_gen as usize];
                let sem_gen_present = self.sem_present[idx_gen as usize];
                let next_chain = if is_last {
                    sem_real_present
                } else {
                    self.flights[slot_idx].sem_step[i]
                };

                let t = (i + 1) as f32 / (k + 1) as f32;
                if self
                    .submit_synth_and_blit(
                        dev,
                        queue,
                        slot_idx,
                        i,
                        bank,
                        gen_sc_img,
                        &[prev_chain, sem_acq],
                        &[sem_gen_present, next_chain],
                        t,
                        cfg,
                    )
                    .is_err()
                {
                    // `prev_chain` is still signaled; hand it to `present(idx_real)` and retire it safely at teardown.
                    real_wait_sem = prev_chain;
                    if !self.extra_retired_sems.contains(&prev_chain) {
                        self.extra_retired_sems.push(prev_chain);
                    }
                    self.recycle_acquired(
                        dev,
                        swapchain_fn,
                        queue,
                        swapchain,
                        slot_idx,
                        &acquired[i..],
                        cfg,
                    );
                    break;
                }
                self.image_presented[idx_gen as usize] = true;
                prev_chain = next_chain;

                let wait_arr = [sem_gen_present];
                let sc_arr = [swapchain];
                let idx_arr = [idx_gen];
                let pinfo = vk::PresentInfoKHR::default()
                    .wait_semaphores(&wait_arr)
                    .swapchains(&sc_arr)
                    .image_indices(&idx_arr);
                // SAFETY: `gen_sc_img` was acquired and transitioned to `PRESENT_SRC_KHR`.
                let pres = unsafe { (swapchain_fn.queue_present_khr)(queue, &pinfo) };
                if pres != vk::Result::SUCCESS && pres != vk::Result::SUBOPTIMAL_KHR {
                    if !is_last {
                        // Recycle any remaining acquired images cleanly and hand `prev_chain` to `idx_real`.
                        real_wait_sem = prev_chain;
                        if !self.extra_retired_sems.contains(&prev_chain) {
                            self.extra_retired_sems.push(prev_chain);
                        }
                        self.recycle_acquired(
                            dev,
                            swapchain_fn,
                            queue,
                            swapchain,
                            slot_idx,
                            &acquired[i + 1..],
                            cfg,
                        );
                    }
                    break;
                }
                self.gen_count += 1;

                if needs_soft_pace {
                    let t0 = Instant::now();
                    std::thread::sleep(pace_step);
                    self.pacer.record_slept(t0.elapsed());
                }
            }
        }

        // Flip ping-pong bank (`prev <- curr` with ZERO GPU image copy!)
        self.curr_bank ^= 1;
        self.has_prev = true;
        self.frame_count += 1;
        self.flight_idx = (self.flight_idx + 1) % FLIGHT_SLOTS;

        PresentOutcome::WaitSemaphore(real_wait_sem)
    }

    /// Headless offscreen execution test entry point (synchronous drain for deterministic readback).
    pub fn run_offscreen_frame(
        &mut self,
        dev: &ash::Device,
        queue: vk::Queue,
        src_img: vk::Image,
        dst_img: vk::Image,
        t: f32,
        cfg: &LayerConfig,
    ) -> Result<(), String> {
        let slot_idx = self.flight_idx;
        self.wait_flight_slot(dev, slot_idx)?;
        let bank = self.curr_bank;
        let sem_cap = self.flights[slot_idx].sem_flow;

        self.submit_capture_and_flow(dev, queue, slot_idx, bank, src_img, &[], sem_cap, cfg)?;
        let mut chain_sem = sem_cap;

        if self.has_prev {
            let sem_g = self.sem_present[0];
            self.submit_synth_and_blit(
                dev,
                queue,
                slot_idx,
                0,
                bank,
                dst_img,
                &[chain_sem],
                &[sem_g],
                t,
                cfg,
            )?;
            chain_sem = sem_g;
            self.gen_count += 1;
        }

        let wait_arr = [chain_sem];
        let stages = [vk::PipelineStageFlags::ALL_COMMANDS];
        let drain = [vk::SubmitInfo::default()
            .wait_semaphores(&wait_arr)
            .wait_dst_stage_mask(&stages)];
        // SAFETY: `chain_sem` was just signaled above and `queue` is valid.
        unsafe {
            dev.queue_submit(queue, &drain, vk::Fence::null())
                .map_err(|e| format!("drain submit: {e:?}"))?;
            dev.queue_wait_idle(queue)
                .map_err(|e| format!("drain wait idle: {e:?}"))?;
        }
        self.curr_bank ^= 1;
        self.has_prev = true;
        self.frame_count += 1;
        self.flight_idx = (self.flight_idx + 1) % FLIGHT_SLOTS;
        Ok(())
    }

    pub(super) fn drain_semaphore(
        &mut self,
        dev: &ash::Device,
        queue: vk::Queue,
        slot_idx: usize,
        sem: vk::Semaphore,
    ) {
        let fence = self.flights[slot_idx].fence_aux;
        if self.flights[slot_idx].aux_used {
            // SAFETY: waiting on previously submitted aux fence before reuse.
            let _wait = unsafe { dev.wait_for_fences(&[fence], true, u64::MAX) };
            self.flights[slot_idx].aux_used = false;
        }
        let wait_arr = [sem];
        let stages = [vk::PipelineStageFlags::ALL_COMMANDS];
        let submit = [vk::SubmitInfo::default()
            .wait_semaphores(&wait_arr)
            .wait_dst_stage_mask(&stages)];
        // SAFETY: consuming signaled semaphore cleanly on `queue`.
        let submitted = unsafe {
            dev.reset_fences(&[fence]).is_ok() && dev.queue_submit(queue, &submit, fence).is_ok()
        };
        if submitted {
            self.flights[slot_idx].aux_used = true;
        }
    }

    /// Safely return acquired swapchain images on an error path, transitioning any never-presented
    /// image from `UNDEFINED -> PRESENT_SRC_KHR` first (`VUID-VkPresentInfoKHR-pImageIndices-01430`).
    #[allow(
        clippy::too_many_arguments,
        reason = "Error-path swapchain image recycler requires device, dispatch table, queue, swapchain, slot, slice, and config"
    )]
    pub(super) fn recycle_acquired(
        &mut self,
        dev: &ash::Device,
        swapchain_fn: &ash::khr::swapchain::DeviceFn,
        queue: vk::Queue,
        swapchain: vk::SwapchainKHR,
        slot_idx: usize,
        acquired: &[(u32, vk::Semaphore)],
        cfg: &LayerConfig,
    ) {
        for &(idx_gen, sem_acq) in acquired {
            let mut present_wait = sem_acq;
            if !self.image_presented[idx_gen as usize] {
                let cb = self.flights[slot_idx].cb_aux;
                let fence = self.flights[slot_idx].fence_aux;
                if self.flights[slot_idx].aux_used {
                    // SAFETY: wait for previous aux submission on this slot.
                    let _wait = unsafe { dev.wait_for_fences(&[fence], true, u64::MAX) };
                    self.flights[slot_idx].aux_used = false;
                }
                let sem_out = self.sem_present[idx_gen as usize];
                let sc_img = self.swapchain_images[idx_gen as usize];
                // SAFETY: recording minimal layout transition `UNDEFINED -> PRESENT_SRC_KHR`.
                let ok = unsafe {
                    dev.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())
                        .is_ok()
                        && dev
                            .begin_command_buffer(
                                cb,
                                &vk::CommandBufferBeginInfo::default()
                                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                            )
                            .is_ok()
                };
                if ok {
                    barrier_img(
                        dev,
                        cb,
                        sc_img,
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::PRESENT_SRC_KHR,
                    );
                    let wait_arr = [sem_acq];
                    let stages = [vk::PipelineStageFlags::ALL_COMMANDS];
                    let cbs = [cb];
                    let sigs = [sem_out];
                    let submit = [vk::SubmitInfo::default()
                        .wait_semaphores(&wait_arr)
                        .wait_dst_stage_mask(&stages)
                        .command_buffers(&cbs)
                        .signal_semaphores(&sigs)];
                    // SAFETY: submitting minimal transition before present recycle.
                    let sub_ok = unsafe {
                        dev.end_command_buffer(cb).is_ok()
                            && dev.reset_fences(&[fence]).is_ok()
                            && dev.queue_submit(queue, &submit, fence).is_ok()
                    };
                    if sub_ok {
                        self.flights[slot_idx].aux_used = true;
                        self.image_presented[idx_gen as usize] = true;
                        present_wait = sem_out;
                    }
                }
            }
            let wait_arr = [present_wait];
            let sc_arr = [swapchain];
            let idx_arr = [idx_gen];
            let recycle = vk::PresentInfoKHR::default()
                .wait_semaphores(&wait_arr)
                .swapchains(&sc_arr)
                .image_indices(&idx_arr);
            // SAFETY: returning acquired swapchain image to presentation engine.
            let rc = unsafe { (swapchain_fn.queue_present_khr)(queue, &recycle) };
            if rc != vk::Result::SUCCESS && rc != vk::Result::SUBOPTIMAL_KHR && cfg.log_enabled {
                eprintln!("[rscaling-vk-layer] recycle present returned {rc:?}");
            }
        }
    }

    pub(super) fn wait_flight_slot(
        &mut self,
        dev: &ash::Device,
        slot_idx: usize,
    ) -> Result<(), String> {
        let slot = &mut self.flights[slot_idx];
        let mut fences = Vec::with_capacity(2 + MAX_GEN);
        if slot.capture_used {
            fences.push(slot.fence_capture);
        }
        fences.extend(slot.fence_synth.iter().copied().take(slot.synth_used));
        if slot.aux_used {
            fences.push(slot.fence_aux);
        }
        if !fences.is_empty() {
            // SAFETY: all fences belong to `dev` and were submitted in this flight slot.
            unsafe {
                dev.wait_for_fences(&fences, true, u64::MAX)
                    .map_err(|e| format!("wait flight slot fences: {e:?}"))?;
            }
        }
        slot.capture_used = false;
        slot.synth_used = 0;
        slot.aux_used = false;
        Ok(())
    }

    pub(super) fn wait_all_flights(&mut self, dev: &ash::Device) -> Result<(), String> {
        for s in 0..FLIGHT_SLOTS {
            self.wait_flight_slot(dev, s)?;
        }
        Ok(())
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Capture and optical flow recording receives slot, bank, swapchain image, semaphores, and config"
    )]
    pub(super) fn submit_capture_and_flow(
        &mut self,
        dev: &ash::Device,
        queue: vk::Queue,
        slot_idx: usize,
        bank: usize,
        real_sc_img: vk::Image,
        wait_sems: &[vk::Semaphore],
        signal_sem: vk::Semaphore,
        cfg: &LayerConfig,
    ) -> Result<(), String> {
        let layout_snap = self.snapshot_layouts();
        let res = self.record_and_submit_capture(
            dev,
            queue,
            slot_idx,
            bank,
            real_sc_img,
            wait_sems,
            signal_sem,
            cfg,
        );
        if res.is_err() {
            self.restore_layouts(layout_snap);
        }
        res
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Internal capture recording helper shares capture parameters cleanly for layout rollback"
    )]
    pub(super) fn record_and_submit_capture(
        &mut self,
        dev: &ash::Device,
        queue: vk::Queue,
        slot_idx: usize,
        bank: usize,
        real_sc_img: vk::Image,
        wait_sems: &[vk::Semaphore],
        signal_sem: vk::Semaphore,
        cfg: &LayerConfig,
    ) -> Result<(), String> {
        let cb = self.flights[slot_idx].cb_capture;
        let fence = self.flights[slot_idx].fence_capture;
        // SAFETY: `wait_flight_slot` ensured `cb` and `fence` are idle.
        unsafe {
            dev.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())
                .map_err(|e| format!("reset cb: {e:?}"))?;
            dev.begin_command_buffer(
                cb,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .map_err(|e| format!("begin cb: {e:?}"))?;
        }

        barrier_img(
            dev,
            cb,
            real_sc_img,
            vk::ImageLayout::PRESENT_SRC_KHR,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        );
        barrier_gpu(
            dev,
            cb,
            &mut self.frames[bank],
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        );

        let blit = [vk::ImageBlit {
            src_subresource: color_subresource(),
            src_offsets: [
                vk::Offset3D { x: 0, y: 0, z: 0 },
                vk::Offset3D {
                    x: self.extent.width as i32,
                    y: self.extent.height as i32,
                    z: 1,
                },
            ],
            dst_subresource: color_subresource(),
            dst_offsets: [
                vk::Offset3D { x: 0, y: 0, z: 0 },
                vk::Offset3D {
                    x: self.frames[bank].width as i32,
                    y: self.frames[bank].height as i32,
                    z: 1,
                },
            ],
        }];
        // SAFETY: 1:1 extent blit with NEAREST avoids requiring `SAMPLED_IMAGE_FILTER_LINEAR` on swapchain format.
        unsafe {
            dev.cmd_blit_image(
                cb,
                real_sc_img,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                self.frames[bank].image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &blit,
                vk::Filter::NEAREST,
            );
        }

        barrier_img(
            dev,
            cb,
            real_sc_img,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::ImageLayout::PRESENT_SRC_KHR,
        );
        barrier_gpu(dev, cb, &mut self.frames[bank], vk::ImageLayout::GENERAL);

        if !self.has_prev {
            clear_to_zero(dev, cb, &mut self.ui_mask);
            clear_to_zero(dev, cb, &mut self.dummy_rgba16f);
        }

        for img in &mut self.luma_pyr[bank] {
            barrier_gpu(dev, cb, img, vk::ImageLayout::GENERAL);
        }
        compute_barrier(dev, cb);

        for lvl in 0..4 {
            let (iw, ih) = if lvl == 0 {
                (self.frames[bank].width, self.frames[bank].height)
            } else {
                (
                    self.luma_pyr[bank][lvl - 1].width,
                    self.luma_pyr[bank][lvl - 1].height,
                )
            };
            let ow = self.luma_pyr[bank][lvl].width;
            let oh = self.luma_pyr[bank][lvl].height;
            let pc = LumaPyrPush {
                in_w: iw,
                in_h: ih,
                out_w: ow,
                out_h: oh,
                from_rgba: u32::from(lvl == 0),
            };
            dispatch_kernel(
                dev,
                cb,
                &self.k_luma,
                self.ds_luma[bank][lvl],
                bytemuck::bytes_of(&pc),
                ow,
                oh,
            );
            compute_barrier(dev, cb);
        }

        if self.has_prev && cfg.multiplier > 1 {
            let prev = 1 - bank;
            barrier_gpu(dev, cb, &mut self.frames[prev], vk::ImageLayout::GENERAL);
            barrier_gpu(dev, cb, &mut self.ui_mask, vk::ImageLayout::GENERAL);
            barrier_gpu(dev, cb, &mut self.dummy_rgba16f, vk::ImageLayout::GENERAL);
            for lvl in 0..4 {
                barrier_gpu(
                    dev,
                    cb,
                    &mut self.luma_pyr[prev][lvl],
                    vk::ImageLayout::GENERAL,
                );
                barrier_gpu(dev, cb, &mut self.flow_a[lvl], vk::ImageLayout::GENERAL);
                barrier_gpu(dev, cb, &mut self.flow_b[lvl], vk::ImageLayout::GENERAL);
            }

            if cfg.ui_rate > 0 && self.frame_count.is_multiple_of(u64::from(cfg.ui_rate)) {
                let pc = UiMaskPush {
                    w: self.frames[bank].width,
                    h: self.frames[bank].height,
                    alpha_static: (0.06 * cfg.ui_rate as f32).clamp(0.03, 0.25),
                    alpha_move: 0.65,
                    diff_thresh: 0.015,
                };
                dispatch_kernel(
                    dev,
                    cb,
                    &self.k_uimask,
                    self.ds_uimask[bank],
                    bytemuck::bytes_of(&pc),
                    pc.w,
                    pc.h,
                );
            }

            for lvl in (0..4).rev() {
                let w = self.flow_a[lvl].width;
                let h = self.flow_a[lvl].height;
                let (cw, ch) = if lvl == 3 {
                    (w, h)
                } else {
                    (self.flow_b[lvl + 1].width, self.flow_b[lvl + 1].height)
                };
                let pc_flow = DenseFlowPush {
                    w,
                    h,
                    coarse_w: cw,
                    coarse_h: ch,
                    use_coarse: u32::from(lvl < 3),
                    iters: if lvl == 0 { 2 } else { 3 },
                };
                dispatch_kernel(
                    dev,
                    cb,
                    &self.k_flow,
                    self.ds_flow[bank][lvl],
                    bytemuck::bytes_of(&pc_flow),
                    w,
                    h,
                );
                compute_barrier(dev, cb);

                let pc_smooth = FlowSmoothPush { w, h };
                dispatch_kernel(
                    dev,
                    cb,
                    &self.k_smooth,
                    self.ds_smooth[bank][lvl],
                    bytemuck::bytes_of(&pc_smooth),
                    w,
                    h,
                );
                compute_barrier(dev, cb);
            }
        }

        // SAFETY: command buffer recording ends cleanly.
        unsafe {
            dev.end_command_buffer(cb)
                .map_err(|e| format!("end cb: {e:?}"))?;
        }

        let stages = vec![vk::PipelineStageFlags::ALL_COMMANDS; wait_sems.len()];
        let cbs = [cb];
        let sigs = [signal_sem];
        let submit = [vk::SubmitInfo::default()
            .wait_semaphores(wait_sems)
            .wait_dst_stage_mask(&stages)
            .command_buffers(&cbs)
            .signal_semaphores(&sigs)];
        // SAFETY: all handles in `submit` are valid on `dev` and `fence` is idle.
        unsafe {
            dev.reset_fences(&[fence])
                .map_err(|e| format!("reset fence: {e:?}"))?;
            dev.queue_submit(queue, &submit, fence)
                .map_err(|e| format!("queue_submit capture: {e:?}"))?;
        }
        self.flights[slot_idx].capture_used = true;
        Ok(())
    }
}

mod synth;
