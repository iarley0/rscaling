//! GPU-only Vulkan compute pipeline for dense 4-level pyramid Lucas-Kanade optical flow,
//! temporal UI mask, and bidirectional frame synthesis directly on the game's `VkDevice`.
#![allow(
    unsafe_code,
    reason = "Vulkan driver dispatch through ash requires unsafe FFI calls"
)]

use ash::vk;

use crate::config::LayerConfig;
use crate::vk_helpers::{
    ComputeKernel, DenseFlowPush, FlowSmoothPush, GpuImage, LumaPyrPush, SynthPush, UiMaskPush,
    alloc_set, barrier_gpu, barrier_img, color_subresource, compute_barrier, dispatch_kernel,
    dsl_binding, write_flow_set, write_luma_set, write_storage_3, write_synth_set,
};

const LUMA_PYR_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/luma_pyr.spv"));
const DENSE_FLOW_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/dense_flow.spv"));
const FLOW_SMOOTH_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/flow_smooth.spv"));
const UI_MASK_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/ui_mask.spv"));
const SYNTH_RCAS_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/synth_rcas.spv"));

/// Semaphore ring size for presentation sync so a semaphore passed to `vkQueuePresentKHR`
/// is never reused before the presentation engine finishes consuming it.
const SEM_RING: usize = 16;

/// All persistent GPU resources attached to a single intercepted `VkSwapchainKHR`.
pub struct SwapchainFrameGen {
    pub extent: vk::Extent2D,
    pub swapchain_images: Vec<vk::Image>,
    pub has_prev: bool,
    pub frame_count: u64,
    pub gen_count: u64,
    sampler: vk::Sampler,
    cmd_pool: vk::CommandPool,
    cmd_buf: vk::CommandBuffer,
    fence: vk::Fence,
    sem_capture: vk::Semaphore,
    sem_acquire: [vk::Semaphore; SEM_RING],
    sem_gen: [vk::Semaphore; SEM_RING],
    sem_final: [vk::Semaphore; SEM_RING],
    acq_ring_idx: usize,
    gen_ring_idx: usize,
    final_ring_idx: usize,
    desc_pool: vk::DescriptorPool,
    k_luma: ComputeKernel,
    k_flow: ComputeKernel,
    k_smooth: ComputeKernel,
    k_uimask: ComputeKernel,
    k_synth: ComputeKernel,
    prev_img: GpuImage,
    curr_img: GpuImage,
    synth_img: GpuImage,
    ui_mask: GpuImage,
    dummy_r16f: GpuImage,
    dummy_rg16f: GpuImage,
    luma_prev: [GpuImage; 4],
    luma_curr: [GpuImage; 4],
    flow_a: [GpuImage; 4],
    flow_b: [GpuImage; 4],
    ds_luma_prev: [vk::DescriptorSet; 4],
    ds_luma_curr: [vk::DescriptorSet; 4],
    ds_flow: [vk::DescriptorSet; 4],
    ds_smooth: [vk::DescriptorSet; 4],
    ds_uimask: vk::DescriptorSet,
    ds_synth: vk::DescriptorSet,
}

impl std::fmt::Debug for SwapchainFrameGen {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SwapchainFrameGen")
            .field("extent", &self.extent)
            .field("images", &self.swapchain_images.len())
            .field("frame_count", &self.frame_count)
            .field("gen_count", &self.gen_count)
            .finish_non_exhaustive()
    }
}

impl SwapchainFrameGen {
    pub fn new(
        dev: &ash::Device,
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        queue_family: u32,
        extent: vk::Extent2D,
        swapchain_images: Vec<vk::Image>,
        cfg: &LayerConfig,
    ) -> Result<Self, String> {
        let w = extent.width.max(1);
        let h = extent.height.max(1);
        let fw = ((w as f32 * cfg.flow_scale).round() as u32).max(16).min(w);
        let fh = ((h as f32 * cfg.flow_scale).round() as u32).max(16).min(h);

        let sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE);
        // SAFETY: `dev` is valid.
        let sampler = unsafe { dev.create_sampler(&sampler_info, None) }
            .map_err(|e| format!("vkCreateSampler failed: {e:?}"))?;

        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(queue_family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        // SAFETY: `queue_family` is a valid graphics+compute queue family on `dev`.
        let cmd_pool = unsafe { dev.create_command_pool(&pool_info, None) }
            .map_err(|e| format!("vkCreateCommandPool failed: {e:?}"))?;

        let cb_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(cmd_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: `cmd_pool` is valid.
        let cmd_buf = unsafe { dev.allocate_command_buffers(&cb_info) }
            .map_err(|e| format!("vkAllocateCommandBuffers failed: {e:?}"))?[0];

        let fence_info = vk::FenceCreateInfo::default();
        // SAFETY: `dev` is valid.
        let fence = unsafe { dev.create_fence(&fence_info, None) }
            .map_err(|e| format!("vkCreateFence failed: {e:?}"))?;

        let sem_capture = create_sem(dev)?;
        let sem_acquire = create_sem_ring(dev)?;
        let sem_gen = create_sem_ring(dev)?;
        let sem_final = create_sem_ring(dev)?;

        // Build all 5 compute kernels from build-time validated SPIR-V
        let cs = vk::ShaderStageFlags::COMPUTE;
        let k_luma = ComputeKernel::new(
            dev,
            LUMA_PYR_SPV,
            &[
                dsl_binding(0, vk::DescriptorType::COMBINED_IMAGE_SAMPLER, cs),
                dsl_binding(1, vk::DescriptorType::COMBINED_IMAGE_SAMPLER, cs),
                dsl_binding(2, vk::DescriptorType::STORAGE_IMAGE, cs),
            ],
            std::mem::size_of::<LumaPyrPush>() as u32,
        )?;
        let k_flow = ComputeKernel::new(
            dev,
            DENSE_FLOW_SPV,
            &[
                dsl_binding(0, vk::DescriptorType::COMBINED_IMAGE_SAMPLER, cs),
                dsl_binding(1, vk::DescriptorType::COMBINED_IMAGE_SAMPLER, cs),
                dsl_binding(2, vk::DescriptorType::COMBINED_IMAGE_SAMPLER, cs),
                dsl_binding(3, vk::DescriptorType::STORAGE_IMAGE, cs),
            ],
            std::mem::size_of::<DenseFlowPush>() as u32,
        )?;
        let k_smooth = ComputeKernel::new(
            dev,
            FLOW_SMOOTH_SPV,
            &[
                dsl_binding(0, vk::DescriptorType::STORAGE_IMAGE, cs),
                dsl_binding(1, vk::DescriptorType::STORAGE_IMAGE, cs),
                dsl_binding(2, vk::DescriptorType::STORAGE_IMAGE, cs),
            ],
            std::mem::size_of::<FlowSmoothPush>() as u32,
        )?;
        let k_uimask = ComputeKernel::new(
            dev,
            UI_MASK_SPV,
            &[
                dsl_binding(0, vk::DescriptorType::STORAGE_IMAGE, cs),
                dsl_binding(1, vk::DescriptorType::STORAGE_IMAGE, cs),
                dsl_binding(2, vk::DescriptorType::STORAGE_IMAGE, cs),
            ],
            std::mem::size_of::<UiMaskPush>() as u32,
        )?;
        let k_synth = ComputeKernel::new(
            dev,
            SYNTH_RCAS_SPV,
            &[
                dsl_binding(0, vk::DescriptorType::COMBINED_IMAGE_SAMPLER, cs),
                dsl_binding(1, vk::DescriptorType::COMBINED_IMAGE_SAMPLER, cs),
                dsl_binding(2, vk::DescriptorType::COMBINED_IMAGE_SAMPLER, cs),
                dsl_binding(3, vk::DescriptorType::COMBINED_IMAGE_SAMPLER, cs),
                dsl_binding(4, vk::DescriptorType::STORAGE_IMAGE, cs),
            ],
            std::mem::size_of::<SynthPush>() as u32,
        )?;

        // Allocate persistent GPU-local images
        let rgba_usage = vk::ImageUsageFlags::STORAGE
            | vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::TRANSFER_DST;
        let flow_usage = vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED;
        let clear_flow_usage = flow_usage | vk::ImageUsageFlags::TRANSFER_DST;

        let prev_img = GpuImage::new(dev, mem_props, w, h, vk::Format::R8G8B8A8_UNORM, rgba_usage)?;
        let curr_img = GpuImage::new(dev, mem_props, w, h, vk::Format::R8G8B8A8_UNORM, rgba_usage)?;
        let synth_img =
            GpuImage::new(dev, mem_props, w, h, vk::Format::R8G8B8A8_UNORM, rgba_usage)?;
        let ui_mask = GpuImage::new(
            dev,
            mem_props,
            w,
            h,
            vk::Format::R16_SFLOAT,
            clear_flow_usage,
        )?;
        let dummy_r16f = GpuImage::new(
            dev,
            mem_props,
            1,
            1,
            vk::Format::R16_SFLOAT,
            clear_flow_usage,
        )?;
        let dummy_rg16f = GpuImage::new(
            dev,
            mem_props,
            1,
            1,
            vk::Format::R16G16_SFLOAT,
            clear_flow_usage,
        )?;

        let mip_dims = [
            (fw, fh),
            ((fw / 2).max(1), (fh / 2).max(1)),
            ((fw / 4).max(1), (fh / 4).max(1)),
            ((fw / 8).max(1), (fh / 8).max(1)),
        ];
        let luma_prev =
            alloc_pyramid(dev, mem_props, mip_dims, vk::Format::R16_SFLOAT, flow_usage)?;
        let luma_curr =
            alloc_pyramid(dev, mem_props, mip_dims, vk::Format::R16_SFLOAT, flow_usage)?;
        let flow_a = alloc_pyramid(
            dev,
            mem_props,
            mip_dims,
            vk::Format::R16G16_SFLOAT,
            flow_usage,
        )?;
        let flow_b = alloc_pyramid(
            dev,
            mem_props,
            mip_dims,
            vk::Format::R16G16_SFLOAT,
            flow_usage,
        )?;

        // Descriptor pool & pre-written descriptor sets (18 total sets)
        let pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_IMAGE,
                descriptor_count: 64,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                descriptor_count: 64,
            },
        ];
        let dp_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(24)
            .pool_sizes(&pool_sizes);
        // SAFETY: `dev` is valid.
        let desc_pool = unsafe { dev.create_descriptor_pool(&dp_info, None) }
            .map_err(|e| format!("vkCreateDescriptorPool failed: {e:?}"))?;

        let ds_luma_prev = alloc_set_4(dev, desc_pool, k_luma.dsl)?;
        let ds_luma_curr = alloc_set_4(dev, desc_pool, k_luma.dsl)?;
        let ds_flow = alloc_set_4(dev, desc_pool, k_flow.dsl)?;
        let ds_smooth = alloc_set_4(dev, desc_pool, k_smooth.dsl)?;
        let ds_uimask = alloc_set(dev, desc_pool, k_uimask.dsl)?;
        let ds_synth = alloc_set(dev, desc_pool, k_synth.dsl)?;

        // Bind descriptors with zero read/write aliasing (dummy 1x1 views for unused bindings)
        for lvl in 0..4 {
            let src_p = if lvl == 0 {
                dummy_r16f.view
            } else {
                luma_prev[lvl - 1].view
            };
            let src_c = if lvl == 0 {
                dummy_r16f.view
            } else {
                luma_curr[lvl - 1].view
            };
            write_luma_set(
                dev,
                ds_luma_prev[lvl],
                sampler,
                prev_img.view,
                src_p,
                luma_prev[lvl].view,
            );
            write_luma_set(
                dev,
                ds_luma_curr[lvl],
                sampler,
                curr_img.view,
                src_c,
                luma_curr[lvl].view,
            );

            let coarse_view = if lvl == 3 {
                dummy_rg16f.view
            } else {
                flow_b[lvl + 1].view
            };
            write_flow_set(
                dev,
                ds_flow[lvl],
                sampler,
                luma_prev[lvl].view,
                luma_curr[lvl].view,
                coarse_view,
                flow_a[lvl].view,
            );
            write_storage_3(
                dev,
                ds_smooth[lvl],
                luma_curr[lvl].view,
                flow_a[lvl].view,
                flow_b[lvl].view,
            );
        }
        write_storage_3(dev, ds_uimask, prev_img.view, curr_img.view, ui_mask.view);
        write_synth_set(
            dev,
            ds_synth,
            sampler,
            prev_img.view,
            curr_img.view,
            flow_b[0].view,
            ui_mask.view,
            synth_img.view,
        );

        Ok(Self {
            extent,
            swapchain_images,
            has_prev: false,
            frame_count: 0,
            gen_count: 0,
            sampler,
            cmd_pool,
            cmd_buf,
            fence,
            sem_capture,
            sem_acquire,
            sem_gen,
            sem_final,
            acq_ring_idx: 0,
            gen_ring_idx: 0,
            final_ring_idx: 0,
            desc_pool,
            k_luma,
            k_flow,
            k_smooth,
            k_uimask,
            k_synth,
            prev_img,
            curr_img,
            synth_img,
            ui_mask,
            dummy_r16f,
            dummy_rg16f,
            luma_prev,
            luma_curr,
            flow_a,
            flow_b,
            ds_luma_prev,
            ds_luma_curr,
            ds_flow,
            ds_smooth,
            ds_uimask,
            ds_synth,
        })
    }

    /// Execute the full frame-generation cycle for one intercepted `vkQueuePresentKHR`.
    /// Returns the semaphore the caller should wait on when presenting `idx_real`.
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
    ) -> Result<vk::Semaphore, String> {
        let Some(&real_sc_img) = self.swapchain_images.get(idx_real as usize) else {
            return Err("swapchain image index out of bounds".to_string());
        };

        // 1. Copy game's rendered swapchain image -> `curr_img` (VRAM-to-VRAM) and compute dense optical flow.
        // Once this succeeds, `wait_sems` have been consumed by the GPU queue and `sem_capture` is pending.
        self.submit_capture_and_flow(dev, queue, real_sc_img, wait_sems, cfg)?;
        let mut chain_sem = self.sem_capture;

        // 2. If we have a previous frame and multiplier > 1, generate & present `M - 1` intermediate frames.
        if self.has_prev && cfg.multiplier > 1 {
            let mult = cfg.multiplier.clamp(2, 8);
            for step in 1..mult {
                let sem_acq = self.sem_acquire[self.acq_ring_idx];
                self.acq_ring_idx = (self.acq_ring_idx + 1) % SEM_RING;

                let mut idx_gen = 0u32;
                // Bounded 5ms timeout guarantees we NEVER deadlock if swapchain images are busy.
                // SAFETY: `swapchain` and `sem_acq` are valid handles on `dev`.
                let acq = unsafe {
                    (swapchain_fn.acquire_next_image_khr)(
                        dev.handle(),
                        swapchain,
                        5_000_000,
                        sem_acq,
                        vk::Fence::null(),
                        &mut idx_gen,
                    )
                };
                if (acq != vk::Result::SUCCESS && acq != vk::Result::SUBOPTIMAL_KHR)
                    || idx_gen == idx_real
                {
                    break;
                }
                let Some(&gen_sc_img) = self.swapchain_images.get(idx_gen as usize) else {
                    break;
                };

                let sem_g = self.sem_gen[self.gen_ring_idx];
                self.gen_ring_idx = (self.gen_ring_idx + 1) % SEM_RING;

                let t = step as f32 / mult as f32;
                if self
                    .submit_synth_and_blit(
                        dev,
                        queue,
                        gen_sc_img,
                        &[chain_sem, sem_acq],
                        sem_g,
                        t,
                        cfg,
                    )
                    .is_err()
                {
                    break;
                }
                // `chain_sem` was consumed by `submit_synth_and_blit`.
                chain_sem = vk::Semaphore::null();

                // Present generated frame immediately via downstream `vkQueuePresentKHR`.
                let wait_arr = [sem_g];
                let sc_arr = [swapchain];
                let idx_arr = [idx_gen];
                let pinfo = vk::PresentInfoKHR::default()
                    .wait_semaphores(&wait_arr)
                    .swapchains(&sc_arr)
                    .image_indices(&idx_arr);
                // SAFETY: `gen_sc_img` was acquired and transitioned to `PRESENT_SRC_KHR`.
                let pres = unsafe { (swapchain_fn.queue_present_khr)(queue, &pinfo) };
                if pres != vk::Result::SUCCESS && pres != vk::Result::SUBOPTIMAL_KHR {
                    break;
                }
                self.gen_count += 1;
            }
        }

        // 3. Rotate `prev_img <- curr_img` on GPU and produce a fresh ring semaphore for presenting `idx_real`.
        let sem_out = self.sem_final[self.final_ring_idx];
        self.final_ring_idx = (self.final_ring_idx + 1) % SEM_RING;
        if let Err(e) = self.submit_rotate_prev(dev, queue, chain_sem, sem_out) {
            if cfg.log_enabled {
                eprintln!("[rscaling-vk-layer] rotate prev failed: {e}");
            }
            // Return `chain_sem` (if still pending) so caller doesn't re-wait on already-consumed `wait_sems`.
            return Ok(chain_sem);
        }
        self.has_prev = true;
        self.frame_count += 1;

        Ok(sem_out)
    }

    /// Headless offscreen execution test entry point (captures `src_img`, computes 4-level optical flow,
    /// synthesizes into `dst_img`, and rotates `prev_img <- curr_img`).
    pub fn run_offscreen_frame(
        &mut self,
        dev: &ash::Device,
        queue: vk::Queue,
        src_img: vk::Image,
        dst_img: vk::Image,
        t: f32,
        cfg: &LayerConfig,
    ) -> Result<(), String> {
        self.submit_capture_and_flow(dev, queue, src_img, &[], cfg)?;
        let mut chain_sem = self.sem_capture;
        if self.has_prev {
            let sem_g = self.sem_gen[self.gen_ring_idx];
            self.gen_ring_idx = (self.gen_ring_idx + 1) % SEM_RING;
            self.submit_synth_and_blit(dev, queue, dst_img, &[chain_sem], sem_g, t, cfg)?;
            chain_sem = sem_g;
            self.gen_count += 1;
        }
        let sem_out = self.sem_final[self.final_ring_idx];
        self.final_ring_idx = (self.final_ring_idx + 1) % SEM_RING;
        self.submit_rotate_prev(dev, queue, chain_sem, sem_out)?;
        // Drain `sem_out` in offscreen test mode so no semaphore stays signaled.
        let wait_arr = [sem_out];
        let stages = [vk::PipelineStageFlags::ALL_COMMANDS];
        let drain = [vk::SubmitInfo::default()
            .wait_semaphores(&wait_arr)
            .wait_dst_stage_mask(&stages)];
        // SAFETY: `sem_out` was just signaled by `submit_rotate_prev`.
        unsafe {
            dev.reset_fences(&[self.fence])
                .map_err(|e| format!("reset drain fence: {e:?}"))?;
            dev.queue_submit(queue, &drain, self.fence)
                .map_err(|e| format!("drain submit: {e:?}"))?;
            dev.wait_for_fences(&[self.fence], true, 100_000_000)
                .map_err(|e| format!("wait drain fence: {e:?}"))?;
        }
        self.has_prev = true;
        self.frame_count += 1;
        Ok(())
    }

    fn submit_capture_and_flow(
        &mut self,
        dev: &ash::Device,
        queue: vk::Queue,
        real_sc_img: vk::Image,
        wait_sems: &[vk::Semaphore],
        cfg: &LayerConfig,
    ) -> Result<(), String> {
        let cb = self.cmd_buf;
        // SAFETY: fence was waited on after previous submission.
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

        // Transition swapchain image PRESENT_SRC -> TRANSFER_SRC and curr_img -> TRANSFER_DST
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
            &mut self.curr_img,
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
                    x: self.curr_img.width as i32,
                    y: self.curr_img.height as i32,
                    z: 1,
                },
            ],
        }];
        // SAFETY: both images are in matching transfer layouts with valid extents.
        unsafe {
            dev.cmd_blit_image(
                cb,
                real_sc_img,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                self.curr_img.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &blit,
                vk::Filter::LINEAR,
            );
        }

        // Restore swapchain image back to PRESENT_SRC_KHR
        barrier_img(
            dev,
            cb,
            real_sc_img,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::ImageLayout::PRESENT_SRC_KHR,
        );
        barrier_gpu(dev, cb, &mut self.curr_img, vk::ImageLayout::GENERAL);

        // Initialize ui_mask and 1x1 dummy images on very first frame
        if !self.has_prev {
            clear_to_zero(dev, cb, &mut self.ui_mask);
            clear_to_zero(dev, cb, &mut self.dummy_r16f);
            clear_to_zero(dev, cb, &mut self.dummy_rg16f);
        }

        // When previous frame exists, run 4-level Dense Lucas-Kanade Optical Flow + Bilateral Smooth + UI Mask
        if self.has_prev && cfg.multiplier > 1 {
            barrier_gpu(dev, cb, &mut self.prev_img, vk::ImageLayout::GENERAL);
            barrier_gpu(dev, cb, &mut self.ui_mask, vk::ImageLayout::GENERAL);
            barrier_gpu(dev, cb, &mut self.dummy_r16f, vk::ImageLayout::GENERAL);
            barrier_gpu(dev, cb, &mut self.dummy_rg16f, vk::ImageLayout::GENERAL);
            for lvl in 0..4 {
                barrier_gpu(dev, cb, &mut self.luma_prev[lvl], vk::ImageLayout::GENERAL);
                barrier_gpu(dev, cb, &mut self.luma_curr[lvl], vk::ImageLayout::GENERAL);
                barrier_gpu(dev, cb, &mut self.flow_a[lvl], vk::ImageLayout::GENERAL);
                barrier_gpu(dev, cb, &mut self.flow_b[lvl], vk::ImageLayout::GENERAL);
            }

            if cfg.ui_rate > 0 && self.frame_count.is_multiple_of(u64::from(cfg.ui_rate)) {
                let pc = UiMaskPush {
                    w: self.curr_img.width,
                    h: self.curr_img.height,
                    alpha: (0.15 * cfg.ui_rate as f32).clamp(0.05, 0.9),
                    diff_thresh: 0.015,
                };
                dispatch_kernel(
                    dev,
                    cb,
                    &self.k_uimask,
                    self.ds_uimask,
                    bytemuck::bytes_of(&pc),
                    pc.w,
                    pc.h,
                );
            }

            for lvl in 0..4 {
                let (iw, ih) = if lvl == 0 {
                    (self.curr_img.width, self.curr_img.height)
                } else {
                    (
                        self.luma_curr[lvl - 1].width,
                        self.luma_curr[lvl - 1].height,
                    )
                };
                let ow = self.luma_curr[lvl].width;
                let oh = self.luma_curr[lvl].height;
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
                    self.ds_luma_prev[lvl],
                    bytemuck::bytes_of(&pc),
                    ow,
                    oh,
                );
                dispatch_kernel(
                    dev,
                    cb,
                    &self.k_luma,
                    self.ds_luma_curr[lvl],
                    bytemuck::bytes_of(&pc),
                    ow,
                    oh,
                );
                compute_barrier(dev, cb);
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
                    self.ds_flow[lvl],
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
                    self.ds_smooth[lvl],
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
        let sigs = [self.sem_capture];
        let submit = [vk::SubmitInfo::default()
            .wait_semaphores(wait_sems)
            .wait_dst_stage_mask(&stages)
            .command_buffers(&cbs)
            .signal_semaphores(&sigs)];
        // SAFETY: all handles in `submit` are valid on `dev`.
        unsafe {
            dev.reset_fences(&[self.fence])
                .map_err(|e| format!("reset fence: {e:?}"))?;
            dev.queue_submit(queue, &submit, self.fence)
                .map_err(|e| format!("queue_submit capture: {e:?}"))?;
            dev.wait_for_fences(&[self.fence], true, 100_000_000)
                .map_err(|e| format!("wait capture fence: {e:?}"))?;
        }
        Ok(())
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Synthesis submission passes swapchain target, wait/signal semaphores, interpolation t, and config"
    )]
    fn submit_synth_and_blit(
        &mut self,
        dev: &ash::Device,
        queue: vk::Queue,
        gen_sc_img: vk::Image,
        wait_sems_raw: &[vk::Semaphore],
        signal_sem: vk::Semaphore,
        t: f32,
        cfg: &LayerConfig,
    ) -> Result<(), String> {
        let wait_sems: Vec<vk::Semaphore> = wait_sems_raw
            .iter()
            .copied()
            .filter(|&s| s != vk::Semaphore::null())
            .collect();
        let cb = self.cmd_buf;
        // SAFETY: fence was waited on prior to reuse.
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
            self.ds_synth,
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
        // SAFETY: `synth_img` and `gen_sc_img` are in matching transfer layouts.
        unsafe {
            dev.cmd_blit_image(
                cb,
                self.synth_img.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                gen_sc_img,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &blit,
                vk::Filter::LINEAR,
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
        let sigs = [signal_sem];
        let submit = [vk::SubmitInfo::default()
            .wait_semaphores(&wait_sems)
            .wait_dst_stage_mask(&stages)
            .command_buffers(&cbs)
            .signal_semaphores(&sigs)];
        // SAFETY: all handles in `submit` are valid on `dev`.
        unsafe {
            dev.reset_fences(&[self.fence])
                .map_err(|e| format!("reset synth fence: {e:?}"))?;
            dev.queue_submit(queue, &submit, self.fence)
                .map_err(|e| format!("queue_submit synth: {e:?}"))?;
            dev.wait_for_fences(&[self.fence], true, 100_000_000)
                .map_err(|e| format!("wait synth fence: {e:?}"))?;
        }
        Ok(())
    }

    fn submit_rotate_prev(
        &mut self,
        dev: &ash::Device,
        queue: vk::Queue,
        wait_sem: vk::Semaphore,
        signal_sem: vk::Semaphore,
    ) -> Result<(), String> {
        let cb = self.cmd_buf;
        // SAFETY: fence was waited on prior to reuse.
        unsafe {
            dev.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())
                .map_err(|e| format!("reset rotate cb: {e:?}"))?;
            dev.begin_command_buffer(
                cb,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .map_err(|e| format!("begin rotate cb: {e:?}"))?;
        }

        barrier_gpu(
            dev,
            cb,
            &mut self.curr_img,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        );
        barrier_gpu(
            dev,
            cb,
            &mut self.prev_img,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        );

        let copy = [vk::ImageCopy {
            src_subresource: color_subresource(),
            src_offset: vk::Offset3D::default(),
            dst_subresource: color_subresource(),
            dst_offset: vk::Offset3D::default(),
            extent: vk::Extent3D {
                width: self.curr_img.width,
                height: self.curr_img.height,
                depth: 1,
            },
        }];
        // SAFETY: both images have identical format & extent and transfer layouts.
        unsafe {
            dev.cmd_copy_image(
                cb,
                self.curr_img.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                self.prev_img.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &copy,
            );
        }
        barrier_gpu(dev, cb, &mut self.prev_img, vk::ImageLayout::GENERAL);
        barrier_gpu(dev, cb, &mut self.curr_img, vk::ImageLayout::GENERAL);

        // SAFETY: end recording cleanly.
        unsafe {
            dev.end_command_buffer(cb)
                .map_err(|e| format!("end rotate cb: {e:?}"))?;
        }

        let wait_arr = if wait_sem != vk::Semaphore::null() {
            vec![wait_sem]
        } else {
            Vec::new()
        };
        let stages = vec![vk::PipelineStageFlags::ALL_COMMANDS; wait_arr.len()];
        let cbs = [cb];
        let sigs = [signal_sem];
        let submit = [vk::SubmitInfo::default()
            .wait_semaphores(&wait_arr)
            .wait_dst_stage_mask(&stages)
            .command_buffers(&cbs)
            .signal_semaphores(&sigs)];
        // SAFETY: all handles in `submit` are valid on `dev`.
        unsafe {
            dev.reset_fences(&[self.fence])
                .map_err(|e| format!("reset rotate fence: {e:?}"))?;
            dev.queue_submit(queue, &submit, self.fence)
                .map_err(|e| format!("queue_submit rotate: {e:?}"))?;
            dev.wait_for_fences(&[self.fence], true, 100_000_000)
                .map_err(|e| format!("wait rotate fence: {e:?}"))?;
        }
        Ok(())
    }

    pub fn destroy(self, dev: &ash::Device) {
        // SAFETY: wait for device idle before freeing owned swapchain resources.
        unsafe {
            if let Err(e) = dev.device_wait_idle() {
                eprintln!("[rscaling-vk-layer] device_wait_idle during destroy: {e:?}");
            }
            for i in 0..4 {
                self.luma_prev[i].destroy(dev);
                self.luma_curr[i].destroy(dev);
                self.flow_a[i].destroy(dev);
                self.flow_b[i].destroy(dev);
            }
            self.dummy_r16f.destroy(dev);
            self.dummy_rg16f.destroy(dev);
            self.prev_img.destroy(dev);
            self.curr_img.destroy(dev);
            self.synth_img.destroy(dev);
            self.ui_mask.destroy(dev);
            self.k_luma.destroy(dev);
            self.k_flow.destroy(dev);
            self.k_smooth.destroy(dev);
            self.k_uimask.destroy(dev);
            self.k_synth.destroy(dev);
            dev.destroy_descriptor_pool(self.desc_pool, None);
            dev.destroy_semaphore(self.sem_capture, None);
            for s in self.sem_acquire {
                dev.destroy_semaphore(s, None);
            }
            for s in self.sem_gen {
                dev.destroy_semaphore(s, None);
            }
            for s in self.sem_final {
                dev.destroy_semaphore(s, None);
            }
            dev.destroy_fence(self.fence, None);
            dev.destroy_command_pool(self.cmd_pool, None);
            dev.destroy_sampler(self.sampler, None);
        }
    }
}

fn create_sem(dev: &ash::Device) -> Result<vk::Semaphore, String> {
    let info = vk::SemaphoreCreateInfo::default();
    // SAFETY: `dev` is valid.
    unsafe { dev.create_semaphore(&info, None) }
        .map_err(|e| format!("vkCreateSemaphore failed: {e:?}"))
}

fn create_sem_ring(dev: &ash::Device) -> Result<[vk::Semaphore; SEM_RING], String> {
    let mut out = [vk::Semaphore::null(); SEM_RING];
    for slot in &mut out {
        *slot = create_sem(dev)?;
    }
    Ok(out)
}

fn alloc_pyramid(
    dev: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    dims: [(u32, u32); 4],
    format: vk::Format,
    usage: vk::ImageUsageFlags,
) -> Result<[GpuImage; 4], String> {
    Ok([
        GpuImage::new(dev, mem_props, dims[0].0, dims[0].1, format, usage)?,
        GpuImage::new(dev, mem_props, dims[1].0, dims[1].1, format, usage)?,
        GpuImage::new(dev, mem_props, dims[2].0, dims[2].1, format, usage)?,
        GpuImage::new(dev, mem_props, dims[3].0, dims[3].1, format, usage)?,
    ])
}

fn alloc_set_4(
    dev: &ash::Device,
    pool: vk::DescriptorPool,
    dsl: vk::DescriptorSetLayout,
) -> Result<[vk::DescriptorSet; 4], String> {
    Ok([
        alloc_set(dev, pool, dsl)?,
        alloc_set(dev, pool, dsl)?,
        alloc_set(dev, pool, dsl)?,
        alloc_set(dev, pool, dsl)?,
    ])
}

fn clear_to_zero(dev: &ash::Device, cb: vk::CommandBuffer, img: &mut GpuImage) {
    barrier_gpu(dev, cb, img, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
    let clear = vk::ClearColorValue {
        float32: [0.0, 0.0, 0.0, 1.0],
    };
    let range = [vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    }];
    // SAFETY: `img` is in `TRANSFER_DST_OPTIMAL`.
    unsafe {
        dev.cmd_clear_color_image(
            cb,
            img.image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &clear,
            &range,
        );
    }
    barrier_gpu(dev, cb, img, vk::ImageLayout::GENERAL);
}
