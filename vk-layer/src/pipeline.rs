//! Async ring-buffered, ping-pong GPU compute pipeline for 4-level dense pyramid optical flow,
//! asymmetric EMA UI mask, and bidirectional frame synthesis directly on the game's `VkDevice`.
#![allow(
    unsafe_code,
    reason = "Vulkan driver dispatch through ash requires unsafe FFI calls"
)]

use std::time::{Duration, Instant};

use ash::vk;

use crate::config::LayerConfig;
use crate::vk_helpers::{
    ComputeKernel, DenseFlowPush, FlowSmoothPush, GpuImage, LumaPyrPush, SynthPush, UiMaskPush,
    alloc_set, barrier_gpu, barrier_img, clear_to_zero, color_subresource, compute_barrier,
    dispatch_kernel, dsl_binding, write_flow_set, write_luma_set, write_storage_3, write_synth_set,
};

const LUMA_PYR_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/luma_pyr.spv"));
const DENSE_FLOW_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/dense_flow.spv"));
const FLOW_SMOOTH_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/flow_smooth.spv"));
const UI_MASK_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/ui_mask.spv"));
const SYNTH_RCAS_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/synth_rcas.spv"));

/// Number of frames kept in flight asynchronously (avoids mid-frame `vkWaitForFences` stalls).
const FLIGHT_SLOTS: usize = 4;
/// Maximum generated frames per real frame (supports multipliers up to 8x).
const MAX_GEN: usize = 7;
/// Vulkan 1.0 core-mandatory format supporting `STORAGE_IMAGE`, `SAMPLED_IMAGE`, linear filter, and `BLIT_SRC`/`BLIT_DST`
/// with zero optional extensions while preserving sRGB shadow precision and HDR > 1.0.
const HDR_FMT: vk::Format = vk::Format::R16G16B16A16_SFLOAT;

/// Outcome of intercepting a single `vkQueuePresentKHR`.
#[derive(Clone, Copy, Debug)]
pub enum PresentOutcome {
    /// Nothing was submitted; the caller's original `wait_sems` were NOT consumed.
    Passthrough,
    /// Capture submitted and consumed the original `wait_sems`; caller must present `idx_real` waiting on this semaphore.
    WaitSemaphore(vk::Semaphore),
}

/// Net-of-sleep non-FIFO soft pacer. Subtracts the layer's own sleep duration from the measured
/// inter-present interval so EMA never enters a positive-feedback loop on uncapped games.
#[derive(Clone, Debug)]
pub struct FramePacer {
    last_arrival: Option<Instant>,
    last_sleep_ns: u64,
    pub ema_interval_ns: f64,
}

impl Default for FramePacer {
    fn default() -> Self {
        Self {
            last_arrival: None,
            last_sleep_ns: 0,
            ema_interval_ns: 16_666_667.0,
        }
    }
}

impl FramePacer {
    /// Record a real frame arrival and return the per-step soft-pace sleep duration (clamped so we
    /// never block an uncapped game thread for more than 45% of its net frame time or 10 ms total).
    pub fn on_arrival(&mut self, now: Instant, mult: u32) -> Duration {
        let raw_ns = self
            .last_arrival
            .map(|prev| now.duration_since(prev).as_nanos() as u64);
        self.last_arrival = Some(now);
        self.update_interval_ns(raw_ns, mult)
    }

    /// Pure arithmetic core of `on_arrival` (directly verifiable by Kani without `clock_gettime`).
    pub fn update_interval_ns(&mut self, raw_ns: Option<u64>, mult: u32) -> Duration {
        if let Some(raw) = raw_ns {
            let net_ns = raw.saturating_sub(self.last_sleep_ns) as f64;
            if (2_000_000.0..=100_000_000.0).contains(&net_ns) {
                self.ema_interval_ns = self.ema_interval_ns * 0.85 + net_ns * 0.15;
            }
        }
        self.last_sleep_ns = 0;

        let gen_steps = f64::from(mult.saturating_sub(1).max(1));
        let max_total_ns = (self.ema_interval_ns * 0.45).min(10_000_000.0);
        let step_ns = (self.ema_interval_ns / f64::from(mult.max(1)))
            .min(max_total_ns / gen_steps)
            .clamp(500_000.0, 8_000_000.0);
        Duration::from_nanos(step_ns as u64)
    }

    pub fn record_slept(&mut self, slept: Duration) {
        self.last_sleep_ns = self.last_sleep_ns.saturating_add(slept.as_nanos() as u64);
    }
}

struct FlightSlot {
    cb_capture: vk::CommandBuffer,
    fence_capture: vk::Fence,
    sem_flow: vk::Semaphore,
    capture_used: bool,
    cb_synth: [vk::CommandBuffer; MAX_GEN],
    fence_synth: [vk::Fence; MAX_GEN],
    sem_acq: [vk::Semaphore; MAX_GEN],
    sem_step: [vk::Semaphore; MAX_GEN],
    synth_used: usize,
    cb_aux: vk::CommandBuffer,
    fence_aux: vk::Fence,
    aux_used: bool,
}

#[derive(Clone, Copy)]
struct LayoutSnapshot {
    frames: [vk::ImageLayout; 2],
    synth_img: vk::ImageLayout,
    ui_mask: vk::ImageLayout,
    dummy: vk::ImageLayout,
    luma_pyr: [[vk::ImageLayout; 4]; 2],
    flow_a: [vk::ImageLayout; 4],
    flow_b: [vk::ImageLayout; 4],
}

/// Owned Vulkan resources cleaned up cleanly even on partial allocation failure.
struct PipelineResources {
    sampler: Option<vk::Sampler>,
    cmd_pool: Option<vk::CommandPool>,
    desc_pool: Option<vk::DescriptorPool>,
    fences: Vec<vk::Fence>,
    semaphores: Vec<vk::Semaphore>,
    kernels: Vec<ComputeKernel>,
    images: Vec<GpuImage>,
}

impl PipelineResources {
    fn new() -> Self {
        Self {
            sampler: None,
            cmd_pool: None,
            desc_pool: None,
            fences: Vec::new(),
            semaphores: Vec::new(),
            kernels: Vec::new(),
            images: Vec::new(),
        }
    }

    fn destroy_all(self, dev: &ash::Device) {
        // SAFETY: caller ensures no active GPU submissions reference any owned handle.
        unsafe {
            for img in &self.images {
                img.destroy(dev);
            }
            for k in &self.kernels {
                k.destroy(dev);
            }
            if let Some(dp) = self.desc_pool {
                dev.destroy_descriptor_pool(dp, None);
            }
            for s in self.semaphores {
                dev.destroy_semaphore(s, None);
            }
            for f in self.fences {
                dev.destroy_fence(f, None);
            }
            if let Some(cp) = self.cmd_pool {
                dev.destroy_command_pool(cp, None);
            }
            if let Some(smp) = self.sampler {
                dev.destroy_sampler(smp, None);
            }
        }
    }
}

/// All persistent GPU resources attached to a single intercepted `VkSwapchainKHR`.
pub struct SwapchainFrameGen {
    pub extent: vk::Extent2D,
    pub swapchain_images: Vec<vk::Image>,
    pub present_mode: vk::PresentModeKHR,
    pub has_prev: bool,
    pub frame_count: u64,
    pub gen_count: u64,
    curr_bank: usize,
    flight_idx: usize,
    last_queue: Option<vk::Queue>,
    image_presented: Vec<bool>,
    /// One presentation-wait semaphore per swapchain image (VUID-vkQueueSubmit-pSignalSemaphores-00067 compliant).
    sem_present: Vec<vk::Semaphore>,
    /// Any internal semaphore unexpectedly handed to `vkQueuePresentKHR` on a synth-submit fallback path,
    /// tracked so it is retired safely at `vkDestroyDevice` instead of destroyed early.
    extra_retired_sems: Vec<vk::Semaphore>,
    flights: [FlightSlot; FLIGHT_SLOTS],
    sampler: vk::Sampler,
    cmd_pool: vk::CommandPool,
    desc_pool: vk::DescriptorPool,
    k_luma: ComputeKernel,
    k_flow: ComputeKernel,
    k_smooth: ComputeKernel,
    k_uimask: ComputeKernel,
    k_synth: ComputeKernel,
    frames: [GpuImage; 2],
    synth_img: GpuImage,
    ui_mask: GpuImage,
    dummy_rgba16f: GpuImage,
    luma_pyr: [[GpuImage; 4]; 2],
    flow_a: [GpuImage; 4],
    flow_b: [GpuImage; 4],
    ds_luma: [[vk::DescriptorSet; 4]; 2],
    ds_flow: [[vk::DescriptorSet; 4]; 2],
    ds_smooth: [[vk::DescriptorSet; 4]; 2],
    ds_uimask: [vk::DescriptorSet; 2],
    ds_synth: [vk::DescriptorSet; 2],
    pacer: FramePacer,
}

impl std::fmt::Debug for SwapchainFrameGen {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SwapchainFrameGen")
            .field("extent", &self.extent)
            .field("images", &self.swapchain_images.len())
            .field("present_mode", &self.present_mode)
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
        present_mode: vk::PresentModeKHR,
        cfg: &LayerConfig,
    ) -> Result<Self, String> {
        let mut owned = PipelineResources::new();
        match Self::build_inner(
            dev,
            mem_props,
            queue_family,
            extent,
            swapchain_images,
            present_mode,
            cfg,
            &mut owned,
        ) {
            Ok(fg) => Ok(fg),
            Err(err) => {
                owned.destroy_all(dev);
                Err(err)
            }
        }
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Rollback-safe constructor passes device, memory properties, swapchain state, and resource tracker"
    )]
    fn build_inner(
        dev: &ash::Device,
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        queue_family: u32,
        extent: vk::Extent2D,
        swapchain_images: Vec<vk::Image>,
        present_mode: vk::PresentModeKHR,
        cfg: &LayerConfig,
        owned: &mut PipelineResources,
    ) -> Result<Self, String> {
        let w = extent.width.max(1);
        let h = extent.height.max(1);
        let fw = ((w as f32 * cfg.flow_scale).round() as u32).max(16).min(w);
        let fh = ((h as f32 * cfg.flow_scale).round() as u32).max(16).min(h);
        let n_sc = swapchain_images.len();

        let sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE);
        // SAFETY: `dev` is valid.
        let sampler = unsafe { dev.create_sampler(&sampler_info, None) }
            .map_err(|e| format!("vkCreateSampler failed: {e:?}"))?;
        owned.sampler = Some(sampler);

        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(queue_family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        // SAFETY: `queue_family` is a valid graphics+compute queue family on `dev`.
        let cmd_pool = unsafe { dev.create_command_pool(&pool_info, None) }
            .map_err(|e| format!("vkCreateCommandPool failed: {e:?}"))?;
        owned.cmd_pool = Some(cmd_pool);

        // Allocate CBs: per flight slot -> 1 capture + MAX_GEN synth + 1 aux recycle/drain
        let total_cbs = (FLIGHT_SLOTS * (2 + MAX_GEN)) as u32;
        let cb_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(cmd_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(total_cbs);
        // SAFETY: `cmd_pool` is valid.
        let cbs = unsafe { dev.allocate_command_buffers(&cb_info) }
            .map_err(|e| format!("vkAllocateCommandBuffers failed: {e:?}"))?;

        let mut cb_iter = cbs.into_iter();
        let mut flight_vec = Vec::with_capacity(FLIGHT_SLOTS);
        for _ in 0..FLIGHT_SLOTS {
            let cb_capture = cb_iter
                .next()
                .ok_or_else(|| "short command buffer allocation".to_string())?;
            let fence_capture = create_signaled_fence(dev, owned)?;
            let sem_flow = create_sem(dev, owned)?;
            let mut cb_synth = [vk::CommandBuffer::null(); MAX_GEN];
            let mut fence_synth = [vk::Fence::null(); MAX_GEN];
            let mut sem_acq = [vk::Semaphore::null(); MAX_GEN];
            let mut sem_step = [vk::Semaphore::null(); MAX_GEN];
            for i in 0..MAX_GEN {
                cb_synth[i] = cb_iter
                    .next()
                    .ok_or_else(|| "short synth command buffer allocation".to_string())?;
                fence_synth[i] = create_signaled_fence(dev, owned)?;
                sem_acq[i] = create_sem(dev, owned)?;
                sem_step[i] = create_sem(dev, owned)?;
            }
            let cb_aux = cb_iter
                .next()
                .ok_or_else(|| "short aux command buffer allocation".to_string())?;
            let fence_aux = create_signaled_fence(dev, owned)?;
            flight_vec.push(FlightSlot {
                cb_capture,
                fence_capture,
                sem_flow,
                capture_used: false,
                cb_synth,
                fence_synth,
                sem_acq,
                sem_step,
                synth_used: 0,
                cb_aux,
                fence_aux,
                aux_used: false,
            });
        }
        let flights: [FlightSlot; FLIGHT_SLOTS] = flight_vec
            .try_into()
            .map_err(|_| "flight slot array length mismatch".to_string())?;

        // One presentation-wait semaphore per swapchain image
        let mut sem_present = Vec::with_capacity(n_sc);
        for _ in 0..n_sc {
            sem_present.push(create_sem(dev, owned)?);
        }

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
        let k_flow = match ComputeKernel::new(
            dev,
            DENSE_FLOW_SPV,
            &[
                dsl_binding(0, vk::DescriptorType::COMBINED_IMAGE_SAMPLER, cs),
                dsl_binding(1, vk::DescriptorType::COMBINED_IMAGE_SAMPLER, cs),
                dsl_binding(2, vk::DescriptorType::COMBINED_IMAGE_SAMPLER, cs),
                dsl_binding(3, vk::DescriptorType::STORAGE_IMAGE, cs),
            ],
            std::mem::size_of::<DenseFlowPush>() as u32,
        ) {
            Ok(k) => k,
            Err(e) => {
                owned.kernels.push(k_luma);
                return Err(e);
            }
        };
        let k_smooth = match ComputeKernel::new(
            dev,
            FLOW_SMOOTH_SPV,
            &[
                dsl_binding(0, vk::DescriptorType::STORAGE_IMAGE, cs),
                dsl_binding(1, vk::DescriptorType::STORAGE_IMAGE, cs),
                dsl_binding(2, vk::DescriptorType::STORAGE_IMAGE, cs),
            ],
            std::mem::size_of::<FlowSmoothPush>() as u32,
        ) {
            Ok(k) => k,
            Err(e) => {
                owned.kernels.extend([k_luma, k_flow]);
                return Err(e);
            }
        };
        let k_uimask = match ComputeKernel::new(
            dev,
            UI_MASK_SPV,
            &[
                dsl_binding(0, vk::DescriptorType::STORAGE_IMAGE, cs),
                dsl_binding(1, vk::DescriptorType::STORAGE_IMAGE, cs),
                dsl_binding(2, vk::DescriptorType::STORAGE_IMAGE, cs),
            ],
            std::mem::size_of::<UiMaskPush>() as u32,
        ) {
            Ok(k) => k,
            Err(e) => {
                owned.kernels.extend([k_luma, k_flow, k_smooth]);
                return Err(e);
            }
        };
        let k_synth = match ComputeKernel::new(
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
        ) {
            Ok(k) => k,
            Err(e) => {
                owned.kernels.extend([k_luma, k_flow, k_smooth, k_uimask]);
                return Err(e);
            }
        };

        let hdr_usage = vk::ImageUsageFlags::STORAGE
            | vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::TRANSFER_DST;
        let flow_usage = vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED;
        let clear_usage = flow_usage | vk::ImageUsageFlags::TRANSFER_DST;
        let mip_dims = [
            (fw, fh),
            ((fw / 2).max(1), (fh / 2).max(1)),
            ((fw / 4).max(1), (fh / 4).max(1)),
            ((fw / 8).max(1), (fh / 8).max(1)),
        ];

        let alloc_imgs = |owned: &mut PipelineResources| -> Result<(), String> {
            owned
                .images
                .push(GpuImage::new(dev, mem_props, w, h, HDR_FMT, hdr_usage)?);
            owned
                .images
                .push(GpuImage::new(dev, mem_props, w, h, HDR_FMT, hdr_usage)?);
            owned
                .images
                .push(GpuImage::new(dev, mem_props, w, h, HDR_FMT, hdr_usage)?);
            owned
                .images
                .push(GpuImage::new(dev, mem_props, w, h, HDR_FMT, clear_usage)?);
            owned
                .images
                .push(GpuImage::new(dev, mem_props, 1, 1, HDR_FMT, clear_usage)?);
            for _bank in 0..2 {
                for (mw, mh) in mip_dims {
                    owned
                        .images
                        .push(GpuImage::new(dev, mem_props, mw, mh, HDR_FMT, flow_usage)?);
                }
            }
            for _ab in 0..2 {
                for (mw, mh) in mip_dims {
                    owned
                        .images
                        .push(GpuImage::new(dev, mem_props, mw, mh, HDR_FMT, flow_usage)?);
                }
            }
            Ok(())
        };
        if let Err(e) = alloc_imgs(owned) {
            owned
                .kernels
                .extend([k_luma, k_flow, k_smooth, k_uimask, k_synth]);
            return Err(e);
        }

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
            .max_sets(32)
            .pool_sizes(&pool_sizes);
        // SAFETY: `dev` is valid.
        let desc_pool = match unsafe { dev.create_descriptor_pool(&dp_info, None) } {
            Ok(dp) => {
                owned.desc_pool = Some(dp);
                dp
            }
            Err(e) => {
                owned
                    .kernels
                    .extend([k_luma, k_flow, k_smooth, k_uimask, k_synth]);
                return Err(format!("vkCreateDescriptorPool failed: {e:?}"));
            }
        };

        let sets_res = (|| -> Result<_, String> {
            let ds_luma = [
                alloc_set_4(dev, desc_pool, k_luma.dsl)?,
                alloc_set_4(dev, desc_pool, k_luma.dsl)?,
            ];
            let ds_flow = [
                alloc_set_4(dev, desc_pool, k_flow.dsl)?,
                alloc_set_4(dev, desc_pool, k_flow.dsl)?,
            ];
            let ds_smooth = [
                alloc_set_4(dev, desc_pool, k_smooth.dsl)?,
                alloc_set_4(dev, desc_pool, k_smooth.dsl)?,
            ];
            let ds_uimask = [
                alloc_set(dev, desc_pool, k_uimask.dsl)?,
                alloc_set(dev, desc_pool, k_uimask.dsl)?,
            ];
            let ds_synth = [
                alloc_set(dev, desc_pool, k_synth.dsl)?,
                alloc_set(dev, desc_pool, k_synth.dsl)?,
            ];
            Ok((ds_luma, ds_flow, ds_smooth, ds_uimask, ds_synth))
        })();
        let (ds_luma, ds_flow, ds_smooth, ds_uimask, ds_synth) = match sets_res {
            Ok(v) => v,
            Err(e) => {
                owned
                    .kernels
                    .extend([k_luma, k_flow, k_smooth, k_uimask, k_synth]);
                return Err(e);
            }
        };

        let mut imgs = owned.images.drain(..);
        let take_img = |it: &mut std::vec::Drain<'_, GpuImage>| -> Result<GpuImage, String> {
            it.next()
                .ok_or_else(|| "missing allocated image".to_string())
        };
        let frames = [take_img(&mut imgs)?, take_img(&mut imgs)?];
        let synth_img = take_img(&mut imgs)?;
        let ui_mask = take_img(&mut imgs)?;
        let dummy_rgba16f = take_img(&mut imgs)?;
        let luma_pyr = [
            [
                take_img(&mut imgs)?,
                take_img(&mut imgs)?,
                take_img(&mut imgs)?,
                take_img(&mut imgs)?,
            ],
            [
                take_img(&mut imgs)?,
                take_img(&mut imgs)?,
                take_img(&mut imgs)?,
                take_img(&mut imgs)?,
            ],
        ];
        let flow_a = [
            take_img(&mut imgs)?,
            take_img(&mut imgs)?,
            take_img(&mut imgs)?,
            take_img(&mut imgs)?,
        ];
        let flow_b = [
            take_img(&mut imgs)?,
            take_img(&mut imgs)?,
            take_img(&mut imgs)?,
            take_img(&mut imgs)?,
        ];
        drop(imgs);

        for bank in 0..2 {
            let prev = 1 - bank;
            for lvl in 0..4 {
                let src_luma = if lvl == 0 {
                    dummy_rgba16f.view
                } else {
                    luma_pyr[bank][lvl - 1].view
                };
                write_luma_set(
                    dev,
                    ds_luma[bank][lvl],
                    sampler,
                    frames[bank].view,
                    src_luma,
                    luma_pyr[bank][lvl].view,
                );
                let coarse_view = if lvl == 3 {
                    dummy_rgba16f.view
                } else {
                    flow_b[lvl + 1].view
                };
                write_flow_set(
                    dev,
                    ds_flow[bank][lvl],
                    sampler,
                    luma_pyr[prev][lvl].view,
                    luma_pyr[bank][lvl].view,
                    coarse_view,
                    flow_a[lvl].view,
                );
                write_storage_3(
                    dev,
                    ds_smooth[bank][lvl],
                    luma_pyr[prev][lvl].view,
                    flow_a[lvl].view,
                    flow_b[lvl].view,
                );
            }
            write_storage_3(
                dev,
                ds_uimask[bank],
                frames[prev].view,
                frames[bank].view,
                ui_mask.view,
            );
            write_synth_set(
                dev,
                ds_synth[bank],
                sampler,
                frames[prev].view,
                frames[bank].view,
                flow_b[0].view,
                ui_mask.view,
                synth_img.view,
            );
        }

        owned.sampler = None;
        owned.cmd_pool = None;
        owned.desc_pool = None;
        owned.fences.clear();
        owned.semaphores.clear();

        Ok(Self {
            extent,
            swapchain_images,
            present_mode,
            has_prev: false,
            frame_count: 0,
            gen_count: 0,
            curr_bank: 0,
            flight_idx: 0,
            last_queue: None,
            image_presented: vec![false; n_sc],
            sem_present,
            extra_retired_sems: Vec::new(),
            flights,
            sampler,
            cmd_pool,
            desc_pool,
            k_luma,
            k_flow,
            k_smooth,
            k_uimask,
            k_synth,
            frames,
            synth_img,
            ui_mask,
            dummy_rgba16f,
            luma_pyr,
            flow_a,
            flow_b,
            ds_luma,
            ds_flow,
            ds_smooth,
            ds_uimask,
            ds_synth,
            pacer: FramePacer::default(),
        })
    }

    fn snapshot_layouts(&self) -> LayoutSnapshot {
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

    fn restore_layouts(&mut self, snap: LayoutSnapshot) {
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

    fn drain_semaphore(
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
    fn recycle_acquired(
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

    fn wait_flight_slot(&mut self, dev: &ash::Device, slot_idx: usize) -> Result<(), String> {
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

    fn wait_all_flights(&mut self, dev: &ash::Device) -> Result<(), String> {
        for s in 0..FLIGHT_SLOTS {
            self.wait_flight_slot(dev, s)?;
        }
        Ok(())
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Capture and optical flow recording receives slot, bank, swapchain image, semaphores, and config"
    )]
    fn submit_capture_and_flow(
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
    fn record_and_submit_capture(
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

    #[allow(
        clippy::too_many_arguments,
        reason = "Synthesis submission passes flight slot, bank, swapchain image, wait/signal semaphores, t, and config"
    )]
    fn submit_synth_and_blit(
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

    /// Wait ONLY on this swapchain's own submitted fences (never `vkDeviceWaitIdle`) and destroy
    /// all GPU images, pipelines, pools, fences, and non-present semaphores immediately.
    ///
    /// Returns the small set of presentation-wait semaphores (`sem_present`, typically 3–6 handles)
    /// to be retired by the caller at `vkDestroyDevice` (`VUID-vkDestroySemaphore-semaphore-05149`),
    /// OR destroys them immediately when `retire_present_sems` is `None` (device teardown / headless test).
    pub fn destroy(
        self,
        dev: &ash::Device,
        mut retire_present_sems: Option<&mut Vec<vk::Semaphore>>,
    ) {
        let mut active_fences = Vec::with_capacity(FLIGHT_SLOTS * (2 + MAX_GEN));
        for slot in &self.flights {
            if slot.capture_used {
                active_fences.push(slot.fence_capture);
            }
            active_fences.extend(slot.fence_synth.iter().copied().take(slot.synth_used));
            if slot.aux_used {
                active_fences.push(slot.fence_aux);
            }
        }
        // SAFETY: wait only for layer-owned fences before destroying owned resources.
        unsafe {
            if !active_fences.is_empty()
                && let Err(e) = dev.wait_for_fences(&active_fences, true, u64::MAX)
            {
                eprintln!("[rscaling-vk-layer] wait_for_fences during destroy: {e:?}");
            }
            for bank in 0..2 {
                self.frames[bank].destroy(dev);
                for img in &self.luma_pyr[bank] {
                    img.destroy(dev);
                }
            }
            for lvl in 0..4 {
                self.flow_a[lvl].destroy(dev);
                self.flow_b[lvl].destroy(dev);
            }
            self.dummy_rgba16f.destroy(dev);
            self.synth_img.destroy(dev);
            self.ui_mask.destroy(dev);
            self.k_luma.destroy(dev);
            self.k_flow.destroy(dev);
            self.k_smooth.destroy(dev);
            self.k_uimask.destroy(dev);
            self.k_synth.destroy(dev);
            dev.destroy_descriptor_pool(self.desc_pool, None);

            // Presentation-wait semaphores may still be pending in WSI until `vkDestroyDevice`.
            if let Some(ref mut retired) = retire_present_sems {
                retired.extend(self.sem_present.iter().copied());
                retired.extend(self.extra_retired_sems.iter().copied());
            } else {
                for s in self.sem_present {
                    dev.destroy_semaphore(s, None);
                }
            }

            for slot in &self.flights {
                if retire_present_sems.is_none()
                    || !self.extra_retired_sems.contains(&slot.sem_flow)
                {
                    dev.destroy_semaphore(slot.sem_flow, None);
                }
                for s in slot.sem_acq {
                    dev.destroy_semaphore(s, None);
                }
                for s in slot.sem_step {
                    if retire_present_sems.is_none() || !self.extra_retired_sems.contains(&s) {
                        dev.destroy_semaphore(s, None);
                    }
                }
                dev.destroy_fence(slot.fence_capture, None);
                for f in slot.fence_synth {
                    dev.destroy_fence(f, None);
                }
                dev.destroy_fence(slot.fence_aux, None);
            }
            dev.destroy_command_pool(self.cmd_pool, None);
            dev.destroy_sampler(self.sampler, None);
        }
    }
}

fn create_signaled_fence(
    dev: &ash::Device,
    owned: &mut PipelineResources,
) -> Result<vk::Fence, String> {
    let info = vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED);
    // SAFETY: `dev` is valid.
    let f = unsafe { dev.create_fence(&info, None) }
        .map_err(|e| format!("vkCreateFence failed: {e:?}"))?;
    owned.fences.push(f);
    Ok(f)
}

fn create_sem(dev: &ash::Device, owned: &mut PipelineResources) -> Result<vk::Semaphore, String> {
    let info = vk::SemaphoreCreateInfo::default();
    // SAFETY: `dev` is valid.
    let s = unsafe { dev.create_semaphore(&info, None) }
        .map_err(|e| format!("vkCreateSemaphore failed: {e:?}"))?;
    owned.semaphores.push(s);
    Ok(s)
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
