use super::*;

// SAFETY: invoked by Vulkan application per `vkCreateSwapchainKHR` specification.
/// # Safety
/// `device`, `p_create_info`, `p_allocator`, and `p_swapchain` must satisfy the Vulkan API contract.
pub(super) unsafe extern "system" fn layer_create_swapchain_khr(
    device: vk::Device,
    p_create_info: *const vk::SwapchainCreateInfoKHR<'_>,
    p_allocator: *const vk::AllocationCallbacks<'_>,
    p_swapchain: *mut vk::SwapchainKHR,
) -> vk::Result {
    if p_create_info.is_null() || p_swapchain.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    // SAFETY: `device` and `p_create_info` are valid per Vulkan specification.
    let (dev_key, mut modified) = unsafe { (dispatch_key(device), *p_create_info) };
    let Some(ddata) = get_device(dev_key) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    if !ddata.has_swapchain {
        return vk::Result::ERROR_EXTENSION_NOT_PRESENT;
    }

    // Check ALL eligibility prerequisites UP FRONT before mutating `min_image_count` or `present_mode`!
    let qf_ok = ddata
        .queue_family_flags
        .get(ddata.default_queue_family as usize)
        .is_some_and(|f| f.contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE));
    let mut eligible = ddata.config.multiplier > 1
        && qf_ok
        && modified.image_extent.width > 0
        && modified.image_extent.height > 0
        && modified.image_array_layers == 1;

    if eligible && let Some(idata) = get_instance(ddata.instance_key) {
        let mut fmt_props = vk::FormatProperties::default();
        // SAFETY: querying format properties on valid physical device.
        unsafe {
            (idata.inst_fn.get_physical_device_format_properties)(
                ddata.physical_device,
                modified.image_format,
                &mut fmt_props,
            );
        }
        let need_blit = vk::FormatFeatureFlags::BLIT_SRC | vk::FormatFeatureFlags::BLIT_DST;
        let blit_ok = fmt_props.optimal_tiling_features.contains(need_blit);
        eligible = blit_ok && idata.has_surface;

        if eligible {
            let mut caps = vk::SurfaceCapabilitiesKHR::default();
            // SAFETY: querying surface capabilities on valid physical device and surface.
            let rc = unsafe {
                (idata
                    .surface_fn
                    .get_physical_device_surface_capabilities_khr)(
                    ddata.physical_device,
                    modified.surface,
                    &mut caps,
                )
            };
            let want_usage = vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
            if rc != vk::Result::SUCCESS || !caps.supported_usage_flags.contains(want_usage) {
                eligible = false;
            } else {
                modified.image_usage |= want_usage;
                let extra = modified
                    .min_image_count
                    .saturating_add(ddata.config.multiplier.saturating_sub(1));
                modified.min_image_count = if caps.max_image_count > 0 {
                    extra.min(caps.max_image_count)
                } else {
                    extra
                };

                // Query supported surface present modes AND respect `VkSwapchainPresentModesCreateInfoEXT`
                let mut pm_count = 0u32;
                // SAFETY: querying surface present modes count.
                let rc_pm = unsafe {
                    (idata
                        .surface_fn
                        .get_physical_device_surface_present_modes_khr)(
                        ddata.physical_device,
                        modified.surface,
                        &mut pm_count,
                        std::ptr::null_mut(),
                    )
                };
                let mut modes = Vec::new();
                if rc_pm == vk::Result::SUCCESS && pm_count > 0 {
                    modes.resize(pm_count as usize, vk::PresentModeKHR::FIFO);
                    // SAFETY: querying surface present modes list into allocated vector.
                    let rc_list = unsafe {
                        (idata
                            .surface_fn
                            .get_physical_device_surface_present_modes_khr)(
                            ddata.physical_device,
                            modified.surface,
                            &mut pm_count,
                            modes.as_mut_ptr(),
                        )
                    };
                    if rc_list != vk::Result::SUCCESS {
                        modes.clear();
                    }
                }
                // SAFETY: `modified.p_next` is a valid Vulkan `pNext` chain.
                let compat = unsafe { swapchain_compatible_present_modes(modified.p_next) };
                if let Some(compat_modes) = compat {
                    modes.retain(|m| compat_modes.contains(m));
                }

                if let Some(req) = &ddata.config.present_mode {
                    let desired = match req.as_str() {
                        "fifo" => Some(vk::PresentModeKHR::FIFO),
                        "fifo_relaxed" => Some(vk::PresentModeKHR::FIFO_RELAXED),
                        "mailbox" => Some(vk::PresentModeKHR::MAILBOX),
                        "immediate" => Some(vk::PresentModeKHR::IMMEDIATE),
                        _ => None,
                    };
                    if let Some(m) = desired
                        && modes.contains(&m)
                    {
                        modified.present_mode = m;
                    } else if ddata.config.log_enabled {
                        eprintln!(
                            "[rscaling-vk-layer] ignoring unsupported/unknown RSCALING_PRESENT_MODE='{req}'"
                        );
                    }
                } else if modes.contains(&vk::PresentModeKHR::FIFO) {
                    modified.present_mode = vk::PresentModeKHR::FIFO;
                }
            }
        }
    } else {
        eligible = false;
    }

    // Call downstream `vkCreateSwapchainKHR` with NO mutex held (prevents re-entrancy deadlocks!)
    // SAFETY: calling downstream swapchain creation and image enumeration.
    let (res, sc, sc_images) = unsafe {
        let res =
            (ddata.swapchain_fn.create_swapchain_khr)(device, &modified, p_allocator, p_swapchain);
        if res != vk::Result::SUCCESS {
            return res;
        }
        let sc = *p_swapchain;
        let mut count = 0u32;
        let rc_count = (ddata.swapchain_fn.get_swapchain_images_khr)(
            device,
            sc,
            &mut count,
            std::ptr::null_mut(),
        );
        let mut imgs = Vec::new();
        if rc_count == vk::Result::SUCCESS && count > 0 {
            imgs.resize(count as usize, vk::Image::null());
            let rc_imgs = (ddata.swapchain_fn.get_swapchain_images_khr)(
                device,
                sc,
                &mut count,
                imgs.as_mut_ptr(),
            );
            if rc_imgs != vk::Result::SUCCESS {
                imgs.clear();
            }
        }
        (res, sc, imgs)
    };
    if res != vk::Result::SUCCESS {
        return res;
    }

    if eligible && !sc_images.is_empty() {
        let img_count = sc_images.len();
        match SwapchainFrameGen::new(
            &ddata.device,
            &ddata.mem_props,
            ddata.default_queue_family,
            modified.image_extent,
            sc_images,
            modified.present_mode,
            &ddata.config,
        ) {
            Ok(fg) => {
                if ddata.config.log_enabled {
                    eprintln!(
                        "[rscaling-vk-layer] Swapchain {}x{} ready ({img_count} images, mode={:?}, {}x framegen)",
                        modified.image_extent.width,
                        modified.image_extent.height,
                        modified.present_mode,
                        ddata.config.multiplier
                    );
                }
                let replaced = ddata
                    .swapchains
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(vk::Handle::as_raw(sc), Arc::new(Mutex::new(Some(fg))));
                if let Some(old_slot) = replaced
                    && let Some(old_fg) = old_slot.lock().unwrap_or_else(|e| e.into_inner()).take()
                {
                    let mut retired = ddata
                        .retired_semaphores
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    old_fg.destroy(&ddata.device, Some(&mut retired));
                }
            }
            Err(e) => {
                if ddata.config.log_enabled {
                    eprintln!("[rscaling-vk-layer] FrameGen init skipped: {e}");
                }
            }
        }
    }

    vk::Result::SUCCESS
}

// SAFETY: invoked by Vulkan application per `vkDestroySwapchainKHR` specification.
/// # Safety
/// `device`, `swapchain`, and `p_allocator` must satisfy the Vulkan API contract.
pub(super) unsafe extern "system" fn layer_destroy_swapchain_khr(
    device: vk::Device,
    swapchain: vk::SwapchainKHR,
    p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    // SAFETY: `device` is a valid dispatchable handle.
    let dev_key = unsafe { dispatch_key(device) };
    let Some(ddata) = get_device(dev_key) else {
        return;
    };
    if !ddata.has_swapchain {
        return;
    }
    let removed = ddata
        .swapchains
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&vk::Handle::as_raw(swapchain));

    // Lock per-swapchain Option unconditionally (NEVER leaks even if a concurrent thread held an Arc!)
    // and destroy GPU images/pipelines/fences while retiring presentation-wait semaphores to `vkDestroyDevice`.
    if let Some(slot) = removed
        && let Some(fg) = slot.lock().unwrap_or_else(|e| e.into_inner()).take()
    {
        let mut retired = Vec::new();
        fg.destroy(&ddata.device, Some(&mut retired));
        if !retired.is_empty() {
            ddata
                .retired_semaphores
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .extend(retired);
        }
    }
    // SAFETY: layer resources referencing `swapchain` images are freed prior to downstream destroy.
    unsafe { (ddata.swapchain_fn.destroy_swapchain_khr)(device, swapchain, p_allocator) };
}

// SAFETY: invoked by Vulkan application per `vkQueuePresentKHR` specification.
/// # Safety
/// `queue` and `p_present_info` must satisfy the Vulkan API contract.
pub(super) unsafe extern "system" fn layer_queue_present_khr(
    queue: vk::Queue,
    p_present_info: *const vk::PresentInfoKHR<'_>,
) -> vk::Result {
    if p_present_info.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    // SAFETY: `queue` and `p_present_info` are valid per Vulkan specification.
    let (dev_key, pinfo) = unsafe { (dispatch_key(queue), *p_present_info) };
    let Some(ddata) = get_device(dev_key) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    if !ddata.has_swapchain {
        return vk::Result::ERROR_EXTENSION_NOT_PRESENT;
    }

    if ddata.config.multiplier <= 1
        || pinfo.swapchain_count != 1
        || pinfo.p_swapchains.is_null()
        || pinfo.p_image_indices.is_null()
    {
        // SAFETY: passthrough with zero locks held.
        return unsafe { (ddata.swapchain_fn.queue_present_khr)(queue, p_present_info) };
    }

    let qfam_mismatch = ddata
        .queue_families
        .lock()
        .ok()
        .and_then(|m| m.get(&vk::Handle::as_raw(queue)).copied())
        .is_some_and(|qf| qf != ddata.default_queue_family);
    if qfam_mismatch {
        // SAFETY: presenting queue family differs from graphics+compute pool; pass through.
        return unsafe { (ddata.swapchain_fn.queue_present_khr)(queue, p_present_info) };
    }

    // SAFETY: `pinfo.swapchain_count == 1` and pointers were verified non-null above.
    let (sc, idx_real, wait_sems) = unsafe {
        let sc = *pinfo.p_swapchains;
        let idx_real = *pinfo.p_image_indices;
        let sems = if pinfo.wait_semaphore_count > 0 && !pinfo.p_wait_semaphores.is_null() {
            std::slice::from_raw_parts(pinfo.p_wait_semaphores, pinfo.wait_semaphore_count as usize)
        } else {
            &[]
        };
        (sc, idx_real, sems)
    };

    let slot_arc = ddata
        .swapchains
        .lock()
        .ok()
        .and_then(|m| m.get(&vk::Handle::as_raw(sc)).cloned());

    let outcome = if let Some(slot_arc) = slot_arc {
        let mut guard = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(fg) = guard.as_mut() {
            let out = fg.process_present(
                &ddata.device,
                &ddata.swapchain_fn,
                queue,
                sc,
                idx_real,
                wait_sems,
                &ddata.config,
            );
            if ddata.config.log_enabled && fg.frame_count > 0 && fg.frame_count.is_multiple_of(120)
            {
                eprintln!(
                    "[rscaling-vk-layer] real={} generated={} ({}x)",
                    fg.frame_count, fg.gen_count, ddata.config.multiplier
                );
            }
            out
        } else {
            PresentOutcome::Passthrough
        }
    } else {
        PresentOutcome::Passthrough
    };

    // Call final downstream `vkQueuePresentKHR` with ZERO locks held!
    match outcome {
        PresentOutcome::WaitSemaphore(final_sem) => {
            let mut modified = pinfo;
            let wait_arr = [final_sem];
            if final_sem != vk::Semaphore::null() {
                modified.wait_semaphore_count = 1;
                modified.p_wait_semaphores = wait_arr.as_ptr();
            } else {
                modified.wait_semaphore_count = 0;
                modified.p_wait_semaphores = std::ptr::null();
            }
            // SAFETY: `modified` points to live stack array `wait_arr` for the duration of the call.
            unsafe { (ddata.swapchain_fn.queue_present_khr)(queue, &modified) }
        }
        PresentOutcome::Passthrough => {
            // SAFETY: original `wait_sems` were never consumed.
            unsafe { (ddata.swapchain_fn.queue_present_khr)(queue, p_present_info) }
        }
    }
}
