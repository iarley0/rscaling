//! End-to-end headless Vulkan GPU test for all 5 SPIR-V compute kernels in `SwapchainFrameGen`.
//! Uploads two shifted synthetic frames (`prev` at x=24, `curr` at x=36), runs the full
//! 4-level Dense Lucas-Kanade Optical Flow + Bilateral Smooth + UI Mask + Bidirectional Synthesis
//! pipeline on the host Vulkan GPU, and reads back the synthesized `t = 0.5` midpoint image.
#![allow(
    unsafe_code,
    clippy::expect_used,
    reason = "Headless Vulkan GPU integration test invokes ash Vulkan commands directly"
)]

use ash::vk;
use rscaling_vk_layer::config::LayerConfig;
use rscaling_vk_layer::pipeline::SwapchainFrameGen;

fn find_mem(
    props: &vk::PhysicalDeviceMemoryProperties,
    bits: u32,
    req: vk::MemoryPropertyFlags,
) -> Option<u32> {
    (0..props.memory_type_count).find(|&i| {
        (bits & (1 << i)) != 0 && props.memory_types[i as usize].property_flags.contains(req)
    })
}

fn make_rgba_image(
    dev: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    w: u32,
    h: u32,
) -> Result<(vk::Image, vk::DeviceMemory), String> {
    let info = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(vk::Format::R8G8B8A8_UNORM)
        .extent(vk::Extent3D {
            width: w,
            height: h,
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED);
    // SAFETY: `dev` is a valid test Vulkan device and all create/alloc descriptors are valid.
    unsafe {
        let img = dev
            .create_image(&info, None)
            .map_err(|e| format!("{e:?}"))?;
        let reqs = dev.get_image_memory_requirements(img);
        let mt = find_mem(
            mem_props,
            reqs.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )
        .ok_or("no DEVICE_LOCAL memory")?;
        let mem = dev
            .allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(reqs.size)
                    .memory_type_index(mt),
                None,
            )
            .map_err(|e| format!("{e:?}"))?;
        dev.bind_image_memory(img, mem, 0)
            .map_err(|e| format!("{e:?}"))?;
        Ok((img, mem))
    }
}

fn make_staging_buf(
    dev: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    size: u64,
) -> Result<(vk::Buffer, vk::DeviceMemory), String> {
    // SAFETY: `dev` is a valid test Vulkan device and buffer allocation parameters are valid.
    unsafe {
        let buf = dev
            .create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size)
                    .usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )
            .map_err(|e| format!("{e:?}"))?;
        let reqs = dev.get_buffer_memory_requirements(buf);
        let mt = find_mem(
            mem_props,
            reqs.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )
        .ok_or("no HOST_VISIBLE memory")?;
        let mem = dev
            .allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(reqs.size)
                    .memory_type_index(mt),
                None,
            )
            .map_err(|e| format!("{e:?}"))?;
        dev.bind_buffer_memory(buf, mem, 0)
            .map_err(|e| format!("{e:?}"))?;
        Ok((buf, mem))
    }
}

fn paint_moving_box(w: u32, h: u32, box_x: u32) -> Vec<u8> {
    let mut data = vec![24u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let idx = ((y * w + x) * 4) as usize;
            data[idx] = 20;
            data[idx + 1] = 24;
            data[idx + 2] = 30;
            data[idx + 3] = 255;
            if (box_x..box_x + 24).contains(&x) && (20..44).contains(&y) {
                let lx = (x - box_x) as f32 / 24.0;
                let ly = (y - 20) as f32 / 24.0;
                data[idx] = (180.0 + 70.0 * lx) as u8;
                data[idx + 1] = (160.0 + 80.0 * ly) as u8;
                data[idx + 2] = 220;
                data[idx + 3] = 255;
            }
        }
    }
    data
}

#[test]
fn spirv_framegen_pipeline_synthesizes_midpoint_on_vulkan_gpu() {
    // SAFETY: loading system Vulkan ICD and creating a temporary headless test device.
    // `_entry` must stay alive until after `instance.destroy_instance` so `libvulkan.so.1` stays loaded.
    let (_entry, instance, dev, queue, mem_props, qf) = unsafe {
        let Ok(entry) = ash::Entry::load() else {
            return;
        };
        let app = vk::ApplicationInfo::default().api_version(vk::make_api_version(0, 1, 0, 0));
        let Ok(instance) = entry.create_instance(
            &vk::InstanceCreateInfo::default().application_info(&app),
            None,
        ) else {
            return;
        };
        let Ok(pdevs) = instance.enumerate_physical_devices() else {
            instance.destroy_instance(None);
            return;
        };
        let Some(&pdev) = pdevs.first() else {
            instance.destroy_instance(None);
            return;
        };
        let qprops = instance.get_physical_device_queue_family_properties(pdev);
        let want = vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE;
        let Some(qf_idx) = qprops.iter().position(|q| q.queue_flags.contains(want)) else {
            instance.destroy_instance(None);
            return;
        };
        let qf = qf_idx as u32;
        let prio = [1.0f32];
        let qci = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(qf)
            .queue_priorities(&prio)];
        let Ok(dev) = instance.create_device(
            pdev,
            &vk::DeviceCreateInfo::default().queue_create_infos(&qci),
            None,
        ) else {
            instance.destroy_instance(None);
            return;
        };
        let queue = dev.get_device_queue(qf, 0);
        let mem_props = instance.get_physical_device_memory_properties(pdev);
        (entry, instance, dev, queue, mem_props, qf)
    };

    let (w, h) = (128u32, 64u32);
    let byte_len = u64::from(w * h * 4);
    let (src_img, src_mem) = make_rgba_image(&dev, &mem_props, w, h).expect("create src image");
    let (dst_img, dst_mem) = make_rgba_image(&dev, &mem_props, w, h).expect("create dst image");
    let (stg_buf, stg_mem) = make_staging_buf(&dev, &mem_props, byte_len).expect("create staging");

    // SAFETY: `dev` and `qf` are valid.
    let (cmd_pool, cb) = unsafe {
        let pool = dev
            .create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(qf)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
            .expect("create cmd pool");
        let cb = dev
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
            .expect("alloc cb")[0];
        (pool, cb)
    };

    let upload_as_present_src = |pixels: &[u8]| {
        // SAFETY: staging buffer size matches `pixels.len()` and image layout transitions are synchronized.
        unsafe {
            let ptr = dev
                .map_memory(stg_mem, 0, byte_len, vk::MemoryMapFlags::empty())
                .expect("map");
            std::ptr::copy_nonoverlapping(pixels.as_ptr(), ptr.cast::<u8>(), pixels.len());
            dev.unmap_memory(stg_mem);

            dev.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())
                .expect("reset cb");
            dev.begin_command_buffer(
                cb,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .expect("begin cb");
            let sub = vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            };
            let to_dst = [vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .image(src_img)
                .subresource_range(sub)
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)];
            dev.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &to_dst,
            );
            let region = [vk::BufferImageCopy {
                buffer_offset: 0,
                buffer_row_length: 0,
                buffer_image_height: 0,
                image_subresource: vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                },
                image_offset: vk::Offset3D::default(),
                image_extent: vk::Extent3D {
                    width: w,
                    height: h,
                    depth: 1,
                },
            }];
            dev.cmd_copy_buffer_to_image(
                cb,
                stg_buf,
                src_img,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &region,
            );
            let to_pres = [vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
                .image(src_img)
                .subresource_range(sub)
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::MEMORY_READ)];
            dev.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &to_pres,
            );
            dev.end_command_buffer(cb).expect("end cb");
            let cbs = [cb];
            dev.queue_submit(
                queue,
                &[vk::SubmitInfo::default().command_buffers(&cbs)],
                vk::Fence::null(),
            )
            .expect("submit upload");
            dev.queue_wait_idle(queue).expect("wait upload");
        }
    };

    let cfg = LayerConfig {
        multiplier: 2,
        flow_scale: 0.5,
        sharpness: 0.25,
        ui_threshold: 0.8,
        ui_rate: 1,
        present_mode: None,
        log_enabled: false,
    };
    let mut fg = SwapchainFrameGen::new(
        &dev,
        &mem_props,
        qf,
        vk::Extent2D {
            width: w,
            height: h,
        },
        vec![src_img, dst_img],
        vk::PresentModeKHR::FIFO,
        &cfg,
    )
    .expect("init SwapchainFrameGen");

    let f0 = paint_moving_box(w, h, 24);
    upload_as_present_src(&f0);
    fg.run_offscreen_frame(&dev, queue, src_img, dst_img, 0.5, &cfg)
        .expect("run frame 0");
    assert_eq!(fg.frame_count, 1);
    assert_eq!(fg.gen_count, 0);

    let f1 = paint_moving_box(w, h, 36);
    upload_as_present_src(&f1);
    fg.run_offscreen_frame(&dev, queue, src_img, dst_img, 0.5, &cfg)
        .expect("run frame 1");
    assert_eq!(fg.frame_count, 2);
    assert_eq!(fg.gen_count, 1);

    let readback_dst = |out: &mut [u8]| {
        // SAFETY: copying `dst_img` to host-coherent staging buffer after queue sync.
        unsafe {
            dev.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())
                .expect("reset readback cb");
            dev.begin_command_buffer(
                cb,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .expect("begin readback cb");
            let sub = vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            };
            let to_src = [vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::PRESENT_SRC_KHR)
                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .image(dst_img)
                .subresource_range(sub)
                .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ)];
            dev.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &to_src,
            );
            let region = [vk::BufferImageCopy {
                buffer_offset: 0,
                buffer_row_length: 0,
                buffer_image_height: 0,
                image_subresource: vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                },
                image_offset: vk::Offset3D::default(),
                image_extent: vk::Extent3D {
                    width: w,
                    height: h,
                    depth: 1,
                },
            }];
            dev.cmd_copy_image_to_buffer(
                cb,
                dst_img,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                stg_buf,
                &region,
            );
            dev.end_command_buffer(cb).expect("end readback cb");
            let cbs = [cb];
            dev.queue_submit(
                queue,
                &[vk::SubmitInfo::default().command_buffers(&cbs)],
                vk::Fence::null(),
            )
            .expect("submit readback");
            dev.queue_wait_idle(queue).expect("wait readback");

            let ptr = dev
                .map_memory(stg_mem, 0, byte_len, vk::MemoryMapFlags::empty())
                .expect("map readback");
            std::ptr::copy_nonoverlapping(ptr.cast::<u8>(), out.as_mut_ptr(), out.len());
            dev.unmap_memory(stg_mem);
        }
    };

    let mut out = vec![0u8; byte_len as usize];
    readback_dst(&mut out);

    // Strict motion-compensation checks (a naive 50/50 zero-flow blend yields R~113 at x=33 and R~104 at x=27, failing BOTH!):
    let center_idx = ((32 * w + 42) * 4) as usize;
    let bg_idx = ((8 * w + 8) * 4) as usize;
    let mid_left_idx = ((32 * w + 33) * 4) as usize;
    let trail_idx = ((32 * w + 27) * 4) as usize;
    assert!(
        out[center_idx] > 165 && out[center_idx + 2] > 180,
        "expected bright synthesized box center at x=42, got {:?}",
        &out[center_idx..center_idx + 4]
    );
    assert!(
        out[mid_left_idx] > 160,
        "expected motion-warped bright pixel at x=33 (>160 vs naive blend ~113), got {:?}",
        &out[mid_left_idx..mid_left_idx + 4]
    );
    assert!(
        out[trail_idx] < 60,
        "expected uncovered dark trailing background at x=27 (<60 vs naive blend ~104), got {:?}",
        &out[trail_idx..trail_idx + 4]
    );
    assert!(
        out[bg_idx] < 50 && out[bg_idx + 1] < 50,
        "expected dark background, got {:?}",
        &out[bg_idx..bg_idx + 4]
    );

    // Run Frame 2 (`box_x = 48`) and read back pixels to verify the second ping-pong bank (`curr_bank = 0`) end-to-end!
    // Midpoint between x=36..60 and x=48..72 is x=42..66 (center at x=54, warped left edge at x=45, uncovered trail at x=39).
    let f2 = paint_moving_box(w, h, 48);
    upload_as_present_src(&f2);
    fg.run_offscreen_frame(&dev, queue, src_img, dst_img, 0.5, &cfg)
        .expect("run frame 2");
    assert_eq!(fg.frame_count, 3);
    assert_eq!(fg.gen_count, 2);
    readback_dst(&mut out);
    let b0_mid_idx = ((32 * w + 45) * 4) as usize;
    let b0_trail_idx = ((32 * w + 39) * 4) as usize;
    assert!(
        out[b0_mid_idx] > 160,
        "bank-0 expected motion-warped bright pixel at x=45 (>160), got {:?}",
        &out[b0_mid_idx..b0_mid_idx + 4]
    );
    assert!(
        out[b0_trail_idx] < 60,
        "bank-0 expected uncovered dark trailing background at x=39 (<60), got {:?}",
        &out[b0_trail_idx..b0_trail_idx + 4]
    );

    fg.destroy(&dev, None);
    // SAFETY: `fg.destroy` waited for all layer fences and `readback_dst` waited for queue idle; freeing test handles.
    unsafe {
        dev.destroy_command_pool(cmd_pool, None);
        dev.destroy_buffer(stg_buf, None);
        dev.free_memory(stg_mem, None);
        dev.destroy_image(src_img, None);
        dev.free_memory(src_mem, None);
        dev.destroy_image(dst_img, None);
        dev.free_memory(dst_mem, None);
        dev.destroy_device(None);
        instance.destroy_instance(None);
    }
}
