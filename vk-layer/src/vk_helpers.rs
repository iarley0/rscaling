//! Low-level Vulkan resource, compute pipeline, descriptor, and barrier helpers for the layer.
#![allow(
    unsafe_code,
    reason = "Vulkan resource creation and command recording through ash require unsafe FFI calls"
)]

use ash::vk;
use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct LumaPyrPush {
    pub in_w: u32,
    pub in_h: u32,
    pub out_w: u32,
    pub out_h: u32,
    pub from_rgba: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct DenseFlowPush {
    pub w: u32,
    pub h: u32,
    pub coarse_w: u32,
    pub coarse_h: u32,
    pub use_coarse: u32,
    pub iters: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct FlowSmoothPush {
    pub w: u32,
    pub h: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct UiMaskPush {
    pub w: u32,
    pub h: u32,
    pub alpha_static: f32,
    pub alpha_move: f32,
    pub diff_thresh: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct SynthPush {
    pub w: u32,
    pub h: u32,
    pub t: f32,
    pub ui_threshold: f32,
    pub sharpness: f32,
    pub flow_w: u32,
    pub flow_h: u32,
}

#[derive(Debug)]
pub(crate) struct GpuImage {
    pub image: vk::Image,
    pub memory: vk::DeviceMemory,
    pub view: vk::ImageView,
    pub width: u32,
    pub height: u32,
    pub layout: vk::ImageLayout,
}

impl GpuImage {
    pub fn new(
        dev: &ash::Device,
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        width: u32,
        height: u32,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
    ) -> Result<Self, String> {
        let w = width.max(1);
        let h = height.max(1);
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D {
                width: w,
                height: h,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);

        // SAFETY: `dev` is a valid Vulkan device handle and `info` has valid parameters.
        let image = unsafe { dev.create_image(&info, None) }
            .map_err(|e| format!("vkCreateImage failed: {e:?}"))?;
        // SAFETY: `image` was just created on `dev`.
        let reqs = unsafe { dev.get_image_memory_requirements(image) };
        let Some(mem_type) = find_memory_type(
            mem_props,
            reqs.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        ) else {
            // SAFETY: destroy created image before returning error to prevent leak.
            unsafe { dev.destroy_image(image, None) };
            return Err("no DEVICE_LOCAL Vulkan memory type found".to_string());
        };

        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(reqs.size)
            .memory_type_index(mem_type);
        // SAFETY: `alloc` specifies valid memory type and required size.
        let memory = unsafe { dev.allocate_memory(&alloc, None) }.map_err(|e| {
            // SAFETY: clean up image on allocation failure.
            unsafe { dev.destroy_image(image, None) };
            format!("vkAllocateMemory failed: {e:?}")
        })?;
        // SAFETY: binding memory at offset 0 satisfies alignment requirements.
        if let Err(e) = unsafe { dev.bind_image_memory(image, memory, 0) } {
            // SAFETY: clean up both handles on bind failure.
            unsafe {
                dev.destroy_image(image, None);
                dev.free_memory(memory, None);
            }
            return Err(format!("vkBindImageMemory failed: {e:?}"));
        }

        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        // SAFETY: `image` is bound to device memory and matches `view_info.format`.
        let view = unsafe { dev.create_image_view(&view_info, None) }.map_err(|e| {
            // SAFETY: clean up image and memory on view creation failure.
            unsafe {
                dev.destroy_image(image, None);
                dev.free_memory(memory, None);
            }
            format!("vkCreateImageView failed: {e:?}")
        })?;

        Ok(Self {
            image,
            memory,
            view,
            width: w,
            height: h,
            layout: vk::ImageLayout::UNDEFINED,
        })
    }

    pub fn destroy(&self, dev: &ash::Device) {
        // SAFETY: caller ensures GPU is idle for all submissions referencing this image.
        unsafe {
            dev.destroy_image_view(self.view, None);
            dev.destroy_image(self.image, None);
            dev.free_memory(self.memory, None);
        }
    }
}

#[derive(Debug)]
pub(crate) struct ComputeKernel {
    pub dsl: vk::DescriptorSetLayout,
    pub layout: vk::PipelineLayout,
    pub pipeline: vk::Pipeline,
}

impl ComputeKernel {
    pub fn new(
        dev: &ash::Device,
        spv_bytes: &[u8],
        bindings: &[vk::DescriptorSetLayoutBinding<'_>],
        push_size: u32,
    ) -> Result<Self, String> {
        let words = spv_bytes_to_u32(spv_bytes)?;
        let mod_info = vk::ShaderModuleCreateInfo::default().code(&words);
        // SAFETY: `words` is valid SPIR-V 1.0 verified at build time by `spirv-val`.
        let module = unsafe { dev.create_shader_module(&mod_info, None) }
            .map_err(|e| format!("vkCreateShaderModule failed: {e:?}"))?;

        let dsl_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(bindings);
        // SAFETY: `dsl_info` references valid stack slice `bindings`.
        let dsl = unsafe { dev.create_descriptor_set_layout(&dsl_info, None) }.map_err(|e| {
            // SAFETY: clean up shader module on error.
            unsafe { dev.destroy_shader_module(module, None) };
            format!("vkCreateDescriptorSetLayout failed: {e:?}")
        })?;

        let pc_range = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::COMPUTE,
            offset: 0,
            size: push_size,
        }];
        let layouts = [dsl];
        let pl_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&layouts)
            .push_constant_ranges(&pc_range);
        // SAFETY: `dsl` is a valid descriptor set layout.
        let layout = unsafe { dev.create_pipeline_layout(&pl_info, None) }.map_err(|e| {
            // SAFETY: clean up resources on error.
            unsafe {
                dev.destroy_descriptor_set_layout(dsl, None);
                dev.destroy_shader_module(module, None);
            }
            format!("vkCreatePipelineLayout failed: {e:?}")
        })?;

        let entry = c"main";
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(entry);
        let cp_info = [vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(layout)];
        let pipes =
            // SAFETY: `cp_info` references valid shader module and pipeline layout.
            unsafe { dev.create_compute_pipelines(vk::PipelineCache::null(), &cp_info, None) }
                .map_err(|(_, e)| {
                    // SAFETY: clean up on pipeline creation error.
                    unsafe {
                        dev.destroy_pipeline_layout(layout, None);
                        dev.destroy_descriptor_set_layout(dsl, None);
                        dev.destroy_shader_module(module, None);
                    }
                    format!("vkCreateComputePipelines failed: {e:?}")
                })?;
        // SAFETY: shader module is no longer needed after pipeline compilation.
        unsafe { dev.destroy_shader_module(module, None) };

        Ok(Self {
            dsl,
            layout,
            pipeline: pipes[0],
        })
    }

    pub fn destroy(&self, dev: &ash::Device) {
        // SAFETY: caller ensures GPU is idle for all submissions referencing this kernel.
        unsafe {
            dev.destroy_pipeline(self.pipeline, None);
            dev.destroy_pipeline_layout(self.layout, None);
            dev.destroy_descriptor_set_layout(self.dsl, None);
        }
    }
}

pub(crate) fn dsl_binding<'a>(
    binding: u32,
    ty: vk::DescriptorType,
    stages: vk::ShaderStageFlags,
) -> vk::DescriptorSetLayoutBinding<'a> {
    vk::DescriptorSetLayoutBinding::default()
        .binding(binding)
        .descriptor_type(ty)
        .descriptor_count(1)
        .stage_flags(stages)
}

pub(crate) fn alloc_set(
    dev: &ash::Device,
    pool: vk::DescriptorPool,
    dsl: vk::DescriptorSetLayout,
) -> Result<vk::DescriptorSet, String> {
    let layouts = [dsl];
    let info = vk::DescriptorSetAllocateInfo::default()
        .descriptor_pool(pool)
        .set_layouts(&layouts);
    // SAFETY: `pool` and `dsl` are valid on `dev`.
    let sets = unsafe { dev.allocate_descriptor_sets(&info) }
        .map_err(|e| format!("vkAllocateDescriptorSets failed: {e:?}"))?;
    Ok(sets[0])
}

pub(crate) fn write_luma_set(
    dev: &ash::Device,
    set: vk::DescriptorSet,
    sampler: vk::Sampler,
    src_rgba: vk::ImageView,
    src_luma: vk::ImageView,
    dst_luma: vk::ImageView,
) {
    let i0 = [vk::DescriptorImageInfo {
        sampler,
        image_view: src_rgba,
        image_layout: vk::ImageLayout::GENERAL,
    }];
    let i1 = [vk::DescriptorImageInfo {
        sampler,
        image_view: src_luma,
        image_layout: vk::ImageLayout::GENERAL,
    }];
    let i2 = [vk::DescriptorImageInfo {
        sampler: vk::Sampler::null(),
        image_view: dst_luma,
        image_layout: vk::ImageLayout::GENERAL,
    }];
    let writes = [
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&i0),
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&i1),
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(2)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .image_info(&i2),
    ];
    // SAFETY: all views, sampler, and `set` are valid on `dev`.
    unsafe { dev.update_descriptor_sets(&writes, &[]) };
}

pub(crate) fn write_storage_3(
    dev: &ash::Device,
    set: vk::DescriptorSet,
    v0: vk::ImageView,
    v1: vk::ImageView,
    v2: vk::ImageView,
) {
    let i0 = [vk::DescriptorImageInfo {
        sampler: vk::Sampler::null(),
        image_view: v0,
        image_layout: vk::ImageLayout::GENERAL,
    }];
    let i1 = [vk::DescriptorImageInfo {
        sampler: vk::Sampler::null(),
        image_view: v1,
        image_layout: vk::ImageLayout::GENERAL,
    }];
    let i2 = [vk::DescriptorImageInfo {
        sampler: vk::Sampler::null(),
        image_view: v2,
        image_layout: vk::ImageLayout::GENERAL,
    }];
    let writes = [
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .image_info(&i0),
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .image_info(&i1),
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(2)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .image_info(&i2),
    ];
    // SAFETY: all views and `set` are valid on `dev`.
    unsafe { dev.update_descriptor_sets(&writes, &[]) };
}

pub(crate) fn write_flow_set(
    dev: &ash::Device,
    set: vk::DescriptorSet,
    sampler: vk::Sampler,
    prev_luma: vk::ImageView,
    curr_luma: vk::ImageView,
    coarse: vk::ImageView,
    out_flow: vk::ImageView,
) {
    let i0 = [vk::DescriptorImageInfo {
        sampler,
        image_view: prev_luma,
        image_layout: vk::ImageLayout::GENERAL,
    }];
    let i1 = [vk::DescriptorImageInfo {
        sampler,
        image_view: curr_luma,
        image_layout: vk::ImageLayout::GENERAL,
    }];
    let i2 = [vk::DescriptorImageInfo {
        sampler,
        image_view: coarse,
        image_layout: vk::ImageLayout::GENERAL,
    }];
    let i3 = [vk::DescriptorImageInfo {
        sampler: vk::Sampler::null(),
        image_view: out_flow,
        image_layout: vk::ImageLayout::GENERAL,
    }];
    let writes = [
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&i0),
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&i1),
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(2)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&i2),
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(3)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .image_info(&i3),
    ];
    // SAFETY: all views, sampler, and `set` are valid on `dev`.
    unsafe { dev.update_descriptor_sets(&writes, &[]) };
}

#[allow(
    clippy::too_many_arguments,
    reason = "Descriptor update binds all 5 synth shader image views explicitly"
)]
pub(crate) fn write_synth_set(
    dev: &ash::Device,
    set: vk::DescriptorSet,
    sampler: vk::Sampler,
    prev: vk::ImageView,
    curr: vk::ImageView,
    flow: vk::ImageView,
    ui_mask: vk::ImageView,
    out_img: vk::ImageView,
) {
    let i0 = [vk::DescriptorImageInfo {
        sampler,
        image_view: prev,
        image_layout: vk::ImageLayout::GENERAL,
    }];
    let i1 = [vk::DescriptorImageInfo {
        sampler,
        image_view: curr,
        image_layout: vk::ImageLayout::GENERAL,
    }];
    let i2 = [vk::DescriptorImageInfo {
        sampler,
        image_view: flow,
        image_layout: vk::ImageLayout::GENERAL,
    }];
    let i3 = [vk::DescriptorImageInfo {
        sampler,
        image_view: ui_mask,
        image_layout: vk::ImageLayout::GENERAL,
    }];
    let i4 = [vk::DescriptorImageInfo {
        sampler: vk::Sampler::null(),
        image_view: out_img,
        image_layout: vk::ImageLayout::GENERAL,
    }];
    let writes = [
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&i0),
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&i1),
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(2)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&i2),
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(3)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&i3),
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(4)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .image_info(&i4),
    ];
    // SAFETY: all views, sampler, and `set` are valid on `dev`.
    unsafe { dev.update_descriptor_sets(&writes, &[]) };
}

pub(crate) fn dispatch_kernel(
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    k: &ComputeKernel,
    ds: vk::DescriptorSet,
    push: &[u8],
    w: u32,
    h: u32,
) {
    // SAFETY: pipeline, layout, descriptor set, and push constants match shader declaration.
    unsafe {
        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, k.pipeline);
        dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, k.layout, 0, &[ds], &[]);
        dev.cmd_push_constants(cb, k.layout, vk::ShaderStageFlags::COMPUTE, 0, push);
        dev.cmd_dispatch(cb, w.div_ceil(8), h.div_ceil(8), 1);
    }
}

/// Full compute memory barrier covering both RAW and WAR hazards across passes/frames.
pub(crate) fn compute_barrier(dev: &ash::Device, cb: vk::CommandBuffer) {
    let b = [vk::MemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)
        .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
    // SAFETY: valid command buffer in recording state.
    unsafe {
        dev.cmd_pipeline_barrier(
            cb,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::DependencyFlags::empty(),
            &b,
            &[],
            &[],
        );
    }
}

pub(crate) fn barrier_gpu(
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    img: &mut GpuImage,
    new_layout: vk::ImageLayout,
) {
    if img.layout == new_layout {
        return;
    }
    barrier_img(dev, cb, img.image, img.layout, new_layout);
    img.layout = new_layout;
}

pub(crate) fn barrier_img(
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    image: vk::Image,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
) {
    let b = [vk::ImageMemoryBarrier::default()
        .old_layout(old_layout)
        .new_layout(new_layout)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        })
        .src_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
        .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)];
    // SAFETY: valid command buffer and image handle.
    unsafe {
        dev.cmd_pipeline_barrier(
            cb,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &b,
        );
    }
}

pub(crate) fn clear_to_zero(dev: &ash::Device, cb: vk::CommandBuffer, img: &mut GpuImage) {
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

pub(crate) fn color_subresource() -> vk::ImageSubresourceLayers {
    vk::ImageSubresourceLayers {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        mip_level: 0,
        base_array_layer: 0,
        layer_count: 1,
    }
}

pub(crate) fn find_memory_type(
    props: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
    req: vk::MemoryPropertyFlags,
) -> Option<u32> {
    (0..props.memory_type_count).find(|&i| {
        (type_bits & (1 << i)) != 0 && props.memory_types[i as usize].property_flags.contains(req)
    })
}

pub(crate) fn spv_bytes_to_u32(bytes: &[u8]) -> Result<Vec<u32>, String> {
    if !bytes.len().is_multiple_of(4) {
        return Err("SPIR-V bytecode length is not a multiple of 4".to_string());
    }
    let (chunks, _) = bytes.as_chunks::<4>();
    Ok(chunks.iter().map(|c| u32::from_le_bytes(*c)).collect())
}
