use super::*;

pub(super) fn create_signaled_fence(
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

pub(super) fn create_sem(
    dev: &ash::Device,
    owned: &mut PipelineResources,
) -> Result<vk::Semaphore, String> {
    let info = vk::SemaphoreCreateInfo::default();
    // SAFETY: `dev` is valid.
    let s = unsafe { dev.create_semaphore(&info, None) }
        .map_err(|e| format!("vkCreateSemaphore failed: {e:?}"))?;
    owned.semaphores.push(s);
    Ok(s)
}

pub(super) fn alloc_set_4(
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
