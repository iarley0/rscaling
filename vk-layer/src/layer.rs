//! Khronos Vulkan Implicit Layer implementation (`VK_LAYER_RSCALING_framegen`).
#![allow(
    unsafe_code,
    reason = "Vulkan Loader-Layer interface requires C ABI dispatch pointers and raw Vulkan handles"
)]

use std::collections::HashMap;
use std::ffi::{CStr, c_char, c_void};
use std::sync::{Mutex, OnceLock};

use ash::vk;

use crate::config::LayerConfig;
use crate::pipeline::SwapchainFrameGen;

// Khronos Vulkan Loader-Layer struct definitions (vk_layer.h)
const VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO: i32 = 47;
const VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO: i32 = 48;
const VK_LAYER_LINK_INFO: u32 = 0;

#[repr(C)]
#[derive(Debug)]
pub struct VkNegotiateLayerInterface {
    pub s_type: i32,
    pub p_next: *mut c_void,
    pub loader_layer_interface_version: u32,
    pub pfn_get_instance_proc_addr: Option<vk::PFN_vkGetInstanceProcAddr>,
    pub pfn_get_device_proc_addr: Option<vk::PFN_vkGetDeviceProcAddr>,
    pub pfn_get_physical_device_proc_addr: *const c_void,
}

#[repr(C)]
struct VkLayerInstanceLink {
    p_next: *mut VkLayerInstanceLink,
    pfn_next_get_instance_proc_addr: vk::PFN_vkGetInstanceProcAddr,
    pfn_next_get_physical_device_proc_addr: *const c_void,
}

#[repr(C)]
struct VkLayerInstanceCreateInfo {
    s_type: i32,
    p_next: *const c_void,
    function: u32,
    p_layer_info: *mut VkLayerInstanceLink,
}

#[repr(C)]
struct VkLayerDeviceLink {
    p_next: *mut VkLayerDeviceLink,
    pfn_next_get_instance_proc_addr: vk::PFN_vkGetInstanceProcAddr,
    pfn_next_get_device_proc_addr: vk::PFN_vkGetDeviceProcAddr,
}

#[repr(C)]
struct VkLayerDeviceCreateInfo {
    s_type: i32,
    p_next: *const c_void,
    function: u32,
    p_layer_info: *mut VkLayerDeviceLink,
}

struct InstanceData {
    instance: vk::Instance,
    next_gipa: vk::PFN_vkGetInstanceProcAddr,
    inst_fn: ash::InstanceFnV1_0,
    surface_fn: ash::khr::surface::InstanceFn,
}

struct DeviceData {
    device: ash::Device,
    physical_device: vk::PhysicalDevice,
    instance_key: usize,
    next_gdpa: vk::PFN_vkGetDeviceProcAddr,
    swapchain_fn: ash::khr::swapchain::DeviceFn,
    default_queue_family: u32,
    queue_family_flags: Vec<vk::QueueFlags>,
    queue_families: HashMap<u64, u32>,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    config: LayerConfig,
    swapchains: HashMap<u64, SwapchainFrameGen>,
}

fn instances() -> &'static Mutex<HashMap<usize, InstanceData>> {
    static MAP: OnceLock<Mutex<HashMap<usize, InstanceData>>> = OnceLock::new();
    MAP.get_or_init(|| Mutex::new(HashMap::new()))
}

fn devices() -> &'static Mutex<HashMap<usize, DeviceData>> {
    static MAP: OnceLock<Mutex<HashMap<usize, DeviceData>>> = OnceLock::new();
    MAP.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Official Khronos dispatch key: first pointer-sized word of any dispatchable Vulkan handle.
// SAFETY: caller must pass a valid dispatchable Vulkan handle (`VkInstance`, `VkPhysicalDevice`,
// `VkDevice`, or `VkQueue`).
#[inline]
unsafe fn dispatch_key<T: vk::Handle>(handle: T) -> usize {
    let raw = handle.as_raw() as *const usize;
    if raw.is_null() {
        0
    } else {
        // SAFETY: dispatchable Vulkan handles point to a loader dispatch table pointer.
        unsafe { *raw }
    }
}

#[inline]
fn to_void_fn(ptr: *const c_void) -> vk::PFN_vkVoidFunction {
    // SAFETY: Vulkan C ABI returns function pointers as erased `PFN_vkVoidFunction`.
    unsafe { std::mem::transmute::<*const c_void, vk::PFN_vkVoidFunction>(ptr) }
}

// SAFETY: Khronos loader invokes this C ABI entry point with a valid negotiation struct pointer.
/// Khronos Vulkan Loader-Layer negotiation entry point.
///
/// # Safety
/// `p_version_struct` must be a valid pointer to a `VkNegotiateLayerInterface` struct supplied by the Vulkan loader.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn vkNegotiateLoaderLayerInterfaceVersion(
    p_version_struct: *mut VkNegotiateLayerInterface,
) -> vk::Result {
    if p_version_struct.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    // SAFETY: loader guarantees `p_version_struct` points to a valid `VkNegotiateLayerInterface`.
    let info = unsafe { &mut *p_version_struct };
    if info.loader_layer_interface_version >= 2 {
        info.loader_layer_interface_version = 2;
        info.pfn_get_instance_proc_addr = Some(vkGetInstanceProcAddr);
        info.pfn_get_device_proc_addr = Some(vkGetDeviceProcAddr);
        info.pfn_get_physical_device_proc_addr = std::ptr::null();
    }
    vk::Result::SUCCESS
}

// SAFETY: Khronos loader/app invokes this C ABI entry point with valid Vulkan arguments.
/// Khronos Vulkan instance procedure lookup entry point.
///
/// # Safety
/// `instance` must be either `VK_NULL_HANDLE` or a valid `VkInstance`, and `p_name` must be a valid NUL-terminated C string.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn vkGetInstanceProcAddr(
    instance: vk::Instance,
    p_name: *const c_char,
) -> vk::PFN_vkVoidFunction {
    if p_name.is_null() {
        return None;
    }
    // SAFETY: `p_name` is a valid NUL-terminated Vulkan command name.
    let name = unsafe { CStr::from_ptr(p_name) }.to_bytes();

    match name {
        b"vkGetInstanceProcAddr" => return to_void_fn(vkGetInstanceProcAddr as *const c_void),
        b"vkCreateInstance" => return to_void_fn(layer_create_instance as *const c_void),
        b"vkDestroyInstance" => return to_void_fn(layer_destroy_instance as *const c_void),
        b"vkCreateDevice" => return to_void_fn(layer_create_device as *const c_void),
        b"vkGetDeviceProcAddr" => return to_void_fn(vkGetDeviceProcAddr as *const c_void),
        b"vkDestroyDevice" => return to_void_fn(layer_destroy_device as *const c_void),
        b"vkGetDeviceQueue" => return to_void_fn(layer_get_device_queue as *const c_void),
        b"vkGetDeviceQueue2" => return to_void_fn(layer_get_device_queue2 as *const c_void),
        b"vkCreateSwapchainKHR" => return to_void_fn(layer_create_swapchain_khr as *const c_void),
        b"vkDestroySwapchainKHR" => {
            return to_void_fn(layer_destroy_swapchain_khr as *const c_void);
        }
        b"vkQueuePresentKHR" => return to_void_fn(layer_queue_present_khr as *const c_void),
        _ => {}
    }

    if instance == vk::Instance::null() {
        return None;
    }
    // SAFETY: `instance` is a valid dispatchable handle.
    let key = unsafe { dispatch_key(instance) };
    let next = instances()
        .lock()
        .ok()
        .and_then(|m| m.get(&key).map(|d| d.next_gipa));
    if let Some(gipa) = next {
        // SAFETY: forwarding unknown command to next layer in chain.
        return unsafe { gipa(instance, p_name) };
    }
    None
}

// SAFETY: Khronos loader/app invokes this C ABI entry point with valid Vulkan arguments.
/// Khronos Vulkan device procedure lookup entry point.
///
/// # Safety
/// `device` must be either `VK_NULL_HANDLE` or a valid `VkDevice`, and `p_name` must be a valid NUL-terminated C string.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn vkGetDeviceProcAddr(
    device: vk::Device,
    p_name: *const c_char,
) -> vk::PFN_vkVoidFunction {
    if p_name.is_null() {
        return None;
    }
    // SAFETY: `p_name` is a valid NUL-terminated Vulkan command name.
    let name = unsafe { CStr::from_ptr(p_name) }.to_bytes();

    match name {
        b"vkGetDeviceProcAddr" => return to_void_fn(vkGetDeviceProcAddr as *const c_void),
        b"vkDestroyDevice" => return to_void_fn(layer_destroy_device as *const c_void),
        b"vkGetDeviceQueue" => return to_void_fn(layer_get_device_queue as *const c_void),
        b"vkGetDeviceQueue2" => return to_void_fn(layer_get_device_queue2 as *const c_void),
        b"vkCreateSwapchainKHR" => return to_void_fn(layer_create_swapchain_khr as *const c_void),
        b"vkDestroySwapchainKHR" => {
            return to_void_fn(layer_destroy_swapchain_khr as *const c_void);
        }
        b"vkQueuePresentKHR" => return to_void_fn(layer_queue_present_khr as *const c_void),
        _ => {}
    }

    if device == vk::Device::null() {
        return None;
    }
    // SAFETY: `device` is a valid dispatchable handle.
    let key = unsafe { dispatch_key(device) };
    let next = devices()
        .lock()
        .ok()
        .and_then(|m| m.get(&key).map(|d| d.next_gdpa));
    if let Some(gdpa) = next {
        // SAFETY: forwarding unknown command to next layer in chain.
        return unsafe { gdpa(device, p_name) };
    }
    None
}

// SAFETY: invoked by Vulkan loader per `vkCreateInstance` specification.
unsafe extern "system" fn layer_create_instance(
    p_create_info: *const vk::InstanceCreateInfo<'_>,
    p_allocator: *const vk::AllocationCallbacks<'_>,
    p_instance: *mut vk::Instance,
) -> vk::Result {
    if p_create_info.is_null() || p_instance.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }

    // SAFETY: `p_create_info` and its `pNext` chain are guaranteed valid by the Vulkan loader.
    let (instance, key, next_gipa) = unsafe {
        let mut cur = (*p_create_info).p_next as *mut VkLayerInstanceCreateInfo;
        let mut found = None;
        while !cur.is_null() {
            let info = &mut *cur;
            if info.s_type == VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO
                && info.function == VK_LAYER_LINK_INFO
                && !info.p_layer_info.is_null()
            {
                let link = &*info.p_layer_info;
                let next_gipa = link.pfn_next_get_instance_proc_addr;
                info.p_layer_info = link.p_next;
                found = Some(next_gipa);
                break;
            }
            cur = info.p_next as *mut VkLayerInstanceCreateInfo;
        }
        let Some(next_gipa) = found else {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        };

        let Some(next_create_fn) = next_gipa(vk::Instance::null(), c"vkCreateInstance".as_ptr())
        else {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        };
        let next_create: vk::PFN_vkCreateInstance = std::mem::transmute(next_create_fn);
        let res = next_create(p_create_info, p_allocator, p_instance);
        if res != vk::Result::SUCCESS {
            return res;
        }
        let inst = *p_instance;
        (inst, dispatch_key(inst), next_gipa)
    };

    let loader = |name: &CStr| -> *const c_void {
        // SAFETY: `next_gipa` and `instance` are valid for the lifetime of this instance.
        unsafe {
            next_gipa(instance, name.as_ptr()).map_or(std::ptr::null(), |f| f as *const c_void)
        }
    };
    let inst_fn = ash::InstanceFnV1_0::load(loader);
    let surface_fn = ash::khr::surface::InstanceFn::load(loader);

    if let Ok(mut map) = instances().lock() {
        map.insert(
            key,
            InstanceData {
                instance,
                next_gipa,
                inst_fn,
                surface_fn,
            },
        );
    }
    if LayerConfig::load().log_enabled {
        eprintln!("[rscaling-vk-layer] vkCreateInstance hooked (key=0x{key:x})");
    }
    vk::Result::SUCCESS
}

// SAFETY: invoked by Vulkan loader per `vkDestroyInstance` specification.
unsafe extern "system" fn layer_destroy_instance(
    instance: vk::Instance,
    p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    if instance == vk::Instance::null() {
        return;
    }
    // SAFETY: `instance` is a valid dispatchable handle.
    let key = unsafe { dispatch_key(instance) };
    let data = instances().lock().ok().and_then(|mut m| m.remove(&key));
    if let Some(d) = data {
        // SAFETY: forwarding destruction to downstream Vulkan instance table.
        unsafe { (d.inst_fn.destroy_instance)(instance, p_allocator) };
    }
}

// SAFETY: invoked by Vulkan loader per `vkCreateDevice` specification.
unsafe extern "system" fn layer_create_device(
    physical_device: vk::PhysicalDevice,
    p_create_info: *const vk::DeviceCreateInfo<'_>,
    p_allocator: *const vk::AllocationCallbacks<'_>,
    p_device: *mut vk::Device,
) -> vk::Result {
    if p_create_info.is_null() || p_device.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }

    // SAFETY: `physical_device` is a valid dispatchable handle.
    let inst_key = unsafe { dispatch_key(physical_device) };
    let inst_handle = instances()
        .lock()
        .ok()
        .and_then(|m| m.get(&inst_key).map(|d| d.instance))
        .unwrap_or(vk::Instance::null());

    // SAFETY: `p_create_info` and its `pNext` link chain are valid per Vulkan loader contract.
    let (device_handle, dev_key, next_gdpa, requested_qfs) = unsafe {
        let mut cur = (*p_create_info).p_next as *mut VkLayerDeviceCreateInfo;
        let mut found = None;
        while !cur.is_null() {
            let info = &mut *cur;
            if info.s_type == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO
                && info.function == VK_LAYER_LINK_INFO
                && !info.p_layer_info.is_null()
            {
                let link = &*info.p_layer_info;
                let next_gipa = link.pfn_next_get_instance_proc_addr;
                let next_gdpa = link.pfn_next_get_device_proc_addr;
                info.p_layer_info = link.p_next;
                found = Some((next_gipa, next_gdpa));
                break;
            }
            cur = info.p_next as *mut VkLayerDeviceCreateInfo;
        }
        let Some((next_gipa, next_gdpa)) = found else {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        };

        let Some(next_create_fn) = next_gipa(inst_handle, c"vkCreateDevice".as_ptr()) else {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        };
        let next_create: vk::PFN_vkCreateDevice = std::mem::transmute(next_create_fn);
        let res = next_create(physical_device, p_create_info, p_allocator, p_device);
        if res != vk::Result::SUCCESS {
            return res;
        }

        let dev = *p_device;
        let ci = &*p_create_info;
        let mut qfs = Vec::new();
        if ci.queue_create_info_count > 0 && !ci.p_queue_create_infos.is_null() {
            let qcis = std::slice::from_raw_parts(
                ci.p_queue_create_infos,
                ci.queue_create_info_count as usize,
            );
            qfs.extend(qcis.iter().map(|q| q.queue_family_index));
        }
        (dev, dispatch_key(dev), next_gdpa, qfs)
    };

    let mut mem_props = vk::PhysicalDeviceMemoryProperties::default();
    let mut queue_family_flags = Vec::new();
    if let Ok(imap) = instances().lock()
        && let Some(idata) = imap.get(&inst_key)
    {
        // SAFETY: `physical_device` belongs to `idata.instance` and out-pointers are valid stack locals.
        unsafe {
            (idata.inst_fn.get_physical_device_memory_properties)(physical_device, &mut mem_props);
            let mut qf_count = 0u32;
            (idata.inst_fn.get_physical_device_queue_family_properties)(
                physical_device,
                &mut qf_count,
                std::ptr::null_mut(),
            );
            if qf_count > 0 {
                let mut props = vec![vk::QueueFamilyProperties::default(); qf_count as usize];
                (idata.inst_fn.get_physical_device_queue_family_properties)(
                    physical_device,
                    &mut qf_count,
                    props.as_mut_ptr(),
                );
                queue_family_flags = props.into_iter().map(|p| p.queue_flags).collect();
            }
        }
    }

    // Pick a requested queue family that supports GRAPHICS | COMPUTE (required for blit + compute)
    let want = vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE;
    let default_qf = requested_qfs
        .iter()
        .copied()
        .find(|&qf| {
            queue_family_flags
                .get(qf as usize)
                .is_some_and(|f| f.contains(want))
        })
        .or_else(|| requested_qfs.first().copied())
        .unwrap_or(0);

    let dev_loader = |name: &CStr| -> *const c_void {
        // SAFETY: `next_gdpa` and `device_handle` are valid for this device's lifetime.
        unsafe {
            next_gdpa(device_handle, name.as_ptr()).map_or(std::ptr::null(), |f| f as *const c_void)
        }
    };
    let mut chain_inst_fn = ash::InstanceFnV1_0::load(|_| std::ptr::null());
    chain_inst_fn.get_device_proc_addr = next_gdpa;
    // SAFETY: `chain_inst_fn.get_device_proc_addr` routes all calls directly to downstream `next_gdpa`.
    let ash_dev = unsafe { ash::Device::load(&chain_inst_fn, device_handle) };
    let swapchain_fn = ash::khr::swapchain::DeviceFn::load(dev_loader);
    let config = LayerConfig::load();

    if config.log_enabled {
        eprintln!(
            "[rscaling-vk-layer] vkCreateDevice hooked (qf={default_qf}, mult={}x, flow_scale={:.2}, sharp={:.2})",
            config.multiplier, config.flow_scale, config.sharpness
        );
    }

    if let Ok(mut map) = devices().lock() {
        map.insert(
            dev_key,
            DeviceData {
                device: ash_dev,
                physical_device,
                instance_key: inst_key,
                next_gdpa,
                swapchain_fn,
                default_queue_family: default_qf,
                queue_family_flags,
                queue_families: HashMap::new(),
                mem_props,
                config,
                swapchains: HashMap::new(),
            },
        );
    }
    vk::Result::SUCCESS
}

// SAFETY: invoked by Vulkan loader per `vkDestroyDevice` specification.
unsafe extern "system" fn layer_destroy_device(
    device: vk::Device,
    p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    if device == vk::Device::null() {
        return;
    }
    // SAFETY: `device` is a valid dispatchable handle.
    let key = unsafe { dispatch_key(device) };
    let data = devices().lock().ok().and_then(|mut m| m.remove(&key));
    if let Some(mut d) = data {
        for (_, fg) in d.swapchains.drain() {
            fg.destroy(&d.device);
        }
        // SAFETY: all layer resources on `d.device` have been destroyed before device teardown.
        unsafe { d.device.destroy_device(p_allocator.as_ref()) };
    }
}

// SAFETY: invoked by Vulkan application per `vkGetDeviceQueue` specification.
unsafe extern "system" fn layer_get_device_queue(
    device: vk::Device,
    queue_family_index: u32,
    queue_index: u32,
    p_queue: *mut vk::Queue,
) {
    if p_queue.is_null() {
        return;
    }
    // SAFETY: `device` is a valid dispatchable handle.
    let dev_key = unsafe { dispatch_key(device) };
    if let Ok(mut map) = devices().lock()
        && let Some(ddata) = map.get_mut(&dev_key)
    {
        // SAFETY: forwarding `vkGetDeviceQueue` to downstream table with valid out-pointer.
        unsafe {
            (ddata.device.fp_v1_0().get_device_queue)(
                device,
                queue_family_index,
                queue_index,
                p_queue,
            );
            let q = *p_queue;
            if q != vk::Queue::null() {
                ddata
                    .queue_families
                    .insert(vk::Handle::as_raw(q), queue_family_index);
            }
        }
    }
}

// SAFETY: invoked by Vulkan application per `vkGetDeviceQueue2` specification.
unsafe extern "system" fn layer_get_device_queue2(
    device: vk::Device,
    p_queue_info: *const vk::DeviceQueueInfo2<'_>,
    p_queue: *mut vk::Queue,
) {
    if p_queue.is_null() || p_queue_info.is_null() {
        return;
    }
    // SAFETY: `device` is a valid dispatchable handle.
    let dev_key = unsafe { dispatch_key(device) };
    if let Ok(mut map) = devices().lock()
        && let Some(ddata) = map.get_mut(&dev_key)
    {
        // SAFETY: forwarding `vkGetDeviceQueue2` to downstream table with valid pointers.
        unsafe {
            (ddata.device.fp_v1_1().get_device_queue2)(device, p_queue_info, p_queue);
            let q = *p_queue;
            if q != vk::Queue::null() {
                ddata
                    .queue_families
                    .insert(vk::Handle::as_raw(q), (*p_queue_info).queue_family_index);
            }
        }
    }
}

// SAFETY: invoked by Vulkan application per `vkCreateSwapchainKHR` specification.
unsafe extern "system" fn layer_create_swapchain_khr(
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
    let Ok(mut map) = devices().lock() else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let Some(ddata) = map.get_mut(&dev_key) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };

    let mut blit_supported = true;
    if let Ok(imap) = instances().lock()
        && let Some(idata) = imap.get(&ddata.instance_key)
    {
        let mut caps = vk::SurfaceCapabilitiesKHR::default();
        let mut fmt_props = vk::FormatProperties::default();
        // SAFETY: querying capabilities & format properties on valid physical device and surface.
        let rc = unsafe {
            (idata.inst_fn.get_physical_device_format_properties)(
                ddata.physical_device,
                modified.image_format,
                &mut fmt_props,
            );
            (idata
                .surface_fn
                .get_physical_device_surface_capabilities_khr)(
                ddata.physical_device,
                modified.surface,
                &mut caps,
            )
        };
        if rc == vk::Result::SUCCESS {
            let want_usage = vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
            if caps.supported_usage_flags.contains(want_usage) {
                modified.image_usage |= want_usage;
            }
            if ddata.config.multiplier > 1 {
                let extra = modified.min_image_count.saturating_add(1);
                modified.min_image_count = if caps.max_image_count > 0 {
                    extra.min(caps.max_image_count)
                } else {
                    extra
                };
            }
        }
        let need_blit = vk::FormatFeatureFlags::BLIT_SRC | vk::FormatFeatureFlags::BLIT_DST;
        blit_supported = fmt_props.optimal_tiling_features.contains(need_blit);
    }

    if let Some(mode) = &ddata.config.present_mode {
        modified.present_mode = match mode.as_str() {
            "fifo" => vk::PresentModeKHR::FIFO,
            "mailbox" => vk::PresentModeKHR::MAILBOX,
            "immediate" => vk::PresentModeKHR::IMMEDIATE,
            _ => modified.present_mode,
        };
    }

    // SAFETY: calling downstream `vkCreateSwapchainKHR` and enumerating created swapchain images.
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

    let qf_ok = ddata
        .queue_family_flags
        .get(ddata.default_queue_family as usize)
        .is_none_or(|f| f.contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE));

    if !sc_images.is_empty()
        && blit_supported
        && qf_ok
        && modified
            .image_usage
            .contains(vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST)
    {
        let img_count = sc_images.len();
        match SwapchainFrameGen::new(
            &ddata.device,
            &ddata.mem_props,
            ddata.default_queue_family,
            modified.image_extent,
            sc_images,
            &ddata.config,
        ) {
            Ok(fg) => {
                if ddata.config.log_enabled {
                    eprintln!(
                        "[rscaling-vk-layer] Swapchain {}x{} ready ({img_count} images, {}x framegen)",
                        modified.image_extent.width,
                        modified.image_extent.height,
                        ddata.config.multiplier
                    );
                }
                ddata.swapchains.insert(vk::Handle::as_raw(sc), fg);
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
unsafe extern "system" fn layer_destroy_swapchain_khr(
    device: vk::Device,
    swapchain: vk::SwapchainKHR,
    p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    // SAFETY: `device` is a valid dispatchable handle.
    let dev_key = unsafe { dispatch_key(device) };
    if let Ok(mut map) = devices().lock()
        && let Some(ddata) = map.get_mut(&dev_key)
    {
        if let Some(fg) = ddata.swapchains.remove(&vk::Handle::as_raw(swapchain)) {
            fg.destroy(&ddata.device);
        }
        // SAFETY: layer resources for `swapchain` are freed prior to downstream destroy.
        unsafe { (ddata.swapchain_fn.destroy_swapchain_khr)(device, swapchain, p_allocator) };
    }
}

// SAFETY: invoked by Vulkan application per `vkQueuePresentKHR` specification.
unsafe extern "system" fn layer_queue_present_khr(
    queue: vk::Queue,
    p_present_info: *const vk::PresentInfoKHR<'_>,
) -> vk::Result {
    if p_present_info.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    // SAFETY: `queue` and `p_present_info` are valid per Vulkan specification.
    let (dev_key, pinfo) = unsafe { (dispatch_key(queue), *p_present_info) };
    let Ok(mut map) = devices().lock() else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let Some(ddata) = map.get_mut(&dev_key) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };

    if pinfo.swapchain_count != 1 || pinfo.p_swapchains.is_null() || pinfo.p_image_indices.is_null()
    {
        // SAFETY: forwarding multi-swapchain present unmodified to downstream chain.
        return unsafe { (ddata.swapchain_fn.queue_present_khr)(queue, p_present_info) };
    }

    if let Some(&qfam) = ddata.queue_families.get(&vk::Handle::as_raw(queue))
        && qfam != ddata.default_queue_family
    {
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

    if let Some(fg) = ddata.swapchains.get_mut(&vk::Handle::as_raw(sc))
        && let Ok(final_sem) = fg.process_present(
            &ddata.device,
            &ddata.swapchain_fn,
            queue,
            sc,
            idx_real,
            wait_sems,
            &ddata.config,
        )
    {
        if ddata.config.log_enabled && fg.frame_count.is_multiple_of(120) {
            eprintln!(
                "[rscaling-vk-layer] real={} generated={} ({}x)",
                fg.frame_count, fg.gen_count, ddata.config.multiplier
            );
        }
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
        return unsafe { (ddata.swapchain_fn.queue_present_khr)(queue, &modified) };
    }

    // SAFETY: passthrough to downstream `vkQueuePresentKHR` when framegen was skipped.
    unsafe { (ddata.swapchain_fn.queue_present_khr)(queue, p_present_info) }
}
