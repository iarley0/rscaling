//! Khronos Vulkan Implicit Layer implementation (`VK_LAYER_RSCALING_framegen`).
#![allow(
    unsafe_code,
    reason = "Vulkan Loader-Layer interface requires C ABI dispatch pointers and raw Vulkan handles"
)]

use std::collections::HashMap;
use std::ffi::{CStr, c_char, c_void};
use std::sync::{Arc, Mutex, OnceLock};

use ash::vk;

use crate::config::LayerConfig;
use crate::pipeline::{PresentOutcome, SwapchainFrameGen};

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
#[derive(Debug)]
pub struct VkLayerInstanceLink {
    pub p_next: *mut VkLayerInstanceLink,
    pub pfn_next_get_instance_proc_addr: Option<vk::PFN_vkGetInstanceProcAddr>,
    pub pfn_next_get_physical_device_proc_addr: *const c_void,
}

#[repr(C)]
#[derive(Debug)]
pub struct VkLayerInstanceCreateInfo {
    pub s_type: i32,
    pub p_next: *const c_void,
    pub function: u32,
    pub p_layer_info: *mut VkLayerInstanceLink,
}

#[repr(C)]
struct VkLayerDeviceLink {
    p_next: *mut VkLayerDeviceLink,
    pfn_next_get_instance_proc_addr: Option<vk::PFN_vkGetInstanceProcAddr>,
    pfn_next_get_device_proc_addr: Option<vk::PFN_vkGetDeviceProcAddr>,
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
    has_surface: bool,
}

type SwapchainSlot = Arc<Mutex<Option<SwapchainFrameGen>>>;

struct DeviceData {
    device: ash::Device,
    physical_device: vk::PhysicalDevice,
    instance_key: usize,
    next_gdpa: vk::PFN_vkGetDeviceProcAddr,
    swapchain_fn: ash::khr::swapchain::DeviceFn,
    has_swapchain: bool,
    has_get_device_queue2: bool,
    default_queue_family: u32,
    queue_family_flags: Vec<vk::QueueFlags>,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    config: LayerConfig,
    queue_families: Mutex<HashMap<u64, u32>>,
    swapchains: Mutex<HashMap<u64, SwapchainSlot>>,
    /// Presentation-wait semaphores retired on `vkDestroySwapchainKHR` and freed at `vkDestroyDevice`,
    /// guaranteeing `VUID-vkDestroySemaphore-semaphore-05149` compliance during WSI async presentation.
    retired_semaphores: Mutex<Vec<vk::Semaphore>>,
}

fn instances() -> &'static Mutex<HashMap<usize, Arc<InstanceData>>> {
    static MAP: OnceLock<Mutex<HashMap<usize, Arc<InstanceData>>>> = OnceLock::new();
    MAP.get_or_init(|| Mutex::new(HashMap::new()))
}

fn devices() -> &'static Mutex<HashMap<usize, Arc<DeviceData>>> {
    static MAP: OnceLock<Mutex<HashMap<usize, Arc<DeviceData>>>> = OnceLock::new();
    MAP.get_or_init(|| Mutex::new(HashMap::new()))
}

fn get_instance(key: usize) -> Option<Arc<InstanceData>> {
    instances().lock().ok().and_then(|m| m.get(&key).cloned())
}

fn get_device(key: usize) -> Option<Arc<DeviceData>> {
    devices().lock().ok().and_then(|m| m.get(&key).cloned())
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

// SAFETY: `p_next` must be null or point to a valid Vulkan `pNext` linked list of `BaseInStructure` headers.
/// Safely walk a heterogeneous `pNext` chain using 16-byte `vk::BaseInStructure` before casting
/// only the matched `VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO` node via raw pointers (zero UB).
///
/// # Safety
/// `p_next` must be null or point to a valid Vulkan `pNext` linked list.
pub(crate) unsafe fn advance_instance_link_info(
    mut p_next: *const c_void,
) -> Option<vk::PFN_vkGetInstanceProcAddr> {
    while !p_next.is_null() {
        let base = p_next.cast::<vk::BaseInStructure<'_>>();
        // SAFETY: every Vulkan `pNext` struct starts with `(sType, pNext)` (`BaseInStructure`).
        let (s_type, next_node) = unsafe { ((*base).s_type.as_raw(), (*base).p_next) };
        if s_type == VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO {
            let info = p_next as *mut VkLayerInstanceCreateInfo;
            // SAFETY: `s_type` matched `VkLayerInstanceCreateInfo`; raw field read/write avoids `&mut` aliasing UB.
            let (function, layer_info) = unsafe {
                (
                    std::ptr::addr_of!((*info).function).read(),
                    std::ptr::addr_of!((*info).p_layer_info).read(),
                )
            };
            if function == VK_LAYER_LINK_INFO && !layer_info.is_null() {
                // SAFETY: `layer_info` is a valid non-null `VkLayerInstanceLink` from the Vulkan loader.
                let (next_gipa, next_link) = unsafe {
                    (
                        std::ptr::addr_of!((*layer_info).pfn_next_get_instance_proc_addr).read(),
                        std::ptr::addr_of!((*layer_info).p_next).read(),
                    )
                };
                if let Some(gipa) = next_gipa {
                    // SAFETY: advancing loader link pointer for downstream layers per Khronos spec.
                    unsafe {
                        std::ptr::addr_of_mut!((*info).p_layer_info).write(next_link);
                    }
                    return Some(gipa);
                }
                return None;
            }
        }
        p_next = next_node.cast::<c_void>();
    }
    None
}

/// Safely walk a heterogeneous `pNext` chain using 16-byte `vk::BaseInStructure` before casting
/// only the matched `VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO` node via raw pointers (zero UB).
// SAFETY: `p_next` must be null or point to a valid Vulkan `pNext` linked list of `BaseInStructure` headers.
unsafe fn advance_device_link_info(
    mut p_next: *const c_void,
) -> Option<(vk::PFN_vkGetInstanceProcAddr, vk::PFN_vkGetDeviceProcAddr)> {
    while !p_next.is_null() {
        let base = p_next.cast::<vk::BaseInStructure<'_>>();
        // SAFETY: every Vulkan `pNext` struct starts with `(sType, pNext)` (`BaseInStructure`).
        let (s_type, next_node) = unsafe { ((*base).s_type.as_raw(), (*base).p_next) };
        if s_type == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO {
            let info = p_next as *mut VkLayerDeviceCreateInfo;
            // SAFETY: `s_type` matched `VkLayerDeviceCreateInfo`; raw pointer access avoids `&mut` UB.
            let (function, layer_info) = unsafe {
                (
                    std::ptr::addr_of!((*info).function).read(),
                    std::ptr::addr_of!((*info).p_layer_info).read(),
                )
            };
            if function == VK_LAYER_LINK_INFO && !layer_info.is_null() {
                // SAFETY: `layer_info` is a valid non-null `VkLayerDeviceLink` from the Vulkan loader.
                let (next_gipa, next_gdpa, next_link) = unsafe {
                    (
                        std::ptr::addr_of!((*layer_info).pfn_next_get_instance_proc_addr).read(),
                        std::ptr::addr_of!((*layer_info).pfn_next_get_device_proc_addr).read(),
                        std::ptr::addr_of!((*layer_info).p_next).read(),
                    )
                };
                if let (Some(gipa), Some(gdpa)) = (next_gipa, next_gdpa) {
                    // SAFETY: advancing loader link pointer for downstream layers per Khronos spec.
                    unsafe {
                        std::ptr::addr_of_mut!((*info).p_layer_info).write(next_link);
                    }
                    return Some((gipa, gdpa));
                }
                return None;
            }
        }
        p_next = next_node.cast::<c_void>();
    }
    None
}

/// Inspect `SwapchainCreateInfoKHR::pNext` safely for `VkSwapchainPresentModesCreateInfoEXT`
/// (`VK_EXT_swapchain_maintenance1`) so we never override `present_mode` to a mode excluded by it.
// SAFETY: `p_next` must be null or a valid Vulkan `pNext` chain.
unsafe fn swapchain_compatible_present_modes(
    mut p_next: *const c_void,
) -> Option<Vec<vk::PresentModeKHR>> {
    while !p_next.is_null() {
        let base = p_next.cast::<vk::BaseInStructure<'_>>();
        // SAFETY: every Vulkan `pNext` struct starts with `BaseInStructure`.
        let (s_type, next_node) = unsafe { ((*base).s_type, (*base).p_next) };
        if s_type == vk::StructureType::SWAPCHAIN_PRESENT_MODES_CREATE_INFO_EXT {
            let pm = p_next.cast::<vk::SwapchainPresentModesCreateInfoEXT<'_>>();
            // SAFETY: `s_type` matched `SWAPCHAIN_PRESENT_MODES_CREATE_INFO_EXT`.
            let (count, ptr) = unsafe { ((*pm).present_mode_count, (*pm).p_present_modes) };
            if count > 0 && !ptr.is_null() {
                // SAFETY: `ptr` points to `count` valid `VkPresentModeKHR` entries per spec.
                let slice = unsafe { std::slice::from_raw_parts(ptr, count as usize) };
                return Some(slice.to_vec());
            }
            return Some(Vec::new());
        }
        p_next = next_node.cast::<c_void>();
    }
    None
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
    if info.loader_layer_interface_version < 2 {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    info.loader_layer_interface_version = 2;
    info.pfn_get_instance_proc_addr = Some(vkGetInstanceProcAddr);
    info.pfn_get_device_proc_addr = Some(vkGetDeviceProcAddr);
    info.pfn_get_physical_device_proc_addr = std::ptr::null();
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

    // Per Vulkan 1.2+ spec Table 2:
    // - `instance == VK_NULL_HANDLE` resolves ONLY global commands (`vkGetInstanceProcAddr`, `vkCreateInstance`).
    // - Non-null `instance` MUST return `NULL` for global commands other than `vkGetInstanceProcAddr`.
    if instance == vk::Instance::null() {
        return match name {
            b"vkGetInstanceProcAddr" => to_void_fn(vkGetInstanceProcAddr as *const c_void),
            b"vkCreateInstance" => to_void_fn(layer_create_instance as *const c_void),
            _ => None,
        };
    }

    match name {
        // NOTE: Khronos `loader_create_instance_chain` queries `vkCreateInstance` on layers with a
        // non-null internal `ptr_instance` handle; the loader trampoline enforces app-facing rules.
        b"vkCreateInstance" => return to_void_fn(layer_create_instance as *const c_void),
        b"vkGetInstanceProcAddr" => return to_void_fn(vkGetInstanceProcAddr as *const c_void),
        b"vkDestroyInstance" => return to_void_fn(layer_destroy_instance as *const c_void),
        b"vkCreateDevice" => return to_void_fn(layer_create_device as *const c_void),
        b"vkGetDeviceProcAddr" => return to_void_fn(vkGetDeviceProcAddr as *const c_void),
        b"vkDestroyDevice" => return to_void_fn(layer_destroy_device as *const c_void),
        b"vkGetDeviceQueue" => return to_void_fn(layer_get_device_queue as *const c_void),
        _ => {}
    }

    // SAFETY: `instance` is a valid dispatchable handle.
    let key = unsafe { dispatch_key(instance) };
    let idata = get_instance(key)?;

    // SAFETY: querying downstream `next_gipa` with valid instance and command name.
    let downstream = unsafe { (idata.next_gipa)(instance, p_name) };
    if downstream.is_some() {
        match name {
            b"vkGetDeviceQueue2" => return to_void_fn(layer_get_device_queue2 as *const c_void),
            b"vkCreateSwapchainKHR" => {
                return to_void_fn(layer_create_swapchain_khr as *const c_void);
            }
            b"vkDestroySwapchainKHR" => {
                return to_void_fn(layer_destroy_swapchain_khr as *const c_void);
            }
            b"vkQueuePresentKHR" => return to_void_fn(layer_queue_present_khr as *const c_void),
            _ => {}
        }
    }
    downstream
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
    if p_name.is_null() || device == vk::Device::null() {
        return None;
    }
    // SAFETY: `p_name` is a valid NUL-terminated Vulkan command name and `device` is non-null.
    let (name, key) = unsafe { (CStr::from_ptr(p_name).to_bytes(), dispatch_key(device)) };
    let ddata = get_device(key)?;

    match name {
        b"vkGetDeviceProcAddr" => return to_void_fn(vkGetDeviceProcAddr as *const c_void),
        b"vkDestroyDevice" => return to_void_fn(layer_destroy_device as *const c_void),
        b"vkGetDeviceQueue" => return to_void_fn(layer_get_device_queue as *const c_void),
        b"vkGetDeviceQueue2" => {
            return if ddata.has_get_device_queue2 {
                to_void_fn(layer_get_device_queue2 as *const c_void)
            } else {
                None
            };
        }
        b"vkCreateSwapchainKHR" => {
            return if ddata.has_swapchain {
                to_void_fn(layer_create_swapchain_khr as *const c_void)
            } else {
                None
            };
        }
        b"vkDestroySwapchainKHR" => {
            return if ddata.has_swapchain {
                to_void_fn(layer_destroy_swapchain_khr as *const c_void)
            } else {
                None
            };
        }
        b"vkQueuePresentKHR" => {
            return if ddata.has_swapchain {
                to_void_fn(layer_queue_present_khr as *const c_void)
            } else {
                None
            };
        }
        _ => {}
    }

    // SAFETY: forwarding unknown command to downstream `next_gdpa` without holding any lock.
    unsafe { (ddata.next_gdpa)(device, p_name) }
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
        let Some(next_gipa) = advance_instance_link_info((*p_create_info).p_next) else {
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
    // SAFETY: probing whether VK_KHR_surface is active on this instance.
    let has_surface = unsafe {
        next_gipa(
            instance,
            c"vkGetPhysicalDeviceSurfaceCapabilitiesKHR".as_ptr(),
        )
        .is_some()
            && next_gipa(
                instance,
                c"vkGetPhysicalDeviceSurfacePresentModesKHR".as_ptr(),
            )
            .is_some()
    };

    if let Ok(mut map) = instances().lock() {
        map.insert(
            key,
            Arc::new(InstanceData {
                instance,
                next_gipa,
                inst_fn,
                surface_fn,
                has_surface,
            }),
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
        // SAFETY: forwarding destruction to downstream Vulkan instance table without holding locks.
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
    let inst_data = get_instance(inst_key);
    let inst_handle = inst_data
        .as_ref()
        .map_or(vk::Instance::null(), |d| d.instance);

    // SAFETY: `p_create_info` and its `pNext` link chain are valid per Vulkan loader contract.
    let (device_handle, dev_key, next_gdpa, requested_qfs, swapchain_ext_enabled) = unsafe {
        let Some((next_gipa, next_gdpa)) = advance_device_link_info((*p_create_info).p_next) else {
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

        let mut has_sc_ext = false;
        if ci.enabled_extension_count > 0 && !ci.pp_enabled_extension_names.is_null() {
            let exts = std::slice::from_raw_parts(
                ci.pp_enabled_extension_names,
                ci.enabled_extension_count as usize,
            );
            for &ext_ptr in exts {
                if !ext_ptr.is_null() && CStr::from_ptr(ext_ptr).to_bytes() == b"VK_KHR_swapchain" {
                    has_sc_ext = true;
                    break;
                }
            }
        }
        (dev, dispatch_key(dev), next_gdpa, qfs, has_sc_ext)
    };

    let mut mem_props = vk::PhysicalDeviceMemoryProperties::default();
    let mut queue_family_flags = Vec::new();
    if let Some(idata) = inst_data {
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
    // Probe both `ppEnabledExtensionNames` AND downstream `next_gdpa` so disabled extensions never leak hooks.
    // SAFETY: probing downstream `next_gdpa` with valid device handle and static C strings.
    let (has_swapchain, has_get_device_queue2) = unsafe {
        let sc = swapchain_ext_enabled
            && next_gdpa(device_handle, c"vkCreateSwapchainKHR".as_ptr()).is_some()
            && next_gdpa(device_handle, c"vkDestroySwapchainKHR".as_ptr()).is_some()
            && next_gdpa(device_handle, c"vkQueuePresentKHR".as_ptr()).is_some()
            && next_gdpa(device_handle, c"vkGetSwapchainImagesKHR".as_ptr()).is_some()
            && next_gdpa(device_handle, c"vkAcquireNextImageKHR".as_ptr()).is_some();
        let q2 = next_gdpa(device_handle, c"vkGetDeviceQueue2".as_ptr()).is_some();
        (sc, q2)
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
            Arc::new(DeviceData {
                device: ash_dev,
                physical_device,
                instance_key: inst_key,
                next_gdpa,
                swapchain_fn,
                has_swapchain,
                has_get_device_queue2,
                default_queue_family: default_qf,
                queue_family_flags,
                mem_props,
                config,
                queue_families: Mutex::new(HashMap::new()),
                swapchains: Mutex::new(HashMap::new()),
                retired_semaphores: Mutex::new(Vec::new()),
            }),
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
    if let Some(d) = data {
        let drained: Vec<SwapchainSlot> = d
            .swapchains
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .drain()
            .map(|(_, v)| v)
            .collect();
        // Per VUID-vkDestroyDevice-device-05137, all queues & WSI presents are idle at device teardown.
        for slot in drained {
            if let Some(fg) = slot.lock().unwrap_or_else(|e| e.into_inner()).take() {
                fg.destroy(&d.device, None);
            }
        }
        let retired: Vec<vk::Semaphore> = d
            .retired_semaphores
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .drain(..)
            .collect();
        // SAFETY: all swapchain presentations on `d.device` are finished at `vkDestroyDevice`.
        unsafe {
            for sem in retired {
                d.device.destroy_semaphore(sem, None);
            }
            d.device.destroy_device(p_allocator.as_ref());
        }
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
    let Some(ddata) = get_device(dev_key) else {
        return;
    };
    // SAFETY: forwarding `vkGetDeviceQueue` to downstream table without holding any mutex.
    let q = unsafe {
        (ddata.device.fp_v1_0().get_device_queue)(device, queue_family_index, queue_index, p_queue);
        *p_queue
    };
    if q != vk::Queue::null()
        && let Ok(mut qm) = ddata.queue_families.lock()
    {
        qm.insert(vk::Handle::as_raw(q), queue_family_index);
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
    let Some(ddata) = get_device(dev_key) else {
        return;
    };
    if !ddata.has_get_device_queue2 {
        return;
    }
    // SAFETY: forwarding `vkGetDeviceQueue2` to downstream table without holding any mutex.
    let (q, qf) = unsafe {
        (ddata.device.fp_v1_1().get_device_queue2)(device, p_queue_info, p_queue);
        (*p_queue, (*p_queue_info).queue_family_index)
    };
    if q != vk::Queue::null()
        && let Ok(mut qm) = ddata.queue_families.lock()
    {
        qm.insert(vk::Handle::as_raw(q), qf);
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
unsafe extern "system" fn layer_destroy_swapchain_khr(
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
unsafe extern "system" fn layer_queue_present_khr(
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
