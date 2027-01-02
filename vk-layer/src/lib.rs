pub mod config;
pub mod layer;
pub mod pipeline;
mod vk_helpers;

#[cfg(kani)]
mod kani_proofs;

pub use layer::{
    vkGetDeviceProcAddr, vkGetInstanceProcAddr, vkNegotiateLoaderLayerInterfaceVersion,
};

/// Standard Khronos Vulkan implicit layer manifest JSON (`file_format_version` 1.1.2)
/// for `VK_LAYER_RSCALING_framegen`. Uses JSON-escaped `library_path` (prefer `"./librscaling_vk_layer.so"`).
pub fn implicit_layer_manifest_json(library_path: &str) -> String {
    let escaped = library_path.replace('\\', "\\\\").replace('"', "\\\"");
    format!(
        r#"{{
  "file_format_version": "1.1.2",
  "layer": {{
    "name": "VK_LAYER_RSCALING_framegen",
    "type": "GLOBAL",
    "library_path": "{escaped}",
    "api_version": "1.3.281",
    "implementation_version": "1",
    "description": "rscaling Vulkan frame generation layer (dense pyramid optical flow)",
    "functions": {{
      "vkNegotiateLoaderLayerInterfaceVersion": "vkNegotiateLoaderLayerInterfaceVersion",
      "vkGetInstanceProcAddr": "vkGetInstanceProcAddr",
      "vkGetDeviceProcAddr": "vkGetDeviceProcAddr"
    }},
    "enable_environment": {{
      "ENABLE_RSCALING": "1"
    }},
    "disable_environment": {{
      "DISABLE_RSCALING": "1"
    }}
  }}
}}
"#
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk;
    use std::collections::HashMap;
    use std::time::{Duration, Instant};

    #[test]
    fn layer_manifest_contains_required_khronos_fields_and_escapes_paths() {
        let json = implicit_layer_manifest_json("./librscaling_vk_layer.so");
        assert!(json.contains("\"file_format_version\": \"1.1.2\""));
        assert!(json.contains("VK_LAYER_RSCALING_framegen"));
        assert!(json.contains("vkNegotiateLoaderLayerInterfaceVersion"));
        assert!(json.contains("ENABLE_RSCALING"));
        assert!(json.contains("\"library_path\": \"./librscaling_vk_layer.so\""));
    }

    #[test]
    fn layer_config_parses_lsfg_section_env_overrides_and_rejects_nan() {
        let ini = "\
[capture]
ui_detection_rate = 99
[lsfg]
ui_detection_rate = 3
ui_detection_threshold = 0.72
";
        let env_map: HashMap<&str, &str> = [
            ("RSCALING_MULTIPLIER", "4"),
            ("RSCALING_FLOW_SCALE", "NaN"),
            ("RSCALING_SHARPNESS", "0.35"),
            ("RSCALING_UI_RATE", "2"),
            ("RSCALING_PRESENT_MODE", "MAILBOX"),
            ("RSCALING_LOG", "true"),
        ]
        .into_iter()
        .collect();

        let cfg = config::LayerConfig::from_sources(Some(ini), |k| {
            env_map.get(k).map(|v| (*v).to_string())
        });
        assert_eq!(cfg.multiplier, 4);
        assert!((cfg.flow_scale - 0.5).abs() < 1e-6);
        assert!((cfg.sharpness - 0.35).abs() < 1e-6);
        assert!((cfg.ui_threshold - 0.72).abs() < 1e-6);
        assert_eq!(cfg.ui_rate, 2);
        assert_eq!(cfg.present_mode.as_deref(), Some("mailbox"));
        assert!(cfg.log_enabled);
    }

    #[test]
    fn pacer_does_not_feed_own_sleep_back_into_ema() {
        let mut pacer = pipeline::FramePacer::default();
        let mut now = Instant::now();
        let game_render = Duration::from_micros(16_667); // uncapped 60 FPS game
        for _ in 0..120 {
            let step = pacer.on_arrival(now, 3); // 3x -> 2 generated frames per real frame
            let slept = step * 2;
            pacer.record_slept(slept);
            now += slept + game_render;
        }
        // Without net-of-sleep subtraction, EMA would diverge to ~50 ms; it must stay right near 16.67 ms!
        let ema_ms = pacer.ema_interval_ns / 1_000_000.0;
        assert!(
            (ema_ms - 16.667).abs() < 0.25,
            "pacer EMA drifted due to positive feedback: {ema_ms:.3} ms"
        );
    }

    #[test]
    #[allow(
        unsafe_code,
        reason = "Directly testing C ABI entry points and BaseInStructure pNext walking"
    )]
    fn c_abi_negotiation_null_lookup_and_pnext_walk_follow_vulkan_spec() {
        // v1 negotiation must be rejected cleanly
        let mut neg_v1 = layer::VkNegotiateLayerInterface {
            s_type: 0,
            p_next: std::ptr::null_mut(),
            loader_layer_interface_version: 1,
            pfn_get_instance_proc_addr: None,
            pfn_get_device_proc_addr: None,
            pfn_get_physical_device_proc_addr: std::ptr::null(),
        };
        // SAFETY: `neg_v1` is a valid stack struct.
        let rc_v1 = unsafe { vkNegotiateLoaderLayerInterfaceVersion(&mut neg_v1) };
        assert_eq!(rc_v1, vk::Result::ERROR_INITIALIZATION_FAILED);

        let mut neg = layer::VkNegotiateLayerInterface {
            s_type: 0,
            p_next: std::ptr::null_mut(),
            loader_layer_interface_version: 2,
            pfn_get_instance_proc_addr: None,
            pfn_get_device_proc_addr: None,
            pfn_get_physical_device_proc_addr: std::ptr::null(),
        };
        // SAFETY: `neg` is a valid stack struct.
        let rc = unsafe { vkNegotiateLoaderLayerInterfaceVersion(&mut neg) };
        assert_eq!(rc, vk::Result::SUCCESS);
        assert_eq!(neg.loader_layer_interface_version, 2);
        assert!(neg.pfn_get_instance_proc_addr.is_some());
        assert!(neg.pfn_get_device_proc_addr.is_some());

        // SAFETY: testing spec behavior for VK_NULL_HANDLE global lookups.
        unsafe {
            assert!(
                vkGetInstanceProcAddr(vk::Instance::null(), c"vkCreateInstance".as_ptr()).is_some()
            );
            assert!(
                vkGetInstanceProcAddr(vk::Instance::null(), c"vkGetInstanceProcAddr".as_ptr())
                    .is_some()
            );
            assert!(
                vkGetInstanceProcAddr(vk::Instance::null(), c"vkQueuePresentKHR".as_ptr())
                    .is_none()
            );
            assert!(
                vkGetInstanceProcAddr(vk::Instance::null(), c"vkDestroyInstance".as_ptr())
                    .is_none()
            );
            assert!(vkGetDeviceProcAddr(vk::Device::null(), c"vkDestroyDevice".as_ptr()).is_none());
        }

        // Verify `advance_instance_link_info` safely walks past a 16-byte `BaseInStructure` prefix node!
        let mut link2 = layer::VkLayerInstanceLink {
            p_next: std::ptr::null_mut(),
            pfn_next_get_instance_proc_addr: None,
            pfn_next_get_physical_device_proc_addr: std::ptr::null(),
        };
        let mut link1 = layer::VkLayerInstanceLink {
            p_next: &mut link2,
            pfn_next_get_instance_proc_addr: Some(vkGetInstanceProcAddr),
            pfn_next_get_physical_device_proc_addr: std::ptr::null(),
        };
        let layer_ci = layer::VkLayerInstanceCreateInfo {
            s_type: 47,
            p_next: std::ptr::null(),
            function: 0,
            p_layer_info: &mut link1,
        };
        // 16-byte prefix node (smaller than 32-byte VkLayerInstanceCreateInfo!)
        let prefix = vk::BaseInStructure {
            s_type: vk::StructureType::APPLICATION_INFO,
            p_next: (&layer_ci as *const layer::VkLayerInstanceCreateInfo)
                .cast::<vk::BaseInStructure<'_>>(),
            _marker: std::marker::PhantomData,
        };
        // SAFETY: `prefix -> layer_ci` is a valid Vulkan `pNext` chain on the stack.
        let found = unsafe {
            layer::advance_instance_link_info((&prefix as *const vk::BaseInStructure<'_>).cast())
        };
        assert!(found.is_some());
        assert_eq!(layer_ci.p_layer_info, &mut link2 as *mut _);
    }
}
