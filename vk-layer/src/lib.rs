pub mod config;
pub mod layer;
pub mod pipeline;
mod vk_helpers;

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
        // NaN must be ignored, preserving default 0.5
        assert!((cfg.flow_scale - 0.5).abs() < 1e-6);
        assert!((cfg.sharpness - 0.35).abs() < 1e-6);
        assert!((cfg.ui_threshold - 0.72).abs() < 1e-6);
        assert_eq!(cfg.ui_rate, 2);
        assert_eq!(cfg.present_mode.as_deref(), Some("mailbox"));
        assert!(cfg.log_enabled);
    }

    #[test]
    #[allow(
        unsafe_code,
        reason = "Directly testing C ABI entry points exported to the Vulkan loader"
    )]
    fn c_abi_negotiation_and_null_instance_lookup_follow_vulkan_spec() {
        let mut neg = layer::VkNegotiateLayerInterface {
            s_type: 0,
            p_next: std::ptr::null_mut(),
            loader_layer_interface_version: 2,
            pfn_get_instance_proc_addr: None,
            pfn_get_device_proc_addr: None,
            pfn_get_physical_device_proc_addr: std::ptr::null(),
        };
        // SAFETY: `neg` is a valid stack-allocated negotiation struct.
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
            // Device/instance commands MUST NOT resolve with VK_NULL_HANDLE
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
    }
}
