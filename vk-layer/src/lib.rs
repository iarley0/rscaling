pub mod config;
pub mod layer;
pub mod pipeline;
mod vk_helpers;

pub use layer::{
    vkGetDeviceProcAddr, vkGetInstanceProcAddr, vkNegotiateLoaderLayerInterfaceVersion,
};

/// Standard Khronos Vulkan implicit layer manifest JSON for `VK_LAYER_RSCALING_framegen`.
pub fn implicit_layer_manifest_json(library_path: &str) -> String {
    format!(
        r#"{{
  "file_format_version": "1.0.0",
  "layer": {{
    "name": "VK_LAYER_RSCALING_framegen",
    "type": "GLOBAL",
    "library_path": "{library_path}",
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

    #[test]
    fn layer_manifest_contains_required_khronos_fields() {
        let json = implicit_layer_manifest_json("/tmp/librscaling_vk_layer.so");
        assert!(json.contains("VK_LAYER_RSCALING_framegen"));
        assert!(json.contains("vkNegotiateLoaderLayerInterfaceVersion"));
        assert!(json.contains("ENABLE_RSCALING"));
    }

    #[test]
    fn layer_config_defaults_are_sane() {
        let cfg = config::LayerConfig::default();
        assert_eq!(cfg.multiplier, 2);
        assert!((cfg.flow_scale - 0.5).abs() < 1e-6);
    }
}
