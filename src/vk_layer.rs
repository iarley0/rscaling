//! Installer, status checker, and game launcher for the `VK_LAYER_RSCALING_framegen` Vulkan implicit layer.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus};

const LAYER_LIB_NAME: &str = "librscaling_vk_layer.so";
const LAYER_JSON_NAME: &str = "VkLayer_rscaling.json";
const PORTABLE_LIB_PATH: &str = "./librscaling_vk_layer.so";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerLogMode {
    Quiet,
    Enabled,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VkLayerStatus {
    pub manifest_path: PathBuf,
    pub installed_lib_path: PathBuf,
    pub manifest_exists: bool,
    pub lib_exists: bool,
    pub built_lib_path: Option<PathBuf>,
}

impl VkLayerStatus {
    pub fn is_installed(&self) -> bool {
        self.manifest_exists && self.lib_exists
    }
}

pub fn implicit_layer_dir() -> Result<PathBuf, String> {
    if let Ok(xdg) = env::var("XDG_DATA_HOME")
        && !xdg.is_empty()
    {
        return Ok(PathBuf::from(xdg).join("vulkan/implicit_layer.d"));
    }
    let home = env::var("HOME").map_err(|_| "HOME environment variable not set".to_string())?;
    Ok(PathBuf::from(home).join(".local/share/vulkan/implicit_layer.d"))
}

/// Recommended Flatpak Sober command with explicit implicit-layer path so Vulkan Loader discovers
/// `VkLayer_rscaling.json` regardless of distro Flatpak `XDG_DATA_DIRS` layout.
pub fn flatpak_sober_command() -> String {
    let dir = implicit_layer_dir()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| "$HOME/.local/share/vulkan/implicit_layer.d".to_string());
    format!(
        "flatpak run --filesystem=xdg-data/vulkan:ro --env=VK_ADD_IMPLICIT_LAYER_PATH=\"{dir}\" --env=ENABLE_RSCALING=1 --env=RSCALING_MULTIPLIER=2 org.vinegarhq.Sober"
    )
}

/// Locate a compiled `librscaling_vk_layer.so`, preferring release builds over debug builds.
pub fn find_built_layer_lib() -> Option<PathBuf> {
    let mut candidates = Vec::new();
    let release_local = PathBuf::from("target/release").join(LAYER_LIB_NAME);
    if let Ok(exe) = env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let exe_is_debug = dir.file_name().is_some_and(|n| n == "debug");
        if exe_is_debug {
            // Prefer optimized release `.so` even when invoked via `cargo run` (also works outside repo root)
            if let Some(parent) = dir.parent() {
                candidates.push(parent.join("release").join(LAYER_LIB_NAME));
            }
            candidates.push(release_local.clone());
            candidates.push(dir.join(LAYER_LIB_NAME));
        } else {
            candidates.push(dir.join(LAYER_LIB_NAME));
            candidates.push(release_local.clone());
        }
    } else {
        candidates.push(release_local);
    }
    candidates.push(PathBuf::from("target/debug").join(LAYER_LIB_NAME));
    candidates.into_iter().find(|p| p.exists())
}

pub fn status() -> Result<VkLayerStatus, String> {
    let dir = implicit_layer_dir()?;
    Ok(status_in(&dir))
}

pub fn status_in(dir: &Path) -> VkLayerStatus {
    let manifest_path = dir.join(LAYER_JSON_NAME);
    let installed_lib_path = dir.join(LAYER_LIB_NAME);
    VkLayerStatus {
        manifest_exists: manifest_path.exists(),
        lib_exists: installed_lib_path.exists(),
        manifest_path,
        installed_lib_path,
        built_lib_path: find_built_layer_lib(),
    }
}

/// Generate a Khronos `1.1.2` Vulkan implicit layer manifest JSON.
/// Pass `Path::new("./librscaling_vk_layer.so")` for portable resolution relative to the manifest directory.
pub fn manifest_json(library_path: &Path) -> String {
    let escaped = library_path
        .display()
        .to_string()
        .replace('\\', "\\\\")
        .replace('"', "\\\"");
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

/// Atomically install `src_lib` and `VkLayer_rscaling.json` into `dir` using sibling temp files + `rename`,
/// preventing `SIGBUS` crashes in already-running Vulkan processes that have the `.so` memory-mapped.
pub fn install_into(dir: &Path, src_lib: &Path) -> Result<String, String> {
    fs::create_dir_all(dir).map_err(|e| format!("failed to create {}: {e}", dir.display()))?;

    let pid = std::process::id();
    let dst_lib = dir.join(LAYER_LIB_NAME);
    let tmp_lib = dir.join(format!("{LAYER_LIB_NAME}.tmp.{pid}"));
    let dst_json = dir.join(LAYER_JSON_NAME);
    let tmp_json = dir.join(format!("{LAYER_JSON_NAME}.tmp.{pid}"));

    if let Err(e) = fs::copy(src_lib, &tmp_lib) {
        let _rm = fs::remove_file(&tmp_lib);
        return Err(format!(
            "failed to stage {} -> {}: {e}",
            src_lib.display(),
            tmp_lib.display()
        ));
    }
    if let Err(e) = fs::rename(&tmp_lib, &dst_lib) {
        let _rm = fs::remove_file(&tmp_lib);
        return Err(format!(
            "failed to atomically replace {}: {e}",
            dst_lib.display()
        ));
    }

    let manifest = manifest_json(Path::new(PORTABLE_LIB_PATH));
    if let Err(e) = fs::write(&tmp_json, manifest) {
        let _rm = fs::remove_file(&tmp_json);
        return Err(format!("failed to stage {}: {e}", tmp_json.display()));
    }
    if let Err(e) = fs::rename(&tmp_json, &dst_json) {
        let _rm = fs::remove_file(&tmp_json);
        return Err(format!(
            "failed to atomically replace {}: {e}",
            dst_json.display()
        ));
    }

    let sober_cmd = flatpak_sober_command();
    Ok(format!(
        "Installed Vulkan implicit layer:\n  {}\n  {}\n\n\
         Usage:\n  \
         Native/Steam: ENABLE_RSCALING=1 RSCALING_MULTIPLIER=2 %command%\n  \
         Flatpak Sober: {sober_cmd}",
        dst_lib.display(),
        dst_json.display()
    ))
}

/// Install `librscaling_vk_layer.so` and `VkLayer_rscaling.json` into `~/.local/share/vulkan/implicit_layer.d/`.
pub fn install() -> Result<String, String> {
    let src_lib = find_built_layer_lib().ok_or_else(|| {
        "librscaling_vk_layer.so not found; build it first with `cargo build --release --workspace`"
            .to_string()
    })?;
    let dir = implicit_layer_dir()?;
    install_into(&dir, &src_lib)
}

/// Remove installed Vulkan implicit layer files from `dir`.
pub fn uninstall_from(dir: &Path) -> Result<String, String> {
    let dst_lib = dir.join(LAYER_LIB_NAME);
    let dst_json = dir.join(LAYER_JSON_NAME);
    let mut removed = Vec::new();
    for p in [&dst_json, &dst_lib] {
        if p.exists() {
            fs::remove_file(p).map_err(|e| format!("failed to remove {}: {e}", p.display()))?;
            removed.push(p.display().to_string());
        }
    }
    if removed.is_empty() {
        Ok("Vulkan implicit layer was not installed.".to_string())
    } else {
        Ok(format!("Removed:\n  {}", removed.join("\n  ")))
    }
}

/// Remove installed Vulkan implicit layer files from `~/.local/share/vulkan/implicit_layer.d/`.
pub fn uninstall() -> Result<String, String> {
    let dir = implicit_layer_dir()?;
    uninstall_from(&dir)
}

/// Launch a command with `ENABLE_RSCALING=1` and layer parameters configured.
pub fn launch_with_layer(
    program: &str,
    args: &[String],
    multiplier: u32,
    flow_scale: f32,
    sharpness: f32,
    log: bool,
) -> Result<ExitStatus, String> {
    let mode = if log {
        LayerLogMode::Enabled
    } else {
        LayerLogMode::Quiet
    };
    launch_with_layer_mode(program, args, multiplier, flow_scale, sharpness, mode)
}

/// Launch a command with `ENABLE_RSCALING=1` and layer parameters configured using [`LayerLogMode`].
pub fn launch_with_layer_mode(
    program: &str,
    args: &[String],
    multiplier: u32,
    flow_scale: f32,
    sharpness: f32,
    log: LayerLogMode,
) -> Result<ExitStatus, String> {
    let mut cmd = Command::new(program);
    cmd.args(args)
        .env("ENABLE_RSCALING", "1")
        .env("RSCALING_MULTIPLIER", multiplier.clamp(1, 8).to_string())
        .env(
            "RSCALING_FLOW_SCALE",
            format!("{:.2}", flow_scale.clamp(0.25, 1.0)),
        )
        .env(
            "RSCALING_SHARPNESS",
            format!("{:.2}", sharpness.clamp(0.0, 1.0)),
        );
    if log == LayerLogMode::Enabled {
        cmd.env("RSCALING_LOG", "1");
    }
    cmd.status()
        .map_err(|e| format!("failed to launch '{program}': {e}"))
}
