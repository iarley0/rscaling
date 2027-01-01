use std::env;
use std::path::PathBuf;
use std::process::Command;

const SHADERS: &[&str] = &[
    "luma_pyr.comp",
    "dense_flow.comp",
    "flow_smooth.comp",
    "ui_mask.comp",
    "synth_rcas.comp",
];

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo:rerun-if-changed=build.rs");
    let out_dir = PathBuf::from(env::var("OUT_DIR")?);
    let shader_dir = PathBuf::from("shaders");

    for name in SHADERS {
        let src = shader_dir.join(name);
        println!("cargo:rerun-if-changed={}", src.display());
        let spv_name = format!("{}.spv", name.trim_end_matches(".comp"));
        let dst = out_dir.join(&spv_name);

        let status = Command::new("glslangValidator")
            .arg("-V")
            .arg("--target-env")
            .arg("vulkan1.0")
            .arg("-o")
            .arg(&dst)
            .arg(&src)
            .status()
            .map_err(|e| {
                format!("failed to execute glslangValidator (install the `glslang` package): {e}")
            })?;
        if !status.success() {
            return Err(format!("glslangValidator failed for {name}").into());
        }

        match Command::new("spirv-val")
            .arg("--target-env")
            .arg("vulkan1.0")
            .arg(&dst)
            .status()
        {
            Ok(st) if !st.success() => {
                return Err(format!("spirv-val rejected compiled {spv_name}").into());
            }
            Ok(_) => {}
            Err(_) => {
                println!(
                    "cargo:warning=spirv-val not found; skipping SPIR-V validation for {spv_name}"
                );
            }
        }
    }
    Ok(())
}
