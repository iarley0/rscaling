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
            .arg("vulkan1.1")
            .arg("-o")
            .arg(&dst)
            .arg(&src)
            .status()?;
        if !status.success() {
            return Err(format!("glslangValidator failed for {name}").into());
        }

        if let Ok(st) = Command::new("spirv-val")
            .arg("--target-env")
            .arg("vulkan1.1")
            .arg(&dst)
            .status()
            && !st.success()
        {
            return Err(format!("spirv-val rejected compiled {spv_name}").into());
        }
    }
    Ok(())
}
