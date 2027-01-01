use std::path::PathBuf;
use std::process::Command;

/// Native Linux file picker using `zenity` (zero extra GTK compile-time deps).
pub fn pick_open_image() -> Option<PathBuf> {
    let out = Command::new("zenity")
        .args([
            "--file-selection",
            "--title=Abrir imagem",
            "--file-filter=Imagens | *.png *.jpg *.jpeg *.webp *.bmp *.ppm",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if s.is_empty() {
        None
    } else {
        Some(PathBuf::from(s))
    }
}

pub fn pick_save_image() -> Option<PathBuf> {
    let out = Command::new("zenity")
        .args([
            "--file-selection",
            "--save",
            "--confirm-overwrite",
            "--title=Salvar imagem",
            "--filename=scaled.png",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if s.is_empty() {
        None
    } else {
        Some(PathBuf::from(s))
    }
}

/// Install `rscaling.desktop` and SVG icon into XDG user directories.
pub fn install_desktop_entry() -> Result<String, String> {
    let home = std::env::var("HOME").map_err(|_| "HOME not set".to_string())?;
    let apps_dir = PathBuf::from(&home).join(".local/share/applications");
    let icon_dir = PathBuf::from(&home).join(".local/share/icons/hicolor/scalable/apps");
    std::fs::create_dir_all(&apps_dir).map_err(|e| e.to_string())?;
    std::fs::create_dir_all(&icon_dir).map_err(|e| e.to_string())?;

    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let desktop_path = apps_dir.join("rscaling.desktop");
    let icon_path = icon_dir.join("rscaling.svg");

    let desktop = format!(
        "[Desktop Entry]\nType=Application\nName=rscaling\n\
         Comment=Clean-room Rust scaling & frame generation (wgpu/Vulkan)\n\
         Exec=\"{}\" gui\nIcon=rscaling\nTerminal=false\nCategories=Game;Utility;Graphics;\n",
        exe.display()
    );
    std::fs::write(&desktop_path, desktop).map_err(|e| e.to_string())?;
    std::fs::write(&icon_path, include_str!("../assets/rscaling.svg"))
        .map_err(|e| e.to_string())?;
    Ok(format!(
        "Installed:\n  {}\n  {}",
        desktop_path.display(),
        icon_path.display()
    ))
}
