//! System tray status & quick-menu controller (StatusNotifier / desktop notification bridge).

use std::process::Command;

/// Lightweight system tray bridge using `notify-send` / IPC actions without C/GTK3 build overhead.
#[derive(Clone, Debug)]
pub struct TrayStatus {
    pub active: bool,
    pub overlay_open: bool,
    pub last_message: String,
}

impl Default for TrayStatus {
    fn default() -> Self {
        Self {
            active: false,
            overlay_open: false,
            last_message: "Idle".to_string(),
        }
    }
}

impl TrayStatus {
    pub fn update(&mut self, active: bool, overlay_open: bool, message: impl Into<String>) {
        self.active = active;
        self.overlay_open = overlay_open;
        self.last_message = message.into();
    }

    /// Emit a non-blocking desktop notification when toggling scaling in background / overlay mode.
    pub fn notify(&self, title: &str, body: &str) {
        let _ = Command::new("notify-send")
            .args(["-a", "rscaling", "-u", "low", title, body])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn();
    }
}
