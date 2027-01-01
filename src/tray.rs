//! Persistent Linux `StatusNotifierItem` system tray icon (`ksni`) + desktop notification bridge.

use std::process::Command;

/// Lightweight system tray state and notification helper.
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

    pub fn notify(&self, title: &str, body: &str) {
        let _ = Command::new("notify-send")
            .args(["-a", "rscaling", "-u", "low", title, body])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn();
    }
}

#[cfg(feature = "tray-sni")]
mod sni {
    use ksni::menu::{MenuItem, StandardItem};
    use ksni::{Tray, TrayService};

    use crate::hotkey::{self, ControlCommand};

    #[derive(Debug)]
    pub struct RscalingTray;

    impl Tray for RscalingTray {
        fn title(&self) -> String {
            "rscaling".to_string()
        }

        fn icon_name(&self) -> String {
            "rscaling".to_string()
        }

        fn id(&self) -> String {
            "rscaling".to_string()
        }

        fn activate(&mut self, _x: i32, _y: i32) {
            let _ = hotkey::send_command(ControlCommand::Toggle);
        }

        fn menu(&self) -> Vec<MenuItem<Self>> {
            vec![
                StandardItem {
                    label: "Escalonar / Parar".to_string(),
                    activate: Box::new(|_| {
                        let _ = hotkey::send_command(ControlCommand::Toggle);
                    }),
                    ..Default::default()
                }
                .into(),
                StandardItem {
                    label: "Overlay Click-Through".to_string(),
                    activate: Box::new(|_| {
                        let _ = hotkey::send_command(ControlCommand::Overlay);
                    }),
                    ..Default::default()
                }
                .into(),
                MenuItem::Separator,
                StandardItem {
                    label: "Sair".to_string(),
                    activate: Box::new(|_| {
                        let _ = hotkey::send_command(ControlCommand::Quit);
                    }),
                    ..Default::default()
                }
                .into(),
            ]
        }
    }

    pub fn spawn_sni_tray() -> ksni::Handle<RscalingTray> {
        let service = TrayService::new(RscalingTray);
        let handle = service.handle();
        service.spawn();
        handle
    }
}

/// Spawn the persistent StatusNotifierItem tray icon in a background thread when `tray-sni` is enabled.
#[cfg(feature = "tray-sni")]
pub fn spawn_tray_icon() -> bool {
    let _handle = sni::spawn_sni_tray();
    true
}

#[cfg(not(feature = "tray-sni"))]
pub fn spawn_tray_icon() -> bool {
    false
}
