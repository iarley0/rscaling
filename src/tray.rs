//! Persistent Linux `StatusNotifierItem` system tray icon (`ksni`) + desktop notification bridge.

use std::process::Command;

/// Lightweight system tray state and notification helper.
#[derive(Clone, Debug)]
pub struct TrayStatus {
    pub active: bool,
    pub overlay_open: bool,
    pub last_message: String,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct TrayActivity {
    pub active: bool,
    pub overlay_open: bool,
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
        self.update_activity(
            TrayActivity {
                active,
                overlay_open,
            },
            message,
        );
    }

    pub fn update_activity(&mut self, activity: TrayActivity, message: impl Into<String>) {
        self.active = activity.active;
        self.overlay_open = activity.overlay_open;
        self.last_message = message.into();
    }

    pub fn notify(&self, title: &str, body: &str) {
        if let Err(e) = Command::new("notify-send")
            .args(["-a", "rscaling", "-u", "low", title, body])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
        {
            eprintln!("notify-send unavailable: {e}");
        }
    }
}

#[cfg(feature = "tray-sni")]
mod sni {
    use ksni::menu::{MenuItem, StandardItem};
    use ksni::{Icon, Tray, TrayService};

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

        fn icon_pixmap(&self) -> Vec<Icon> {
            // Embedded 16x16 ARGB32 fallback icon so the tray works even before `install-desktop`.
            let mut data = Vec::with_capacity(16 * 16 * 4);
            for y in 0..16 {
                for x in 0..16 {
                    let border = x <= 1 || y <= 1 || x >= 14 || y >= 14;
                    let inner = (4..=11).contains(&x) && (4..=11).contains(&y);
                    let (a, r, g, b) = if border {
                        (255u8, 112u8, 214u8, 255u8)
                    } else if inner {
                        (255u8, 58u8, 134u8, 255u8)
                    } else {
                        (255u8, 24u8, 27u8, 34u8)
                    };
                    data.extend_from_slice(&[a, r, g, b]);
                }
            }
            vec![Icon {
                width: 16,
                height: 16,
                data,
            }]
        }

        fn id(&self) -> String {
            "rscaling".to_string()
        }

        fn activate(&mut self, _x: i32, _y: i32) {
            if let Err(e) = hotkey::send_command(ControlCommand::Toggle) {
                eprintln!("tray toggle failed: {e}");
            }
        }

        fn menu(&self) -> Vec<MenuItem<Self>> {
            vec![
                StandardItem {
                    label: "Escalonar / Parar".to_string(),
                    activate: Box::new(|_| {
                        if let Err(e) = hotkey::send_command(ControlCommand::Toggle) {
                            eprintln!("tray toggle failed: {e}");
                        }
                    }),
                    ..Default::default()
                }
                .into(),
                StandardItem {
                    label: "Overlay Click-Through".to_string(),
                    activate: Box::new(|_| {
                        if let Err(e) = hotkey::send_command(ControlCommand::Overlay) {
                            eprintln!("tray overlay failed: {e}");
                        }
                    }),
                    ..Default::default()
                }
                .into(),
                MenuItem::Separator,
                StandardItem {
                    label: "Sair".to_string(),
                    activate: Box::new(|_| {
                        if let Err(e) = hotkey::send_command(ControlCommand::Quit) {
                            eprintln!("tray quit failed: {e}");
                        }
                    }),
                    ..Default::default()
                }
                .into(),
            ]
        }
    }

    pub fn spawn_sni_tray() -> Option<ksni::Handle<RscalingTray>> {
        std::env::var_os("DBUS_SESSION_BUS_ADDRESS")?;
        let service = TrayService::new(RscalingTray);
        let handle = service.handle();
        service.spawn();
        Some(handle)
    }
}

/// Owned tray lifecycle guard; shuts down the StatusNotifierItem cleanly when dropped.
pub struct TrayGuard {
    #[cfg(feature = "tray-sni")]
    handle: Option<ksni::Handle<sni::RscalingTray>>,
}

impl std::fmt::Debug for TrayGuard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TrayGuard").finish_non_exhaustive()
    }
}

impl Drop for TrayGuard {
    fn drop(&mut self) {
        #[cfg(feature = "tray-sni")]
        if let Some(h) = self.handle.take() {
            h.shutdown();
        }
    }
}

/// Spawn the persistent StatusNotifierItem tray icon when `tray-sni` is enabled and D-Bus is present.
pub fn spawn_tray_icon() -> Option<TrayGuard> {
    #[cfg(feature = "tray-sni")]
    {
        sni::spawn_sni_tray().map(|h| TrayGuard { handle: Some(h) })
    }
    #[cfg(not(feature = "tray-sni"))]
    {
        None
    }
}
