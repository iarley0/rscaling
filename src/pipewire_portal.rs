//! PipeWire + `xdg-desktop-portal` ScreenCast integration (Wayland zero-copy session control).

use std::process::Command;

/// Status of the host's `org.freedesktop.portal.ScreenCast` D-Bus interface.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScreenCastPortalStatus {
    pub portal_reachable: bool,
    pub available_source_types: u32,
    pub available_cursor_modes: u32,
    pub pipewire_daemon_running: bool,
    pub notes: String,
}

impl ScreenCastPortalStatus {
    /// Query the live `xdg-desktop-portal` ScreenCast interface using `gdbus`.
    pub fn probe() -> Self {
        let pipewire_daemon_running = Command::new("pgrep")
            .args(["-x", "pipewire"])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .is_ok_and(|s| s.success());

        let source_types = query_portal_u32("AvailableSourceTypes").unwrap_or(0);
        let cursor_modes = query_portal_u32("AvailableCursorModes").unwrap_or(0);
        let portal_reachable = source_types > 0 || cursor_modes > 0;

        let notes = if portal_reachable && pipewire_daemon_running {
            format!(
                "ScreenCast ready (sources=0b{source_types:b}, cursor_modes=0b{cursor_modes:b}, PipeWire running)"
            )
        } else if pipewire_daemon_running {
            "PipeWire running; portal ScreenCast not responding on session bus".to_string()
        } else {
            "PipeWire daemon not detected; using threaded Wayland/X11 fallback".to_string()
        };

        Self {
            portal_reachable,
            available_source_types: source_types,
            available_cursor_modes: cursor_modes,
            pipewire_daemon_running,
            notes,
        }
    }

    /// Request a ScreenCast session handle via `org.freedesktop.portal.ScreenCast.CreateSession`.
    /// Returns the D-Bus object path if the portal accepts the session.
    pub fn create_session(token: &str) -> Result<String, String> {
        let arg = format!(
            "{{'handle_token': <'{token}'>, 'session_handle_token': <'{token}_sess'>}}"
        );
        let out = Command::new("gdbus")
            .args([
                "call",
                "--session",
                "--dest",
                "org.freedesktop.portal.Desktop",
                "--object-path",
                "/org/freedesktop/portal/desktop",
                "--method",
                "org.freedesktop.portal.ScreenCast.CreateSession",
                &arg,
            ])
            .output()
            .map_err(|e| format!("gdbus unavailable: {e}"))?;
        if !out.status.success() {
            return Err(String::from_utf8_lossy(&out.stderr).trim().to_string());
        }
        Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
    }
}

fn query_portal_u32(property: &str) -> Option<u32> {
    let out = Command::new("gdbus")
        .args([
            "call",
            "--session",
            "--dest",
            "org.freedesktop.portal.Desktop",
            "--object-path",
            "/org/freedesktop/portal/desktop",
            "--method",
            "org.freedesktop.DBus.Properties.Get",
            "org.freedesktop.portal.ScreenCast",
            property,
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    // Typical gdbus output: "(<uint32 7>,)"
    text.split_whitespace()
        .find_map(|tok| tok.trim_end_matches(|c: char| !c.is_ascii_digit()).parse::<u32>().ok())
}
