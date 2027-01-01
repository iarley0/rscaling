//! PipeWire + `xdg-desktop-portal` ScreenCast integration (Wayland session probing & handshake).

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

    /// Validate a D-Bus ScreenCast token (alphanumeric/underscore only) before constructing request options.
    pub fn validate_token(token: &str) -> Result<&str, String> {
        if token.is_empty()
            || token.len() > 64
            || !token
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_')
        {
            return Err(
                "invalid ScreenCast handle token (use 1..=64 ASCII alphanumeric/_ chars)"
                    .to_string(),
            );
        }
        Ok(token)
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
    text.split_whitespace().find_map(|tok| {
        tok.trim_end_matches(|c: char| !c.is_ascii_digit())
            .parse::<u32>()
            .ok()
    })
}
