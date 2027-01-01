use std::process::Command;

use serde::{Deserialize, Serialize};
use x11rb::connection::Connection;
use x11rb::protocol::randr::ConnectionExt as RandrExt;
use x11rb::protocol::xproto::{ConnectionExt as XprotoExt, ImageFormat};
use x11rb::rust_connection::RustConnection;

use crate::capture::{CaptureBackend, CapturedFrame};
use crate::frame::RgbaFrame;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WindowInfo {
    pub id: String,
    pub title: String,
    pub app_class: String,
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
    pub backend: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DisplayInfo {
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub refresh_hz: f32,
}

/// Query the currently focused window (for auto-scale profile matching).
pub fn active_window() -> Option<WindowInfo> {
    let out = Command::new("hyprctl")
        .args(["-j", "activewindow"])
        .output()
        .ok()?;
    if out.status.success() {
        let client: HyprClient = serde_json::from_slice(&out.stdout).ok()?;
        if client.mapped && client.size[0] > 0 && client.size[1] > 0 {
            return Some(WindowInfo {
                id: client.address,
                title: client.title,
                app_class: client.class,
                x: client.at[0],
                y: client.at[1],
                width: client.size[0],
                height: client.size[1],
                backend: "wayland-hyprland".to_string(),
            });
        }
    }
    None
}

/// Persistent X11 capture session reusing one `RustConnection` across frames (no per-frame reconnect).
impl std::fmt::Debug for PersistentX11Capture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PersistentX11Capture")
            .field("window", &self.window)
            .finish_non_exhaustive()
    }
}

pub struct PersistentX11Capture {
    conn: RustConnection,
    window: u32,
}

impl PersistentX11Capture {
    pub fn open(window_id: Option<u32>) -> Result<Self, String> {
        let (conn, screen_num) =
            RustConnection::connect(None).map_err(|e| format!("X11 connect failed: {e}"))?;
        let window = window_id.unwrap_or_else(|| conn.setup().roots[screen_num].root);
        Ok(Self { conn, window })
    }

    pub fn capture(&self) -> Result<RgbaFrame, String> {
        let geom = self
            .conn
            .get_geometry(self.window)
            .map_err(|e| e.to_string())?
            .reply()
            .map_err(|e| e.to_string())?;
        let img = self
            .conn
            .get_image(
                ImageFormat::Z_PIXMAP,
                self.window,
                0,
                0,
                geom.width,
                geom.height,
                !0,
            )
            .map_err(|e| e.to_string())?
            .reply()
            .map_err(|e| e.to_string())?;

        let w = geom.width as usize;
        let h = geom.height as usize;
        let mut frame = RgbaFrame::new(w, h);
        for (i, chunk) in img.data.chunks_exact(4).take(w * h).enumerate() {
            let o = i * 4;
            frame.data[o] = chunk[2];
            frame.data[o + 1] = chunk[1];
            frame.data[o + 2] = chunk[0];
            frame.data[o + 3] = 255;
        }
        Ok(frame)
    }
}

/// Enumerate connected displays and refresh rates via Hyprland (`hyprctl`) or X11 RandR.
pub fn list_displays() -> Vec<DisplayInfo> {
    if let Ok(monitors) = list_hyprland_monitors()
        && !monitors.is_empty()
    {
        return monitors;
    }
    if let Ok(monitors) = list_x11_monitors()
        && !monitors.is_empty()
    {
        return monitors;
    }
    vec![DisplayInfo {
        name: "Primary Display".to_string(),
        width: 1920,
        height: 1080,
        refresh_hz: 60.0,
    }]
}

/// Enumerate open desktop windows via Hyprland (Wayland) and/or X11/XWayland.
pub fn list_windows() -> Vec<WindowInfo> {
    let mut windows = Vec::new();
    if let Ok(mut w) = list_hyprland_windows() {
        windows.append(&mut w);
    }
    if windows.is_empty()
        && let Ok(mut w) = list_x11_windows()
    {
        windows.append(&mut w);
    }
    windows
}

/// Capture a single RGBA frame from a desktop window (or full screen if `target` is `None`).
pub fn capture_once(target: Option<&WindowInfo>) -> Result<RgbaFrame, String> {
    if let Some(win) = target {
        if win.backend == "x11" {
            return capture_x11_window(win.id.parse::<u32>().map_err(|e| e.to_string())?);
        }
        return capture_grim_region(win.x, win.y, win.width, win.height);
    }

    if std::env::var_os("WAYLAND_DISPLAY").is_some() {
        capture_grim_fullscreen()
    } else {
        capture_x11_root()
    }
}

/// Live Linux window capture backend implementing `CaptureBackend`.
#[derive(Debug)]
pub struct LinuxCaptureBackend {
    pub target: Option<WindowInfo>,
    start_instant: std::time::Instant,
}

impl LinuxCaptureBackend {
    pub fn new(target: Option<WindowInfo>) -> Self {
        Self {
            target,
            start_instant: std::time::Instant::now(),
        }
    }
}

impl CaptureBackend for LinuxCaptureBackend {
    fn name(&self) -> &'static str {
        if std::env::var_os("WAYLAND_DISPLAY").is_some() {
            "Wayland/Hyprland (grim)"
        } else {
            "X11 (x11rb)"
        }
    }

    fn acquire_next_frame(&mut self) -> Option<CapturedFrame> {
        let frame = capture_once(self.target.as_ref()).ok()?;
        let timestamp_s = self.start_instant.elapsed().as_secs_f64();
        Some(CapturedFrame { frame, timestamp_s })
    }
}

// ---------- Hyprland (Wayland) helpers ----------

#[derive(Deserialize)]
struct HyprClient {
    address: String,
    title: String,
    class: String,
    at: [i32; 2],
    size: [u32; 2],
    mapped: bool,
}

#[derive(Deserialize)]
struct HyprMonitor {
    name: String,
    width: u32,
    height: u32,
    #[serde(rename = "refreshRate")]
    refresh_rate: f32,
}

fn list_hyprland_monitors() -> Result<Vec<DisplayInfo>, String> {
    let out = Command::new("hyprctl")
        .args(["-j", "monitors"])
        .output()
        .map_err(|e| format!("hyprctl unavailable: {e}"))?;
    if !out.status.success() {
        return Err("hyprctl monitors failed".to_string());
    }
    let parsed: Vec<HyprMonitor> =
        serde_json::from_slice(&out.stdout).map_err(|e| e.to_string())?;
    Ok(parsed
        .into_iter()
        .map(|m| DisplayInfo {
            name: m.name,
            width: m.width,
            height: m.height,
            refresh_hz: m.refresh_rate,
        })
        .collect())
}

fn list_hyprland_windows() -> Result<Vec<WindowInfo>, String> {
    let out = Command::new("hyprctl")
        .args(["-j", "clients"])
        .output()
        .map_err(|e| format!("hyprctl unavailable: {e}"))?;
    if !out.status.success() {
        return Err("hyprctl clients failed".to_string());
    }
    let parsed: Vec<HyprClient> =
        serde_json::from_slice(&out.stdout).map_err(|e| e.to_string())?;
    Ok(parsed
        .into_iter()
        .filter(|c| c.mapped && c.size[0] > 0 && c.size[1] > 0)
        .map(|c| WindowInfo {
            id: c.address,
            title: c.title,
            app_class: c.class,
            x: c.at[0],
            y: c.at[1],
            width: c.size[0],
            height: c.size[1],
            backend: "wayland-hyprland".to_string(),
        })
        .collect())
}

fn capture_grim_fullscreen() -> Result<RgbaFrame, String> {
    let out = Command::new("grim")
        .args(["-t", "ppm", "-"])
        .output()
        .map_err(|e| format!("grim unavailable: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "grim fullscreen capture failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    RgbaFrame::from_ppm_bytes(&out.stdout)
}

fn capture_grim_region(x: i32, y: i32, width: u32, height: u32) -> Result<RgbaFrame, String> {
    let geom = format!("{x},{y} {width}x{height}");
    let out = Command::new("grim")
        .args(["-t", "ppm", "-g", &geom, "-"])
        .output()
        .map_err(|e| format!("grim unavailable: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "grim region capture failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    RgbaFrame::from_ppm_bytes(&out.stdout)
}

// ---------- X11 / XWayland (x11rb) helpers ----------

fn list_x11_monitors() -> Result<Vec<DisplayInfo>, String> {
    let (conn, screen_num) =
        RustConnection::connect(None).map_err(|e| format!("X11 connect failed: {e}"))?;
    let screen = &conn.setup().roots[screen_num];
    let res = conn
        .randr_get_screen_resources_current(screen.root)
        .map_err(|e| e.to_string())?
        .reply()
        .map_err(|e| e.to_string())?;

    let mut displays = Vec::new();
    for crtc in &res.crtcs {
        let info = conn
            .randr_get_crtc_info(*crtc, res.config_timestamp)
            .map_err(|e| e.to_string())?
            .reply()
            .map_err(|e| e.to_string())?;
        if info.width == 0 || info.height == 0 {
            continue;
        }
        let mut hz = 60.0f32;
        if let Some(mode) = res.modes.iter().find(|m| m.id == info.mode) {
            let denom = (mode.htotal as f32) * (mode.vtotal as f32);
            if denom > 0.0 {
                hz = mode.dot_clock as f32 / denom;
            }
        }
        displays.push(DisplayInfo {
            name: format!("CRTC-{}", crtc),
            width: info.width as u32,
            height: info.height as u32,
            refresh_hz: hz,
        });
    }
    Ok(displays)
}

fn list_x11_windows() -> Result<Vec<WindowInfo>, String> {
    let (conn, screen_num) =
        RustConnection::connect(None).map_err(|e| format!("X11 connect failed: {e}"))?;
    let screen = &conn.setup().roots[screen_num];
    let tree = conn
        .query_tree(screen.root)
        .map_err(|e| e.to_string())?
        .reply()
        .map_err(|e| e.to_string())?;

    let wm_name_atom = conn
        .intern_atom(false, b"WM_NAME")
        .map_err(|e| e.to_string())?
        .reply()
        .map_err(|e| e.to_string())?
        .atom;

    let mut out = Vec::new();
    for win in tree.children {
        let Ok(geom_cookie) = conn.get_geometry(win) else {
            continue;
        };
        let Ok(geom) = geom_cookie.reply() else {
            continue;
        };
        if geom.width < 100 || geom.height < 100 {
            continue;
        }
        let title = conn
            .get_property(false, win, wm_name_atom, x11rb::protocol::xproto::AtomEnum::STRING, 0, 256)
            .ok()
            .and_then(|c| c.reply().ok())
            .and_then(|r| String::from_utf8(r.value).ok())
            .unwrap_or_default();
        if title.is_empty() {
            continue;
        }
        out.push(WindowInfo {
            id: win.to_string(),
            title,
            app_class: "x11".to_string(),
            x: geom.x as i32,
            y: geom.y as i32,
            width: geom.width as u32,
            height: geom.height as u32,
            backend: "x11".to_string(),
        });
    }
    Ok(out)
}

fn capture_x11_root() -> Result<RgbaFrame, String> {
    let (conn, screen_num) =
        RustConnection::connect(None).map_err(|e| format!("X11 connect failed: {e}"))?;
    let screen = &conn.setup().roots[screen_num];
    capture_x11_window(screen.root)
}

fn capture_x11_window(window: u32) -> Result<RgbaFrame, String> {
    let (conn, _) =
        RustConnection::connect(None).map_err(|e| format!("X11 connect failed: {e}"))?;
    let geom = conn
        .get_geometry(window)
        .map_err(|e| e.to_string())?
        .reply()
        .map_err(|e| e.to_string())?;
    let img = conn
        .get_image(
            ImageFormat::Z_PIXMAP,
            window,
            0,
            0,
            geom.width,
            geom.height,
            !0,
        )
        .map_err(|e| e.to_string())?
        .reply()
        .map_err(|e| e.to_string())?;

    let w = geom.width as usize;
    let h = geom.height as usize;
    let mut frame = RgbaFrame::new(w, h);
    // X11 ZPixmap on 24/32-bit visuals is typically BGRX
    for (i, chunk) in img.data.chunks_exact(4).take(w * h).enumerate() {
        let o = i * 4;
        frame.data[o] = chunk[2];
        frame.data[o + 1] = chunk[1];
        frame.data[o + 2] = chunk[0];
        frame.data[o + 3] = 255;
    }
    Ok(frame)
}
