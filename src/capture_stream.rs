use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::capture::CapturedFrame;
use crate::frame::RgbaFrame;
use crate::linux_capture::{self, WindowInfo};
use crate::pipewire_stream::NativePipeWireStream;

/// Source selection for `CaptureStream`.
#[derive(Clone, Debug)]
pub enum CaptureSource {
    Synthetic,
    Desktop(Option<WindowInfo>),
    PipeWireNode(u32),
}

/// Runtime capability report for Linux capture backends.
#[derive(Clone, Debug)]
pub struct ZeroCopyCapabilities {
    pub pipewire_lib: bool,
    pub xdg_desktop_portal: bool,
    pub drm_render_node: bool,
    pub wayland_session: bool,
    pub x11_display: bool,
    pub grim_available: bool,
    pub active_strategy: String,
}

impl ZeroCopyCapabilities {
    pub fn probe() -> Self {
        let pipewire_lib = Command::new("pkg-config")
            .args(["--exists", "libpipewire-0.3"])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .is_ok_and(|s| s.success());
        let xdg_desktop_portal = Path::new("/usr/lib/xdg-desktop-portal").exists()
            || Path::new("/usr/libexec/xdg-desktop-portal").exists()
            || Command::new("pgrep")
                .args(["-x", "xdg-desktop-portal"])
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .status()
                .is_ok_and(|s| s.success());
        let drm_render_node = Path::new("/dev/dri/renderD128").exists();
        let wayland_session = std::env::var_os("WAYLAND_DISPLAY").is_some();
        let x11_display = std::env::var_os("DISPLAY").is_some();
        let grim_available = Command::new("which")
            .arg("grim")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .is_ok_and(|s| s.success());

        let active_strategy = if wayland_session && grim_available {
            "Threaded Wayland region capture (grim; PipeWire node capture available)".to_string()
        } else if x11_display {
            "Threaded persistent X11 capture (x11rb)".to_string()
        } else {
            "Synthetic capture fallback".to_string()
        };

        Self {
            pipewire_lib,
            xdg_desktop_portal,
            drm_render_node,
            wayland_session,
            x11_display,
            grim_available,
            active_strategy,
        }
    }
}

struct SharedSlot {
    latest: Option<CapturedFrame>,
    captured_count: u64,
    dropped_count: u64,
    capture_fps: f64,
    last_error: Option<String>,
}

/// Non-blocking continuous background capture stream.
/// Keeps the latest frame in a shared slot so capture latency never stalls the render/GUI thread.
pub struct CaptureStream {
    running: Arc<AtomicBool>,
    slot: Arc<Mutex<SharedSlot>>,
    handle: Option<JoinHandle<()>>,
}

impl std::fmt::Debug for CaptureStream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CaptureStream")
            .field("running", &self.running.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

impl CaptureStream {
    pub fn start(target: Option<WindowInfo>, synthetic: bool) -> Self {
        let source = if synthetic {
            CaptureSource::Synthetic
        } else {
            CaptureSource::Desktop(target)
        };
        Self::start_source(source)
    }

    pub fn start_source(source: CaptureSource) -> Self {
        let running = Arc::new(AtomicBool::new(true));
        let slot = Arc::new(Mutex::new(SharedSlot {
            latest: None,
            captured_count: 0,
            dropped_count: 0,
            capture_fps: 0.0,
            last_error: None,
        }));

        let run_flag = Arc::clone(&running);
        let shared = Arc::clone(&slot);
        let handle = thread::Builder::new()
            .name("rscaling-capture".to_string())
            .spawn(move || {
                capture_thread_main(source, &run_flag, &shared);
            })
            .ok();

        Self {
            running,
            slot,
            handle,
        }
    }

    /// Take the latest captured frame without blocking the render thread.
    pub fn try_take_latest(&self) -> Option<CapturedFrame> {
        self.slot.lock().ok().and_then(|mut s| s.latest.take())
    }

    pub fn stats(&self) -> (u64, u64, f64, Option<String>) {
        self.slot
            .lock()
            .map(|s| {
                (
                    s.captured_count,
                    s.dropped_count,
                    s.capture_fps,
                    s.last_error.clone(),
                )
            })
            .unwrap_or((0, 0, 0.0, None))
    }

    pub fn stop(&mut self) {
        self.running.store(false, Ordering::Relaxed);
        if let Some(h) = self.handle.take()
            && let Err(e) = h.join()
        {
            eprintln!("capture thread join error: {e:?}");
        }
    }
}

impl Drop for CaptureStream {
    fn drop(&mut self) {
        self.stop();
    }
}

fn capture_thread_main(source: CaptureSource, run_flag: &AtomicBool, shared: &Mutex<SharedSlot>) {
    let start = Instant::now();
    let mut prev = Instant::now();
    let mut frame_idx = 0u64;
    let mut ema_fps = 0.0f64;

    let mut pw_stream = match &source {
        CaptureSource::PipeWireNode(node_id) => match NativePipeWireStream::start(*node_id) {
            Ok(s) => Some(s),
            Err(e) => {
                if let Ok(mut guard) = shared.lock() {
                    guard.last_error = Some(e);
                }
                return;
            }
        },
        _ => None,
    };

    let mut desktop_target = match &source {
        CaptureSource::Desktop(t) => t.clone(),
        _ => None,
    };
    let mut last_geom_refresh = Instant::now();

    // Open persistent X11 connection for both specific X11 windows and X11 fullscreen.
    let x11_session = match &source {
        CaptureSource::Desktop(Some(win)) if win.backend == "x11" => win
            .id
            .parse::<u32>()
            .ok()
            .and_then(|id| linux_capture::PersistentX11Capture::open(Some(id)).ok()),
        CaptureSource::Desktop(None) if std::env::var_os("WAYLAND_DISPLAY").is_none() => {
            linux_capture::PersistentX11Capture::open(None).ok()
        }
        _ => None,
    };

    while run_flag.load(Ordering::Relaxed) {
        let result = match &source {
            CaptureSource::Synthetic => {
                let motion = ((frame_idx * 4) % 160) as i32;
                frame_idx += 1;
                thread::sleep(Duration::from_millis(8));
                Ok(RgbaFrame::synthetic_scene(320, 180, motion))
            }
            CaptureSource::PipeWireNode(_) => {
                if let Some(pw) = &mut pw_stream {
                    if let Some(frame) = pw.try_take_frame() {
                        Ok(frame)
                    } else {
                        thread::sleep(Duration::from_millis(2));
                        continue;
                    }
                } else {
                    Err("PipeWire stream not connected".to_string())
                }
            }
            CaptureSource::Desktop(_) => {
                if let Some(x11) = &x11_session {
                    x11.capture()
                } else {
                    // Periodically track moves/resizes of the Hyprland target window.
                    if let Some(win) = &desktop_target
                        && win.backend == "wayland-hyprland"
                        && last_geom_refresh.elapsed() >= Duration::from_millis(250)
                    {
                        last_geom_refresh = Instant::now();
                        if let Some(fresh) = linux_capture::refresh_hyprland_window(&win.id) {
                            desktop_target = Some(fresh);
                        }
                    }
                    linux_capture::capture_once(desktop_target.as_ref())
                }
            }
        };

        let now = Instant::now();
        let dt = now.duration_since(prev).as_secs_f64();
        prev = now;
        if dt > 0.0 {
            let inst_fps = 1.0 / dt;
            ema_fps = if ema_fps == 0.0 {
                inst_fps
            } else {
                ema_fps * 0.85 + inst_fps * 0.15
            };
        }

        if let Ok(mut guard) = shared.lock() {
            match result {
                Ok(frame) => {
                    if guard.latest.is_some() {
                        guard.dropped_count += 1;
                    }
                    guard.latest = Some(CapturedFrame {
                        frame,
                        timestamp_s: start.elapsed().as_secs_f64(),
                    });
                    guard.captured_count += 1;
                    guard.capture_fps = ema_fps;
                    guard.last_error = None;
                }
                Err(e) => {
                    guard.last_error = Some(e);
                    drop(guard);
                    thread::sleep(Duration::from_millis(50));
                }
            }
        }
    }
}
