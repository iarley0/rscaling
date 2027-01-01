use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::capture::CapturedFrame;
use crate::frame::RgbaFrame;
use crate::linux_capture::{self, WindowInfo};

/// Runtime capability report for zero-copy Linux capture backends (PipeWire / DMA-BUF / Portal).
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
            .status()
            .is_ok_and(|s| s.success());
        let xdg_desktop_portal = Path::new("/usr/lib/xdg-desktop-portal").exists()
            || Path::new("/usr/libexec/xdg-desktop-portal").exists()
            || Command::new("pgrep")
                .args(["-x", "xdg-desktop-portal"])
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
            if pipewire_lib && drm_render_node {
                "Threaded Wayland capture (PipeWire/DMA-BUF ready)".to_string()
            } else {
                "Threaded Wayland capture (grim)".to_string()
            }
        } else if x11_display {
            "Threaded X11 capture (x11rb)".to_string()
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
impl std::fmt::Debug for CaptureStream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CaptureStream")
            .field("running", &self.running.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

pub struct CaptureStream {
    running: Arc<AtomicBool>,
    slot: Arc<Mutex<SharedSlot>>,
    handle: Option<JoinHandle<()>>,
}

impl CaptureStream {
    pub fn start(target: Option<WindowInfo>, synthetic: bool) -> Self {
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
                let start = Instant::now();
                let mut prev = Instant::now();
                let mut frame_idx = 0u64;
                let mut ema_fps = 0.0f64;

                let x11_session = if !synthetic
                    && target.as_ref().is_some_and(|w| w.backend == "x11")
                {
                    target
                        .as_ref()
                        .and_then(|w| w.id.parse::<u32>().ok())
                        .and_then(|id| linux_capture::PersistentX11Capture::open(Some(id)).ok())
                } else {
                    None
                };

                while run_flag.load(Ordering::Relaxed) {
                    let result = if synthetic {
                        let motion = ((frame_idx * 4) % 160) as i32;
                        frame_idx += 1;
                        thread::sleep(Duration::from_millis(8));
                        Ok(RgbaFrame::synthetic_scene(320, 180, motion))
                    } else if let Some(x11) = &x11_session {
                        x11.capture()
                    } else {
                        linux_capture::capture_once(target.as_ref())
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
            .map(|s| (s.captured_count, s.dropped_count, s.capture_fps, s.last_error.clone()))
            .unwrap_or((0, 0, 0.0, None))
    }

    pub fn stop(&mut self) {
        self.running.store(false, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for CaptureStream {
    fn drop(&mut self) {
        self.stop();
    }
}
