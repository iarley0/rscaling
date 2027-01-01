use std::io::{BufRead, BufReader, Read, Write};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::thread;
use std::time::Duration;

/// Global hotkey / external IPC command sent by `rscaling ctl <cmd>` or compositor keybinds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ControlCommand {
    Toggle,
    Start,
    Stop,
    Overlay,
    Quit,
}

impl ControlCommand {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "toggle" => Some(Self::Toggle),
            "start" => Some(Self::Start),
            "stop" => Some(Self::Stop),
            "overlay" => Some(Self::Overlay),
            "quit" | "exit" => Some(Self::Quit),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Toggle => "toggle",
            Self::Start => "start",
            Self::Stop => "stop",
            Self::Overlay => "overlay",
            Self::Quit => "quit",
        }
    }
}

/// Default per-user Unix domain socket path for global hotkey IPC.
pub fn default_socket_path() -> PathBuf {
    if let Ok(runtime) = std::env::var("XDG_RUNTIME_DIR")
        && !runtime.is_empty()
    {
        return PathBuf::from(runtime).join("rscaling.sock");
    }
    let user = std::env::var("USER")
        .or_else(|_| std::env::var("LOGNAME"))
        .unwrap_or_else(|_| "user".to_string());
    let sanitized: String = user
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
        .collect();
    PathBuf::from(format!("/tmp/rscaling-{sanitized}.sock"))
}

pub type WakeupFn = Arc<dyn Fn() + Send + Sync>;

/// Non-blocking IPC server allowing global Wayland/X11 compositor binds and tray actions to control `rscaling`.
pub struct HotkeyServer {
    pub socket_path: PathBuf,
    rx: Receiver<ControlCommand>,
    running: Arc<AtomicBool>,
}

impl std::fmt::Debug for HotkeyServer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HotkeyServer")
            .field("socket_path", &self.socket_path)
            .finish_non_exhaustive()
    }
}

impl HotkeyServer {
    pub fn start() -> Result<Self, String> {
        Self::start_at(default_socket_path(), None)
    }

    pub fn start_with_wakeup(wakeup: Option<WakeupFn>) -> Result<Self, String> {
        Self::start_at(default_socket_path(), wakeup)
    }

    pub fn start_at(socket_path: PathBuf, wakeup: Option<WakeupFn>) -> Result<Self, String> {
        if socket_path.exists() {
            // Do not hijack a live running instance; only unlink a stale socket.
            if UnixStream::connect(&socket_path).is_ok() {
                return Err(format!(
                    "another rscaling instance is already listening on {}",
                    socket_path.display()
                ));
            }
            if let Err(e) = std::fs::remove_file(&socket_path) {
                return Err(format!(
                    "failed to remove stale socket {}: {e}",
                    socket_path.display()
                ));
            }
        }

        let listener = UnixListener::bind(&socket_path)
            .map_err(|e| format!("failed to bind IPC socket {}: {e}", socket_path.display()))?;
        if let Err(e) =
            std::fs::set_permissions(&socket_path, std::fs::Permissions::from_mode(0o600))
        {
            eprintln!(
                "warning: could not set 0600 on {}: {e}",
                socket_path.display()
            );
        }
        if let Err(e) = listener.set_nonblocking(true) {
            return Err(format!("failed to set nonblocking IPC socket: {e}"));
        }

        let (tx, rx) = mpsc::sync_channel(64);
        let running = Arc::new(AtomicBool::new(true));
        let run_flag = Arc::clone(&running);

        thread::Builder::new()
            .name("rscaling-ipc".to_string())
            .spawn(move || {
                while run_flag.load(Ordering::Relaxed) {
                    match listener.accept() {
                        Ok((mut stream, _)) => {
                            let _ = stream.set_read_timeout(Some(Duration::from_millis(250)));
                            let _ = stream.set_write_timeout(Some(Duration::from_millis(250)));
                            let Ok(cloned) = stream.try_clone() else {
                                continue;
                            };
                            let mut reader = BufReader::new(cloned.take(256));
                            let mut line = String::new();
                            if reader.read_line(&mut line).is_ok() {
                                if let Some(cmd) = ControlCommand::parse(&line) {
                                    if tx.try_send(cmd).is_ok() {
                                        if let Some(wake) = &wakeup {
                                            wake();
                                        }
                                        let _ = writeln!(stream, "ok:{}", cmd.as_str());
                                    } else {
                                        let _ = writeln!(stream, "err:queue full");
                                    }
                                } else {
                                    let _ = writeln!(stream, "err:unknown command");
                                }
                            }
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            thread::sleep(Duration::from_millis(20));
                        }
                        Err(_) => {
                            thread::sleep(Duration::from_millis(50));
                        }
                    }
                }
            })
            .map_err(|e| format!("failed to spawn IPC thread: {e}"))?;

        Ok(Self {
            socket_path,
            rx,
            running,
        })
    }

    pub fn poll(&self) -> Vec<ControlCommand> {
        let mut cmds = Vec::new();
        while let Ok(c) = self.rx.try_recv() {
            cmds.push(c);
        }
        cmds
    }
}

impl Drop for HotkeyServer {
    fn drop(&mut self) {
        self.running.store(false, Ordering::Relaxed);
        if self.socket_path.exists()
            && let Err(e) = std::fs::remove_file(&self.socket_path)
        {
            eprintln!(
                "warning: failed to remove IPC socket {}: {e}",
                self.socket_path.display()
            );
        }
    }
}

/// Send a control command to a running `rscaling` GUI instance via IPC socket.
pub fn send_command(cmd: ControlCommand) -> Result<String, String> {
    send_command_to(&default_socket_path(), cmd)
}

pub fn send_command_to(path: &Path, cmd: ControlCommand) -> Result<String, String> {
    let mut stream = UnixStream::connect(path)
        .map_err(|e| format!("no running rscaling instance at {}: {e}", path.display()))?;
    let _ = stream.set_read_timeout(Some(Duration::from_millis(500)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(500)));
    writeln!(stream, "{}", cmd.as_str()).map_err(|e| e.to_string())?;
    let mut resp = String::new();
    let mut reader = BufReader::new(stream.take(256));
    reader.read_line(&mut resp).map_err(|e| e.to_string())?;
    Ok(resp.trim().to_string())
}

/// Register a global Hyprland keybind pointing to `rscaling ctl toggle`.
pub fn register_hyprland_bind(mods: &str, key: &str) -> Result<String, String> {
    let exe = std::env::current_exe()
        .map_err(|e| e.to_string())?
        .display()
        .to_string();
    let bind_arg = format!("{mods}, {key}, exec, \"{exe}\" ctl toggle");
    let out = Command::new("hyprctl")
        .args(["keyword", "bind", &bind_arg])
        .output()
        .map_err(|e| format!("hyprctl unavailable: {e}"))?;
    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr).trim().to_string());
    }
    Ok(format!("Bound {mods}+{key} -> \"{exe}\" ctl toggle"))
}
