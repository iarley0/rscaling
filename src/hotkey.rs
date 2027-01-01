use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::PathBuf;
use std::process::Command;
use std::sync::mpsc::{self, Receiver};
use std::thread;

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
    let runtime = std::env::var("XDG_RUNTIME_DIR").unwrap_or_else(|_| "/tmp".to_string());
    PathBuf::from(runtime).join("rscaling.sock")
}

/// Non-blocking IPC server allowing global Wayland/X11 compositor binds to control `rscaling`.
#[derive(Debug)]
pub struct HotkeyServer {
    pub socket_path: PathBuf,
    rx: Receiver<ControlCommand>,
}

impl HotkeyServer {
    pub fn start() -> Result<Self, String> {
        let socket_path = default_socket_path();
        if socket_path.exists() {
            let _ = std::fs::remove_file(&socket_path);
        }
        let listener = UnixListener::bind(&socket_path)
            .map_err(|e| format!("failed to bind IPC socket {}: {e}", socket_path.display()))?;
        let (tx, rx) = mpsc::channel();

        thread::Builder::new()
            .name("rscaling-ipc".to_string())
            .spawn(move || {
                for conn in listener.incoming() {
                    let Ok(mut stream) = conn else {
                        continue;
                    };
                    let Ok(cloned) = stream.try_clone() else {
                        continue;
                    };
                    let mut reader = BufReader::new(cloned);
                    let mut line = String::new();
                    if reader.read_line(&mut line).is_ok() {
                        if let Some(cmd) = ControlCommand::parse(&line) {
                            let _ = tx.send(cmd);
                            let _ = writeln!(stream, "ok:{}", cmd.as_str());
                        } else {
                            let _ = writeln!(stream, "err:unknown command");
                        }
                    }
                }
            })
            .map_err(|e| format!("failed to spawn IPC thread: {e}"))?;

        Ok(Self { socket_path, rx })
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
        let _ = std::fs::remove_file(&self.socket_path);
    }
}

/// Send a control command to a running `rscaling` GUI instance via IPC socket.
pub fn send_command(cmd: ControlCommand) -> Result<String, String> {
    let path = default_socket_path();
    let mut stream = UnixStream::connect(&path)
        .map_err(|e| format!("no running rscaling instance at {}: {e}", path.display()))?;
    writeln!(stream, "{}", cmd.as_str()).map_err(|e| e.to_string())?;
    let mut resp = String::new();
    let mut reader = BufReader::new(stream);
    reader.read_line(&mut resp).map_err(|e| e.to_string())?;
    Ok(resp.trim().to_string())
}

/// Register a global Hyprland keybind pointing to `rscaling ctl toggle`.
pub fn register_hyprland_bind(mods: &str, key: &str) -> Result<String, String> {
    let exe = std::env::current_exe()
        .map_err(|e| e.to_string())?
        .display()
        .to_string();
    let bind_arg = format!("{mods}, {key}, exec, {exe} ctl toggle");
    let out = Command::new("hyprctl")
        .args(["keyword", "bind", &bind_arg])
        .output()
        .map_err(|e| format!("hyprctl unavailable: {e}"))?;
    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr).trim().to_string());
    }
    Ok(format!("Bound {mods}+{key} -> {exe} ctl toggle"))
}
