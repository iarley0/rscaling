use std::fs;
use std::io;
use std::path::Path;

use serde::{Deserialize, Serialize};

/// Configuration mirroring Lossless Scaling 3.3.0.0's `config.ini` schema and defaults.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Config {
    pub rendering: RenderingConfig,
    pub capture: CaptureConfig,
    pub lsfg: LsfgIniConfig,
    pub fps_counter: FpsCounterConfig,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RenderingConfig {
    pub flush: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CaptureConfig {
    pub frametime_buffer_size: usize,
    pub frametime_buffer_reset_multiplier: f64,
    pub queue_draining_momentum: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LsfgIniConfig {
    pub ui_detection_rate: u32,
    pub ui_detection_threshold: f32,
    pub real_timestamp_tolerance: f64,
    pub base_framerate_threshold: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FpsCounterConfig {
    pub scale: f32,
    pub color: u32,
    pub font: String,
    pub offset_x: i32,
    pub offset_y: i32,
    pub show_captured: bool,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            rendering: RenderingConfig { flush: true },
            capture: CaptureConfig {
                frametime_buffer_size: 15,
                frametime_buffer_reset_multiplier: 6.0,
                queue_draining_momentum: 0.01,
            },
            lsfg: LsfgIniConfig {
                ui_detection_rate: 1,
                ui_detection_threshold: 0.5,
                real_timestamp_tolerance: 0.05,
                base_framerate_threshold: 10.0,
            },
            fps_counter: FpsCounterConfig {
                scale: 1.0,
                color: 0xD3D3D3,
                font: "Consolas".to_string(),
                offset_x: 0,
                offset_y: 0,
                show_captured: true,
            },
        }
    }
}

impl Config {
    pub fn load_from_file(path: impl AsRef<Path>) -> io::Result<Self> {
        let text = fs::read_to_string(path)?;
        Ok(Self::parse_ini(&text))
    }

    pub fn save_to_file(&self, path: impl AsRef<Path>) -> io::Result<()> {
        fs::write(path, self.to_ini())
    }

    pub fn parse_ini(input: &str) -> Self {
        let mut cfg = Self::default();
        let mut section = String::new();

        for raw_line in input.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with(';') || line.starts_with('#') {
                continue;
            }
            if line.starts_with('[') && line.ends_with(']') {
                section = line[1..line.len() - 1].trim().to_ascii_lowercase();
                continue;
            }
            let Some((key, val)) = line.split_once('=') else {
                continue;
            };
            let key = key.trim().to_ascii_lowercase();
            let val = val.trim();

            match (section.as_str(), key.as_str()) {
                ("rendering", "flush") => {
                    if let Ok(v) = val.parse::<u32>() {
                        cfg.rendering.flush = v != 0;
                    }
                }
                ("capture", "frametime_buffer_size") => {
                    if let Ok(v) = val.parse::<usize>() {
                        cfg.capture.frametime_buffer_size = v.max(1);
                    }
                }
                ("capture", "frametime_buffer_reset_multiplier") => {
                    if let Ok(v) = val.parse::<f64>() {
                        cfg.capture.frametime_buffer_reset_multiplier = v.max(1.0);
                    }
                }
                ("capture", "queue_draining_momentum") => {
                    if let Ok(v) = val.parse::<f64>() {
                        cfg.capture.queue_draining_momentum = v.clamp(0.0, 1.0);
                    }
                }
                ("lsfg", "ui_detection_rate") => {
                    if let Ok(v) = val.parse::<u32>() {
                        cfg.lsfg.ui_detection_rate = v;
                    }
                }
                ("lsfg", "ui_detection_threshold") => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.lsfg.ui_detection_threshold = v.clamp(0.0, 1.0);
                    }
                }
                ("lsfg", "real_timestamp_tolerance") => {
                    if let Ok(v) = val.parse::<f64>() {
                        cfg.lsfg.real_timestamp_tolerance = v.max(0.0);
                    }
                }
                ("lsfg", "base_framerate_threshold") => {
                    if let Ok(v) = val.parse::<f64>() {
                        cfg.lsfg.base_framerate_threshold = v.max(0.0);
                    }
                }
                ("fps_counter", "scale") => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.fps_counter.scale = v.max(0.25);
                    }
                }
                ("fps_counter", "color") => {
                    if let Some(hex) = val.strip_prefix("0x").or_else(|| val.strip_prefix("0X")) {
                        if let Ok(c) = u32::from_str_radix(hex, 16) {
                            cfg.fps_counter.color = c & 0x00FF_FFFF;
                        }
                    } else if let Ok(c) = val.parse::<u32>() {
                        cfg.fps_counter.color = c & 0x00FF_FFFF;
                    }
                }
                ("fps_counter", "font") => {
                    if !val.is_empty() {
                        cfg.fps_counter.font = val.to_string();
                    }
                }
                ("fps_counter", "offset_x") => {
                    if let Ok(v) = val.parse::<i32>() {
                        cfg.fps_counter.offset_x = v;
                    }
                }
                ("fps_counter", "offset_y") => {
                    if let Ok(v) = val.parse::<i32>() {
                        cfg.fps_counter.offset_y = v;
                    }
                }
                ("fps_counter", "show_captured") => {
                    if let Ok(v) = val.parse::<u32>() {
                        cfg.fps_counter.show_captured = v != 0;
                    }
                }
                _ => {}
            }
        }

        cfg
    }

    pub fn to_ini(&self) -> String {
        format!(
            "[rendering]\nflush = {}\n\n\
             [capture]\nframetime_buffer_size = {}\nframetime_buffer_reset_multiplier = {}\nqueue_draining_momentum = {}\n\n\
             [lsfg]\nui_detection_rate = {}\nui_detection_threshold = {}\nreal_timestamp_tolerance = {}\nbase_framerate_threshold = {}\n\n\
             [fps_counter]\nscale = {:.1}\ncolor = 0x{:06X}\nfont = {}\noffset_x = {}\noffset_y = {}\nshow_captured = {}\n",
            u8::from(self.rendering.flush),
            self.capture.frametime_buffer_size,
            self.capture.frametime_buffer_reset_multiplier,
            self.capture.queue_draining_momentum,
            self.lsfg.ui_detection_rate,
            self.lsfg.ui_detection_threshold,
            self.lsfg.real_timestamp_tolerance,
            self.lsfg.base_framerate_threshold,
            self.fps_counter.scale,
            self.fps_counter.color & 0x00FF_FFFF,
            self.fps_counter.font,
            self.fps_counter.offset_x,
            self.fps_counter.offset_y,
            u8::from(self.fps_counter.show_captured),
        )
    }
}
