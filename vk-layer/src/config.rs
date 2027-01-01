use std::env;
use std::fs;
use std::path::PathBuf;

/// Runtime configuration for `VK_LAYER_RSCALING_framegen`, loaded from environment variables
/// with fallback defaults from `~/.config/rscaling/config.ini`.
#[derive(Clone, Debug)]
pub struct LayerConfig {
    pub multiplier: u32,
    pub flow_scale: f32,
    pub sharpness: f32,
    pub ui_threshold: f32,
    pub ui_rate: u32,
    pub present_mode: Option<String>,
    pub log_enabled: bool,
}

impl Default for LayerConfig {
    fn default() -> Self {
        Self {
            multiplier: 2,
            flow_scale: 0.5,
            sharpness: 0.0,
            ui_threshold: 0.5,
            ui_rate: 1,
            present_mode: None,
            log_enabled: false,
        }
    }
}

impl LayerConfig {
    pub fn load() -> Self {
        let mut cfg = Self::default();

        // Load optional `[lsfg]` overrides from `~/.config/rscaling/config.ini`
        if let Some(path) = config_ini_path()
            && let Ok(text) = fs::read_to_string(path)
        {
            for raw in text.lines() {
                let line = raw.trim();
                let Some((k, v)) = line.split_once('=') else {
                    continue;
                };
                let key = k.trim().to_ascii_lowercase();
                let val = v.trim();
                match key.as_str() {
                    "ui_detection_rate" => {
                        if let Ok(r) = val.parse::<u32>() {
                            cfg.ui_rate = r;
                        }
                    }
                    "ui_detection_threshold" => {
                        if let Ok(t) = val.parse::<f32>() {
                            cfg.ui_threshold = t.clamp(0.0, 1.0);
                        }
                    }
                    _ => {}
                }
            }
        }

        if let Ok(v) = env::var("RSCALING_MULTIPLIER")
            && let Ok(m) = v.parse::<u32>()
        {
            cfg.multiplier = m.clamp(1, 8);
        }
        if let Ok(v) = env::var("RSCALING_FLOW_SCALE")
            && let Ok(f) = v.parse::<f32>()
        {
            cfg.flow_scale = f.clamp(0.25, 1.0);
        }
        if let Ok(v) = env::var("RSCALING_SHARPNESS")
            && let Ok(s) = v.parse::<f32>()
        {
            cfg.sharpness = s.clamp(0.0, 1.0);
        }
        if let Ok(v) = env::var("RSCALING_UI_THRESHOLD")
            && let Ok(t) = v.parse::<f32>()
        {
            cfg.ui_threshold = t.clamp(0.0, 1.0);
        }
        if let Ok(v) = env::var("RSCALING_PRESENT_MODE")
            && !v.trim().is_empty()
        {
            cfg.present_mode = Some(v.trim().to_ascii_lowercase());
        }
        if let Ok(v) = env::var("RSCALING_LOG") {
            cfg.log_enabled = v == "1" || v.eq_ignore_ascii_case("true");
        }

        cfg
    }
}

fn config_ini_path() -> Option<PathBuf> {
    if let Ok(xdg) = env::var("XDG_CONFIG_HOME")
        && !xdg.is_empty()
    {
        return Some(PathBuf::from(xdg).join("rscaling").join("config.ini"));
    }
    let home = env::var("HOME").ok()?;
    Some(
        PathBuf::from(home)
            .join(".config")
            .join("rscaling")
            .join("config.ini"),
    )
}
