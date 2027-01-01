use std::env;
use std::fs;
use std::path::PathBuf;

/// Runtime configuration for `VK_LAYER_RSCALING_framegen`, loaded from environment variables
/// with fallback defaults from `[lsfg]` in `~/.config/rscaling/config.ini`.
#[derive(Clone, Debug, PartialEq)]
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
        let ini_text = config_ini_path().and_then(|p| fs::read_to_string(p).ok());
        Self::from_sources(ini_text.as_deref(), |k| env::var(k).ok())
    }

    pub fn from_sources<F>(ini_text: Option<&str>, mut get_env: F) -> Self
    where
        F: FnMut(&str) -> Option<String>,
    {
        let mut cfg = Self::default();

        // Parse only `[lsfg]` (or top-level unsectioned) keys from `config.ini`
        if let Some(text) = ini_text {
            let mut in_lsfg = true;
            for raw in text.lines() {
                let line = raw.trim();
                if line.is_empty() || line.starts_with('#') || line.starts_with(';') {
                    continue;
                }
                if line.starts_with('[') && line.ends_with(']') {
                    let sec = line[1..line.len() - 1].trim().to_ascii_lowercase();
                    in_lsfg = sec == "lsfg";
                    continue;
                }
                if !in_lsfg {
                    continue;
                }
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
                        if let Ok(t) = val.parse::<f32>()
                            && t.is_finite()
                        {
                            cfg.ui_threshold = t.clamp(0.0, 1.0);
                        }
                    }
                    _ => {}
                }
            }
        }

        if let Some(v) = get_env("RSCALING_MULTIPLIER")
            && let Ok(m) = v.trim().parse::<u32>()
        {
            cfg.multiplier = m.clamp(1, 8);
        }
        if let Some(v) = get_env("RSCALING_FLOW_SCALE")
            && let Ok(f) = v.trim().parse::<f32>()
            && f.is_finite()
        {
            cfg.flow_scale = f.clamp(0.25, 1.0);
        }
        if let Some(v) = get_env("RSCALING_SHARPNESS")
            && let Ok(s) = v.trim().parse::<f32>()
            && s.is_finite()
        {
            cfg.sharpness = s.clamp(0.0, 1.0);
        }
        if let Some(v) = get_env("RSCALING_UI_THRESHOLD")
            && let Ok(t) = v.trim().parse::<f32>()
            && t.is_finite()
        {
            cfg.ui_threshold = t.clamp(0.0, 1.0);
        }
        if let Some(v) = get_env("RSCALING_UI_RATE")
            && let Ok(r) = v.trim().parse::<u32>()
        {
            cfg.ui_rate = r;
        }
        if let Some(v) = get_env("RSCALING_PRESENT_MODE") {
            let trimmed = v.trim().to_ascii_lowercase();
            if !trimmed.is_empty() {
                cfg.present_mode = Some(trimmed);
            }
        }
        if let Some(v) = get_env("RSCALING_LOG") {
            let trimmed = v.trim();
            cfg.log_enabled = trimmed == "1" || trimmed.eq_ignore_ascii_case("true");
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
