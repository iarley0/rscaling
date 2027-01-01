use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::settings::{
    Anime4kTier, CaptureApi, FrameGenVersion, LsfgMode, ScalingFitMode, ScalingMode, ScalingType,
    Settings, SyncMode,
};

/// Serializable game/global profile mirroring `LosslessScaling.dll`'s profile system.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GameProfile {
    pub name: String,
    #[serde(default)]
    pub executable: Option<String>,
    #[serde(default)]
    pub window_title_hint: Option<String>,
    #[serde(default)]
    pub auto_scale: bool,
    pub scaling_mode: ScalingMode,
    pub scaling_fit_mode: ScalingFitMode,
    pub scaling_type: ScalingType,
    pub scaling_variant: i32,
    pub scale_factor: f32,
    pub resize_before_scaling: bool,
    pub sharpness: f32,
    pub performance_mode: bool,
    pub anime4k_tier: Anime4kTier,
    pub frame_gen_version: FrameGenVersion,
    pub lsfg_mode: LsfgMode,
    pub lsfg_multiplier: u32,
    pub lsfg_target_fps: f32,
    pub lsfg_flow_scale: f32,
    pub lsfg_performance: bool,
    pub show_fps: bool,
    pub hdr_support: bool,
    pub gsync_support: bool,
    pub capture_api: CaptureApi,
    pub queue_target: u32,
    pub sync_mode: SyncMode,
    pub max_frame_latency: u32,
    pub hide_cursor: bool,
    pub scale_cursor: bool,
    pub clip_cursor: bool,
    pub adjust_cursor_speed: bool,
    pub preferred_adapter: i32,
    pub preferred_display: i32,
    pub crop_top: i32,
    pub crop_bottom: i32,
    pub crop_left: i32,
    pub crop_right: i32,
    pub multi_display_mode: bool,
}

impl GameProfile {
    pub fn from_settings(name: impl Into<String>, settings: &Settings) -> Self {
        Self {
            name: name.into(),
            executable: None,
            window_title_hint: None,
            auto_scale: false,
            scaling_mode: settings.scaling_mode,
            scaling_fit_mode: settings.scaling_fit_mode,
            scaling_type: settings.scaling_type,
            scaling_variant: settings.scaling_variant,
            scale_factor: settings.scale_factor,
            resize_before_scaling: settings.resize_before_scaling,
            sharpness: settings.sharpness,
            performance_mode: settings.performance_mode,
            anime4k_tier: settings.anime4k_tier,
            frame_gen_version: settings.frame_gen_version,
            lsfg_mode: settings.lsfg_mode,
            lsfg_multiplier: settings.lsfg_multiplier,
            lsfg_target_fps: settings.lsfg_target_fps,
            lsfg_flow_scale: settings.lsfg_flow_scale,
            lsfg_performance: settings.lsfg_performance,
            show_fps: settings.show_fps,
            hdr_support: settings.hdr_support,
            gsync_support: settings.gsync_support,
            capture_api: settings.capture_api,
            queue_target: settings.queue_target,
            sync_mode: settings.sync_mode,
            max_frame_latency: settings.max_frame_latency,
            hide_cursor: settings.hide_cursor,
            scale_cursor: settings.scale_cursor,
            clip_cursor: settings.clip_cursor,
            adjust_cursor_speed: settings.adjust_cursor_speed,
            preferred_adapter: settings.preferred_adapter,
            preferred_display: settings.preferred_display,
            crop_top: settings.crop_top,
            crop_bottom: settings.crop_bottom,
            crop_left: settings.crop_left,
            crop_right: settings.crop_right,
            multi_display_mode: settings.multi_display_mode,
        }
    }

    pub fn to_settings(&self) -> Settings {
        Settings {
            scaling_mode: self.scaling_mode,
            scaling_fit_mode: self.scaling_fit_mode,
            scaling_type: self.scaling_type,
            scaling_variant: self.scaling_variant,
            scale_factor: self.scale_factor,
            resize_before_scaling: self.resize_before_scaling,
            sharpness: self.sharpness,
            performance_mode: self.performance_mode,
            anime4k_tier: self.anime4k_tier,
            frame_gen_version: self.frame_gen_version,
            lsfg_mode: self.lsfg_mode,
            lsfg_multiplier: self.lsfg_multiplier,
            lsfg_target_fps: self.lsfg_target_fps,
            lsfg_flow_scale: self.lsfg_flow_scale,
            lsfg_performance: self.lsfg_performance,
            show_fps: self.show_fps,
            hdr_support: self.hdr_support,
            gsync_support: self.gsync_support,
            capture_api: self.capture_api,
            queue_target: self.queue_target,
            sync_mode: self.sync_mode,
            max_frame_latency: self.max_frame_latency,
            hide_cursor: self.hide_cursor,
            scale_cursor: self.scale_cursor,
            clip_cursor: self.clip_cursor,
            adjust_cursor_speed: self.adjust_cursor_speed,
            preferred_adapter: self.preferred_adapter,
            preferred_display: self.preferred_display,
            crop_top: self.crop_top,
            crop_bottom: self.crop_bottom,
            crop_left: self.crop_left,
            crop_right: self.crop_right,
            multi_display_mode: self.multi_display_mode,
        }
    }

    pub fn apply_settings(&mut self, settings: &Settings) {
        let name = self.name.clone();
        let exe = self.executable.clone();
        let hint = self.window_title_hint.clone();
        let auto = self.auto_scale;
        *self = Self::from_settings(name, settings);
        self.executable = exe;
        self.window_title_hint = hint;
        self.auto_scale = auto;
    }
}

/// Persistent collection of named scaling profiles.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProfileStore {
    pub active_index: usize,
    pub hotkey: String,
    pub use_gpu: bool,
    pub profiles: Vec<GameProfile>,
}

impl Default for ProfileStore {
    fn default() -> Self {
        Self {
            active_index: 0,
            hotkey: "Ctrl+Alt+S".to_string(),
            use_gpu: true,
            profiles: vec![GameProfile::from_settings("Default", &Settings::default())],
        }
    }
}

impl ProfileStore {
    pub fn default_config_dir() -> PathBuf {
        if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME")
            && !xdg.is_empty()
        {
            return PathBuf::from(xdg).join("rscaling");
        }
        if let Ok(home) = std::env::var("HOME")
            && !home.is_empty()
        {
            return PathBuf::from(home).join(".config").join("rscaling");
        }
        PathBuf::from(".rscaling")
    }

    pub fn default_path() -> PathBuf {
        Self::default_config_dir().join("profiles.json")
    }

    pub fn load_or_default(path: impl AsRef<Path>) -> Self {
        Self::load(path).unwrap_or_default()
    }

    pub fn load(path: impl AsRef<Path>) -> io::Result<Self> {
        let raw = fs::read_to_string(path)?;
        let mut store: Self = serde_json::from_str(&raw)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        if store.profiles.is_empty() {
            store
                .profiles
                .push(GameProfile::from_settings("Default", &Settings::default()));
        }
        if store.active_index >= store.profiles.len() {
            store.active_index = 0;
        }
        Ok(store)
    }

    pub fn save(&self, path: impl AsRef<Path>) -> io::Result<()> {
        let p = path.as_ref();
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent)?;
        }
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        fs::write(p, json)
    }

    pub fn active(&self) -> &GameProfile {
        let idx = self.active_index.min(self.profiles.len().saturating_sub(1));
        &self.profiles[idx]
    }

    pub fn active_mut(&mut self) -> &mut GameProfile {
        let idx = self.active_index.min(self.profiles.len().saturating_sub(1));
        &mut self.profiles[idx]
    }

    pub fn add_profile(&mut self, name: impl Into<String>, settings: &Settings) -> usize {
        self.profiles
            .push(GameProfile::from_settings(name, settings));
        let idx = self.profiles.len() - 1;
        self.active_index = idx;
        idx
    }

    pub fn remove_active(&mut self) -> bool {
        if self.profiles.len() <= 1 {
            return false;
        }
        self.profiles.remove(self.active_index);
        if self.active_index >= self.profiles.len() {
            self.active_index = self.profiles.len() - 1;
        }
        true
    }
}
