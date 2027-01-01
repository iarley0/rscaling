use serde::{Deserialize, Serialize};

/// Scaling algorithm selection matching Lossless.dll's `FUN_1800109b0` dispatcher IDs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[repr(i32)]
pub enum ScalingType {
    Off = 0,
    Ls1 = 1,
    Fsr = 2,
    Nis = 3,
    Sgsr = 4,
    BicubicCas = 5,
    Anime4k = 6,
    NearestNeighbor = 7,
    Xbr = 8,
    SharpBilinear = 9,
    Bilinear = 10,
}

impl ScalingType {
    pub fn from_id(id: i32) -> Self {
        match id {
            1 => Self::Ls1,
            2 => Self::Fsr,
            3 => Self::Nis,
            4 => Self::Sgsr,
            5 => Self::BicubicCas,
            6 => Self::Anime4k,
            7 => Self::NearestNeighbor,
            8 => Self::Xbr,
            9 => Self::SharpBilinear,
            10 => Self::Bilinear,
            _ => Self::Off,
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "off" | "none" => Some(Self::Off),
            "ls1" | "ls1_p" => Some(Self::Ls1),
            "fsr" | "amd-fsr" => Some(Self::Fsr),
            "nis" => Some(Self::Nis),
            "sgsr" => Some(Self::Sgsr),
            "bicubic" | "cas" | "bicubic-cas" | "bicubic_cas" => Some(Self::BicubicCas),
            "anime4k" | "anime4k-s" | "anime4k-m" | "anime4k-l" | "anime4k-vl" | "anime4k-ul" => {
                Some(Self::Anime4k)
            }
            "nn" | "nearest" | "nearest-neighbor" => Some(Self::NearestNeighbor),
            "xbr" => Some(Self::Xbr),
            "sharp-bilinear" | "sharp_bilinear" => Some(Self::SharpBilinear),
            "bilinear" => Some(Self::Bilinear),
            _ => None,
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Ls1 => "LS1",
            Self::Fsr => "AMD FSR",
            Self::Nis => "NVIDIA Image Scaling",
            Self::Sgsr => "SGSR",
            Self::BicubicCas => "Bicubic CAS",
            Self::Anime4k => "Anime4K",
            Self::NearestNeighbor => "Nearest Neighbor",
            Self::Xbr => "xBR",
            Self::SharpBilinear => "Sharp Bilinear",
            Self::Bilinear => "Bilinear",
        }
    }
}

/// Anime4K quality tier discovered in `FUN_1800109b0` (`S`, `M`, `L`, `VL`, `UL`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[repr(i32)]
pub enum Anime4kTier {
    Small = 0,
    Medium = 1,
    Large = 2,
    VeryLarge = 3,
    UltraLarge = 4,
}

impl Anime4kTier {
    pub fn from_id(id: i32) -> Self {
        match id {
            1 => Self::Medium,
            2 => Self::Large,
            3 => Self::VeryLarge,
            4 => Self::UltraLarge,
            _ => Self::Small,
        }
    }

    pub fn passes(self) -> usize {
        match self {
            Self::Small => 1,
            Self::Medium => 2,
            Self::Large => 3,
            Self::VeryLarge => 4,
            Self::UltraLarge => 5,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[repr(i32)]
pub enum FrameGenVersion {
    Off = 0,
    Lsfg1 = 1,
    Lsfg2 = 2,
    Lsfg3 = 3,
    Lsfg4 = 4,
}

impl FrameGenVersion {
    pub fn from_id(id: i32) -> Self {
        match id {
            1 => Self::Lsfg1,
            2 => Self::Lsfg2,
            3 => Self::Lsfg3,
            4 => Self::Lsfg4,
            _ => Self::Off,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[repr(i32)]
pub enum LsfgMode {
    Fixed = 0,
    Adaptive = 1,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[repr(i32)]
pub enum CaptureApi {
    Dxgi = 0,
    Wgc = 1,
    Gdi = 2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[repr(i32)]
pub enum SyncMode {
    Off = 0,
    Default = 1,
    Vsync1 = 2,
    Vsync2 = 3,
    Vsync3 = 4,
    Vsync4 = 5,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[repr(i32)]
pub enum ScalingMode {
    Auto = 0,
    Custom = 1,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[repr(i32)]
pub enum ScalingFitMode {
    AspectRatio = 0,
    Fullscreen = 1,
}

/// Complete runtime settings mirroring `Lossless.dll`'s 32-parameter `ApplySettings` ABI.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Settings {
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

impl Default for Settings {
    fn default() -> Self {
        Self {
            scaling_mode: ScalingMode::Auto,
            scaling_fit_mode: ScalingFitMode::AspectRatio,
            scaling_type: ScalingType::Ls1,
            scaling_variant: 0,
            scale_factor: 2.0,
            resize_before_scaling: false,
            sharpness: 0.5,
            performance_mode: false,
            anime4k_tier: Anime4kTier::Medium,
            frame_gen_version: FrameGenVersion::Off,
            lsfg_mode: LsfgMode::Fixed,
            lsfg_multiplier: 2,
            lsfg_target_fps: 60.0,
            lsfg_flow_scale: 0.5,
            lsfg_performance: false,
            show_fps: true,
            hdr_support: false,
            gsync_support: false,
            capture_api: CaptureApi::Dxgi,
            queue_target: 1,
            sync_mode: SyncMode::Off,
            max_frame_latency: 3,
            hide_cursor: false,
            scale_cursor: false,
            clip_cursor: false,
            adjust_cursor_speed: false,
            preferred_adapter: 0,
            preferred_display: 0,
            crop_top: 0,
            crop_bottom: 0,
            crop_left: 0,
            crop_right: 0,
            multi_display_mode: false,
        }
    }
}
