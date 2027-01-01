# Reverse Engineering Report — Lossless Scaling 3.3.0.0

Clean-room static reverse engineering performed with **Ghidra 12.2 (headless)**, custom **PE/DXBC Python parsers**, `objdump`, `file`, and string analysis.

## Target Binaries

| File | Size | SHA-256 | Role |
|---|---:|---|---|
| `Lossless.dll` | 6,267,904 B | `91bf76c28891de37b93ebf34c21b4f195da518a0a6f69e9f5dd642e04bb0d540` | Native x86-64 core engine (PE32+ DLL, 6 sections, 574 functions) |
| `LosslessScaling.dll` | 167,424 B | `2700214ac8b17420834551f96a64b3154f89fd6cd1b1d7d05eb8a35806bc195f` | .NET 9 WPF UI assembly (`net9.0`, `Microsoft.WindowsDesktop.App`) |
| `LosslessScaling.exe` | 166,400 B | `0d1dda580d92c2f0cd35ee73276a8c10d97fc148bc73054ebe430c3b13d8d4c3` | .NET apphost launcher |

- Version info (`VS_VERSION_INFO`): `THS` / `Lossless Scaling 3.3.0.0` (Copyright (C) 2026)
- `.text` section of `Lossless.dll`: only `0x3d7f7` (~252 KB)
- `.rsrc` section of `Lossless.dll`: `0x5a3a70` (~5.9 MB, **94% of total binary size**)

## Exported API (`Lossless.dll` — 11 Functions)

| Ordinal | RVA | Name | Purpose (observed via Ghidra) |
|---:|---|---|---|
| 1 | `0x0331d0` | `Activate` | Toggles scaling session, registers/unregisters `SetWinEventHook(3, 0x800b, ...)` |
| 2 | `0x032d00` | `ApplySettings` | Copies 32 configuration parameters into global engine state |
| 3 | `0x032860` | `GetAdapterNames` | Returns cached DXGI adapter list string |
| 4 | `0x032890` | `GetDisplayNames` | Returns cached DXGI output display list string |
| 5 | `0x032900` | `GetDwmRefreshRate` | Calls `DwmGetCompositionTimingInfo` and computes `numerator / denominator` |
| 6 | `0x032850` | `GetForegroundWindowEx` | Indirect call through `DAT_180057620` |
| 7 | `0x032ea0` | `Init` | Registers window classes, `CoInitializeEx`, creates WinRT `DispatcherQueueController` |
| 8 | `0x0328f0` | `IsWindowsBuildAtLeast` | Calls `VerifyVersionInfoW` with major 10 / build threshold |
| 9 | `0x0328c0` | `SetDriverSettings` | Initializes NVAPI and applies driver profile settings |
| 10 | `0x032980` | `SetWindowsSettings` | Enumerates DXGI adapters/outputs and writes `UserGpuPreferences` registry key |
| 11 | `0x033130` | `UnInit` | Deactivates if active, releases `DispatcherQueueController`, calls `CoUninitialize` |

## Scaler Dispatcher (`FUN_1800109b0`)

Observed C++ RTTI vftables dispatched by `DAT_1800575ec`:

| Case | Variant | C++ Vftable | Shader Loader Function(s) |
|---:|---|---|---|
| `0, 7, 9, 10` | — | `SinglePass::vftable` | `FUN_18002dd30` / `FUN_18002f040` |
| `1` | `0` | `LS1::vftable` | `FUN_18001d9a0` (11 shaders: IDs `146..160`) |
| `1` | `1` | `LS1_P::vftable` | `FUN_18001e5d0` (ID `146`) |
| `2` | — | `FSR::vftable` | `FUN_18001cfb0` / `FUN_18001d6b0` (EASU + RCAS constant buffers) |
| `3` | — | `NIS::vftable` | `FUN_18002e7c0` (ID `249` + `Cs` constant buffer) |
| `4` | — | `SinglePass::vftable` (`SGSR`) | Single-pass shader |
| `5` | — | `Bicubic_CAS::vftable` | `FUN_18000af80` (IDs `133, 134` + CAS constant buffer) |
| `6` | `S/M/L/VL/UL` | `Anime4k_*::vftable` | `FUN_180005180` / `065d0` / `079a0` / `08cd0` / `09e60` (IDs `101..132`, `135`, `251`, `252`) |

## Embedded DXBC Shaders (234 Compute Shaders — all `cs_5_0`)

All 234 `RT_RCDATA` resources are valid `cs_5_0` DXBC containers (IDs `101..302` and `401..432`), loaded via `FUN_18002f530` (`FindResourceW` + `CreateComputeShader`):

- **LSFG 1/2** (`FUN_180017a40`): 72 compute shaders (IDs `163..242`)
- **LSFG 3** (`FUN_1800201f0`): 47 compute shaders (IDs `254..301`)
- **LSFG 4** (`FUN_180027420`): 32 compute shaders (IDs `401..432`), optical flow (`InputFrame1`, `InputFrame2`, `OutputFlow`), UI mask (`InputUiMask`, `OutputMask`), multi-mip pyramid (`OutputMip0..3`)
- **Anime4K** (5 tiers): IDs `101..132` + shared `135, 251, 252`
- **Bicubic CAS**: IDs `133, 134`
- **LS1 / LS1_P**: IDs `146..160`
- **NIS / Single-pass**: ID `249` and surrounding resources

## Capture, Pacing & System Subsystems

- **DXGI Desktop Duplication**: `FUN_18000c420` (reads `frametime_buffer_size`, `frametime_buffer_reset_multiplier`, `queue_draining_momentum`)
- **Windows Graphics Capture (WGC)**: `FUN_180039a10` (C++/WinRT `2.0.240405.15`, `Direct3D11CaptureFramePool`, `GraphicsCaptureSession`)
- **Config parser (`config.ini`)**: `FUN_180033ce0`
- **GPU scheduling priority**: `FUN_18002f3f0` / `FUN_18002f490` (`D3DKMTSetProcessSchedulingPriorityClass` via `Gdi32.dll`)
- **Overlay / Multi-Display WinEvent hook**: `FUN_180033350` (`EVENT_SYSTEM_FOREGROUND`, `EVENT_SYSTEM_MINIMIZESTART/END`, `EVENT_OBJECT_LOCATIONCHANGE`, `EVENT_OBJECT_DESTROY`)
- **Main scale controller**: `FUN_180033fa0`
- **NVAPI integration**: `FUN_18002e4b0`

## `rscaling` Clean-Room Rust Architecture

No proprietary bytecode, assets, or shaders from `Lossless.dll` were copied into this repository. `rscaling` reimplements the architecture from scratch in pure Rust:

- `src/config.rs` — exact `config.ini` schema and defaults (`[rendering]`, `[capture]`, `[lsfg]`, `[fps_counter]`)
- `src/settings.rs` — typed settings & enums matching `ApplySettings` / `FUN_1800109b0`
- `src/capture.rs` — `CaptureBackend`, `FrametimeBuffer` (spike reset), `FrameQueue` (overflow drop + draining momentum)
- `src/scalers/` — clean-room implementations of Nearest, Bilinear, Sharp Bilinear, Bicubic+CAS, FSR (EASU+RCAS), NIS, SGSR, LS1/LS1_P, Anime4K (S/M/L/VL/UL), and xBR
- `src/lsfg.rs` — optical flow (block-matching SAD), static UI detection mask, bidirectional motion-compensated frame synthesis (fixed & adaptive modes)
- `src/fps.rs` — 5x7 bitmap FPS counter overlay
- `src/engine.rs` — `LosslessEngine` pipeline orchestration
- `src/c_api.rs` — matching 11 `extern "C"` exports (`cdylib` target)
- `src/main.rs` — CLI (`info`, `config`, `scale`, `bench`, `demo-lsfg`)
