<div align="center">

<img src="assets/icon.svg" width="76" height="76" alt="rscaling icon">

# rscaling

**Clean-room Rust frame generation & GPU upscaling for Linux — featuring an `lsfg-vk`-style Vulkan Implicit Layer (SPIR-V 1.0) and a native `wgpu`/`egui` desktop app.**

[![Rust](https://img.shields.io/badge/Rust-2024%20Edition-orange?logo=rust)](https://www.rust-lang.org/)
[![Vulkan](https://img.shields.io/badge/Vulkan-Implicit%20Layer%20v2-AC162C?logo=vulkan)](vk-layer/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Linux](https://img.shields.io/badge/Linux-Wayland%20%7C%20X11%20%7C%20Flatpak-informational?logo=linux)](#quick-start)

</div>

---

## Overview

`rscaling` is a clean-room open-source Linux reimplementation inspired by [Lossless Scaling](REVERSE_ENGINEERING.md) and `lsfg-vk`, written from scratch in Rust + GLSL/SPIR-V + WGSL. **No proprietary bytecode, DLLs, neural weights, or shaders are required or included.**

It ships two complementary modes in one Cargo workspace:

1. **Vulkan Implicit Layer (`VK_LAYER_RSCALING_framegen` / `librscaling_vk_layer.so`)** — hooks `vkQueuePresentKHR` directly on any Vulkan game's `VkDevice` (native Vulkan, Steam/Proton/DXVK/VKD3D, and Flatpak apps like Sober) with **100% GPU VRAM-to-VRAM** dense optical flow frame generation. Works in **fullscreen on a single monitor** with zero screen capture or CPU readback.
2. **Desktop App & CLI (`rscaling`)** — `egui` + zero-readback `wgpu` GPU upscaler & frame generator with 10 scalers, native PipeWire (`libpipewire-0.3`) & X11/Hyprland window capture, click-through overlay, `StatusNotifierItem` system tray, Unix-socket IPC hotkeys, and per-app JSON profiles.

---

## Key Features

### Vulkan Implicit Frame-Generation Layer (`vk-layer/`)
- **Khronos Loader-Layer v2**: safe `BaseInStructure` `pNext` traversal, lock-free `Arc<DeviceData>` dispatch, per-swapchain `Arc<Mutex<Option<SwapchainFrameGen>>>` lifecycle, and clean `vkDestroySwapchainKHR` / `vkDestroyDevice` semaphore retirement (`VUID`-clean).
- **Pure SPIR-V 1.0 (`OpCapability Shader` only)**: all 5 compute kernels compile with `--target-env vulkan1.0` and use Vulkan 1.0 core-mandatory `VK_FORMAT_R16G16B16A16_SFLOAT` (`rgba16f`) intermediates — preserving sRGB shadow precision and HDR values `> 1.0` without requiring `shaderStorageImageExtendedFormats`.
- **Async 4-slot flight ring + zero-copy ping-pong**: pipelines up to 4 frames in flight without mid-frame `vkWaitForFences` stalls, eliminates full-frame `prev <- curr` copies, and drops to zero-overhead passthrough when `RSCALING_MULTIPLIER=1`.
- **5-pass SPIR-V Compute Pipeline**:
  1. `luma_pyr.comp` — 4-level Reinhard-compressed luminance pyramid.
  2. `dense_flow.comp` — 4-level coarse-to-fine Dense Sub-Pixel Pyramid Lucas-Kanade optical flow (5×5 window, Tikhonov regularization).
  3. `flow_smooth.comp` — `prev_luma`-guided 3×3 edge-aware bilateral flow smoother.
  4. `ui_mask.comp` — asymmetric temporal EMA static HUD/UI detector (slow attack, fast motion unlock).
  5. `synth_rcas.comp` — bidirectional dense-flow frame synthesis, disocclusion fallback, static UI lock, and optional motion-aligned FidelityFX-capped RCAS sharpening.
- **Smart Frame Pacing**: automatically reserves `multiplier - 1` extra swapchain images and defaults to `VK_PRESENT_MODE_FIFO_KHR` (respecting `VkSwapchainPresentModesCreateInfoEXT`) so Wayland/Hyprland compositors scan out every generated frame instead of dropping them in a 1-slot `MAILBOX`; includes a net-of-sleep `FramePacer` when non-FIFO modes are explicitly requested.
- **Atomic Installer & Flatpak Support**: installs via temp-file + `rename` (zero `SIGBUS` in running Vulkan games) with portable `"./librscaling_vk_layer.so"` (`file_format_version: "1.1.2"`).

### Desktop Upscaler, Capture & CLI (`src/`)
- **10 Clean-Room Scalers (CPU + `wgpu`/WGSL Compute)**: Nearest, Bilinear, Sharp Bilinear, Bicubic+CAS, AMD FSR (multi-pass EASU + safe RCAS), NVIDIA Image Scaling (NIS), Snapdragon GSR (SGSR), LS1 / LS1_P, Anime4K (S/M/L/VL/UL), and xBR.
- **GPU Compositor Frame Generation**: 4-level coarse-to-fine WGSL block-matching optical flow with sub-pixel parabolic refinement + temporal EMA UI mask + fixed (`2x`/`3x`/`4x`) & adaptive pacing.
- **Linux Capture & Desktop Integration**: native `libpipewire-0.3` C shim + `xdg-desktop-portal` ScreenCast probe, X11 MIT-SHM + Hyprland/Wayland window enumeration, zero-readback `wgpu::Texture` rendering in `eframe`, click-through overlay, `ksni` system tray, `.desktop` installer, and Unix-socket IPC (`rscaling ctl toggle|overlay|quit`).
- **11 C ABI Exports** (`cdylib`) + `config.ini` schema parity documented in [REVERSE_ENGINEERING.md](REVERSE_ENGINEERING.md).

---

## Quick Start

### Prerequisites (Linux)
- **Rust** toolchain (`rust-toolchain.toml` pins `1.101.0`, Rust 2024 edition)
- **GLSL / SPIR-V compiler**: `glslangValidator` (`glslang` package) and optionally `spirv-val` (`spirv-tools`)
- **Build tools**: C compiler (`gcc`/`clang`), `pkg-config`, `libpipewire-0.3` headers (optional if building `--no-default-features`)
- **Vulkan ICD** (Mesa RADV / ANV / NVK / proprietary NVIDIA)

```bash
# Arch Linux / Omarchy
sudo pacman -S glslang spirv-tools pipewire pkgconf
```

### Build & Install the Vulkan Implicit Layer

```bash
git clone https://github.com/iarley0/rscaling.git
cd rscaling

# Build both the `rscaling` CLI/GUI and `librscaling_vk_layer.so`
cargo build --locked --release --workspace

# Atomically install `librscaling_vk_layer.so` + `VkLayer_rscaling.json`
# into ~/.local/share/vulkan/implicit_layer.d/
./target/release/rscaling install-vk-layer

# Verify installation
./target/release/rscaling vk-layer-status
```

---

## Usage

### 1. Vulkan Implicit Layer (`VK_LAYER_RSCALING_framegen`)

**Steam / Proton (Launch Options):**
```bash
ENABLE_RSCALING=1 RSCALING_MULTIPLIER=2 %command%
```

**Flatpak (e.g., Sober / Roblox):**
```bash
flatpak run \
  --filesystem=xdg-data/vulkan:ro \
  --env=VK_ADD_IMPLICIT_LAYER_PATH="$HOME/.local/share/vulkan/implicit_layer.d" \
  --env=ENABLE_RSCALING=1 \
  --env=RSCALING_MULTIPLIER=2 \
  org.vinegarhq.Sober
```

**Any native Vulkan game via CLI wrapper:**
```bash
./target/release/rscaling run --multiplier 2 --flow-scale 0.5 --sharpness 0.25 --log -- <game-command> [args...]
```

#### Layer Environment Variables

| Variable | Default | Range / Values | Description |
|---|---:|---|---|
| `ENABLE_RSCALING` | `0` | `1` | Enables the implicit Vulkan layer for the launched process |
| `DISABLE_RSCALING` | `0` | `1` | Forces the layer off even if enabled |
| `RSCALING_MULTIPLIER` | `2` | `1..8` | Frame multiplier (`1` = zero-overhead passthrough) |
| `RSCALING_FLOW_SCALE` | `0.5` | `0.25..1.0` | Optical-flow pyramid resolution scale relative to swapchain |
| `RSCALING_SHARPNESS` | `0.0` | `0.0..1.0` | Optional motion-aligned safe RCAS sharpening on generated frames |
| `RSCALING_UI_THRESHOLD` | `0.5` | `0.0..1.0` | Static UI lock threshold (`0.0` disables UI locking) |
| `RSCALING_UI_RATE` | `1` | `0..N` | Update UI mask every `N` real frames (`0` disables updates) |
| `RSCALING_PRESENT_MODE` | *(auto `fifo`)* | `fifo`, `fifo_relaxed`, `mailbox`, `immediate` | Overrides swapchain present mode if supported by surface |
| `RSCALING_LOG` | `0` | `1`, `true` | Prints hook lifecycle & frame counters every 120 real frames to `stderr` |

### 2. Desktop GUI & CLI

```bash
# Launch the desktop UI (Settings, Live Preview, config.ini editor, System & Layer controls)
./target/release/rscaling gui

# Benchmark all 10 scalers on your GPU (wgpu) or CPU
./target/release/rscaling bench --width 1280 --height 720 --factor 1.5 --iters 10 --gpu

# Offline image upscaling (PNG / JPEG / WebP / PPM)
./target/release/rscaling scale input.png output.png --scaler fsr --factor 2.0 --sharpness 0.5 --gpu

# Global hotkey IPC commands (bind in Hyprland / Sway / KDE)
./target/release/rscaling ctl toggle
./target/release/rscaling ctl overlay
```

---

## Architecture

```text
rscaling/
├── Cargo.toml                 # Workspace root + `rscaling` app/lib crate
├── src/
│   ├── vk_layer.rs            # Atomic Vulkan layer installer, status & CLI launcher
│   ├── gpu/                   # wgpu zero-readback pipeline & WGSL compute shaders
│   ├── scalers/               # 10 clean-room CPU scalers (FSR, NIS, SGSR, LS1, Anime4K, ...)
│   ├── lsfg.rs                # CPU optical flow, UI mask & frame synthesis
│   ├── pipewire_stream.rs     # Native libpipewire-0.3 capture + pw_capture.c shim
│   ├── linux_capture.rs       # X11 MIT-SHM + Hyprland/Wayland capture & window enumeration
│   ├── gui/                   # egui desktop UI, click-through overlay & profiles
│   ├── hotkey.rs / tray.rs    # Unix-socket IPC server & ksni StatusNotifierItem tray
│   └── c_api.rs               # 11 C ABI lifecycle exports
├── vk-layer/                  # Standalone `librscaling_vk_layer.so` Vulkan Implicit Layer
│   ├── build.rs               # GLSL -> SPIR-V 1.0 compilation & spirv-val verification
│   ├── shaders/               # 5 GLSL 450 compute shaders (luma, dense_flow, smooth, ui, synth)
│   ├── src/
│   │   ├── layer.rs           # Khronos Loader-Layer v2 hooks & lock-free Arc dispatch
│   │   ├── pipeline.rs        # 4-slot async flight ring, ping-pong banks & FramePacer
│   │   ├── vk_helpers.rs      # Vulkan image/kernel/descriptor/barrier helpers
│   │   └── config.rs          # Env + `[lsfg]` config.ini loader
│   └── tests/gpu_pipeline.rs  # End-to-end Vulkan 1.0 GPU integration test (both banks)
└── REVERSE_ENGINEERING.md     # Clean-room Ghidra & PE/DXBC analysis notes
```

---

## Technical Scope & Limitations

- **Clean-room classical optical flow**: `rscaling`'s SPIR-V frame generator implements a 4-level dense sub-pixel pyramid Lucas-Kanade optical flow + bilateral smoothing + temporal UI mask. It does **not** load proprietary neural FP16 models from Lossless Scaling, so fast disocclusions or complex particle effects may show more ghosting than closed-source neural frame generators.
- **API coverage**: the Vulkan implicit layer works with native Vulkan apps, Proton/Wine DX9–DX12 games (via DXVK / VKD3D-Proton), and Flatpak Vulkan apps. Pure OpenGL apps need Zink (`MESA_LOADER_DRIVER_OVERRIDE=zink`) or the `rscaling` desktop compositor mode.
- **Architecture**: currently builds for `x86_64` Linux (32-bit `i686` layer packaging is not yet included).

---

## Testing & Verification

```bash
cargo fmt --check
cargo clippy --locked --workspace --all-targets --all-features -- -D warnings
cargo test --locked --workspace --all-features   # includes real Vulkan 1.0 GPU compute test
cargo test --locked --no-default-features        # pure-Rust headless build check

# Formal verification (Kani CBMC model checking + Verus SMT/Z3 proofs)
cargo kani -p rscaling-vk-layer --output-format terse
cargo kani -p rscaling --no-default-features --output-format terse
verus verus/rscaling_proofs.rs
```

---

## License

Licensed under the [MIT License](LICENSE). Clean-room implementation — all code and shaders in this repository were written from scratch.
