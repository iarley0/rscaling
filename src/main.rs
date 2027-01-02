use std::env;
use std::path::PathBuf;
use std::time::Instant;

use rscaling::capture::{CaptureBackend, SyntheticCapture};
use rscaling::config::Config;
use rscaling::engine::LosslessEngine;
use rscaling::frame::RgbaFrame;
use rscaling::linux_capture;
use rscaling::profiles::ProfileStore;
use rscaling::scalers::{ScaleParams, scale_frame};
use rscaling::settings::{Anime4kTier, FrameGenVersion, ScalingType, Settings};

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        #[cfg(feature = "gui")]
        {
            if let Err(e) = rscaling::gui::run_gui() {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
            return;
        }
        #[cfg(not(feature = "gui"))]
        {
            print_help();
            return;
        }
    }

    match args[0].as_str() {
        "gui" => {
            #[cfg(feature = "gui")]
            {
                if let Err(e) = rscaling::gui::run_gui() {
                    eprintln!("error: {e}");
                    std::process::exit(1);
                }
            }
            #[cfg(not(feature = "gui"))]
            {
                eprintln!("error: built without 'gui' feature");
                std::process::exit(1);
            }
        }
        "ctl" => {
            if let Err(e) = cmd_ctl(&args[1..]) {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
        }
        "bind-hotkey" => {
            let mods = flag_value(&args[1..], "--mods").unwrap_or_else(|| "CTRL ALT".to_string());
            let key = flag_value(&args[1..], "--key").unwrap_or_else(|| "S".to_string());
            match rscaling::hotkey::register_hyprland_bind(&mods, &key) {
                Ok(msg) => println!("{msg}"),
                Err(e) => {
                    eprintln!("error: {e}");
                    std::process::exit(1);
                }
            }
        }
        "install-desktop" => match rscaling::desktop::install_desktop_entry() {
            Ok(msg) => println!("{msg}"),
            Err(e) => {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
        },
        "install-vk-layer" => match rscaling::vk_layer::install() {
            Ok(msg) => println!("{msg}"),
            Err(e) => {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
        },
        "uninstall-vk-layer" => match rscaling::vk_layer::uninstall() {
            Ok(msg) => println!("{msg}"),
            Err(e) => {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
        },
        "vk-layer-status" => cmd_vk_layer_status(),
        "run" => {
            if let Err(e) = cmd_run(&args[1..]) {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
        }
        "info" => cmd_info(),
        "windows" => cmd_windows(),
        "displays" => cmd_displays(),
        "profiles" => cmd_profiles(),
        "config" => cmd_config(&args[1..]),
        "capture" => {
            if let Err(e) = cmd_capture(&args[1..]) {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
        }
        "scale" => {
            if let Err(e) = cmd_scale(&args[1..]) {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
        }
        "bench" => cmd_bench(&args[1..]),
        "demo-lsfg" => {
            if let Err(e) = cmd_demo_lsfg(&args[1..]) {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
        }
        "-h" | "--help" | "help" => print_help(),
        other => {
            eprintln!("unknown subcommand: {other}");
            print_help();
            std::process::exit(1);
        }
    }
}

fn print_help() {
    println!(
        "rscaling — Clean-room Rust rewrite of Lossless Scaling (GPU + Linux capture + egui GUI)\n\
         \n\
         USAGE:\n\
         \trscaling                     Launch desktop GUI (eframe/egui)\n\
         \trscaling gui                 Launch desktop GUI (eframe/egui)\n\
         \trscaling info                Show engine, GPU adapters, and displays\n\
         \trscaling windows             List open Wayland/Hyprland or X11 windows\n\
         \trscaling displays            List connected displays and refresh rates\n\
         \trscaling profiles            Show saved profiles JSON path and entries\n\
         \trscaling ctl <cmd>           Send global IPC command (toggle|start|stop|overlay|quit)\n\
         \trscaling bind-hotkey [--mods <m>] [--key <k>]  Register Hyprland global keybind\n\
         \trscaling install-desktop     Install .desktop launcher & SVG icon\n\
         \trscaling install-vk-layer    Install Vulkan implicit layer (lsfg-vk style)\n\
         \trscaling uninstall-vk-layer  Remove Vulkan implicit layer\n\
         \trscaling vk-layer-status     Show Vulkan implicit layer install status\n\
         \trscaling run [--multiplier N] [--flow-scale F] [--sharpness F] [--log] -- <cmd> [args...]\n\
         \trscaling config [--file <p>] Show/validate config.ini\n\
         \trscaling capture --output <path.png|jpg|webp|ppm> [--window <index>]\n\
         \trscaling scale --algo <name> [--factor <f>] [--sharpness <f>] [--gpu] [--input <img|ppm>] [--output <img|ppm>]\n\
         \trscaling bench [--width <w>] [--height <h>] [--factor <f>] [--iters <n>] [--gpu]\n\
         \trscaling demo-lsfg [--multiplier <n>] [--output-dir <dir>] [--gpu]\n\
         \n\
         ALGORITHMS:\n\
         \tnearest, bilinear, sharp-bilinear, bicubic-cas, fsr, nis, sgsr, ls1, ls1_p, anime4k(-s|-m|-l|-vl|-ul), xbr"
    );
}

fn cmd_info() {
    let engine = LosslessEngine::default();
    println!("rscaling v{}", env!("CARGO_PKG_VERSION"));
    println!("Target architecture: Lossless Scaling 3.3.0.0 (clean-room Rust)");
    println!("GPU Adapters: {:?}", engine.get_adapter_names());
    println!("Displays: {:?}", engine.get_display_names());
    println!("Refresh rate: {:.1} Hz", engine.get_dwm_refresh_rate());
    let caps = rscaling::capture_stream::ZeroCopyCapabilities::probe();
    let portal = rscaling::pipewire_portal::ScreenCastPortalStatus::probe();
    println!(
        "Zero-copy capture: {} (pipewire={}, portal={}, drm={})",
        caps.active_strategy, caps.pipewire_lib, caps.xdg_desktop_portal, caps.drm_render_node
    );
    println!("ScreenCast portal: {}", portal.notes);
    println!(
        "PipeWire native shim: {} | SNI tray: {}",
        rscaling::pipewire_stream::pipewire_native_version()
            .unwrap_or_else(|| "disabled".to_string()),
        cfg!(feature = "tray-sni")
    );
    if let Ok(vk) = rscaling::vk_layer::status() {
        println!(
            "Vulkan implicit layer (lsfg-vk): installed={} (manifest={})",
            vk.is_installed(),
            vk.manifest_path.display()
        );
    }
    println!(
        "IPC socket: {}",
        rscaling::hotkey::default_socket_path().display()
    );
    println!(
        "Features: gpu={} gui={}",
        cfg!(feature = "gpu"),
        cfg!(feature = "gui")
    );
    println!(
        "Scaling algorithms (10): nearest, bilinear, sharp-bilinear, bicubic-cas, fsr, nis, sgsr, ls1 (+ls1_p), anime4k (S/M/L/VL/UL), xbr"
    );
    println!(
        "Frame generation: LSFG 1/2/3/4 (Fixed 2x..20x & Adaptive target FPS, UI mask, optical flow)"
    );
    println!(
        "C ABI exports (11): Init, UnInit, Activate, ApplySettings, GetAdapterNames, GetDisplayNames, GetDwmRefreshRate, GetForegroundWindowEx, IsWindowsBuildAtLeast, SetDriverSettings, SetWindowsSettings"
    );
}

fn cmd_vk_layer_status() {
    match rscaling::vk_layer::status() {
        Ok(st) => {
            println!("Vulkan Layer: VK_LAYER_RSCALING_framegen");
            println!("Installed:    {}", st.is_installed());
            println!(
                "Manifest:     {} (exists={})",
                st.manifest_path.display(),
                st.manifest_exists
            );
            println!(
                "Library:      {} (exists={})",
                st.installed_lib_path.display(),
                st.lib_exists
            );
            if let Some(built) = st.built_lib_path {
                println!("Built .so:    {}", built.display());
            }
            println!("\nSteam launch option:");
            println!("  ENABLE_RSCALING=1 RSCALING_MULTIPLIER=2 %command%");
            println!("Flatpak Sober launch:");
            println!("  {}", rscaling::vk_layer::flatpak_sober_command());
        }
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
    }
}

fn parse_f32_in_range(flag: &str, raw: &str, lo: f32, hi: f32) -> Result<f32, String> {
    let parsed = raw
        .parse::<f32>()
        .map_err(|_| format!("invalid float for {flag}: '{raw}'"))?;
    if !parsed.is_finite() || !(lo..=hi).contains(&parsed) {
        return Err(format!(
            "{flag} must be between {lo} and {hi} (got '{raw}')"
        ));
    }
    Ok(parsed)
}

fn cmd_run(args: &[String]) -> Result<(), String> {
    let sep = args
        .iter()
        .position(|a| a == "--")
        .ok_or_else(|| "usage: rscaling run [--multiplier N] [--flow-scale F] [--sharpness F] [--log] -- <cmd> [args...]".to_string())?;
    let opts = &args[..sep];
    let cmd_args = &args[sep + 1..];
    let program = cmd_args
        .first()
        .ok_or_else(|| "missing command after `--`".to_string())?;

    let mut mult: u32 = 2;
    let mut flow_scale: f32 = 0.5;
    let mut sharpness: f32 = 0.0;
    let mut log = false;

    let mut idx = 0;
    while idx < opts.len() {
        let arg = &opts[idx];
        let (flag, inline_val) = match arg.split_once('=') {
            Some((k, v)) => (k, Some(v)),
            None => (arg.as_str(), None),
        };
        let next_val = |idx: &mut usize, flag: &str| -> Result<&str, String> {
            if let Some(v) = inline_val {
                Ok(v)
            } else {
                *idx += 1;
                opts.get(*idx)
                    .map(String::as_str)
                    .ok_or_else(|| format!("missing value for {flag}"))
            }
        };
        match flag {
            "--multiplier" => {
                let raw = next_val(&mut idx, "--multiplier")?;
                let parsed = raw
                    .parse::<u32>()
                    .map_err(|_| format!("invalid integer for --multiplier: '{raw}'"))?;
                if !(1..=8).contains(&parsed) {
                    return Err(format!(
                        "--multiplier must be between 1 and 8 (got {parsed})"
                    ));
                }
                mult = parsed;
            }
            "--flow-scale" => {
                let raw = next_val(&mut idx, "--flow-scale")?;
                flow_scale = parse_f32_in_range("--flow-scale", raw, 0.25, 1.0)?;
            }
            "--sharpness" => {
                let raw = next_val(&mut idx, "--sharpness")?;
                sharpness = parse_f32_in_range("--sharpness", raw, 0.0, 1.0)?;
            }
            "--log" => {
                if inline_val.is_some() {
                    return Err("--log does not take a value".to_string());
                }
                log = true;
            }
            other => {
                return Err(format!(
                    "unknown option for `rscaling run`: '{other}' (expected --multiplier, --flow-scale, --sharpness, --log)"
                ));
            }
        }
        idx += 1;
    }

    if let Ok(st) = rscaling::vk_layer::status()
        && !st.is_installed()
    {
        eprintln!(
            "warning: VK_LAYER_RSCALING_framegen is not installed yet; run `rscaling install-vk-layer` first."
        );
    }

    let status = rscaling::vk_layer::launch_with_layer_mode(
        program,
        &cmd_args[1..],
        mult,
        flow_scale,
        sharpness,
        if log {
            rscaling::vk_layer::LayerLogMode::Enabled
        } else {
            rscaling::vk_layer::LayerLogMode::Quiet
        },
    )?;
    if !status.success() {
        std::process::exit(status.code().unwrap_or(1));
    }
    Ok(())
}

fn cmd_ctl(args: &[String]) -> Result<(), String> {
    let raw = args
        .first()
        .ok_or_else(|| "usage: rscaling ctl <toggle|start|stop|overlay|quit>".to_string())?;
    let cmd = rscaling::hotkey::ControlCommand::parse(raw)
        .ok_or_else(|| format!("unknown IPC command: {raw}"))?;
    let resp = rscaling::hotkey::send_command(cmd)?;
    println!("{resp}");
    Ok(())
}

fn cmd_windows() {
    let wins = linux_capture::list_windows();
    if wins.is_empty() {
        println!("No mapped windows found.");
        return;
    }
    for (i, w) in wins.iter().enumerate() {
        println!(
            "[{i:2}] {} ({}x{} @ {},{}) [{}] — {}",
            w.title, w.width, w.height, w.x, w.y, w.backend, w.app_class
        );
    }
}

fn cmd_displays() {
    for d in linux_capture::list_displays() {
        println!(
            "{} — {}x{} @ {:.2} Hz",
            d.name, d.width, d.height, d.refresh_hz
        );
    }
}

fn cmd_profiles() {
    let path = ProfileStore::default_path();
    let store = ProfileStore::load_or_default(&path);
    println!("Profiles path: {}", path.display());
    for (i, p) in store.profiles.iter().enumerate() {
        let marker = if i == store.active_index { "*" } else { " " };
        println!(
            "{marker} [{i}] {} — {:?} x{:.2}, LSFG {:?} (hotkey: {})",
            p.name, p.scaling_type, p.scale_factor, p.frame_gen_version, store.hotkey
        );
    }
}

fn cmd_capture(args: &[String]) -> Result<(), String> {
    let out = flag_value(args, "--output").ok_or_else(|| "missing --output <path>".to_string())?;
    let wins = linux_capture::list_windows();
    let target = if let Some(raw_idx) = flag_value(args, "--window") {
        let idx: usize = raw_idx
            .parse()
            .map_err(|_| format!("invalid --window index '{raw_idx}'"))?;
        let win = wins.get(idx).ok_or_else(|| {
            format!(
                "--window index {idx} out of range (found {} windows; run `rscaling windows`)",
                wins.len()
            )
        })?;
        Some(win)
    } else {
        None
    };
    let frame = linux_capture::capture_once(target)?;
    frame.save_image(&out)?;
    println!("Captured {}x{} -> {out}", frame.width, frame.height);
    Ok(())
}

fn cmd_config(args: &[String]) {
    let path = flag_value(args, "--file");
    let cfg = if let Some(p) = path {
        match Config::load_from_file(&p) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("failed to load {p}: {e}");
                std::process::exit(1);
            }
        }
    } else {
        Config::default()
    };
    print!("{}", cfg.to_ini());
}

fn parse_algo_spec(name: &str) -> Result<(ScalingType, bool, Anime4kTier), String> {
    let lower = name.to_ascii_lowercase();
    let algo = ScalingType::from_name(&lower)
        .ok_or_else(|| format!("unknown scaling algorithm: {name}"))?;
    let perf = lower == "ls1_p";
    let tier = match lower.as_str() {
        "anime4k-s" => Anime4kTier::Small,
        "anime4k-l" => Anime4kTier::Large,
        "anime4k-vl" => Anime4kTier::VeryLarge,
        "anime4k-ul" => Anime4kTier::UltraLarge,
        _ => Anime4kTier::Medium,
    };
    Ok((algo, perf, tier))
}

fn cmd_scale(args: &[String]) -> Result<(), String> {
    let algo_name = flag_value(args, "--algo").unwrap_or_else(|| "ls1".to_string());
    let (algo, perf, tier) = parse_algo_spec(&algo_name)?;
    let factor: f32 = flag_value(args, "--factor")
        .unwrap_or_else(|| "2.0".to_string())
        .parse()
        .map_err(|_| "invalid --factor".to_string())?;
    let sharpness: f32 = flag_value(args, "--sharpness")
        .unwrap_or_else(|| "0.5".to_string())
        .parse()
        .map_err(|_| "invalid --sharpness".to_string())?;
    let want_gpu = args.iter().any(|a| a == "--gpu");

    let src = if let Some(input) = flag_value(args, "--input") {
        RgbaFrame::load_image(input)?
    } else {
        RgbaFrame::synthetic_scene(320, 180, 0)
    };

    let mut params = ScaleParams::from_factor(&src, factor, sharpness);
    params.performance = perf;
    params.anime4k_tier = tier;

    let t0 = Instant::now();
    let (dst, used_gpu) = if want_gpu {
        #[cfg(feature = "gpu")]
        {
            let ctx = rscaling::gpu::GpuContext::new()?;
            let out = ctx.scale_frame_with_tier(
                &src,
                &rscaling::gpu::GpuScaleConfig {
                    algo,
                    sharpness: params.sharpness,
                    performance: params.performance,
                    anime4k_tier: params.anime4k_tier,
                },
                params.out_width,
                params.out_height,
            )?;
            (out, true)
        }
        #[cfg(not(feature = "gpu"))]
        {
            eprintln!("warning: --gpu requested but built without 'gpu' feature; using CPU");
            (scale_frame(&src, algo, &params), false)
        }
    } else {
        (scale_frame(&src, algo, &params), false)
    };
    let elapsed = t0.elapsed();

    println!(
        "{} ({}): {}x{} -> {}x{} in {:.2} ms",
        algo.display_name(),
        if used_gpu { "GPU" } else { "CPU" },
        src.width,
        src.height,
        dst.width,
        dst.height,
        elapsed.as_secs_f64() * 1000.0
    );

    if let Some(output) = flag_value(args, "--output") {
        dst.save_image(&output)?;
        println!("Saved {output}");
    }
    Ok(())
}

fn cmd_bench(args: &[String]) {
    let width: usize = flag_value(args, "--width")
        .unwrap_or_else(|| "320".to_string())
        .parse()
        .unwrap_or(320);
    let height: usize = flag_value(args, "--height")
        .unwrap_or_else(|| "180".to_string())
        .parse()
        .unwrap_or(180);
    let factor: f32 = flag_value(args, "--factor")
        .unwrap_or_else(|| "2.0".to_string())
        .parse()
        .unwrap_or(2.0);
    let iters: usize = flag_value(args, "--iters")
        .unwrap_or_else(|| "3".to_string())
        .parse()
        .unwrap_or(3)
        .max(1);
    let want_gpu = args.iter().any(|a| a == "--gpu");

    let src = RgbaFrame::synthetic_scene(width, height, 0);
    let out_w = ((width as f32 * factor).round() as usize).max(1);
    let out_h = ((height as f32 * factor).round() as usize).max(1);

    #[cfg(feature = "gpu")]
    let gpu = if want_gpu {
        match rscaling::gpu::GpuContext::new() {
            Ok(g) => {
                println!("GPU Adapter: {} ({})", g.adapter_name, g.backend_name);
                Some(g)
            }
            Err(e) => {
                eprintln!("GPU unavailable ({e}), falling back to CPU");
                None
            }
        }
    } else {
        None
    };

    #[cfg(feature = "gpu")]
    let using_gpu = gpu.is_some();
    #[cfg(not(feature = "gpu"))]
    let using_gpu = {
        if want_gpu {
            eprintln!("warning: built without 'gpu' feature; running CPU benchmark");
        }
        false
    };

    println!(
        "Benchmark: {width}x{height} -> {out_w}x{out_h} ({iters} iters each, {})",
        if using_gpu {
            "GPU wgpu"
        } else {
            "CPU reference"
        }
    );

    let algos = [
        (ScalingType::NearestNeighbor, false, Anime4kTier::Small),
        (ScalingType::Bilinear, false, Anime4kTier::Small),
        (ScalingType::SharpBilinear, false, Anime4kTier::Small),
        (ScalingType::BicubicCas, false, Anime4kTier::Small),
        (ScalingType::Sgsr, false, Anime4kTier::Small),
        (ScalingType::Fsr, false, Anime4kTier::Small),
        (ScalingType::Nis, false, Anime4kTier::Small),
        (ScalingType::Ls1, true, Anime4kTier::Small),
        (ScalingType::Ls1, false, Anime4kTier::Small),
        (ScalingType::Anime4k, false, Anime4kTier::Small),
        (ScalingType::Xbr, false, Anime4kTier::Small),
    ];

    for (algo, perf, tier) in algos {
        let params = ScaleParams {
            out_width: out_w,
            out_height: out_h,
            sharpness: 0.5,
            performance: perf,
            anime4k_tier: tier,
        };
        let t0 = Instant::now();
        for _ in 0..iters {
            #[cfg(feature = "gpu")]
            if let Some(g) = &gpu {
                let _ = g.scale_frame_with_tier(
                    &src,
                    &rscaling::gpu::GpuScaleConfig {
                        algo,
                        sharpness: 0.5,
                        performance: perf,
                        anime4k_tier: tier,
                    },
                    out_w,
                    out_h,
                );
                continue;
            }
            let _ = scale_frame(&src, algo, &params);
        }
        let avg_ms = (t0.elapsed().as_secs_f64() * 1000.0) / iters as f64;
        let label = if algo == ScalingType::Ls1 && perf {
            "LS1_P"
        } else {
            algo.display_name()
        };
        println!("  {label:<22} {avg_ms:7.2} ms/frame");
    }
}

fn cmd_demo_lsfg(args: &[String]) -> Result<(), String> {
    let mult: u32 = flag_value(args, "--multiplier")
        .unwrap_or_else(|| "2".to_string())
        .parse()
        .unwrap_or(2)
        .clamp(2, 4);
    let out_dir = flag_value(args, "--output-dir").map(PathBuf::from);
    let use_gpu = args.iter().any(|a| a == "--gpu");

    let mut engine = LosslessEngine::default();
    engine.init(None);
    if use_gpu {
        let name = engine.enable_gpu()?;
        println!("Using GPU: {name}");
    }
    let settings = Settings {
        scaling_type: ScalingType::Fsr,
        scale_factor: 1.5,
        frame_gen_version: FrameGenVersion::Lsfg4,
        lsfg_multiplier: mult,
        show_fps: true,
        ..Settings::default()
    };
    engine.apply_settings(settings);
    engine.activate(0);

    let mut cap = SyntheticCapture::new(256, 144, 60.0, Some(4));
    let mut frame_idx = 0usize;
    let t0 = Instant::now();
    while let Some(frame) = cap.acquire_next_frame() {
        let outs = engine.process_frame(frame);
        for out in outs {
            if let Some(dir) = &out_dir {
                std::fs::create_dir_all(dir)
                    .map_err(|e| format!("failed to create output dir: {e}"))?;
                let p = dir.join(format!("frame_{frame_idx:03}.png"));
                out.save_image(&p)?;
            }
            frame_idx += 1;
        }
    }
    println!(
        "LSFG4 {mult}x demo complete ({}): 4 captured -> {frame_idx} output frames in {:.2} ms",
        if use_gpu { "GPU" } else { "CPU" },
        t0.elapsed().as_secs_f64() * 1000.0
    );
    Ok(())
}

fn flag_value(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}
