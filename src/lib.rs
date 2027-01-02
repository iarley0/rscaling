pub mod c_api;
pub mod capture;
pub mod capture_stream;
pub mod config;
pub mod cursor;
pub mod desktop;
pub mod engine;
pub mod fps;
pub mod frame;
#[cfg(feature = "gpu")]
pub mod gpu;
#[cfg(feature = "gui")]
pub mod gui;
pub mod hotkey;
pub mod linux_capture;
pub mod lsfg;
pub mod pipewire_portal;
pub mod pipewire_stream;
pub mod profiles;
pub mod scalers;
pub mod settings;
pub mod tray;
pub mod vk_layer;

#[cfg(kani)]
mod kani_proofs;

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    use super::*;
    use crate::capture::{CaptureBackend, FrameQueue, FrametimeBuffer, SyntheticCapture};
    use crate::config::Config;
    use crate::engine::LosslessEngine;
    use crate::frame::RgbaFrame;
    use crate::lsfg::{LsfgGenerator, OpticalFlowField, UiMask};
    use crate::profiles::ProfileStore;
    use crate::scalers::{ScaleParams, crop_frame, scale_frame};
    use crate::settings::{Anime4kTier, FrameGenVersion, LsfgMode, ScalingType, Settings};

    #[test]
    fn rgba_frame_from_raw_requires_exact_buffer_length() {
        assert!(RgbaFrame::from_raw(1, 1, vec![0; 4]).is_ok());
        assert!(RgbaFrame::from_raw(1, 1, vec![0; 3]).is_err());
        assert!(RgbaFrame::from_raw(1, 1, vec![0; 5]).is_err());
    }

    #[test]
    fn config_round_trip_matches_lossless_defaults() {
        let ini = "\
[rendering]\n\
flush = 1\n\
\n\
[capture]\n\
frametime_buffer_size = 15\n\
frametime_buffer_reset_multiplier = 6\n\
queue_draining_momentum = 0.01\n\
\n\
[lsfg]\n\
ui_detection_rate = 1\n\
ui_detection_threshold = 0.5\n\
real_timestamp_tolerance = 0.05\n\
base_framerate_threshold = 10\n\
\n\
[fps_counter]\n\
scale = 1.0\n\
color = 0xD3D3D3\n\
font = Consolas\n\
offset_x = 0\n\
offset_y = 0\n\
show_captured = 1\n";
        let parsed = Config::parse_ini(ini);
        assert_eq!(parsed, Config::default());
        let reparsed = Config::parse_ini(&parsed.to_ini());
        assert_eq!(parsed, reparsed);
    }

    #[test]
    fn profiles_store_round_trips_json() {
        let mut store = ProfileStore::default();
        let s = Settings {
            scaling_type: ScalingType::Fsr,
            scale_factor: 1.5,
            frame_gen_version: FrameGenVersion::Lsfg4,
            ..Settings::default()
        };
        store.add_profile("Cyberpunk", &s);
        assert_eq!(store.profiles.len(), 2);

        let path = std::env::temp_dir().join("rscaling_test_profiles.json");
        assert!(store.save(&path).is_ok());
        let loaded = ProfileStore::load(&path);
        assert_eq!(loaded.ok(), Some(store));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn png_round_trip_and_malformed_ppm_rejection() {
        let src = RgbaFrame::synthetic_scene(64, 36, 4);
        let path = std::env::temp_dir().join("rscaling_test_img.png");
        assert!(src.save_image(&path).is_ok());
        let loaded = RgbaFrame::load_image(&path);
        assert!(loaded.is_ok());
        if let Ok(img) = loaded {
            assert_eq!(img.width, 64);
            assert_eq!(img.height, 36);
            assert_eq!(img.data, src.data);
        }
        let _ = std::fs::remove_file(&path);

        // Malformed PPM checks
        assert!(RgbaFrame::from_ppm_bytes(b"P3\n1 1\n255\n").is_err());
        assert!(RgbaFrame::from_ppm_bytes(b"P6\n0 10\n255\n").is_err());
        assert!(RgbaFrame::from_ppm_bytes(b"P6\n10 10\n255\nshort").is_err());
        assert!(RgbaFrame::from_ppm_bytes(b"P6\n999999999999 999999999999\n255\n").is_err());
        // 0x0 frame must not panic on get_rgba
        let empty = RgbaFrame::new(0, 0);
        assert_eq!(empty.get_rgba(0, 0), [0, 0, 0, 255]);
    }

    #[test]
    fn frametime_buffer_resets_on_spike() {
        let mut buf = FrametimeBuffer::new(15, 6.0);
        for _ in 0..5 {
            assert!(!buf.push(1.0 / 60.0));
        }
        assert!((buf.fps() - 60.0).abs() < 0.01);
        assert!(buf.push(0.25));
        assert_eq!(buf.len(), 1);
    }

    #[test]
    fn frame_queue_drops_oldest_when_full() {
        let mut q = FrameQueue::new(2, 0.1);
        let f = RgbaFrame::new(4, 4);
        assert!(!q.push(capture::CapturedFrame {
            frame: f.clone(),
            timestamp_s: 0.0,
        }));
        assert!(!q.push(capture::CapturedFrame {
            frame: f.clone(),
            timestamp_s: 1.0,
        }));
        assert!(q.push(capture::CapturedFrame {
            frame: f,
            timestamp_s: 2.0,
        }));
        assert_eq!(q.dropped_frames(), 1);
        assert_eq!(q.pop().map(|c| c.timestamp_s), Some(1.0));
    }

    #[test]
    fn rcas_does_not_invert_midtone_contrast_on_fsr_and_ls1() {
        // Horizontal midtone step from 90 -> 150 (triggers headroom/mx_l > 0.25 if uncapped!)
        let mut src = RgbaFrame::new(32, 32);
        for y in 0..32 {
            for x in 0..32 {
                let v = if x < 16 { 90 } else { 150 };
                src.set_rgba(x, y, [v, v, v, 255]);
            }
        }
        for algo in [ScalingType::Fsr, ScalingType::Ls1] {
            for sharp in [0.0, 0.5, 1.0] {
                let params = ScaleParams {
                    out_width: 64,
                    out_height: 64,
                    sharpness: sharp,
                    performance: false,
                    anime4k_tier: Anime4kTier::Small,
                };
                let out = scale_frame(&src, algo, &params);
                let left = out.get_rgba(10, 32)[0];
                let right = out.get_rgba(54, 32)[0];
                assert!(
                    right > left + 30,
                    "contrast inverted or crushed for {algo:?} sharp={sharp}: left={left} right={right}"
                );
                // Near the edge, brighter side must stay brighter than darker side (no pole blowup)
                let edge_l = out.get_rgba(30, 32)[0];
                let edge_r = out.get_rgba(33, 32)[0];
                assert!(
                    edge_r >= edge_l,
                    "edge inversion for {algo:?} sharp={sharp}: edge_l={edge_l} edge_r={edge_r}"
                );
            }
        }
    }

    #[test]
    fn sharp_bilinear_is_crisp_at_integer_scale() {
        let mut src = RgbaFrame::new(4, 4);
        for y in 0..4 {
            for x in 0..4 {
                let v = if (x + y) % 2 == 0 { 20 } else { 230 };
                src.set_rgba(x, y, [v, v, v, 255]);
            }
        }
        let params = ScaleParams {
            out_width: 8,
            out_height: 8,
            sharpness: 0.5,
            performance: false,
            anime4k_tier: Anime4kTier::Small,
        };
        let out = scale_frame(&src, ScalingType::SharpBilinear, &params);
        // At exact 2x integer scale, pixel (0,0) and (1,0) must both match source (0,0)=20 crisply.
        assert_eq!(out.get_rgba(0, 0)[0], 20);
        assert_eq!(out.get_rgba(1, 0)[0], 20);
        assert_eq!(out.get_rgba(2, 0)[0], 230);
        assert_eq!(out.get_rgba(3, 0)[0], 230);
    }

    #[test]
    fn all_scalers_produce_expected_dimensions() {
        let src = RgbaFrame::synthetic_scene(64, 36, 0);
        let algos = [
            ScalingType::NearestNeighbor,
            ScalingType::Bilinear,
            ScalingType::SharpBilinear,
            ScalingType::BicubicCas,
            ScalingType::Fsr,
            ScalingType::Nis,
            ScalingType::Sgsr,
            ScalingType::Ls1,
            ScalingType::Anime4k,
            ScalingType::Xbr,
        ];
        for algo in algos {
            let params = ScaleParams {
                out_width: 128,
                out_height: 72,
                sharpness: 0.6,
                performance: false,
                anime4k_tier: Anime4kTier::Small,
            };
            let out = scale_frame(&src, algo, &params);
            assert_eq!(out.width, 128, "width mismatch for {algo:?}");
            assert_eq!(out.height, 72, "height mismatch for {algo:?}");
        }
    }

    #[test]
    fn crop_frame_reduces_dimensions() {
        let src = RgbaFrame::new(100, 80);
        let cropped = crop_frame(&src, 5, 5, 10, 10);
        assert_eq!(cropped.width, 80);
        assert_eq!(cropped.height, 70);
    }

    #[test]
    fn optical_flow_tracks_horizontal_motion() {
        let prev = RgbaFrame::synthetic_scene(160, 90, 0);
        let curr = RgbaFrame::synthetic_scene(160, 90, 8);
        let flow = OpticalFlowField::estimate(&prev, &curr, 16, 12);
        let mv = flow.sample_at(160 / 3, 90 / 2);
        assert!(
            (4.0..=10.0).contains(&mv.dx),
            "expected positive horizontal flow ~8px, got {mv:?}"
        );
    }

    #[test]
    fn ui_mask_and_lsfg_survive_window_resize() {
        let small = RgbaFrame::synthetic_scene(64, 36, 0);
        let large = RgbaFrame::synthetic_scene(128, 72, 4);
        let mut mask = UiMask::new(64, 36);
        // Must reset cleanly instead of panicking OOB
        mask.update(&small, &large, 1);
        assert_eq!(mask.width, 128);
        assert_eq!(mask.height, 72);

        let mut lsfg = LsfgGenerator::new(
            FrameGenVersion::Lsfg4,
            LsfgMode::Fixed,
            Config::default().lsfg,
        );
        let _ = lsfg.process(&small, 60.0);
        let (resized_out, _) = lsfg.process(&large, 60.0);
        assert!(resized_out.is_empty());
    }

    #[test]
    fn ui_mask_distinguishes_static_hud_from_moving_box() {
        let prev = RgbaFrame::synthetic_scene(160, 90, 0);
        let curr = RgbaFrame::synthetic_scene(160, 90, 12);
        let mut mask = UiMask::new(160, 90);
        for _ in 0..8 {
            mask.update(&prev, &curr, 1);
        }
        assert!(mask.is_ui(16, 16, 0.5));
        let ratio = mask.ui_pixel_ratio(0.5);
        assert!(ratio > 0.0 && ratio < 1.0);
    }

    #[test]
    fn lsfg_generates_intermediate_frames_for_fixed_and_adaptive() {
        let mut lsfg = LsfgGenerator::new(
            FrameGenVersion::Lsfg4,
            LsfgMode::Fixed,
            Config::default().lsfg,
        );
        lsfg.multiplier = 3;
        let f0 = RgbaFrame::synthetic_scene(128, 72, 0);
        let f1 = RgbaFrame::synthetic_scene(128, 72, 6);
        let (out0, _) = lsfg.process(&f0, 60.0);
        assert!(out0.is_empty());
        let (out1, flow) = lsfg.process(&f1, 60.0);
        assert_eq!(out1.len(), 2);
        assert!(flow.is_some());

        let (out2, _) = lsfg.process(&f1, 5.0);
        assert!(out2.is_empty());
    }

    #[test]
    fn engine_end_to_end_pipeline_with_synthetic_capture() {
        let mut engine = LosslessEngine::default();
        assert!(engine.init(None));
        let settings = Settings {
            scaling_type: ScalingType::Fsr,
            scale_factor: 2.0,
            frame_gen_version: FrameGenVersion::Lsfg3,
            lsfg_multiplier: 2,
            show_fps: true,
            ..Settings::default()
        };
        engine.apply_settings(settings);
        assert!(engine.activate(0));

        let mut cap = SyntheticCapture::new(96, 54, 60.0, Some(3));
        let mut produced = 0;
        while let Some(frame) = cap.acquire_next_frame() {
            let outs = engine.process_frame(frame);
            for out in &outs {
                assert_eq!(out.width, 192);
                assert_eq!(out.height, 108);
            }
            produced += outs.len();
        }
        assert_eq!(produced, 5);
        engine.uninit();
        assert!(!engine.is_active());
    }

    #[test]
    fn c_api_lifecycle_exports_work() {
        assert!(c_api::Init(std::ptr::null()));
        assert!(c_api::GetDwmRefreshRate() > 0.0);
        assert!(!c_api::GetAdapterNames().is_null());
        assert!(!c_api::GetDisplayNames().is_null());
        c_api::ApplySettings(
            0, 0, 2, 0, 2.0, false, 0.5, false, 4, 0, 2, 60.0, 0.5, false, true, false, false,
            false, 0, 1, 0, 3, false, false, false, false, 0, 0, 0, 0, 0, 0,
        );
        assert!(c_api::Activate(0));
        c_api::UnInit();
    }

    #[test]
    fn ipc_server_round_trip_wakeup_and_no_hijack() {
        let sock = std::env::temp_dir().join(format!("rscaling_test_{}.sock", std::process::id()));
        let woke = Arc::new(AtomicBool::new(false));
        let woke_cb = Arc::clone(&woke);
        let server = hotkey::HotkeyServer::start_at(
            sock.clone(),
            Some(Arc::new(move || woke_cb.store(true, Ordering::SeqCst))),
        );
        assert!(server.is_ok());
        if let Ok(srv) = server {
            // Second server on the same live socket must refuse to hijack
            assert!(hotkey::HotkeyServer::start_at(sock.clone(), None).is_err());

            let resp = hotkey::send_command_to(&sock, hotkey::ControlCommand::Toggle);
            assert_eq!(resp.ok().as_deref(), Some("ok:toggle"));
            std::thread::sleep(std::time::Duration::from_millis(30));
            assert!(woke.load(Ordering::SeqCst));
            assert_eq!(srv.poll(), vec![hotkey::ControlCommand::Toggle]);
        }
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn gpu_compute_scaler_lsfg_non_inversion_and_stride_alignment() {
        let Ok(gpu) = gpu::GpuContext::new() else {
            return;
        };
        // Non-256-byte-aligned dimensions to verify row-stride math (e.g. 101x57 -> 203x115)
        let src = RgbaFrame::synthetic_scene(101, 57, 0);
        let curr = RgbaFrame::synthetic_scene(101, 57, 4);

        let fsr_out = gpu.scale_frame(
            &src,
            ScalingType::Fsr,
            203,
            115,
            0.8,
            crate::gpu::GpuScaleMode::Quality,
        );
        assert!(fsr_out.is_ok());
        if let Ok(img) = fsr_out {
            assert_eq!(img.width, 203);
            assert_eq!(img.height, 115);
        }

        // Verify GPU RCAS does not invert midtone step contrast
        let mut step = RgbaFrame::new(32, 32);
        for y in 0..32 {
            for x in 0..32 {
                let v = if x < 16 { 90 } else { 150 };
                step.set_rgba(x, y, [v, v, v, 255]);
            }
        }
        if let Ok(step_out) = gpu.scale_frame(
            &step,
            ScalingType::Ls1,
            64,
            64,
            1.0,
            crate::gpu::GpuScaleMode::Quality,
        ) {
            assert!(step_out.get_rgba(33, 32)[0] >= step_out.get_rgba(30, 32)[0]);
        }

        // Verify multi-pass Anime4K differs from plain Bilinear on GPU
        let bilin = gpu.scale_frame(
            &src,
            ScalingType::Bilinear,
            202,
            114,
            0.5,
            crate::gpu::GpuScaleMode::Quality,
        );
        let a4k = gpu.scale_frame_with_tier(
            &src,
            &gpu::GpuScaleConfig {
                algo: ScalingType::Anime4k,
                sharpness: 0.9,
                performance: false,
                anime4k_tier: Anime4kTier::Large,
            },
            202,
            114,
        );
        if let (Ok(b), Ok(a)) = (bilin, a4k) {
            assert_ne!(
                b.data, a.data,
                "GPU Anime4K must run multi-pass, not plain bilinear"
            );
        }

        // Zero-readback persistent target + LSFG ingest & multi-t present
        let mut target = gpu.create_output_target(101, 57, 203, 115);
        let lsfg_cfg = gpu::GpuLsfgConfig {
            enabled: true,
            t: 0.5,
            flow_scale: 0.5,
            performance: false,
            ui_rate: 1,
            ui_threshold: 0.5,
        };
        let scale_cfg = gpu::GpuScaleConfig {
            algo: ScalingType::Fsr,
            sharpness: 0.5,
            performance: false,
            anime4k_tier: Anime4kTier::Medium,
        };
        assert!(gpu.ingest_frame(&mut target, &src, &lsfg_cfg));
        assert!(gpu.ingest_frame(&mut target, &curr, &lsfg_cfg));
        gpu.present_from_target(&target, &scale_cfg, &lsfg_cfg);

        // HDR Rgba16Float allocation check
        let (hdr_tex, _hdr_view) = gpu.create_hdr_texture(128, 72);
        assert_eq!(hdr_tex.format(), wgpu::TextureFormat::Rgba16Float);

        // Full GPU 4-level optical flow + dimension mismatch rejection
        let mid_full = gpu.lsfg_full_gpu(&src, &curr, 16, 0.5, 0.5);
        assert!(mid_full.is_ok());
        assert!(
            gpu.lsfg_full_gpu(&src, &RgbaFrame::new(32, 32), 16, 0.5, 0.5)
                .is_err()
        );
    }

    #[test]
    fn capture_stream_synthetic_delivers_frames() {
        let mut stream =
            capture_stream::CaptureStream::start(crate::capture_stream::CaptureSource::Synthetic);
        let mut got = false;
        for _ in 0..20 {
            if let Some(f) = stream.try_take_latest() {
                assert_eq!(f.frame.width, 320);
                assert_eq!(f.frame.height, 180);
                got = true;
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        stream.stop();
        assert!(got, "CaptureStream did not yield a synthetic frame");
    }

    #[test]
    fn zero_copy_probe_and_cursor_overlay_work() {
        let caps = capture_stream::ZeroCopyCapabilities::probe();
        assert!(!caps.active_strategy.is_empty());
        let mut f = RgbaFrame::new(32, 32);
        cursor::draw_scaled_cursor(&mut f, 4, 4, 2);
        assert_eq!(f.get_rgba(4, 4), [0, 0, 0, 255]);
    }

    #[test]
    fn portal_probe_token_validation_and_tray_status_work() {
        let status = pipewire_portal::ScreenCastPortalStatus::probe();
        assert!(!status.notes.is_empty());
        assert!(pipewire_portal::ScreenCastPortalStatus::validate_token("rscaling_1").is_ok());
        assert!(pipewire_portal::ScreenCastPortalStatus::validate_token("bad'inject").is_err());
        #[cfg(feature = "pipewire-native")]
        assert!(pipewire_stream::pipewire_native_version().is_some());
        let mut tray = tray::TrayStatus::default();
        tray.update(
            tray::TrayActivity {
                active: true,
                overlay_open: false,
            },
            "Active",
        );
        assert!(tray.active);
        assert_eq!(tray.last_message, "Active");
    }

    #[test]
    fn engine_apply_config_propagates_lsfg_and_capture_settings() {
        let mut engine = LosslessEngine::default();
        let mut cfg = Config::default();
        cfg.lsfg.ui_detection_rate = 4;
        cfg.lsfg.ui_detection_threshold = 0.8;
        cfg.lsfg.base_framerate_threshold = 24.0;
        cfg.capture.frametime_buffer_size = 30;
        engine.apply_config(cfg.clone());
        assert_eq!(engine.config, cfg);
        assert_eq!(engine.lsfg_config().ui_detection_rate, 4);
        assert!((engine.lsfg_config().ui_detection_threshold - 0.8).abs() < 1e-6);
        assert!((engine.lsfg_config().base_framerate_threshold - 24.0).abs() < 1e-6);
    }

    #[test]
    fn vk_layer_manifest_and_atomic_install_round_trip() {
        let json = vk_layer::manifest_json(std::path::Path::new("./librscaling_vk_layer.so"));
        assert!(json.contains("\"file_format_version\": \"1.1.2\""));
        assert!(json.contains("VK_LAYER_RSCALING_framegen"));
        assert!(json.contains("ENABLE_RSCALING"));
        assert!(json.contains("\"library_path\": \"./librscaling_vk_layer.so\""));
        assert!(vk_layer::status().is_ok());

        let tmp = std::env::temp_dir().join(format!("rscaling_vk_test_{}", std::process::id()));
        let fake_so = tmp.join("src_fake.so");
        let layer_dir = tmp.join("implicit_layer.d");
        std::fs::create_dir_all(&tmp).unwrap();
        std::fs::write(&fake_so, b"ELF_FAKE_LAYER").unwrap();

        let msg = vk_layer::install_into(&layer_dir, &fake_so).expect("atomic install");
        assert!(msg.contains("VK_ADD_IMPLICIT_LAYER_PATH"));
        let st = vk_layer::status_in(&layer_dir);
        assert!(st.is_installed());
        let written_json = std::fs::read_to_string(&st.manifest_path).unwrap();
        assert!(written_json.contains("\"library_path\": \"./librscaling_vk_layer.so\""));

        let rm_msg = vk_layer::uninstall_from(&layer_dir).expect("uninstall");
        assert!(rm_msg.contains("Removed"));
        assert!(!vk_layer::status_in(&layer_dir).is_installed());
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
