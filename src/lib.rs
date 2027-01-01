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

#[cfg(test)]
mod tests {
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
        let mut s = Settings::default();
        s.scaling_type = ScalingType::Fsr;
        s.scale_factor = 1.5;
        s.frame_gen_version = FrameGenVersion::Lsfg4;
        store.add_profile("Cyberpunk", &s);
        assert_eq!(store.profiles.len(), 2);

        let path = std::env::temp_dir().join("rscaling_test_profiles.json");
        store.save(&path).unwrap();
        let loaded = ProfileStore::load(&path).unwrap();
        assert_eq!(loaded, store);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn png_round_trip_works() {
        let src = RgbaFrame::synthetic_scene(64, 36, 4);
        let path = std::env::temp_dir().join("rscaling_test_img.png");
        src.save_image(&path).unwrap();
        let loaded = RgbaFrame::load_image(&path).unwrap();
        assert_eq!(loaded.width, 64);
        assert_eq!(loaded.height, 36);
        assert_eq!(loaded.data, src.data);
        let _ = std::fs::remove_file(&path);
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
        assert_eq!(q.pop().unwrap().timestamp_s, 1.0);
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
            mv.dx >= 4.0 && mv.dx <= 10.0,
            "expected positive horizontal flow ~8px, got {mv:?}"
        );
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
        let mut settings = Settings::default();
        settings.scaling_type = ScalingType::Fsr;
        settings.scale_factor = 2.0;
        settings.frame_gen_version = FrameGenVersion::Lsfg3;
        settings.lsfg_multiplier = 2;
        settings.show_fps = true;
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

    #[cfg(feature = "gpu")]
    #[test]
    fn gpu_compute_scaler_and_lsfg_run_when_adapter_present() {
        let Ok(gpu) = gpu::GpuContext::new() else {
            return;
        };
        let src = RgbaFrame::synthetic_scene(64, 36, 0);
        let out = gpu
            .scale_frame(&src, ScalingType::Fsr, 128, 72, 0.5, false)
            .expect("GPU FSR scale failed");
        assert_eq!(out.width, 128);
        assert_eq!(out.height, 72);

        // Zero-readback persistent staging + texture dispatch test
        let mut target = gpu.create_output_target(64, 36, 128, 72);
        gpu.process_into_texture(
            &mut target,
            &src,
            ScalingType::Fsr,
            0.5,
            false,
            Anime4kTier::Medium,
            false,
            0.5,
            1,
            0.5,
        );
        // Chain 4-level LSFG + temporal UI mask + multi-pass Anime4K directly on GPU
        let curr = RgbaFrame::synthetic_scene(64, 36, 4);
        gpu.process_into_texture(
            &mut target,
            &curr,
            ScalingType::Anime4k,
            0.6,
            false,
            Anime4kTier::Small,
            true,
            0.5,
            1,
            0.5,
        );

        // HDR Rgba16Float texture allocation check
        let (hdr_tex, _hdr_view) = gpu.create_hdr_texture(128, 72);
        assert_eq!(hdr_tex.format(), wgpu::TextureFormat::Rgba16Float);

        // Full GPU 4-level multi-mip optical flow + LSFG synthesis test
        let mid_full = gpu
            .lsfg_full_gpu(&src, &curr, 16, 0.5, 0.5)
            .expect("GPU full LSFG optical flow + synth failed");
        assert_eq!(mid_full.width, 64);
        assert_eq!(mid_full.height, 36);
    }

    #[test]
    fn capture_stream_synthetic_delivers_frames() {
        let mut stream = capture_stream::CaptureStream::start(None, true);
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
    fn portal_probe_and_tray_status_work() {
        let status = pipewire_portal::ScreenCastPortalStatus::probe();
        assert!(!status.notes.is_empty());
        assert!(pipewire_stream::pipewire_native_version().is_some());
        let mut tray = tray::TrayStatus::default();
        tray.update(true, false, "Active");
        assert!(tray.active);
        assert_eq!(tray.last_message, "Active");
    }
}
