use eframe::egui::{self, Color32, RichText, Vec2};

use crate::config::Config;
use crate::gui::{ActiveTab, RscalingApp};
use crate::settings::{
    Anime4kTier, CaptureApi, FrameGenVersion, LsfgMode, ScalingFitMode, ScalingMode, ScalingType,
    SyncMode,
};

impl RscalingApp {
    pub(crate) fn ui_chrome(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::top("top_bar").show(ctx, |ui| {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(format!("rscaling v{}", env!("CARGO_PKG_VERSION")))
                        .size(18.0)
                        .strong()
                        .color(Color32::from_rgb(110, 205, 255)),
                );
                ui.separator();
                ui.selectable_value(&mut self.active_tab, ActiveTab::Scale, "Configurações");
                ui.selectable_value(&mut self.active_tab, ActiveTab::Preview, "Preview");
                ui.selectable_value(&mut self.active_tab, ActiveTab::Config, "config.ini");
                ui.selectable_value(&mut self.active_tab, ActiveTab::System, "Sistema");

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let btn_text = if self.live_running {
                        "⏹ Parar"
                    } else {
                        "▶ Escalonar"
                    };
                    let btn_color = if self.live_running {
                        Color32::from_rgb(185, 65, 65)
                    } else {
                        Color32::from_rgb(45, 145, 95)
                    };
                    if ui
                        .add(egui::Button::new(RichText::new(btn_text).strong()).fill(btn_color))
                        .clicked()
                    {
                        self.toggle_live(ctx);
                    }
                    if ui
                        .button(if self.overlay_open {
                            "Fechar Overlay"
                        } else {
                            "Overlay"
                        })
                        .clicked()
                    {
                        self.overlay_open = !self.overlay_open;
                    }
                    if ui.button("Salvar Perfil").clicked() {
                        self.save_active_profile();
                    }
                    let mode_badge = if self.engine.use_gpu && self.zero_copy_gpu.is_some() {
                        "GPU Zero-RB"
                    } else if self.engine.use_gpu {
                        "GPU"
                    } else {
                        "CPU"
                    };
                    ui.label(
                        RichText::new(format!("[{mode_badge}] {:.2} ms", self.last_frame_ms))
                            .monospace()
                            .color(Color32::from_rgb(160, 230, 175)),
                    );
                });
            });
            ui.add_space(4.0);
        });

        egui::SidePanel::left("profiles_panel")
            .default_width(228.0)
            .show(ctx, |ui| {
                ui.add_space(6.0);
                ui.heading("Perfis");
                ui.separator();

                let mut new_active = self.store.active_index;
                for (i, p) in self.store.profiles.iter().enumerate() {
                    if ui
                        .selectable_label(i == self.store.active_index, &p.name)
                        .clicked()
                    {
                        new_active = i;
                    }
                }
                if new_active != self.store.active_index {
                    self.store.active_index = new_active;
                    self.engine
                        .apply_settings(self.store.active().to_settings());
                }

                // Auto-scale profile fields
                let active_prof = self.store.active_mut();
                ui.checkbox(&mut active_prof.auto_scale, "Auto-escalar ao focar");
                if active_prof.auto_scale {
                    let exe = active_prof.executable.get_or_insert_with(String::new);
                    ui.add(
                        egui::TextEdit::singleline(exe)
                            .hint_text("Classe/app (ex: Sober)")
                            .desired_width(195.0),
                    );
                }

                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.add(
                        egui::TextEdit::singleline(&mut self.new_profile_name)
                            .hint_text("Novo perfil...")
                            .desired_width(135.0),
                    );
                    if ui.button("+").clicked() && !self.new_profile_name.trim().is_empty() {
                        let name = self.new_profile_name.trim().to_string();
                        self.new_profile_name.clear();
                        self.store.add_profile(name, &self.engine.settings);
                    }
                });
                if ui.button("Remover ativo").clicked() && self.store.remove_active() {
                    self.engine
                        .apply_settings(self.store.active().to_settings());
                }

                ui.add_space(12.0);
                ui.heading("Alvo de Captura");
                ui.separator();

                let prev_synthetic = self.use_synthetic;
                ui.checkbox(&mut self.use_synthetic, "Cena sintética (demo)");
                if prev_synthetic != self.use_synthetic {
                    self.zero_copy_target = None;
                    if self.live_running {
                        self.start_capture_stream();
                    }
                    self.status_line = if self.use_synthetic {
                        "Alvo: Cena sintética".to_string()
                    } else {
                        "Alvo: Captura real (Wayland/X11)".to_string()
                    };
                }

                if !self.use_synthetic {
                    let prev_pw = self.use_pipewire_node;
                    ui.checkbox(&mut self.use_pipewire_node, "PipeWire Node ID direto");
                    if self.use_pipewire_node {
                        ui.horizontal(|ui| {
                            ui.add(
                                egui::TextEdit::singleline(&mut self.pipewire_node_input)
                                    .hint_text("Node ID (ex: 54)")
                                    .desired_width(115.0),
                            );
                            if ui.button("Conectar").clicked() && self.live_running {
                                self.zero_copy_target = None;
                                self.start_capture_stream();
                            }
                        });
                    } else {
                        if prev_pw != self.use_pipewire_node && self.live_running {
                            self.zero_copy_target = None;
                            self.start_capture_stream();
                        }
                        if ui.button("↻ Atualizar janelas").clicked() {
                            self.refresh_system();
                        }
                        let mut changed_target = false;
                        egui::ScrollArea::vertical()
                            .max_height(190.0)
                            .show(ui, |ui| {
                                if ui
                                    .selectable_label(
                                        self.selected_window_id.is_none(),
                                        "Tela inteira",
                                    )
                                    .clicked()
                                {
                                    self.selected_window_id = None;
                                    changed_target = true;
                                }
                                for win in &self.windows {
                                    let label = if win.title.chars().count() > 26 {
                                        let s: String = win.title.chars().take(24).collect();
                                        format!("{s}..")
                                    } else {
                                        win.title.clone()
                                    };
                                    let is_sel =
                                        self.selected_window_id.as_deref() == Some(win.id.as_str());
                                    if ui
                                        .selectable_label(is_sel, label)
                                        .on_hover_text(format!(
                                            "{} ({}x{} @ {},{} - {})",
                                            win.app_class,
                                            win.width,
                                            win.height,
                                            win.x,
                                            win.y,
                                            win.backend
                                        ))
                                        .clicked()
                                    {
                                        self.selected_window_id = Some(win.id.clone());
                                        changed_target = true;
                                    }
                                }
                            });
                        if changed_target {
                            self.zero_copy_target = None;
                            let target_name = self
                                .selected_window()
                                .map(|w| format!("{} ({}x{})", w.title, w.width, w.height))
                                .unwrap_or_else(|| "Tela inteira".to_string());
                            if self.live_running {
                                self.start_capture_stream();
                            }
                            self.status_line = format!("Alvo selecionado: {target_name}");
                        }
                    }
                }

                ui.add_space(10.0);
                ui.label(
                    RichText::new(
                        "Atalhos globais (IPC):\nrscaling ctl toggle\nrscaling ctl overlay",
                    )
                    .small()
                    .color(Color32::GRAY),
                );
            });

        egui::TopBottomPanel::bottom("status_bar").show(ctx, |ui| {
            ui.horizontal(|ui| {
                let err_msg = self.capture_stream.as_ref().and_then(|s| s.stats().3);
                if let Some(err) = err_msg {
                    ui.label(
                        RichText::new(format!("Captura erro: {err}")).color(Color32::LIGHT_RED),
                    );
                } else {
                    ui.label(&self.status_line);
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let cap_info = self
                        .capture_stream
                        .as_ref()
                        .map(|s| {
                            let (_, drop_c, fps, _) = s.stats();
                            format!("Cap: {fps:.0} FPS (drop {drop_c})")
                        })
                        .unwrap_or_else(|| "Cap: parada".to_string());
                    ui.label(format!(
                        "Saída: {}x{} | {cap_info}",
                        self.last_output_size.0, self.last_output_size.1
                    ));
                });
            });
        });
    }

    pub(crate) fn ui_scale_tab(&mut self, ui: &mut egui::Ui) {
        let mut s = self.engine.settings.clone();
        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.columns(2, |cols| {
                cols[0].group(|ui| {
                    ui.set_min_width(ui.available_width());
                    ui.heading("Scaling");
                    ui.separator();

                    egui::ComboBox::from_label("Modo")
                        .selected_text(format!("{:?}", s.scaling_mode))
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut s.scaling_mode, ScalingMode::Auto, "Auto");
                            ui.selectable_value(&mut s.scaling_mode, ScalingMode::Custom, "Custom");
                        });

                    egui::ComboBox::from_label("Ajuste")
                        .selected_text(format!("{:?}", s.scaling_fit_mode))
                        .show_ui(ui, |ui| {
                            ui.selectable_value(
                                &mut s.scaling_fit_mode,
                                ScalingFitMode::AspectRatio,
                                "Aspect Ratio",
                            );
                            ui.selectable_value(
                                &mut s.scaling_fit_mode,
                                ScalingFitMode::Fullscreen,
                                "Fullscreen",
                            );
                        });

                    egui::ComboBox::from_label("Algoritmo")
                        .selected_text(s.scaling_type.display_name())
                        .show_ui(ui, |ui| {
                            for algo in [
                                ScalingType::Off,
                                ScalingType::Ls1,
                                ScalingType::Fsr,
                                ScalingType::Nis,
                                ScalingType::Sgsr,
                                ScalingType::BicubicCas,
                                ScalingType::Anime4k,
                                ScalingType::NearestNeighbor,
                                ScalingType::Xbr,
                                ScalingType::SharpBilinear,
                                ScalingType::Bilinear,
                            ] {
                                ui.selectable_value(&mut s.scaling_type, algo, algo.display_name());
                            }
                        });

                    ui.add(egui::Slider::new(&mut s.scale_factor, 1.0..=4.0).text("Fator"));
                    ui.add(egui::Slider::new(&mut s.sharpness, 0.0..=1.0).text("Nitidez"));
                    ui.checkbox(&mut s.performance_mode, "Modo Performance (ex.: LS1_P)");

                    if s.scaling_type == ScalingType::Anime4k {
                        egui::ComboBox::from_label("Anime4K Tier")
                            .selected_text(format!("{:?}", s.anime4k_tier))
                            .show_ui(ui, |ui| {
                                ui.selectable_value(&mut s.anime4k_tier, Anime4kTier::Small, "S");
                                ui.selectable_value(&mut s.anime4k_tier, Anime4kTier::Medium, "M");
                                ui.selectable_value(&mut s.anime4k_tier, Anime4kTier::Large, "L");
                                ui.selectable_value(
                                    &mut s.anime4k_tier,
                                    Anime4kTier::VeryLarge,
                                    "VL",
                                );
                                ui.selectable_value(
                                    &mut s.anime4k_tier,
                                    Anime4kTier::UltraLarge,
                                    "UL",
                                );
                            });
                    }
                });

                cols[1].group(|ui| {
                    ui.set_min_width(ui.available_width());
                    ui.heading("Frame Generation (LSFG)");
                    ui.separator();

                    egui::ComboBox::from_label("Versão")
                        .selected_text(format!("{:?}", s.frame_gen_version))
                        .show_ui(ui, |ui| {
                            ui.selectable_value(
                                &mut s.frame_gen_version,
                                FrameGenVersion::Off,
                                "Off",
                            );
                            ui.selectable_value(
                                &mut s.frame_gen_version,
                                FrameGenVersion::Lsfg1,
                                "LSFG 1",
                            );
                            ui.selectable_value(
                                &mut s.frame_gen_version,
                                FrameGenVersion::Lsfg2,
                                "LSFG 2",
                            );
                            ui.selectable_value(
                                &mut s.frame_gen_version,
                                FrameGenVersion::Lsfg3,
                                "LSFG 3",
                            );
                            ui.selectable_value(
                                &mut s.frame_gen_version,
                                FrameGenVersion::Lsfg4,
                                "LSFG 4",
                            );
                        });

                    egui::ComboBox::from_label("Modo LSFG")
                        .selected_text(format!("{:?}", s.lsfg_mode))
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut s.lsfg_mode, LsfgMode::Fixed, "Fixed");
                            ui.selectable_value(&mut s.lsfg_mode, LsfgMode::Adaptive, "Adaptive");
                        });

                    if s.lsfg_mode == LsfgMode::Fixed {
                        ui.add(
                            egui::Slider::new(&mut s.lsfg_multiplier, 2..=8).text("Multiplicador"),
                        );
                    } else {
                        ui.add(
                            egui::Slider::new(&mut s.lsfg_target_fps, 30.0..=240.0)
                                .text("Target FPS"),
                        );
                    }
                    ui.add(
                        egui::Slider::new(&mut s.lsfg_flow_scale, 0.25..=1.0).text("Flow Scale"),
                    );
                    ui.checkbox(&mut s.lsfg_performance, "Performance Mode");
                });
            });

            ui.add_space(10.0);
            ui.columns(2, |cols| {
                cols[0].group(|ui| {
                    ui.set_min_width(ui.available_width());
                    ui.heading("Captura & Sincronização");
                    ui.separator();

                    egui::ComboBox::from_label("API (perfil)")
                        .selected_text(format!("{:?}", s.capture_api))
                        .show_ui(ui, |ui| {
                            ui.selectable_value(
                                &mut s.capture_api,
                                CaptureApi::Dxgi,
                                "DXGI / Wayland",
                            );
                            ui.selectable_value(&mut s.capture_api, CaptureApi::Wgc, "WGC / X11");
                            ui.selectable_value(
                                &mut s.capture_api,
                                CaptureApi::Gdi,
                                "GDI / Fallback",
                            );
                        });
                    egui::ComboBox::from_label("Sync Mode (perfil)")
                        .selected_text(format!("{:?}", s.sync_mode))
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut s.sync_mode, SyncMode::Off, "Off");
                            ui.selectable_value(&mut s.sync_mode, SyncMode::Default, "Default");
                            ui.selectable_value(&mut s.sync_mode, SyncMode::Vsync1, "VSync 1");
                            ui.selectable_value(&mut s.sync_mode, SyncMode::Vsync2, "VSync 2");
                        });
                    ui.add(egui::Slider::new(&mut s.queue_target, 0..=4).text("Queue Target"));
                    ui.checkbox(&mut s.show_fps, "Mostrar contador de FPS");
                });

                cols[1].group(|ui| {
                    ui.set_min_width(ui.available_width());
                    ui.heading("Cursor, Crop & Aceleração");
                    ui.separator();
                    ui.checkbox(&mut s.clip_cursor, "Clip cursor");
                    ui.checkbox(&mut s.hide_cursor, "Ocultar cursor");
                    ui.separator();
                    ui.label(RichText::new("Crop (px)").strong());
                    ui.horizontal(|ui| {
                        ui.add(
                            egui::DragValue::new(&mut s.crop_top)
                                .range(0..=500)
                                .prefix("T:"),
                        );
                        ui.add(
                            egui::DragValue::new(&mut s.crop_bottom)
                                .range(0..=500)
                                .prefix("B:"),
                        );
                        ui.add(
                            egui::DragValue::new(&mut s.crop_left)
                                .range(0..=500)
                                .prefix("L:"),
                        );
                        ui.add(
                            egui::DragValue::new(&mut s.crop_right)
                                .range(0..=500)
                                .prefix("R:"),
                        );
                    });
                    ui.separator();
                    ui.checkbox(&mut self.engine.use_gpu, "GPU Compute Zero-Readback (wgpu)");
                    if ui
                        .button("Registrar hotkey global Hyprland (Ctrl+Alt+S)")
                        .clicked()
                    {
                        match crate::hotkey::register_hyprland_bind("CTRL ALT", "S") {
                            Ok(msg) => self.status_line = msg,
                            Err(e) => self.status_line = format!("Erro hotkey: {e}"),
                        }
                    }
                });
            });
        });
        if s != self.engine.settings {
            s.scaling_variant = s.anime4k_tier as i32;
            self.engine.apply_settings(s);
        }
    }

    pub(crate) fn ui_preview_tab(
        &mut self,
        ui: &mut egui::Ui,
        ctx: &egui::Context,
        frame: &mut eframe::Frame,
    ) {
        if !self.fullscreen_overlay {
            ui.horizontal(|ui| {
                if ui.button("Capturar 1 frame agora").clicked() {
                    self.step_pipeline(ctx, frame);
                }
                if ui.button("Abrir imagem...").clicked() {
                    self.start_open_image_dialog(ctx);
                }
                if ui.button("Salvar imagem...").clicked() {
                    self.start_save_image_dialog(ctx);
                }
                if ui.button("Overlay Click-Through").clicked() {
                    self.overlay_open = !self.overlay_open;
                }
                if ui.button("Tela cheia (F11)").clicked() {
                    self.fullscreen_overlay = true;
                    ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(true));
                }
            });
            ui.separator();
        }

        let origin = ui.cursor().min;
        if let Some((tex_id, tex_sz)) = self.active_preview_texture() {
            let avail = ui.available_size();
            let draw_size = match self.engine.settings.scaling_fit_mode {
                ScalingFitMode::Fullscreen => avail,
                ScalingFitMode::AspectRatio => {
                    let scale = (avail.x / tex_sz.x).min(avail.y / tex_sz.y).max(0.1);
                    Vec2::new(tex_sz.x * scale, tex_sz.y * scale)
                }
            };
            ui.centered_and_justified(|ui| {
                ui.image((tex_id, draw_size));
            });
            self.paint_fps_badge(ui, origin);
        } else {
            ui.centered_and_justified(|ui| {
                ui.label("Clique em '▶ Escalonar', 'Capturar 1 frame agora' ou 'Abrir imagem...'.");
            });
        }
    }

    pub(crate) fn ui_config_tab(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            if ui.button("Aplicar e salvar config.ini").clicked() {
                let parsed = Config::parse_ini(&self.config_text);
                self.live_frametimes =
                    crate::capture::FrametimeBuffer::from_config(&parsed.capture);
                self.engine.apply_config(parsed.clone());
                self.config_text = parsed.to_ini();
                if let Some(parent) = self.config_path.parent()
                    && let Err(e) = std::fs::create_dir_all(parent)
                {
                    self.status_line = format!("Erro ao criar diretório: {e}");
                    return;
                }
                match parsed.save_to_file(&self.config_path) {
                    Ok(()) => self.status_line = format!("Salvo {}", self.config_path.display()),
                    Err(e) => self.status_line = format!("Erro: {e}"),
                }
            }
            if ui.button("Restaurar padrões").clicked() {
                let def = Config::default();
                self.config_text = def.to_ini();
                self.live_frametimes = crate::capture::FrametimeBuffer::from_config(&def.capture);
                self.engine.apply_config(def);
            }
        });
        ui.separator();
        ui.add(
            egui::TextEdit::multiline(&mut self.config_text)
                .font(egui::TextStyle::Monospace)
                .desired_width(f32::INFINITY)
                .desired_rows(22),
        );
    }

    pub(crate) fn ui_system_tab(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            if ui.button("↻ Atualizar hardware").clicked() {
                self.refresh_system();
            }
            if ui.button("Executar benchmark (CPU vs GPU)").clicked() {
                self.run_quick_bench();
            }
            if ui.button("Instalar atalho .desktop").clicked() {
                match crate::desktop::install_desktop_entry() {
                    Ok(msg) => self.status_line = msg.replace('\n', " "),
                    Err(e) => self.status_line = format!("Erro: {e}"),
                }
            }
            if ui.button("Instalar Vulkan Layer (lsfg-vk)").clicked() {
                match crate::vk_layer::install() {
                    Ok(_) => {
                        self.status_line =
                            "Vulkan Layer VK_LAYER_RSCALING_framegen instalado!".to_string()
                    }
                    Err(e) => self.status_line = format!("Erro Vulkan Layer: {e}"),
                }
                self.vk_layer_status = crate::vk_layer::status();
            }
            if ui.button("Remover Vulkan Layer").clicked() {
                match crate::vk_layer::uninstall() {
                    Ok(msg) => self.status_line = msg.replace('\n', " "),
                    Err(e) => self.status_line = format!("Erro: {e}"),
                }
                self.vk_layer_status = crate::vk_layer::status();
            }
        });
        ui.separator();

        ui.heading("Vulkan Implicit Layer (estilo lsfg-vk)");
        match &self.vk_layer_status {
            Ok(st) => {
                ui.label(format!(
                    "• Status: {} | Manifesto: {}",
                    if st.is_installed() {
                        "INSTALADO"
                    } else {
                        "não instalado"
                    },
                    st.manifest_path.display()
                ));
                ui.label("• Steam: ENABLE_RSCALING=1 RSCALING_MULTIPLIER=2 %command%");
                ui.label(format!("• Sober (Flatpak): {}", self.flatpak_sober_cmd));
            }
            Err(e) => {
                ui.label(format!("• Erro ao consultar layer: {e}"));
            }
        }
        ui.add_space(8.0);

        ui.heading("Capacidades de Captura");
        ui.label(format!("• Estratégia ativa: {}", self.caps.active_strategy));
        ui.label(format!(
            "• PipeWire: {} | xdg-desktop-portal: {} | DRM renderD128: {} | grim: {}",
            if self.caps.pipewire_lib {
                "sim"
            } else {
                "não"
            },
            if self.caps.xdg_desktop_portal {
                "sim"
            } else {
                "não"
            },
            if self.caps.drm_render_node {
                "sim"
            } else {
                "não"
            },
            if self.caps.grim_available {
                "sim"
            } else {
                "não"
            },
        ));
        ui.label(format!("• Portal ScreenCast: {}", self.portal_status.notes));
        ui.label(format!(
            "• IPC Socket: {}",
            self.hotkey_server
                .as_ref()
                .map(|s| s.socket_path.display().to_string())
                .unwrap_or_else(|| "desativado".to_string())
        ));

        ui.add_space(8.0);
        ui.heading("Adaptadores de GPU (wgpu)");
        for a in &self.adapters {
            ui.label(format!("• {a}"));
        }

        ui.add_space(8.0);
        ui.heading("Monitores");
        for d in &self.displays {
            ui.label(format!(
                "• {} — {}x{} @ {:.1} Hz",
                d.name, d.width, d.height, d.refresh_hz
            ));
        }

        if !self.bench_results.is_empty() {
            ui.add_space(10.0);
            ui.heading("Benchmark 320x180 → 640x360");
            egui::Grid::new("bench_grid").striped(true).show(ui, |ui| {
                ui.strong("Algoritmo");
                ui.strong("CPU (ms)");
                ui.strong("GPU wgpu (ms)");
                ui.end_row();
                for (name, cpu, gpu) in &self.bench_results {
                    ui.label(name);
                    ui.label(format!("{cpu:.2}"));
                    if *gpu >= 0.0 {
                        ui.label(format!("{gpu:.2}"));
                    } else {
                        ui.label("N/A");
                    }
                    ui.end_row();
                }
            });
        }
    }
}
