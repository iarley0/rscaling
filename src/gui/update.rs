use super::*;

impl eframe::App for RscalingApp {
    fn update(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        self.handle_ipc(ctx);
        self.poll_dialogs(ctx);
        self.poll_autoscale(ctx);

        if ctx.input(|i| i.key_pressed(egui::Key::F11)) {
            self.fullscreen_overlay = !self.fullscreen_overlay;
            ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(self.fullscreen_overlay));
        }
        if ctx.input(|i| i.modifiers.ctrl && i.modifiers.alt && i.key_pressed(egui::Key::S)) {
            self.toggle_live(ctx);
        }

        if self.live_running {
            // Re-apply cursor settings every frame because egui resets cursor icon each frame.
            cursor::apply_cursor_settings(
                ctx,
                cursor::CursorSettings {
                    hide: self.engine.settings.hide_cursor,
                    clip: self.engine.settings.clip_cursor,
                    active: true,
                },
            );
            self.step_pipeline(ctx, frame);
            ctx.request_repaint();
        }

        // Dedicated borderless click-through overlay viewport sized to the primary monitor.
        if self.overlay_open {
            let tex_info = self.active_preview_texture();
            let fit_mode = self.engine.settings.scaling_fit_mode;
            let disp = self
                .displays
                .first()
                .map(|d| [d.width as f32, d.height as f32])
                .unwrap_or([1280.0, 720.0]);
            let overlay_id = egui::ViewportId::from_hash_of("rscaling-overlay-viewport");
            let builder = egui::ViewportBuilder::default()
                .with_title("rscaling Overlay")
                .with_decorations(false)
                .with_always_on_top()
                .with_transparent(true)
                .with_mouse_passthrough(true)
                .with_inner_size(disp);
            ctx.show_viewport_immediate(overlay_id, builder, |vctx, _class| {
                egui::CentralPanel::default()
                    .frame(egui::Frame::NONE.fill(Color32::TRANSPARENT))
                    .show(vctx, |ui| {
                        let origin = ui.max_rect().min;
                        if let Some((id, sz)) = tex_info {
                            let avail = ui.available_size();
                            let draw_sz = match fit_mode {
                                ScalingFitMode::Fullscreen => avail,
                                ScalingFitMode::AspectRatio => {
                                    let s = (avail.x / sz.x).min(avail.y / sz.y).max(0.1);
                                    sz * s
                                }
                            };
                            ui.centered_and_justified(|ui| {
                                ui.image((id, draw_sz));
                            });
                        }
                        self.paint_fps_badge(ui, origin);
                    });
            });
        }

        if !self.fullscreen_overlay {
            self.ui_chrome(ctx);
        }

        egui::CentralPanel::default().show(ctx, |ui| match self.active_tab {
            ActiveTab::Scale => self.ui_scale_tab(ui),
            ActiveTab::Preview => self.ui_preview_tab(ui, ctx, frame),
            ActiveTab::Config => self.ui_config_tab(ui),
            ActiveTab::System => self.ui_system_tab(ui),
        });
    }
}
