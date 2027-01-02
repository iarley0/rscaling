use crate::frame::RgbaFrame;

#[cfg(feature = "gui")]
use eframe::egui;

#[derive(Clone, Copy, Debug)]
pub struct CursorSettings {
    pub hide: bool,
    pub clip: bool,
    pub active: bool,
}

/// Apply cursor visibility and grabbing/clipping policies to an `egui` viewport.
#[cfg(feature = "gui")]
pub fn apply_cursor_settings(
    ctx: &egui::Context,
    hide_cursor: bool,
    clip_cursor: bool,
    active: bool,
) {
    apply_cursor_policy(
        ctx,
        CursorSettings {
            hide: hide_cursor,
            clip: clip_cursor,
            active,
        },
    );
}

/// Apply cursor visibility and grabbing/clipping policies using [`CursorSettings`].
#[cfg(feature = "gui")]
pub fn apply_cursor_policy(ctx: &egui::Context, settings: CursorSettings) {
    if settings.active && settings.hide {
        ctx.set_cursor_icon(egui::CursorIcon::None);
    } else {
        ctx.set_cursor_icon(egui::CursorIcon::Default);
    }

    let grab = if settings.active && settings.clip {
        egui::CursorGrab::Confined
    } else {
        egui::CursorGrab::None
    };
    ctx.send_viewport_cmd(egui::ViewportCommand::CursorGrab(grab));
}

/// Draw a crisp scaled software cursor indicator at `(x, y)` when `scale_cursor` is enabled.
pub fn draw_scaled_cursor(frame: &mut RgbaFrame, x: usize, y: usize, scale: usize) {
    let s = scale.clamp(1, 6);
    const ARROW: [&str; 9] = [
        "#........",
        "##.......",
        "#@#......",
        "#@@#.....",
        "#@@@#....",
        "#@@@@#...",
        "#@@###...",
        "#@#......",
        "##.......",
    ];
    for (row, line) in ARROW.iter().enumerate() {
        for (col, ch) in line.chars().enumerate() {
            let color = match ch {
                '#' => Some([0, 0, 0, 255]),
                '@' => Some([255, 255, 255, 255]),
                _ => None,
            };
            if let Some(rgba) = color {
                for dy in 0..s {
                    for dx in 0..s {
                        frame.set_rgba(x + col * s + dx, y + row * s + dy, rgba);
                    }
                }
            }
        }
    }
}
