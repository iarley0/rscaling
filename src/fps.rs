use crate::config::FpsCounterConfig;
use crate::frame::RgbaFrame;

/// Minimal 5x7 bitmap font glyphs for crisp dependency-free FPS counter overlays.
fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch {
        '0' => [
            0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110,
        ],
        '1' => [
            0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
        ],
        '2' => [
            0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111,
        ],
        '3' => [
            0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110,
        ],
        '4' => [
            0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010,
        ],
        '5' => [
            0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110,
        ],
        '6' => [
            0b01110, 0b10000, 0b11110, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
        '7' => [
            0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000,
        ],
        '8' => [
            0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110,
        ],
        '9' => [
            0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b11100,
        ],
        '/' => [
            0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000,
        ],
        '.' => [
            0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100,
        ],
        'F' | 'f' => [
            0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000,
        ],
        'P' | 'p' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000,
        ],
        'S' | 's' => [
            0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110,
        ],
        _ => [0; 7],
    }
}

/// Render the FPS counter overlay onto `frame`, honoring `[fps_counter]` settings from `config.ini`.
pub fn draw_fps_overlay(
    frame: &mut RgbaFrame,
    captured_fps: f64,
    output_fps: f64,
    cfg: &FpsCounterConfig,
) {
    let text = if cfg.show_captured {
        format!("{captured_fps:.0}/{output_fps:.0}")
    } else {
        format!("{output_fps:.0}")
    };

    let scale = (cfg.scale.round() as i32).max(1);
    let color = [
        ((cfg.color >> 16) & 0xFF) as u8,
        ((cfg.color >> 8) & 0xFF) as u8,
        (cfg.color & 0xFF) as u8,
        255,
    ];
    let shadow = [0u8, 0, 0, 255];

    let start_x = 12 + cfg.offset_x;
    let start_y = 12 + cfg.offset_y;

    for (ci, ch) in text.chars().enumerate() {
        let glyph = glyph_5x7(ch);
        let gx = start_x + ci as i32 * 6 * scale;
        for (row, &bits) in glyph.iter().enumerate() {
            for col in 0..5 {
                if (bits & (1 << (4 - col))) != 0 {
                    for sy in 0..scale {
                        for sx in 0..scale {
                            let px = gx + col * scale + sx;
                            let py = start_y + row as i32 * scale + sy;
                            if px + 1 >= 0 && py + 1 >= 0 {
                                frame.set_rgba((px + 1) as usize, (py + 1) as usize, shadow);
                            }
                            if px >= 0 && py >= 0 {
                                frame.set_rgba(px as usize, py as usize, color);
                            }
                        }
                    }
                }
            }
        }
    }
}
