//! ASCII art: the layer redrawn as a grid of text characters, one per cell, picked by the cell's
//! brightness from a ramp (`.:-=+*#%@` and others), with optional edge characters (`| - / \`)
//! along outlines, ink from the picture or one colour, and a transparent, paper or dimmed
//! background. Alpha is kept: a cell is as opaque as the pixels under it on average.
//!
//! All integer maths, so the GPU twin (`gpu_fx`, `ASCII_*_WGSL`) gives the very same bytes:
//! `ascii_plan` turns the settings into tables both sides use, `cell_stats` / `cell_glyph` /
//! `draw_pixel` are what the shaders mirror. The font is a built-in 5 x 7 bitmap in a 6 x 8 box.

use super::*;
use super::params::{choice, colour, shown_for, slider, slider_c, toggle};

pub const ASCII: &[ParamDef] = &[
    choice(
        "charset",
        "Characters",
        &["Classic   .:-=+*#%@", "Detailed   .,:;i1tfLCG08@", "Round   .oO@", "Blocks   ░▒▓█", "Binary   01"],
        0,
    ),
    slider_c("size", "Cell width", 4.0, 64.0, 1.0, 10.0, " px", 0.1),
    slider("height", "Cell height", 50.0, 250.0, 5.0, 140.0, "%"),
    choice("dense", "Dense characters on", &["Dark areas", "Bright areas"], 0),
    slider("contrast", "Contrast", 0.0, 300.0, 1.0, 100.0, "%"),
    slider("brightness", "Brightness", -100.0, 100.0, 1.0, 0.0, "%"),
    choice("edges", "Edge characters", &["Off", "On   | - / \\", "Edges only"], 0),
    shown_for(slider("threshold", "Edge threshold", 1.0, 100.0, 1.0, 25.0, "%"), "edges", &[1, 2]),
    choice("ink", "Ink", &["Cell colour", "Pixel colour", "One colour"], 0),
    shown_for(colour("inkc", "Ink colour", [20, 20, 20]), "ink", &[2]),
    choice("background", "Background", &["Transparent", "Paper colour", "Dimmed picture"], 0),
    shown_for(colour("paper", "Paper", [245, 240, 230]), "background", &[1]),
    shown_for(slider("dim", "Picture brightness", 0.0, 100.0, 1.0, 25.0, "%"), "background", &[2]),
    toggle("bold", "Bold", false),
];

/// The ramps of `charset`, sparse to dense.
const RAMPS: [&str; 5] = [" .:-=+*#%@", " .,:;i1tfLCG08@", " .oO@", " ░▒▓█", " 01"];
/// Edge characters, by direction: vertical, horizontal, rising, falling.
const EDGES: [char; 4] = ['|', '-', '/', '\\'];

/// Where the font starts in `AsciiPlan::table` (after 256 levels and 4 edge glyphs).
pub(crate) const FONT_AT: usize = 260;
/// The widest and tallest cell (keeps the cell sums within `u32`).
const MAX_CW: u32 = 64;
const MAX_CH: u32 = 160;

/// Everything both the CPU and the GPU need, worked out from the settings.
pub(crate) struct AsciiPlan {
    pub cw: u32,
    pub ch: u32,
    /// `[0, 256)`: glyph for each brightness; `[256, 260)`: edge glyphs (`EDGES`); from
    /// `FONT_AT`: two words per glyph, rows 0..4 and 4..8, 8 bits a row (6 used, bit = column).
    pub table: Vec<u32>,
    /// Edge strength² at which a cell gets an edge character (`u32::MAX`: never).
    pub edge2: u32,
    pub bold: bool,
    /// 0 cell colour, 1 pixel colour, 2 `ink`.
    pub ink_mode: u32,
    pub ink: [u8; 3],
    /// 0 transparent, 1 `paper`, 2 the picture times `dim` / 255.
    pub bg_mode: u32,
    pub paper: [u8; 3],
    pub dim: u32,
}

pub(crate) fn ascii_plan(p: &Params) -> AsciiPlan {
    let cw = (p.num("size").round().max(1.0) as u32).min(MAX_CW);
    let ch = ((cw as f64 * p.num("height") / 100.0).round().max(1.0) as u32).min(MAX_CH);
    let edges = p.index("edges").min(2);
    let ramp: Vec<char> = if edges == 2 { vec![' '] } else { RAMPS[p.index("charset").min(RAMPS.len() - 1)].chars().collect() };
    let mut glyphs: Vec<char> = Vec::new();
    let id = |c: char, glyphs: &mut Vec<char>| match glyphs.iter().position(|&g| g == c) {
        Some(i) => i as u32,
        None => {
            glyphs.push(c);
            glyphs.len() as u32 - 1
        }
    };
    let contrast = p.num("contrast") / 100.0;
    let brightness = p.num("brightness") / 100.0;
    let dark_dense = p.index("dense") == 0;
    let n = ramp.len();
    let mut table = Vec::with_capacity(FONT_AT + 64);
    for l in 0..256 {
        let mut v = ((l as f64 / 255.0 - 0.5) * contrast + 0.5 + brightness).clamp(0.0, 1.0);
        if dark_dense {
            v = 1.0 - v;
        }
        let k = ((v * n as f64) as usize).min(n - 1);
        table.push(id(ramp[k], &mut glyphs));
    }
    for c in EDGES {
        table.push(id(c, &mut glyphs));
    }
    for &c in &glyphs {
        let rows = glyph_rows(c);
        let word = |r: &[u8]| r.iter().enumerate().fold(0u32, |w, (i, &b)| w | (b as u32) << (i * 8));
        table.push(word(&rows[..4]));
        table.push(word(&rows[4..]));
    }
    let threshold = (p.num("threshold") / 100.0 * 1020.0).round().max(1.0);
    AsciiPlan {
        cw,
        ch,
        table,
        edge2: if edges == 0 { u32::MAX } else { (threshold * threshold) as u32 },
        bold: p.flag("bold"),
        ink_mode: p.index("ink").min(2) as u32,
        ink: p.colour("inkc"),
        bg_mode: p.index("background").min(2) as u32,
        paper: p.colour("paper"),
        dim: (p.num("dim") / 100.0 * 255.0).round().clamp(0.0, 255.0) as u32,
    }
}

/// A cell's average: straight colour and average alpha, packed as `r | g << 8 | b << 16 | a << 24`.
pub(crate) fn cell_stats(px: &[u32], w: usize, h: usize, plan: &AsciiPlan, cx: usize, cy: usize) -> u32 {
    let (cw, ch) = (plan.cw as usize, plan.ch as usize);
    let (x0, y0) = (cx * cw, cy * ch);
    let (x1, y1) = ((x0 + cw).min(w), (y0 + ch).min(h));
    let mut s = [0u32; 4];
    for y in y0..y1 {
        for &v in &px[y * w + x0..y * w + x1] {
            let b = v.to_ne_bytes();
            for k in 0..4 {
                s[k] += b[k] as u32;
            }
        }
    }
    let n = ((x1 - x0) * (y1 - y0)) as u32;
    let a = (s[3] + n / 2) / n;
    let c = |k: usize| (s[k] * 255 + s[3] / 2).checked_div(s[3]).map_or(0, |v| v.min(255));
    c(0) | c(1) << 8 | c(2) << 16 | a << 24
}

/// `luma8` of a packed straight cell.
fn cell_luma(c: u32) -> u32 {
    (54 * (c & 255) + 183 * ((c >> 8) & 255) + 18 * ((c >> 16) & 255)) / 255
}

/// The glyph of cell (`cx`, `cy`) of a `cols` x `rows` grid of `cells`; `None`: an empty cell.
pub(crate) fn cell_glyph(cells: &[u32], cols: usize, rows: usize, plan: &AsciiPlan, cx: usize, cy: usize) -> Option<u32> {
    let c = cells[cy * cols + cx];
    if c >> 24 == 0 {
        return None;
    }
    let mut g = plan.table[cell_luma(c) as usize];
    if plan.edge2 != u32::MAX {
        // Sobel over the cells' brightness times their alpha (so outlines against nothing count).
        let l = |dx: i32, dy: i32| {
            let x = (cx as i32 + dx).clamp(0, cols as i32 - 1) as usize;
            let y = (cy as i32 + dy).clamp(0, rows as i32 - 1) as usize;
            let c = cells[y * cols + x];
            (cell_luma(c) * (c >> 24) / 255) as i32
        };
        let gx = l(1, -1) + 2 * l(1, 0) + l(1, 1) - l(-1, -1) - 2 * l(-1, 0) - l(-1, 1);
        let gy = l(-1, 1) + 2 * l(0, 1) + l(1, 1) - l(-1, -1) - 2 * l(0, -1) - l(1, -1);
        if (gx * gx + gy * gy) as u32 >= plan.edge2 {
            let (ax, ay) = (gx.abs(), gy.abs());
            let dir = if 5 * ay <= 2 * ax {
                0
            } else if 5 * ax <= 2 * ay {
                1
            } else if (gx > 0) == (gy > 0) {
                2
            } else {
                3
            };
            g = plan.table[256 + dir];
        }
    }
    Some(g)
}

/// Whether glyph `g` covers column `gx` (0..6), row `gy` (0..8).
fn ink_at(table: &[u32], g: u32, gx: u32, gy: u32) -> bool {
    let word = table[FONT_AT + 2 * g as usize + (gy / 4) as usize];
    (word >> ((gy % 4) * 8 + gx)) & 1 == 1
}

/// The output pixel at (`x`, `y`) of a cell with average `cell` and glyph `glyph`; `src` is
/// the original pixel there.
pub(crate) fn draw_pixel(plan: &AsciiPlan, x: u32, y: u32, cell: u32, glyph: u32, src: u32) -> u32 {
    let (lx, ly) = (x % plan.cw, y % plan.ch);
    let (gx, gy) = (lx * 6 / plan.cw, ly * 8 / plan.ch);
    let on = ink_at(&plan.table, glyph, gx, gy) || (plan.bold && gx > 0 && ink_at(&plan.table, glyph, gx - 1, gy));
    let a = (cell >> 24) as u8;
    let rgb = |c: u32| [c as u8, (c >> 8) as u8, (c >> 16) as u8];
    if on {
        match plan.ink_mode {
            0 => premultiply(rgb(cell), a),
            1 => src,
            _ => premultiply(plan.ink, a),
        }
    } else {
        match plan.bg_mode {
            0 => 0,
            1 => premultiply(plan.paper, a),
            _ => {
                let [r, g, b, sa] = src.to_ne_bytes();
                let d = |v: u8| ((v as u32 * plan.dim + 127) / 255) as u8;
                u32::from_ne_bytes([d(r), d(g), d(b), sa])
            }
        }
    }
}

pub fn run_ascii(p: &Params, w: usize, h: usize, px: Vec<u32>) -> Vec<u32> {
    let plan = ascii_plan(p);
    let (cols, rows) = (w.div_ceil(plan.cw as usize), h.div_ceil(plan.ch as usize));
    let mut cells = vec![0u32; cols * rows];
    par_chunks(&mut cells, cols, |cy, row| {
        for (cx, c) in row.iter_mut().enumerate() {
            *c = cell_stats(&px, w, h, &plan, cx, cy);
        }
    });
    let mut glyphs = vec![u32::MAX; cols * rows];
    par_chunks(&mut glyphs, cols, |cy, row| {
        for (cx, g) in row.iter_mut().enumerate() {
            *g = cell_glyph(&cells, cols, rows, &plan, cx, cy).unwrap_or(u32::MAX);
        }
    });
    let mut out = vec![0u32; w * h];
    let ch = plan.ch as usize;
    par_chunks(&mut out, w, |y, row| {
        let cy = y / ch;
        for (x, o) in row.iter_mut().enumerate() {
            let cx = x / plan.cw as usize;
            let g = glyphs[cy * cols + cx];
            *o = if g == u32::MAX { 0 } else { draw_pixel(&plan, x as u32, y as u32, cells[cy * cols + cx], g, px[y * w + x]) };
        }
    });
    recycle(px);
    out
}

// ---- the font --------------------------------------------------------------------------------

/// Glyph `c` as 8 rows of 6 bits (bit = column). Text glyphs are 5 x 7 with a free column and
/// row; blocks and edge lines fill the whole box so they join up from cell to cell.
fn glyph_rows(c: char) -> [u8; 8] {
    let pattern = |on: fn(u32, u32) -> bool| {
        let mut rows = [0u8; 8];
        for (y, r) in rows.iter_mut().enumerate() {
            for x in 0..6 {
                if on(x, y as u32) {
                    *r |= 1 << x;
                }
            }
        }
        rows
    };
    match c {
        '░' => return pattern(|x, y| x % 2 == 0 && y % 2 == 0),
        '▒' => return pattern(|x, y| (x + y) % 2 == 0),
        '▓' => return pattern(|x, y| !(x % 2 == 1 && y % 2 == 1)),
        '█' => return pattern(|_, _| true),
        '|' => return pattern(|x, _| x == 2 || x == 3),
        '-' => return pattern(|_, y| y == 3 || y == 4),
        // (Two pixels wide: the column at y and at y + half a row.)
        '/' => return pattern(|x, y| 5 - x == y * 6 / 8 || 5 - x == (y * 6 + 3) / 8),
        '\\' => return pattern(|x, y| x == y * 6 / 8 || x == (y * 6 + 3) / 8),
        _ => {}
    }
    let art: [&str; 7] = match c {
        '.' => [".....", ".....", ".....", ".....", ".....", ".XX..", ".XX.."],
        ',' => [".....", ".....", ".....", ".....", ".XX..", "..X..", ".X..."],
        ':' => [".....", ".XX..", ".XX..", ".....", ".XX..", ".XX..", "....."],
        ';' => [".....", ".XX..", ".XX..", ".....", ".XX..", "..X..", ".X..."],
        '=' => [".....", ".....", "XXXXX", ".....", "XXXXX", ".....", "....."],
        '+' => [".....", "..X..", "..X..", "XXXXX", "..X..", "..X..", "....."],
        '*' => [".....", "..X..", "X.X.X", ".XXX.", "X.X.X", "..X..", "....."],
        '#' => [".X.X.", ".X.X.", "XXXXX", ".X.X.", "XXXXX", ".X.X.", ".X.X."],
        '%' => ["XX...", "XX..X", "...X.", "..X..", ".X...", "X..XX", "...XX"],
        '@' => [".XXX.", "X...X", "X.XXX", "X.X.X", "X.XXX", "X....", ".XXXX"],
        'i' => ["..X..", ".....", ".XX..", "..X..", "..X..", "..X..", ".XXX."],
        '1' => ["..X..", ".XX..", "..X..", "..X..", "..X..", "..X..", ".XXX."],
        't' => [".X...", ".X...", "XXX..", ".X...", ".X...", ".X..X", "..XX."],
        'f' => ["..XX.", ".X..X", ".X...", "XXX..", ".X...", ".X...", ".X..."],
        'L' => ["X....", "X....", "X....", "X....", "X....", "X....", "XXXXX"],
        'C' => [".XXX.", "X...X", "X....", "X....", "X....", "X...X", ".XXX."],
        'G' => [".XXX.", "X...X", "X....", "X.XXX", "X...X", "X...X", ".XXXX"],
        '0' => [".XXX.", "X...X", "X..XX", "X.X.X", "XX..X", "X...X", ".XXX."],
        '8' => [".XXX.", "X...X", "X...X", ".XXX.", "X...X", "X...X", ".XXX."],
        'o' => [".....", ".....", ".XXX.", "X...X", "X...X", "X...X", ".XXX."],
        'O' => [".XXX.", "X...X", "X...X", "X...X", "X...X", "X...X", ".XXX."],
        _ => [".....", ".....", ".....", ".....", ".....", ".....", "....."],
    };
    let mut rows = [0u8; 8];
    for (r, line) in rows.iter_mut().zip(art) {
        for (x, ch) in line.bytes().enumerate() {
            if ch == b'X' {
                *r |= 1 << x;
            }
        }
    }
    rows
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params(set: &[(&'static str, Value)]) -> Params {
        let mut p = Params::defaults(ASCII);
        for &(k, v) in set {
            p.set(k, v);
        }
        p
    }

    #[test]
    fn every_ramp_character_has_a_glyph() {
        for ramp in RAMPS {
            for c in ramp.chars().filter(|&c| c != ' ') {
                assert!(glyph_rows(c).iter().any(|&r| r != 0), "{c:?} has no glyph");
            }
        }
        for c in EDGES {
            assert!(glyph_rows(c).iter().all(|&r| r != 0) || c == '-', "{c:?} should cross the cell");
        }
    }

    #[test]
    fn transparent_stays_transparent_and_alpha_is_kept() {
        let (w, h) = (40, 28);
        let mut px = vec![0u32; w * h];
        // Left half: half-transparent black (premultiplied).
        for y in 0..h {
            for x in 0..20 {
                px[y * w + x] = u32::from_ne_bytes([0, 0, 0, 128]);
            }
        }
        let p = params(&[("ink", Value::Index(2)), ("inkc", Value::Colour([255, 0, 0]))]);
        let out = run_ascii(&p, w, h, px);
        for y in 0..h {
            for x in 20..w {
                assert_eq!(out[y * w + x], 0);
            }
        }
        // Black is dense ('@'): some pixels are red ink at the layer's alpha, none more opaque.
        let left: Vec<u32> = (0..h).flat_map(|y| (0..20).map(move |x| (x, y))).map(|(x, y)| out[y * w + x]).collect();
        assert!(left.iter().any(|&v| v == u32::from_ne_bytes([128, 0, 0, 128])));
        assert!(left.iter().all(|&v| v == 0 || v == u32::from_ne_bytes([128, 0, 0, 128])));
    }

    #[test]
    fn brightness_picks_the_ramp_and_the_dense_end_can_flip() {
        let plan = ascii_plan(&params(&[]));
        let space = plan.table[255];
        let at = plan.table[0];
        assert_ne!(space, at);
        assert!(!(0..8).any(|y| (0..6).any(|x| ink_at(&plan.table, space, x, y))), "white is blank");
        let flipped = ascii_plan(&params(&[("dense", Value::Index(1))]));
        assert!(!(0..8).any(|y| (0..6).any(|x| ink_at(&flipped.table, flipped.table[0], x, y))), "black is blank");
    }

    #[test]
    fn a_vertical_outline_gets_a_bar() {
        let (w, h) = (60usize, 42usize);
        let px: Vec<u32> = (0..w * h).map(|i| if i % w < 30 { 0xff00_0000 } else { 0xffff_ffff }).collect();
        let p = params(&[("edges", Value::Index(2)), ("size", Value::Num(6.0)), ("height", Value::Num(100.0 * 8.0 / 6.0))]);
        let plan = ascii_plan(&p);
        let (cols, rows) = (w.div_ceil(6), h.div_ceil(8));
        let cells: Vec<u32> = (0..cols * rows).map(|i| cell_stats(&px, w, h, &plan, i % cols, i / cols)).collect();
        assert_eq!(cell_glyph(&cells, cols, rows, &plan, 5, 2), Some(plan.table[256]));
        assert_eq!(cell_glyph(&cells, cols, rows, &plan, 1, 2), Some(plan.table[0]), "flat areas stay blank");
    }
}
