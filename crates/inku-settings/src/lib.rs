//! Small user preferences for inku, each declared once: its key, its default, how it is read and written (`Setting`).
//! Kept in `$XDG_CONFIG_HOME/inku`, or `~/.config/inku` (`store`: a plain text file, only what differs from
//! the defaults, written soon after a change). A value that cannot be read or is out of range counts as the default.
//! The music background's tuning has a file of its own (`inku_backdrop::tune`).

pub mod store;

use store::Store;
use inku_brush::preset::BrushPreset;
use inku_brush::tool::{self, Settings, Tool};
use std::cell::{Cell, RefCell};
use std::path::{Path, PathBuf};
use std::time::Duration;

const TITLE: &str = "inku user settings; defaults are not stored";
/// Keys of settings there no longer are: taken out of the file.
const GONE: [&str; 3] = ["app.sound_colours", "app.sound_strength", "tool.blend.brush.texture"];

/// One setting: stored only while it differs from its default.
pub struct Setting<T: 'static> {
    key: &'static str,
    default: T,
    read: fn(&str) -> Option<T>,
    write: fn(&T) -> String,
}

impl<T: Clone + PartialEq> Setting<T> {
    fn get(&self) -> T {
        with_store(|s| s.get(self.key).and_then(self.read)).unwrap_or_else(|| self.default.clone())
    }

    fn set(&self, value: &T) {
        set_value(self.key, (*value != self.default).then(|| (self.write)(value)));
    }
}

/// A setting that is on or off, and its two functions.
macro_rules! switches {
    ($($(#[$doc:meta])* $get:ident, $set:ident = $key:literal, $default:literal;)*) => {$(
        $(#[$doc])*
        pub fn $get() -> bool {
            Setting { key: $key, default: $default, read: read_bool, write: bool::to_string }.get()
        }

        pub fn $set(on: bool) {
            Setting { key: $key, default: $default, read: read_bool, write: bool::to_string }.set(&on);
        }
    )*};
}

switches! {
    performance_in_title, set_performance_in_title = "app.performance_in_title", true;
    /// The performance overlay (frame graph, percentiles, GPU/mip/upload rates).
    performance_overlay, set_performance_overlay = "app.performance_overlay", false;
    /// Hovering the pen or mouse over the window asks the desktop to give it the keyboard focus,
    /// so shortcuts work at once when coming back from another app.
    focus_on_hover, set_focus_on_hover = "app.focus_on_hover", false;
    /// The diagnostic log (see log.rs): errors, warnings and performance trouble written to one
    /// small file in the cache folder.
    diagnostic_log, set_diagnostic_log = "app.diagnostic_log", false;
    /// The living background behind the canvas (see backdrop.rs).
    living_backdrop, set_living_backdrop = "app.living_backdrop", true;
    /// The living background goes on moving while another window has the focus (it costs some GPU and CPU time all the while).
    animate_unfocused, set_animate_unfocused = "app.animate_unfocused", false;
    /// The living background moves to what the computer plays (see `inku_backdrop`).
    react_to_sound, set_react_to_sound = "app.react_to_sound", false;
    /// The background's colours while it moves to sound: the song's cover before the drawing (off: the other way round).
    cover_colours_first, set_cover_colours_first = "app.cover_colours_first", false;
    /// The references window has the living background too, where inku has it.
    references_backdrop, set_references_backdrop = "references.living_backdrop", true;
    /// The references window's performance, in its title or as the overlay (one or neither).
    references_performance_in_title, set_references_performance_in_title = "references.performance_in_title", false;
    references_performance_overlay, set_references_performance_overlay = "references.performance_overlay", false;
    show_version_in_title, set_show_version_in_title = "app.show_version_in_title", false;
}

thread_local! {
    static STORE: RefCell<Option<Store>> = const { RefCell::new(None) };
    static SAVE_GENERATION: Cell<u64> = const { Cell::new(0) };
}

/// Where the app keeps what the user made besides drawings (the brush library):
/// `$XDG_DATA_HOME/inku`, else `~/.local/share/inku` (`%APPDATA%\inku` on Windows).
pub fn data_dir() -> Option<PathBuf> {
    user_dir("XDG_DATA_HOME", ".local/share")
}

fn config_path() -> Option<PathBuf> {
    user_dir("XDG_CONFIG_HOME", ".config")
}

/// `inku` in the folder `variable` names, else in `%APPDATA%` on Windows, else in `~/fallback`.
fn user_dir(variable: &str, fallback: &str) -> Option<PathBuf> {
    let var = |name: &str| std::env::var_os(name).filter(|p| !p.is_empty()).map(PathBuf::from);
    var(variable)
        .or_else(|| if cfg!(target_os = "windows") { var("APPDATA") } else { None })
        .or_else(|| var("HOME").map(|home| home.join(fallback)))
        .map(|dir| dir.join("inku"))
}

fn with_store<R>(f: impl FnOnce(&mut Store) -> R) -> R {
    STORE.with(|slot| {
        let mut slot = slot.borrow_mut();
        f(slot.get_or_insert_with(|| Store::load(config_path(), TITLE)))
    })
}

fn schedule_save() {
    let generation = SAVE_GENERATION.with(|g| {
        let next = g.get().wrapping_add(1);
        g.set(next);
        next
    });
    glib::timeout_add_local_once(Duration::from_millis(350), move || {
        if SAVE_GENERATION.with(|g| g.get() == generation) {
            flush();
        }
    });
}

fn set_value(key: &str, value: Option<String>) {
    let changed = with_store(|store| store.set(key, value));
    if changed {
        schedule_save();
    }
}

/// Load the user's settings once, without creating a file when the app is first opened.
pub fn init() {
    STORE.with(|slot| *slot.borrow_mut() = Some(Store::load(config_path(), TITLE)));
    with_store(|s| GONE.iter().for_each(|key| _ = s.set(key, None))); // (written with the next change)
    SAVE_GENERATION.with(|g| g.set(g.get().wrapping_add(1)));
}

/// Use the code defaults for everything, kept in memory only: nothing is read from or ever
/// written to the user's file. For the benchmark, so the user's settings neither bias it nor
/// get changed by it.
pub fn init_defaults() {
    STORE.with(|slot| *slot.borrow_mut() = Some(Store::load(None, TITLE)));
    SAVE_GENERATION.with(|g| g.set(g.get().wrapping_add(1)));
}

/// What differs from the defaults, for a problem report: a line each, without the folders.
pub fn for_report() -> String {
    with_store(|s| s.values().iter().filter(|(key, _)| !key.contains("folder")).map(|(key, value)| format!("{key} = {value}\n")).collect())
}

/// Flush a pending write (also called when the main window closes).
pub fn flush() {
    with_store(Store::save);
}

/// The audio output it listens to, by its PipeWire name; None = the one the desktop plays on.
pub fn sound_source() -> Option<String> {
    with_store(|s| s.get("app.sound_source").map(str::to_string))
}

pub fn set_sound_source(output: Option<&str>) {
    set_value("app.sound_source", output.filter(|o| !o.is_empty() && !o.contains(['\n', '\r'])).map(str::to_string));
}

pub fn last_save_folder() -> Option<PathBuf> {
    path_at("app.last_save_folder")
}

pub fn set_last_save_folder(path: Option<&Path>) {
    set_path("app.last_save_folder", path);
}

/// The references window's folder.
pub fn references_folder() -> Option<PathBuf> {
    path_at("references.folder")
}

pub fn set_references_folder(path: Option<&Path>) {
    set_path("references.folder", path);
}

fn path_at(key: &str) -> Option<PathBuf> {
    with_store(|s| s.get(key).and_then(decode_path))
}

fn set_path(key: &str, path: Option<&Path>) {
    set_value(key, path.map(|p| encode_path(&p.to_string_lossy())));
}

/// The shapes (width:height) the window may open in (see `window_size`).
pub const WINDOW_RATIOS: [(u32, u32); 8] = [(4, 3), (3, 2), (16, 10), (16, 9), (21, 9), (5, 4), (1, 1), (3, 4)];
pub const DEFAULT_WINDOW_RATIO: (u32, u32) = (4, 3);

const WINDOW_RATIO: Setting<(u32, u32)> = Setting {
    key: "app.window_ratio",
    default: DEFAULT_WINDOW_RATIO,
    read: |v| read_pair(v, ':').filter(|r| WINDOW_RATIOS.contains(r)),
    write: |r| format!("{}:{}", r.0, r.1),
};

/// The shape of the window at launch (one of `WINDOW_RATIOS`).
pub fn window_ratio() -> (u32, u32) {
    WINDOW_RATIO.get()
}

pub fn set_window_ratio(ratio: (u32, u32)) {
    WINDOW_RATIO.set(&ratio);
}

/// The window's size at launch: `ratio`, as tall as the window always opened (800 px; narrower
/// shapes keep that height, very wide ones stop at 1600 px across). Deliberately modest and
/// independent of the screen: a window near the screen's size is placed as if maximised.
pub fn window_size(ratio: (u32, u32)) -> (i32, i32) {
    let r = ratio.0.max(1) as f64 / ratio.1.max(1) as f64;
    let h = 800.0_f64.min(1600.0 / r);
    ((h * r).round() as i32, h.round() as i32)
}

/// The size of a new canvas (Ctrl+N, the start-up canvas, and what Ctrl+Shift+N offers).
pub const DEFAULT_CANVAS: (i32, i32) = (4096, 4096);

const CANVAS_SIZE: Setting<(i32, i32)> = Setting {
    key: "app.canvas_size",
    default: DEFAULT_CANVAS,
    read: |v| read_pair(v, 'x').filter(|&(w, h)| [w, h].iter().all(|side| (1..=inku_file::MAX_DIM as i32).contains(side))),
    write: |size| format!("{}x{}", size.0, size.1),
};

pub fn canvas_size() -> (i32, i32) {
    CANVAS_SIZE.get()
}

pub fn set_canvas_size(size: (i32, i32)) {
    CANVAS_SIZE.set(&size);
}

/// The colour of the paper layer a new drawing starts with. White by default.
pub const DEFAULT_PAPER: (u8, u8, u8) = (255, 255, 255);

const PAPER: Setting<(u8, u8, u8)> = Setting { key: "app.paper_colour", default: DEFAULT_PAPER, read: read_colour, write: colour_text };

pub fn paper_colour() -> (u8, u8, u8) {
    PAPER.get()
}

pub fn set_paper_colour(c: (u8, u8, u8)) {
    PAPER.set(&c);
}

/// The colour wheel's recent colours, newest first (at most `RECENT_COLOURS`).
pub const RECENT_COLOURS: usize = 10;

pub fn recent_colours() -> Vec<(u8, u8, u8)> {
    with_store(|s| {
        s.get("app.recent_colours")
            .map(|v| v.split(',').filter_map(read_colour).take(RECENT_COLOURS).collect())
            .unwrap_or_default()
    })
}

pub fn set_recent_colours(colours: &[(u8, u8, u8)]) {
    let text: Vec<String> = colours.iter().take(RECENT_COLOURS).map(colour_text).collect();
    set_value("app.recent_colours", (!text.is_empty()).then(|| text.join(",")));
}

fn read_colour(text: &str) -> Option<(u8, u8, u8)> {
    let t = text.trim();
    if t.len() != 6 || !t.is_ascii() {
        return None;
    }
    let byte = |i: usize| u8::from_str_radix(&t[i..i + 2], 16).ok();
    Some((byte(0)?, byte(2)?, byte(4)?))
}

fn encode_path(path: &str) -> String {
    let chars: Vec<char> = path.chars().collect();
    let mut out = String::with_capacity(path.len());
    for (i, ch) in chars.iter().copied().enumerate() {
        let escape = ch == '%' || ch.is_control() || ch == '=' ||
            ((i == 0 || i + 1 == chars.len()) && ch.is_whitespace());
        if escape {
            let mut utf8 = [0u8; 4];
            for byte in ch.encode_utf8(&mut utf8).as_bytes() {
                use std::fmt::Write as _;
                let _ = write!(out, "%{byte:02X}");
            }
        } else {
            out.push(ch);
        }
    }
    out
}

fn decode_path(encoded: &str) -> Option<PathBuf> {
    let bytes = encoded.as_bytes();
    let mut decoded = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            let hex = std::str::from_utf8(bytes.get(i + 1..i + 3)?).ok()?;
            decoded.push(u8::from_str_radix(hex, 16).ok()?);
            i += 3;
        } else {
            decoded.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(decoded).ok().map(PathBuf::from)
}

fn read_bool(value: &str) -> Option<bool> {
    match value {
        "true" | "1" | "yes" | "on" => Some(true),
        "false" | "0" | "no" | "off" => Some(false),
        _ => None,
    }
}

fn read_pair<T: std::str::FromStr>(value: &str, between: char) -> Option<(T, T)> {
    let (a, b) = value.split_once(between)?;
    Some((a.trim().parse().ok()?, b.trim().parse().ok()?))
}

fn colour_text((r, g, b): &(u8, u8, u8)) -> String {
    format!("{r:02x}{g:02x}{b:02x}")
}

fn parse_float(value: Option<&str>, default: f64) -> f64 {
    value.and_then(|v| v.parse::<f64>().ok()).filter(|v| v.is_finite()).unwrap_or(default)
}

fn tool_name(tool: Tool) -> &'static str {
    match tool {
        Tool::Pen => "pen",
        Tool::Eraser => "eraser",
        Tool::Blend => "blend",
    }
}

fn tool_key(tool: Tool, field: &str) -> String {
    format!("tool.{}.{}", tool_name(tool), field)
}

/// Restore the three tools' settings, using code defaults for absent or invalid entries.
pub fn load_tool_settings() -> [Settings; 3] {
    let mut result = tool::default_settings();
    with_store(|store| {
        for tool in [Tool::Pen, Tool::Eraser, Tool::Blend] {
            let defaults = tool::default_settings()[tool.index()];
            let mut settings = defaults;
            let read = |field: &str| store.get(&tool_key(tool, field));
            settings.scale = parse_float(read("scale"), defaults.scale).clamp(0.0001, 1_000_000.0);
            settings.opacity = parse_float(read("opacity"), defaults.opacity).clamp(tool::MIN_OPACITY, 1.0);

            settings.brush = match read("brush") {
                Some(text) => BrushPreset::from_ron(text).unwrap_or_else(|e| {
                    inku_diag::log::warn(format!("{} brush preset unreadable ({e}); using the defaults", tool_name(tool)));
                    defaults.brush
                }),
                // Saved before presets existed: one key per option.
                None => BrushPreset::from_legacy(defaults.brush, |k| read(&format!("brush.{k}")).map(str::to_owned)),
            };
            result[tool.index()] = settings;
        }
    });
    result
}

/// Persist only tool settings that differ from their defaults.
pub fn save_tool_settings(settings: [Settings; 3]) {
    let defaults = tool::default_settings();
    let changed = with_store(|store| {
        let mut changed = false;
        for tool in [Tool::Pen, Tool::Eraser, Tool::Blend] {
            let value = settings[tool.index()];
            let default = defaults[tool.index()];
            let mut set = |field: &str, value: String, default: String| {
                changed |= store.set(&tool_key(tool, field), (value != default).then_some(value));
            };
            set("scale", value.scale.to_string(), default.scale.to_string());
            set("opacity", value.opacity.to_string(), default.opacity.to_string());
            let brush = (value.brush != default.brush).then(|| value.brush.to_ron());
            changed |= store.set(&tool_key(tool, "brush"), brush);
            // The one-key-per-option form it replaced (read once by `load_tool_settings`).
            for key in BrushPreset::LEGACY_KEYS {
                changed |= store.set(&tool_key(tool, &format!("brush.{key}")), None);
            }
        }
        changed
    });
    if changed {
        schedule_save();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_brush_preset_survives_the_settings_file() {
        let preset = inku_brush::preset::BrushPreset::for_tool(Tool::Blend).with(|p| {
            p.dynamics.pickup.enabled = true;
            p.tip.roundness = 0.25;
        });
        let mut store = Store::load(None, TITLE);
        store.set(&tool_key(Tool::Blend, "brush"), Some(preset.to_ron()));
        let text = store.get("tool.blend.brush").expect("stored, on one line");
        assert_eq!(BrushPreset::from_ron(text).unwrap(), preset);
    }

    #[test]
    fn only_what_differs_is_stored_and_nonsense_is_the_default() {
        init_defaults();
        set_canvas_size((800, 600));
        set_focus_on_hover(true);
        assert_eq!((canvas_size(), focus_on_hover()), ((800, 600), true));
        set_canvas_size(DEFAULT_CANVAS);
        set_focus_on_hover(false);
        assert!(with_store(|s| s.values().is_empty()));
        with_store(|s| s.set("app.canvas_size", Some("0x99999999".into())) && s.set("app.living_backdrop", Some("maybe".into())));
        assert_eq!((canvas_size(), living_backdrop()), (DEFAULT_CANVAS, true));
    }

    #[test]
    fn path_encoding_round_trips_utf8_and_special_paths() {
        let path = "/home/a user/ébauche=100%\n";
        assert_eq!(decode_path(&encode_path(path)).unwrap(), PathBuf::from(path));
    }

    #[test]
    fn window_opens_in_its_ratio_at_a_modest_size() {
        assert_eq!(window_size((4, 3)), (1067, 800));
        assert_eq!(window_size((1, 1)), (800, 800));
        assert_eq!(window_size((3, 4)), (600, 800));
        let (w, h) = window_size((21, 9));
        assert!(w <= 1600 && (w as f64 / h as f64 - 21.0 / 9.0).abs() < 0.01, "{w}x{h}");
    }
}
