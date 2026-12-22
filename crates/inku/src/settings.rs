//! Small, versioned user preferences for inku.
//!
//! The config is deliberately a plain UTF-8 key/value file (`$XDG_CONFIG_HOME/inku`, or
//! `~/.config/inku`). Unknown keys are kept when writing it, so adding a setting does not make
//! an older build erase settings it does not understand. Defaults are implicit: only values that
//! differ from the code defaults are stored. Writes are debounced and atomic.
//!
//! Several inkus can be open at once: each reads the file when it starts and keeps its own values
//! from then on. A write changes only the settings changed in this one, on top of the file as it
//! is then, so it never undoes what another one stored.

use inku_brush::preset::BrushPreset;
use inku_brush::tool::{self, Settings, Tool};
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Duration;

struct Store {
    path: Option<PathBuf>,
    values: BTreeMap<String, String>,
    /// The settings changed here since the last write: the only ones a write touches.
    changed: BTreeSet<String>,
}

impl Store {
    fn load() -> Self {
        let path = config_path();
        let contents = path.as_ref().and_then(|p| fs::read_to_string(p).ok());
        let values: BTreeMap<String, String> = contents.as_deref().map(parse_file).unwrap_or_default();
        Store { path, values, changed: BTreeSet::new() }
    }

    fn get(&self, key: &str) -> Option<&str> {
        self.values.get(key).map(String::as_str)
    }

    /// Add/change a value, or remove it when `None`. Returns true only for a real change.
    fn set(&mut self, key: String, value: Option<String>) -> bool {
        if self.values.get(&key) == value.as_ref() {
            return false;
        }
        match value {
            Some(value) => self.values.insert(key.clone(), value),
            None => self.values.remove(&key),
        };
        self.changed.insert(key);
        true
    }

    /// The settings to store: those in the file now, with the ones changed here put in.
    fn merged(&self, on_disk: &str) -> BTreeMap<String, String> {
        let mut merged = parse_file(on_disk);
        for key in &self.changed {
            match self.values.get(key) {
                Some(value) => merged.insert(key.clone(), value.clone()),
                None => merged.remove(key),
            };
        }
        merged
    }

    fn serialize(values: &BTreeMap<String, String>) -> String {
        let mut out = String::from("# inku user settings; defaults are not stored\nformat_version = 1\n");
        for (key, value) in values {
            // Values are deliberately restricted to single-line scalars by this module.
            out.push_str(key);
            out.push_str(" = ");
            out.push_str(value);
            out.push('\n');
        }
        out
    }

    fn save_now(&mut self) {
        if self.changed.is_empty() {
            return;
        }
        let Some(path) = self.path.as_ref() else { return };
        let on_disk = match fs::read_to_string(path) {
            Ok(text) => Some(text),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
            Err(error) => {
                inku_diag::log::warn(format!("could not read the settings before saving them: {error}"));
                return;
            }
        };
        let merged = self.merged(on_disk.as_deref().unwrap_or_default());
        // If every preference has returned to its code default, there is nothing to store.
        // Avoid creating a header-only file on a first run, and remove an old file when its
        // last non-default setting is reset.
        if merged.is_empty() {
            match fs::remove_file(path) {
                Ok(()) => {}
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => {
                    inku_diag::log::warn(format!("could not clear default settings: {error}"));
                    return;
                }
            }
            self.changed.clear();
            return;
        }
        let contents = Self::serialize(&merged);
        if on_disk.as_deref() == Some(contents.as_str()) {
            self.changed.clear();
            return;
        }
        let Some(parent) = path.parent() else { return };
        if let Err(error) = fs::create_dir_all(parent) {
            inku_diag::log::warn(format!("could not create the settings folder: {error}"));
            return;
        }
        let file_name = path.file_name().unwrap_or_else(|| std::ffi::OsStr::new("inku")).to_string_lossy();
        let temp = parent.join(format!(".{file_name}.tmp-{}", std::process::id()));
        let result = (|| -> std::io::Result<()> {
            let mut file = OpenOptions::new().create(true).truncate(true).write(true).open(&temp)?;
            file.write_all(contents.as_bytes())?;
            file.sync_all()?;
            fs::rename(&temp, path)?;
            Ok(())
        })();
        match result {
            Ok(()) => self.changed.clear(),
            Err(error) => {
                let _ = fs::remove_file(&temp);
                inku_diag::log::warn(format!("could not save settings: {error}"));
            }
        }
    }
}

thread_local! {
    static STORE: RefCell<Option<Store>> = const { RefCell::new(None) };
    static SAVE_GENERATION: Cell<u64> = const { Cell::new(0) };
}

/// Where the app keeps what the user made besides drawings (the brush library):
/// `$XDG_DATA_HOME/inku`, else `~/.local/share/inku` (`%APPDATA%\inku` on Windows).
pub(crate) fn data_dir() -> Option<PathBuf> {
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

fn parse_file(contents: &str) -> BTreeMap<String, String> {
    let mut values = BTreeMap::new();
    for line in contents.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((key, value)) = line.split_once('=') else { continue };
        let key = key.trim();
        let value = value.trim();
        if !key.is_empty() && !value.is_empty() && key != "format_version" {
            values.insert(key.to_string(), value.to_string());
        }
    }
    values
}

fn with_store<R>(f: impl FnOnce(&mut Store) -> R) -> R {
    STORE.with(|slot| {
        let mut slot = slot.borrow_mut();
        f(slot.get_or_insert_with(Store::load))
    })
}

fn schedule_save() {
    let generation = SAVE_GENERATION.with(|g| {
        let next = g.get().wrapping_add(1);
        g.set(next);
        next
    });
    gtk4::glib::timeout_add_local_once(Duration::from_millis(350), move || {
        if SAVE_GENERATION.with(|g| g.get() == generation) {
            flush();
        }
    });
}

fn set_value(key: String, value: Option<String>) {
    let changed = with_store(|store| store.set(key, value));
    if changed {
        schedule_save();
    }
}

/// Load the user's settings once, without creating a file when the app is first opened.
pub fn init() {
    STORE.with(|slot| *slot.borrow_mut() = Some(Store::load()));
    SAVE_GENERATION.with(|g| g.set(g.get().wrapping_add(1)));
}

/// Use the code defaults for everything, kept in memory only: nothing is read from or ever
/// written to the user's file. For the benchmark, so the user's settings neither bias it nor
/// get changed by it.
pub fn init_defaults() {
    STORE.with(|slot| *slot.borrow_mut() = Some(Store { path: None, values: BTreeMap::new(), changed: BTreeSet::new() }));
    SAVE_GENERATION.with(|g| g.set(g.get().wrapping_add(1)));
}

/// Flush a pending write (also called when the main window closes).
pub fn flush() {
    with_store(Store::save_now);
}

pub fn performance_in_title() -> bool {
    with_store(|s| parse_bool(s.get("app.performance_in_title"), true))
}

pub fn set_performance_in_title(enabled: bool) {
    set_value("app.performance_in_title".into(), (!enabled).then(|| "false".to_string()));
}

/// The performance overlay (frame graph, percentiles, GPU/mip/upload rates). Off by default.
pub fn performance_overlay() -> bool {
    with_store(|s| parse_bool(s.get("app.performance_overlay"), false))
}

pub fn set_performance_overlay(enabled: bool) {
    set_value("app.performance_overlay".into(), enabled.then(|| "true".to_string()));
}

/// Hovering the pen or mouse over the window asks the desktop to give it the keyboard focus,
/// so shortcuts work at once when coming back from another app. On by default.
pub fn focus_on_hover() -> bool {
    with_store(|s| parse_bool(s.get("app.focus_on_hover"), false))
}

pub fn set_focus_on_hover(enabled: bool) {
    set_value("app.focus_on_hover".into(), Some(enabled.to_string()));
}

/// The diagnostic log (see log.rs): errors, warnings and performance trouble written to one
/// small file in the cache folder. Off by default.
pub fn diagnostic_log() -> bool {
    with_store(|s| parse_bool(s.get("app.diagnostic_log"), false))
}

pub fn set_diagnostic_log(enabled: bool) {
    set_value("app.diagnostic_log".into(), enabled.then(|| "true".to_string()));
}

/// The living background behind the canvas (see backdrop.rs). On by default.
pub fn living_backdrop() -> bool {
    with_store(|s| parse_bool(s.get("app.living_backdrop"), true))
}

pub fn set_living_backdrop(enabled: bool) {
    set_value("app.living_backdrop".into(), (!enabled).then(|| "false".to_string()));
}

/// The living background goes on moving while another window has the focus. Off by default (it
/// costs some GPU and CPU time all the while).
pub fn animate_unfocused() -> bool {
    with_store(|s| parse_bool(s.get("app.animate_unfocused"), false))
}

pub fn set_animate_unfocused(enabled: bool) {
    set_value("app.animate_unfocused".into(), enabled.then(|| "true".to_string()));
}

/// The living background moves to what the computer plays (see backdrop/sound.rs). Off by default.
pub fn react_to_sound() -> bool {
    with_store(|s| parse_bool(s.get("app.react_to_sound"), false))
}

pub fn set_react_to_sound(enabled: bool) {
    set_value("app.react_to_sound".into(), enabled.then(|| "true".to_string()));
}

/// The audio output it listens to, by its PipeWire name; None = the one the desktop plays on.
pub fn sound_source() -> Option<String> {
    with_store(|s| s.get("app.sound_source").map(str::to_string))
}

pub fn set_sound_source(output: Option<&str>) {
    set_value("app.sound_source".into(), output.filter(|o| !o.is_empty() && !o.contains(['\n', '\r'])).map(str::to_string));
}

/// How strongly the background moves to the sound: 0 = not at all, 1 = as designed, 2 = twice that.
pub fn sound_strength() -> f32 {
    with_store(|s| s.get("app.sound_strength").and_then(|v| v.parse::<f32>().ok()).filter(|v| v.is_finite()).map_or(1.0, |v| v.clamp(0.0, 2.0)))
}

pub fn set_sound_strength(strength: f32) {
    set_value("app.sound_strength".into(), ((strength - 1.0).abs() > 1e-3).then(|| format!("{strength:.2}")));
}

/// How far the sound may take the background's colours from the drawing's own: 0 = not at all .. 1 = anywhere.
pub fn sound_colours() -> f32 {
    with_store(|s| s.get("app.sound_colours").and_then(|v| v.parse::<f32>().ok()).filter(|v| v.is_finite()).map_or(SOUND_COLOURS, |v| v.clamp(0.0, 1.0)))
}

pub fn set_sound_colours(freedom: f32) {
    set_value("app.sound_colours".into(), ((freedom - SOUND_COLOURS).abs() > 1e-3).then(|| format!("{freedom:.2}")));
}

const SOUND_COLOURS: f32 = 0.2;

pub fn show_version_in_title() -> bool {
    with_store(|s| parse_bool(s.get("app.show_version_in_title"), false))
}

pub fn set_show_version_in_title(enabled: bool) {
    set_value("app.show_version_in_title".into(), enabled.then(|| "true".to_string()));
}

pub fn last_save_folder() -> Option<PathBuf> {
    with_store(|s| s.get("app.last_save_folder").and_then(decode_path))
}

pub fn set_last_save_folder(path: Option<&Path>) {
    set_value(
        "app.last_save_folder".into(),
        path.map(|p| encode_path(&p.to_string_lossy())),
    );
}

/// The shapes (width:height) the window may open in (see `window_size`).
pub const WINDOW_RATIOS: [(u32, u32); 8] = [(4, 3), (3, 2), (16, 10), (16, 9), (21, 9), (5, 4), (1, 1), (3, 4)];
pub const DEFAULT_WINDOW_RATIO: (u32, u32) = (4, 3);

/// The shape of the window at launch (one of `WINDOW_RATIOS`). 4:3 by default.
pub fn window_ratio() -> (u32, u32) {
    with_store(|s| {
        s.get("app.window_ratio")
            .and_then(|v| {
                let (a, b) = v.split_once(':')?;
                Some((a.trim().parse().ok()?, b.trim().parse().ok()?))
            })
            .filter(|r| WINDOW_RATIOS.contains(r))
            .unwrap_or(DEFAULT_WINDOW_RATIO)
    })
}

pub fn set_window_ratio(ratio: (u32, u32)) {
    set_value("app.window_ratio".into(), (ratio != DEFAULT_WINDOW_RATIO).then(|| format!("{}:{}", ratio.0, ratio.1)));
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

pub fn canvas_size() -> (i32, i32) {
    let max = inku_file::MAX_DIM as i32;
    with_store(|s| {
        s.get("app.canvas_size")
            .and_then(|v| {
                let (w, h) = v.split_once('x')?;
                Some((w.trim().parse::<i32>().ok()?, h.trim().parse::<i32>().ok()?))
            })
            .filter(|&(w, h)| (1..=max).contains(&w) && (1..=max).contains(&h))
            .unwrap_or(DEFAULT_CANVAS)
    })
}

pub fn set_canvas_size(size: (i32, i32)) {
    set_value("app.canvas_size".into(), (size != DEFAULT_CANVAS).then(|| format!("{}x{}", size.0, size.1)));
}

/// The colour of the paper layer a new drawing starts with. White by default.
pub const DEFAULT_PAPER: (u8, u8, u8) = (255, 255, 255);

pub fn paper_colour() -> (u8, u8, u8) {
    with_store(|s| s.get("app.paper_colour").and_then(parse_hex_colour).unwrap_or(DEFAULT_PAPER))
}

pub fn set_paper_colour(c: (u8, u8, u8)) {
    set_value("app.paper_colour".into(), (c != DEFAULT_PAPER).then(|| format!("{:02x}{:02x}{:02x}", c.0, c.1, c.2)));
}

/// The colour wheel's recent colours, newest first (at most `RECENT_COLOURS`).
pub const RECENT_COLOURS: usize = 10;

pub fn recent_colours() -> Vec<(u8, u8, u8)> {
    with_store(|s| {
        s.get("app.recent_colours")
            .map(|v| v.split(',').filter_map(parse_hex_colour).take(RECENT_COLOURS).collect())
            .unwrap_or_default()
    })
}

pub fn set_recent_colours(colours: &[(u8, u8, u8)]) {
    let text: Vec<String> = colours.iter().take(RECENT_COLOURS).map(|(r, g, b)| format!("{r:02x}{g:02x}{b:02x}")).collect();
    set_value("app.recent_colours".into(), (!text.is_empty()).then(|| text.join(",")));
}

fn parse_hex_colour(text: &str) -> Option<(u8, u8, u8)> {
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

fn parse_bool(value: Option<&str>, default: bool) -> bool {
    match value {
        Some("true" | "1" | "yes" | "on") => true,
        Some("false" | "0" | "no" | "off") => false,
        _ => default,
    }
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
                changed |= store.set(tool_key(tool, field), (value != default).then_some(value));
            };
            set("scale", value.scale.to_string(), default.scale.to_string());
            set("opacity", value.opacity.to_string(), default.opacity.to_string());
            let brush = (value.brush != default.brush).then(|| value.brush.to_ron());
            changed |= store.set(tool_key(tool, "brush"), brush);
            // The one-key-per-option form it replaced (read once by `load_tool_settings`).
            for key in BrushPreset::LEGACY_KEYS {
                changed |= store.set(tool_key(tool, &format!("brush.{key}")), None);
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
    fn config_parser_keeps_unknown_keys_and_ignores_comments() {
        let parsed = parse_file("# comment\nformat_version = 1\nfuture.setting = 12\ninvalid\n");
        assert_eq!(parsed.get("future.setting").map(String::as_str), Some("12"));
        assert_eq!(parsed.get("format_version"), None);
    }

    #[test]
    fn a_brush_preset_survives_the_settings_file() {
        let preset = inku_brush::preset::BrushPreset::for_tool(Tool::Blend).with(|p| {
            p.dynamics.pickup.enabled = true;
            p.tip.roundness = 0.25;
        });
        let mut store = Store { path: None, values: BTreeMap::new(), changed: BTreeSet::new() };
        store.set(tool_key(Tool::Blend, "brush"), Some(preset.to_ron()));
        let parsed = parse_file(&Store::serialize(&store.values));
        let text = parsed.get("tool.blend.brush").expect("stored");
        assert_eq!(BrushPreset::from_ron(text).unwrap(), preset);
    }

    #[test]
    fn a_write_keeps_what_another_inku_stored() {
        let started_with = "a = 1\nb = 1\nc = 1\n";
        let mut store = Store { path: None, values: parse_file(started_with), changed: BTreeSet::new() };
        assert!(store.set("a".into(), Some("2".into())));
        assert!(store.set("c".into(), None));
        assert!(!store.set("b".into(), Some("1".into())));
        // Meanwhile another one changed b and added d.
        let merged = store.merged("a = 1\nb = 5\nc = 1\nd = 7\n");
        assert_eq!(merged, parse_file("a = 2\nb = 5\nd = 7\n"));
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
