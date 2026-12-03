//! Small, versioned user preferences for inku.
//!
//! The config is deliberately a plain UTF-8 key/value file (`$XDG_CONFIG_HOME/inku`, or
//! `~/.config/inku`). Unknown keys are kept when writing it, so adding a setting does not make
//! an older build erase settings it does not understand. Defaults are implicit: only values that
//! differ from the code defaults are stored. Writes are debounced and atomic.

use crate::effects::{EffectKind, Kind, Params, Value};
use crate::blend::{BlendMode, MixSpace};
use crate::tool::{self, BrushDirection, Settings, SmudgeKind, Tool};
use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Duration;

struct Store {
    path: Option<PathBuf>,
    values: BTreeMap<String, String>,
    last_written: Option<String>,
    /// A write is scheduled only after a value actually changed.
    dirty: bool,
}

impl Store {
    fn load() -> Self {
        let path = config_path();
        let contents = path.as_ref().and_then(|p| fs::read_to_string(p).ok());
        let values = contents.as_deref().map(parse_file).unwrap_or_default();
        Store { path, values, last_written: contents, dirty: false }
    }

    fn get(&self, key: &str) -> Option<&str> {
        self.values.get(key).map(String::as_str)
    }

    /// Add/change a value, or remove it when `None`. Returns true only for a real change.
    fn set(&mut self, key: String, value: Option<String>) -> bool {
        let changed = match value {
            Some(value) => {
                if self.values.get(&key) == Some(&value) {
                    false
                } else {
                    self.values.insert(key, value);
                    true
                }
            }
            None => self.values.remove(&key).is_some(),
        };
        self.dirty |= changed;
        changed
    }

    fn serialize(&self) -> String {
        let mut out = String::from("# inku user settings; defaults are not stored\nformat_version = 1\n");
        for (key, value) in &self.values {
            // Values are deliberately restricted to single-line scalars by this module.
            out.push_str(key);
            out.push_str(" = ");
            out.push_str(value);
            out.push('\n');
        }
        out
    }

    fn save_now(&mut self) {
        if !self.dirty {
            return;
        }
        let Some(path) = self.path.as_ref() else { return };
        // If every preference has returned to its code default, there is nothing to store.
        // Avoid creating a header-only file on a first run, and remove an old file when its
        // last non-default setting is reset.
        if self.values.is_empty() {
            match fs::remove_file(path) {
                Ok(()) => self.last_written = None,
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => {
                    crate::log::warn(format!("could not clear default settings: {error}"));
                    return;
                }
            }
            self.dirty = false;
            return;
        }
        let contents = self.serialize();
        if self.last_written.as_deref() == Some(contents.as_str()) {
            self.dirty = false;
            return;
        }
        let Some(parent) = path.parent() else { return };
        if let Err(error) = fs::create_dir_all(parent) {
            crate::log::warn(format!("could not create the settings folder: {error}"));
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
            Ok(()) => {
                self.last_written = Some(contents);
                self.dirty = false;
            }
            Err(error) => {
                let _ = fs::remove_file(&temp);
                crate::log::warn(format!("could not save settings: {error}"));
            }
        }
    }
}

thread_local! {
    static STORE: RefCell<Option<Store>> = const { RefCell::new(None) };
    static SAVE_GENERATION: Cell<u64> = const { Cell::new(0) };
}

fn config_path() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("XDG_CONFIG_HOME").filter(|p| !p.is_empty()) {
        return Some(PathBuf::from(path).join("inku"));
    }
    #[cfg(target_os = "windows")]
    if let Some(path) = std::env::var_os("APPDATA").filter(|p| !p.is_empty()) {
        return Some(PathBuf::from(path).join("inku"));
    }
    std::env::var_os("HOME")
        .filter(|p| !p.is_empty())
        .map(|home| PathBuf::from(home).join(".config").join("inku"))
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

fn parse_pair(value: &str) -> Option<(f64, f64)> {
    let (a, b) = value.split_once(',')?;
    match (a.trim().parse::<f64>(), b.trim().parse::<f64>()) {
        (Ok(a), Ok(b)) if a.is_finite() && b.is_finite() => Some((a, b)),
        _ => None,
    }
}

fn pair(value: Option<&str>, default: (f64, f64)) -> (f64, f64) {
    value.and_then(parse_pair).unwrap_or(default)
}

fn fmt_pair(pair: (f64, f64)) -> String {
    format!("{},{}", pair.0, pair.1)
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

            let mut brush = defaults.brush;
            brush.roundness = parse_float(read("brush.roundness"), brush.roundness).clamp(0.0, 1.0);
            brush.hardness = parse_float(read("brush.hardness"), brush.hardness).clamp(0.0, 1.0);
            brush.contour_smoothing = parse_bool(read("brush.contour_smoothing"), brush.contour_smoothing);
            brush.texture = parse_float(read("brush.texture"), brush.texture).clamp(0.0, 1.0);
            brush.size_pressure = parse_bool(read("brush.size_pressure"), brush.size_pressure);
            brush.size_range = match read("brush.size_range") {
                Some("none") | None => None,
                Some(value) => parse_pair(value),
            };
            if let Some((lo, hi)) = brush.size_range {
                let lo = lo.clamp(0.0, 1.0);
                brush.size_range = Some((lo, hi.clamp(lo, 1.0)));
            }
            brush.opacity_pressure = parse_bool(read("brush.opacity_pressure"), brush.opacity_pressure);
            let (lo, hi) = pair(read("brush.opacity_range"), brush.opacity_range);
            let lo = lo.clamp(0.0, 1.0);
            brush.opacity_range = (lo, hi.clamp(lo, 1.0));
            brush.direct = parse_bool(read("brush.direct"), brush.direct);
            brush.direction = match read("brush.direction") {
                Some("random") => BrushDirection::Random,
                Some("follow") => BrushDirection::Follow,
                Some("fixed") | None => defaults.brush.direction,
                _ => defaults.brush.direction,
            };
            brush.mode = read("brush.mode").and_then(BlendMode::from_key).unwrap_or(defaults.brush.mode);
            brush.flow = parse_float(read("brush.flow"), brush.flow).clamp(0.01, 1.0);
            brush.spacing = parse_float(read("brush.spacing"), brush.spacing).clamp(tool::MIN_SPACING, tool::MAX_SPACING);
            brush.smudge = read("brush.smudge").and_then(SmudgeKind::from_key).unwrap_or(defaults.brush.smudge);
            brush.length = parse_float(read("brush.length"), brush.length).clamp(0.0, 1.0);
            brush.pickup = parse_float(read("brush.pickup"), brush.pickup).clamp(0.0, 1.0);
            brush.mix_space = read("brush.mix_space").and_then(MixSpace::from_key).unwrap_or(defaults.brush.mix_space);
            brush.colour = parse_float(read("brush.colour"), brush.colour).clamp(0.0, 1.0);
            settings.brush = brush;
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
            let b = value.brush;
            let d = default.brush;
            set("brush.roundness", b.roundness.to_string(), d.roundness.to_string());
            set("brush.hardness", b.hardness.to_string(), d.hardness.to_string());
            set("brush.contour_smoothing", b.contour_smoothing.to_string(), d.contour_smoothing.to_string());
            set("brush.texture", b.texture.to_string(), d.texture.to_string());
            set("brush.size_pressure", b.size_pressure.to_string(), d.size_pressure.to_string());
            set(
                "brush.size_range",
                b.size_range.map(fmt_pair).unwrap_or_else(|| "none".into()),
                d.size_range.map(fmt_pair).unwrap_or_else(|| "none".into()),
            );
            set("brush.opacity_pressure", b.opacity_pressure.to_string(), d.opacity_pressure.to_string());
            set("brush.opacity_range", fmt_pair(b.opacity_range), fmt_pair(d.opacity_range));
            set("brush.direct", b.direct.to_string(), d.direct.to_string());
            let direction = |v| match v {
                BrushDirection::Fixed => "fixed",
                BrushDirection::Random => "random",
                BrushDirection::Follow => "follow",
            };
            set("brush.direction", direction(b.direction).into(), direction(d.direction).into());
            set("brush.mode", b.mode.key().into(), d.mode.key().into());
            set("brush.flow", b.flow.to_string(), d.flow.to_string());
            set("brush.spacing", b.spacing.to_string(), d.spacing.to_string());
            set("brush.smudge", b.smudge.key().into(), d.smudge.key().into());
            set("brush.length", b.length.to_string(), d.length.to_string());
            set("brush.pickup", b.pickup.to_string(), d.pickup.to_string());
            set("brush.mix_space", b.mix_space.key().into(), d.mix_space.key().into());
            set("brush.colour", b.colour.to_string(), d.colour.to_string());
        }
        changed
    });
    if changed {
        schedule_save();
    }
}

fn effect_key(kind: EffectKind) -> &'static str {
    match kind {
        EffectKind::Blur => "blur",
        EffectKind::Sharpen => "sharpen",
        EffectKind::Pixelate => "pixelate",
        EffectKind::Noise => "noise",
        EffectKind::HueSat => "hue_sat",
        EffectKind::Brightness => "brightness",
        EffectKind::Invert => "invert",
        EffectKind::Threshold => "threshold",
        EffectKind::Posterise => "posterise",
        EffectKind::GradientMap => "gradient_map",
        EffectKind::Palette => "palette",
        EffectKind::Dither => "dither",
        EffectKind::LineArt => "line_art",
        EffectKind::NormalMap => "normal_map",
        EffectKind::Emboss => "emboss",
        EffectKind::Glow => "glow",
        EffectKind::Vignette => "vignette",
        EffectKind::Erosion => "erosion",
        EffectKind::PixelSort => "pixel_sort",
        EffectKind::Gravity => "gravity",
        EffectKind::RgbShift => "rgb_shift",
        EffectKind::Glitch => "glitch",
        EffectKind::Distort => "distort",
    }
}

fn effect_value(kind: Kind, value: &str) -> Option<Value> {
    match kind {
        Kind::Slider { min, max, .. } => {
            let n = value.parse::<f64>().ok()?.clamp(min, max);
            n.is_finite().then_some(Value::Num(n))
        }
        Kind::Angle { .. } => {
            let n = value.parse::<f64>().ok()?;
            n.is_finite().then_some(Value::Num(n.rem_euclid(360.0)))
        }
        Kind::Choice { options, .. } => {
            let n = value.parse::<usize>().ok()?;
            (n < options.len()).then_some(Value::Index(n))
        }
        Kind::Toggle { .. } => match value {
            "true" => Some(Value::Flag(true)),
            "false" => Some(Value::Flag(false)),
            _ => None,
        },
        Kind::Colour { .. } => {
            let (r, rest) = value.split_once(',')?;
            let (g, b) = rest.split_once(',')?;
            Some(Value::Colour([r.parse().ok()?, g.parse().ok()?, b.parse().ok()?]))
        }
    }
}

fn format_effect_value(value: Value) -> String {
    match value {
        Value::Num(v) => v.to_string(),
        Value::Index(v) => v.to_string(),
        Value::Flag(v) => v.to_string(),
        Value::Colour([r, g, b]) => format!("{r},{g},{b}"),
    }
}

/// Get the last applied parameters for an effect. Missing values use that effect's defaults.
pub fn effect_params(kind: EffectKind) -> Option<Params> {
    with_store(|store| {
        let defs = kind.params();
        let mut params = Params::defaults(defs);
        let mut found = false;
        for def in defs {
            let key = format!("effect.{}.{}", effect_key(kind), def.key);
            if let Some(raw) = store.get(&key) {
                if let Some(value) = effect_value(def.kind, raw) {
                    params.set(def.key, value);
                    found = true;
                }
            }
        }
        found.then_some(params)
    })
}

/// Keep only non-default values for the last applied effect settings.
pub fn save_effect_params(kind: EffectKind, params: &Params) {
    let changed = with_store(|store| {
        let mut changed = false;
        for def in kind.params() {
            let value = params.get(def.key).unwrap_or_else(|| def.default_value());
            let default = def.default_value();
            let key = format!("effect.{}.{}", effect_key(kind), def.key);
            changed |= store.set(
                key,
                (value != default).then(|| format_effect_value(value)),
            );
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
    fn path_encoding_round_trips_utf8_and_special_paths() {
        let path = "/home/a user/ébauche=100%\n";
        assert_eq!(decode_path(&encode_path(path)).unwrap(), PathBuf::from(path));
    }
}
