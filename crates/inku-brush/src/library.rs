//! The brush library: named presets to choose from in the brush editor.
//!
//!   * Built in (`builtins`): a handful of brushes per tool, made from the engines' features (the
//!     tool's own brush first). They are code, so they improve with the app.
//!   * The user's (`Library`): one RON file per preset in `<data>/brushes/<tool>/` (`<data>` is
//!     `settings::data_dir`, `~/.local/share/inku` on Linux), named after the preset. A file
//!     holds `(name: "...", preset: (...))`, written pretty so it can be read and edited.
//!     Copying a file into the folder is how a brush is shared; a file that does not parse is
//!     skipped (and logged), never fatal. Writes go to a temporary file renamed into place.
//!
//! What the editor shows as the current brush is found by comparing presets (`name_of`): a preset
//! edited after it was chosen is simply no longer any of them.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::dynamics::{Curve, Input, Inputs, Sensor};
use super::mix::MixSpace;
use super::preset::{BrushDirection, BrushPreset, SmudgeKind};
use super::texture::TipShape;
use crate::tool::Tool;

/// A preset with a name.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Named {
    pub name: String,
    pub preset: BrushPreset,
}

fn named(name: &str, preset: BrushPreset) -> Named {
    Named { name: name.to_string(), preset: preset.sanitized() }
}

/// The built-in brushes of `tool`, the tool's own first.
pub fn builtins(tool: Tool) -> Vec<Named> {
    let own = BrushPreset::for_tool(tool);
    let round = |p: &mut BrushPreset| {
        p.tip.roundness = 1.0;
        p.tip.contour_smoothing = true;
    };
    match tool {
        Tool::Pen => vec![
            named("Pen", own),
            named("Round", own.with(round)),
            named("Airbrush", own.with(|p| {
                round(p);
                p.tip.hardness = 0.0;
                p.ink.flow = 0.12;
                p.dynamics.size.enabled = false;
                p.dynamics.flow.enabled = true;
            })),
            named("Pencil", own.with(|p| {
                p.tip.shape = TipShape::Chalk;
                p.tip.grain.strength = 0.55;
                p.tip.grain.scale = 0.75;
                p.dynamics.opacity.enabled = true;
                p.dynamics.opacity.range = Some((0.3, 1.0));
            })),
            named("Chalk", own.with(|p| {
                p.tip.shape = TipShape::Chalk;
                p.tip.direction = BrushDirection::Random;
                p.tip.grain.strength = 0.85;
                p.tip.grain.scale = 2.0;
            })),
            named("Calligraphy", own.with(|p| {
                // A flat nib held at 40 degrees: thick across it, thin along it. (A constant turn:
                // the angle binding with both ends the same.)
                round(p);
                p.tip.aspect = 0.2;
                p.tip.spacing = 0.04;
                p.dynamics.angle.enabled = true;
                p.dynamics.angle.range = Some((40.0 / 360.0, 40.0 / 360.0));
                p.dynamics.size.range = Some((0.4, 1.0));
            })),
            named("Inking", own.with(|p| {
                // Line art: round and hard, smooth curves, a short string to steady the hand.
                round(p);
                p.stroke.curve = true;
                p.stroke.stabilise = 12.0;
                p.dynamics.size.range = Some((0.15, 1.0));
                p.dynamics.size.inputs = Inputs::new(&[Input { sensor: Sensor::Pressure, curve: Curve::Power(0.8) }]);
            })),
            named("Bristles", own.with(|p| {
                p.tip.shape = TipShape::Bristles;
                p.tip.direction = BrushDirection::Follow;
                p.tip.spacing = 0.03;
                p.ink.wet = true;
            })),
            named("Wet round", own.with(|p| {
                round(p);
                p.tip.hardness = 0.6;
                p.ink.wet = true;
            })),
            named("Spatter", own.with(|p| {
                p.tip.shape = TipShape::Spatter;
                p.tip.direction = BrushDirection::Random;
                p.tip.spacing = 0.7;
                p.dynamics.size.enabled = false;
            })),
        ],
        Tool::Eraser => vec![
            named("Eraser", own),
            named("Round", own.with(round)),
            named("Soft", own.with(|p| {
                round(p);
                p.tip.hardness = 0.15;
            })),
            named("Wet", own.with(|p| {
                // A damp cloth: lifts paint, thins it and drags some of it along.
                round(p);
                p.tip.hardness = 0.4;
                p.ink.wet = true;
            })),
            named("Chalk", own.with(|p| {
                p.tip.shape = TipShape::Chalk;
                p.tip.grain.strength = 0.7;
            })),
        ],
        Tool::Blend => vec![
            named("Smear", own),
            named("Finger", own.with(|p| {
                p.wet.pickup = 1.0;
                p.wet.length = 0.15;
                p.tip.hardness = 0.25;
            })),
            named("Palette knife", own.with(|p| {
                p.wet.kind = SmudgeKind::Mix;
                p.tip.roundness = 0.0;
                p.tip.hardness = 0.8;
                p.tip.aspect = 0.35;
                p.tip.direction = BrushDirection::Follow;
            })),
            named("Paint", own.with(|p| {
                p.wet.mix_space = MixSpace::Paint;
                p.wet.length = 0.55;
                p.wet.pickup = 0.6;
            })),
            named("Bristles", own.with(|p| {
                p.tip.shape = TipShape::Bristles;
                p.tip.direction = BrushDirection::Follow;
                p.tip.spacing = 0.03;
            })),
            named("Soften", own.with(|p| {
                p.wet.kind = SmudgeKind::Soften;
                p.wet.blur = 0.12;
            })),
            named("Motion blur", own.with(|p| {
                p.wet.kind = SmudgeKind::Soften;
                p.wet.blur = 0.2;
                p.wet.motion_blur = true;
            })),
        ],
    }
}

/// The name of the first of `lists` holding exactly `preset`, if any.
pub fn name_of<'a>(preset: &BrushPreset, lists: &[&'a [Named]]) -> Option<&'a str> {
    let p = preset.sanitized();
    lists.iter().flat_map(|l| l.iter()).find(|n| n.preset == p).map(|n| n.name.as_str())
}

fn tool_dir(tool: Tool) -> &'static str {
    match tool {
        Tool::Pen => "pen",
        Tool::Eraser => "eraser",
        Tool::Blend => "blend",
    }
}

/// A file name for a preset called `name`: its letters and digits, lower case, words joined by
/// '-' (never empty, never a path).
fn slug(name: &str) -> String {
    let mut s = String::new();
    for c in name.chars().flat_map(char::to_lowercase) {
        if c.is_alphanumeric() {
            s.push(c);
        } else if !s.is_empty() && !s.ends_with('-') {
            s.push('-');
        }
    }
    let s = s.trim_end_matches('-').chars().take(64).collect::<String>();
    if s.is_empty() { "brush".into() } else { s }
}

/// The user's presets of one tool (see the module notes).
pub struct Library {
    dir: PathBuf,
}

impl Library {
    /// The library of `tool` in an app's data folder (inku's: `settings::data_dir`).
    pub fn for_tool(data_dir: &std::path::Path, tool: Tool) -> Library {
        Library::at(data_dir.join("brushes").join(tool_dir(tool)))
    }

    pub fn at(dir: impl Into<PathBuf>) -> Library {
        Library { dir: dir.into() }
    }

    /// Every readable preset, sorted by name, with the file it is in.
    fn entries(&self) -> Vec<(PathBuf, Named)> {
        let Ok(dir) = std::fs::read_dir(&self.dir) else { return Vec::new() };
        let mut v: Vec<(PathBuf, Named)> = dir
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|e| e == "ron"))
            .filter_map(|path| {
                let text = std::fs::read_to_string(&path).ok()?;
                match ron::from_str::<Named>(&text) {
                    Ok(n) if !n.name.trim().is_empty() => Some((path, Named { name: n.name.trim().to_string(), preset: n.preset.sanitized() })),
                    Ok(_) => None,
                    Err(e) => {
                        inku_diag::log::warn(format!("brush preset {} unreadable: {e}", path.display()));
                        None
                    }
                }
            })
            .collect();
        v.sort_by(|a, b| a.1.name.to_lowercase().cmp(&b.1.name.to_lowercase()).then_with(|| a.0.cmp(&b.0)));
        v
    }

    /// The user's presets, sorted by name.
    pub fn list(&self) -> Vec<Named> {
        self.entries().into_iter().map(|(_, n)| n).collect()
    }

    /// Keep `preset` as `name` (replacing a preset of that name).
    pub fn save(&self, name: &str, preset: &BrushPreset) -> std::io::Result<()> {
        let name = name.trim();
        if name.is_empty() {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "a preset needs a name"));
        }
        std::fs::create_dir_all(&self.dir)?;
        let existing = self.entries();
        let path = match existing.iter().find(|(_, n)| n.name == name) {
            Some((path, _)) => path.clone(),
            None => {
                let base = slug(name);
                (1..)
                    .map(|k| self.dir.join(if k == 1 { format!("{base}.ron") } else { format!("{base}-{k}.ron") }))
                    .find(|p| !p.exists())
                    .expect("some name is free")
            }
        };
        let named = Named { name: name.to_string(), preset: preset.sanitized() };
        let text = ron::ser::to_string_pretty(&named, ron::ser::PrettyConfig::default()).map_err(std::io::Error::other)?;
        write_atomically(&path, &text)
    }

    /// Forget the preset called `name` (nothing if there is none).
    pub fn remove(&self, name: &str) -> std::io::Result<()> {
        for (path, n) in self.entries() {
            if n.name == name {
                std::fs::remove_file(path)?;
            }
        }
        Ok(())
    }
}

fn write_atomically(path: &Path, text: &str) -> std::io::Result<()> {
    let temp = path.with_extension("ron.tmp");
    std::fs::write(&temp, text)?;
    std::fs::rename(&temp, path).inspect_err(|_| {
        let _ = std::fs::remove_file(&temp);
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("inku-library-test-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn builtins_are_distinct_and_start_with_the_tools_own() {
        for tool in [Tool::Pen, Tool::Eraser, Tool::Blend] {
            let b = builtins(tool);
            assert_eq!(b[0].preset, BrushPreset::for_tool(tool).sanitized(), "{tool:?}");
            for (i, a) in b.iter().enumerate() {
                for c in &b[i + 1..] {
                    assert_ne!(a.preset, c.preset, "{} and {} are the same brush", a.name, c.name);
                    assert_ne!(a.name, c.name);
                }
                assert_eq!(name_of(&a.preset, &[&b]), Some(a.name.as_str()));
            }
        }
    }

    #[test]
    fn user_presets_are_saved_listed_replaced_and_removed() {
        let dir = temp_dir("roundtrip");
        let lib = Library::at(&dir);
        assert!(lib.list().is_empty(), "no folder yet: no presets");
        let a = BrushPreset::for_tool(Tool::Pen).with(|p| p.tip.hardness = 0.3);
        let b = a.with(|p| p.tip.roundness = 0.5);
        lib.save("  Soft one ", &a).unwrap();
        lib.save("Another/../one", &b).unwrap();
        let names: Vec<String> = lib.list().into_iter().map(|n| n.name).collect();
        assert_eq!(names, ["Another/../one", "Soft one"]);
        assert!(dir.join("another-one.ron").exists(), "the name never becomes a path");
        lib.save("Soft one", &b).unwrap();
        assert_eq!(lib.list().len(), 2, "same name: replaced");
        assert_eq!(lib.list()[1].preset, b);
        lib.remove("Soft one").unwrap();
        assert_eq!(lib.list().len(), 1);
        // A damaged file is skipped, the rest still load.
        std::fs::write(dir.join("broken.ron"), "(name: \"x\", preset: (tip: oops").unwrap();
        assert_eq!(lib.list().len(), 1);
        assert!(lib.save("   ", &a).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn names_that_slug_alike_get_their_own_files() {
        let dir = temp_dir("slugs");
        let lib = Library::at(&dir);
        let p = BrushPreset::default();
        lib.save("Pen!", &p).unwrap();
        lib.save("Pen?", &p.with(|p| p.tip.hardness = 0.5)).unwrap();
        assert_eq!(lib.list().len(), 2);
        assert_eq!(slug("   "), "brush");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
