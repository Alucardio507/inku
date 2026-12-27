//! Short ways to write an effect's settings (`slider`, `choice`, `toggle`, `colour`, `angle`)
//! and to show one only for some choices (`shown_for`).

use super::*;

pub const fn slider(
    key: &'static str,
    label: &'static str,
    min: f64,
    max: f64,
    step: f64,
    default: f64,
    unit: &'static str,
) -> ParamDef {
    ParamDef { key, label, kind: Kind::Slider { min, max, step, default, unit, canvas_max: None }, when: None }
}

/// How far an effect's centre may be put, in % of the canvas: a whole canvas past each edge.
pub const CENTRE_REACH: (f64, f64) = (-100.0, 200.0);

/// Where something of an effect lies across or down the canvas ("cx" / "cy": its centre, which has
/// a handle on the canvas).
pub const fn place(key: &'static str, label: &'static str) -> ParamDef {
    slider(key, label, CENTRE_REACH.0, CENTRE_REACH.1, 0.1, 50.0, "%")
}

/// A slider whose top is a share of the canvas's shorter side.
pub const fn slider_c(
    key: &'static str,
    label: &'static str,
    min: f64,
    max: f64,
    step: f64,
    default: f64,
    unit: &'static str,
    share: f64,
) -> ParamDef {
    ParamDef { key, label, kind: Kind::Slider { min, max, step, default, unit, canvas_max: Some(share) }, when: None }
}

pub const fn choice(
    key: &'static str,
    label: &'static str,
    options: &'static [&'static str],
    default: usize,
) -> ParamDef {
    ParamDef { key, label, kind: Kind::Choice { options, default }, when: None }
}

pub const fn toggle(key: &'static str, label: &'static str, default: bool) -> ParamDef {
    ParamDef { key, label, kind: Kind::Toggle { default }, when: None }
}

pub const fn colour(key: &'static str, label: &'static str, default: [u8; 3]) -> ParamDef {
    ParamDef { key, label, kind: Kind::Colour { default }, when: None }
}

pub const fn angle(key: &'static str, label: &'static str, default: f64) -> ParamDef {
    ParamDef { key, label, kind: Kind::Angle { default }, when: None }
}

/// The same setting, shown only while the choice `key` is one of `entries`.
pub const fn shown_for(def: ParamDef, key: &'static str, entries: &'static [usize]) -> ParamDef {
    ParamDef { key: def.key, label: def.label, kind: def.kind, when: Some((key, entries)) }
}
