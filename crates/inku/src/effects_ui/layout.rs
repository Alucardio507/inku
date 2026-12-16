//! Where the settings sit in the bar: the spots they keep, the cell width and the rows the
//! window's width allows.

use super::*;

/// How many spots the settings that hang on the choice `key` share: the most of them any one
/// option shows.
pub(super) fn group_spots<'a>(defs: impl Iterator<Item = &'a ParamDef> + Clone, key: &str) -> usize {
    let options = match defs.clone().find(|d| d.key == key).map(|d| d.kind) {
        Some(Kind::Choice { options, .. }) => options.len(),
        _ => 0,
    };
    (0..options)
        .map(|v| defs.clone().filter(|d| matches!(d.when, Some((k, a)) if k == key && a.contains(&v))).count())
        .max()
        .unwrap_or(0)
}

/// The most settings that can show at once, over every way of picking the choices (= the number
/// of spots of the bar).
pub(super) fn most_visible(defs: &[ParamDef]) -> usize {
    let always = defs.iter().filter(|d| d.when.is_none()).count();
    let mut keys: Vec<&str> = defs.iter().filter_map(|d| d.when.map(|w| w.0)).collect();
    keys.sort_unstable();
    keys.dedup();
    always + keys.into_iter().map(|k| group_spots(defs.iter(), k)).sum::<usize>()
}

/// The width of a cell and how many sit across, for a window this wide and an effect whose
/// settings are at most `most` at a time. Cells keep their width while there is room; in a narrower
/// window they shrink a little first and only then do settings go onto another row (so the bar
/// stays as flat as it can). It depends on the window alone, never on the values.
pub(super) fn geometry(window_w: i32, most: usize) -> (i32, usize) {
    let gap = COL_GAP as i32;
    let avail = window_w - 2 * SIDE - BODY_PAD + gap;
    let most = most.max(1);
    for rows in 1..=most {
        let across = most.div_ceil(rows);
        let w = avail / across as i32 - gap;
        if w >= MIN_CELL {
            return (w.min(CELL_W), across);
        }
    }
    (MIN_CELL, 1)
}

/// Gives every cell (and every empty spot) this width.
pub(super) fn set_cell_width(fields: &[Field], spots: &[gtk::Box], w: i32) {
    for f in fields {
        f.row.set_size_request(w, -1);
    }
    for b in spots {
        b.set_size_request(w, b.height_request());
    }
}

/// Whether a setting shows: one that belongs to one choice only shows while it is picked.
pub(super) fn is_shown(fields: &[Field], f: &Field) -> bool {
    let Some((key, allowed)) = f.def.when else { return true };
    let chosen = fields
        .iter()
        .find(|g| g.def.key == key)
        .and_then(|g| match &g.input {
            Input::Choice(d) => Some(d.selected() as usize),
            _ => None,
        })
        .unwrap_or(0);
    allowed.contains(&chosen)
}

/// Moves a cell to a spot of the grid (without taking it out of it).
pub(super) fn place(grid: &gtk::Grid, cell: &gtk::Box, col: i32, row: i32) {
    if let Some(child) = grid
        .layout_manager()
        .and_then(|m| m.downcast::<gtk::GridLayout>().ok())
        .and_then(|m| m.layout_child(cell).downcast::<gtk::GridLayoutChild>().ok())
    {
        child.set_column(col);
        child.set_row(row);
    }
}

/// Shows the settings that apply, each in its spot. The spots never move: a setting shown for every
/// choice has its own, and the settings that hang on a choice share a run of spots (as many as its
/// busiest option needs, kept where the first of them is listed), filled from the left. An empty
/// spot keeps its room (`spots` holds one blank cell per spot), so changing a choice changes only
/// what is inside that run. Spots go onto extra rows (spread evenly) only when there are more than
/// fit across (`max_per_line`).
pub(super) fn layout(fields: &[Field], spots: &[gtk::Box], grid: &gtk::Grid, max_per_line: usize) {
    let count = spots.len().max(1);
    let rows = count.div_ceil(max_per_line.max(1));
    let per_line = count.div_ceil(rows);
    let at = |i: usize| ((i % per_line) as i32, (i / per_line) as i32);
    for (i, b) in spots.iter().enumerate() {
        let (c, r) = at(i);
        place(grid, b, c, r);
    }
    let mut next = 0;
    // Per choice: where its run starts, and how much of it is used.
    let mut runs: Vec<(&str, usize, usize)> = Vec::new();
    for f in fields {
        let spot = match f.def.when {
            None => {
                next += 1;
                Some(next - 1)
            }
            Some((key, _)) => {
                let i = match runs.iter().position(|r| r.0 == key) {
                    Some(i) => i,
                    None => {
                        runs.push((key, next, 0));
                        next += group_spots(fields.iter().map(|f| f.def), key);
                        runs.len() - 1
                    }
                };
                is_shown(fields, f).then(|| {
                    runs[i].2 += 1;
                    runs[i].1 + runs[i].2 - 1
                })
            }
        };
        f.row.set_visible(spot.is_some());
        if let Some(spot) = spot {
            let (c, r) = at(spot);
            place(grid, &f.row, c, r);
        }
    }
}
