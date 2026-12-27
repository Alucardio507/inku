//! Where the settings sit: which show, in how many rows, and how wide their cells are.

use super::*;

/// How many settings that hang on the choice `key` can show at once: the most any one option has.
fn most_of_choice(defs: &[ParamDef], key: &str) -> usize {
    let options = match defs.iter().find(|d| d.key == key).map(|d| d.kind) {
        Some(Kind::Choice { options, .. }) => options.len(),
        _ => 0,
    };
    let shows = |d: &&ParamDef, v: usize| matches!(d.when, Some((k, a)) if k == key && a.contains(&v));
    (0..options).map(|v| defs.iter().filter(|d| shows(d, v)).count()).max().unwrap_or(0)
}

/// The most settings that can show at once, over every way of picking the choices.
fn most_visible(defs: &[ParamDef]) -> usize {
    let always = defs.iter().filter(|d| d.when.is_none()).count();
    let mut keys: Vec<&str> = defs.iter().filter_map(|d| d.when.map(|w| w.0)).collect();
    keys.sort_unstable();
    keys.dedup();
    always + keys.into_iter().map(|k| most_of_choice(defs, k)).sum::<usize>()
}

/// How many rows and columns are seen at once in `room` pixels, and a cell's width: as few rows as
/// cells of a readable width allow. It depends on the effect and the window, never on what is
/// picked, so the bar keeps its size.
fn shape(most: usize, room: i32) -> (usize, usize, i32) {
    for rows in 1..=MOST_ROWS {
        let across = most.div_ceil(rows).max(1);
        let cell = (room + GAP) / across as i32 - GAP;
        if cell >= MIN_CELL {
            return (rows, across, cell.min(CELL_W));
        }
    }
    (MOST_ROWS, ((room + GAP) / (MIN_CELL + GAP)).max(1) as usize, MIN_CELL)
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

/// The settings in their rows, which scroll sideways when there are more than fit.
pub(super) struct Rows {
    fields: Rc<Vec<Field>>,
    most: usize,
    grid: gtk::Grid,
    /// Holds the grid, as big as it may get whatever is picked.
    room: gtk::Box,
    pub(super) scroller: gtk::ScrolledWindow,
    rows: Cell<usize>,
    across: Cell<usize>,
    /// The height of the effect's tallest setting (each cell's), once it is known.
    tall: Cell<i32>,
}

impl Rows {
    pub(super) fn new(fields: Rc<Vec<Field>>, defs: &[ParamDef], window_w: i32) -> Rc<Rows> {
        let grid = gtk::Grid::builder().column_spacing(GAP).row_spacing(ROW_GAP).column_homogeneous(true).build();
        let room = gtk::Box::builder().halign(gtk::Align::Center).build();
        room.append(&grid);
        for f in fields.iter() {
            f.row.set_hexpand(false);
            grid.attach(&f.row, 0, 0, 1, 1);
        }
        let scroller = gtk::ScrolledWindow::builder()
            .css_classes(["ink-fx-scroll"])
            .hscrollbar_policy(gtk::PolicyType::Automatic)
            .vscrollbar_policy(gtk::PolicyType::Never)
            .propagate_natural_width(true)
            .propagate_natural_height(true)
            .child(&room)
            .build();
        crate::no_wheel::ignore_wheel(&scroller); // (the wheel scrolls it, wherever it is over it)
        let me = Rc::new(Rows { fields, most: most_visible(defs), grid, room, scroller, rows: Cell::new(1), across: Cell::new(1), tall: Cell::new(-1) });
        me.fit(window_w);
        // Measured once the styles apply, shown or not, so that a choice changes no height.
        let weak = Rc::downgrade(&me);
        me.grid.connect_realize(move |_| {
            let Some(me) = weak.upgrade() else { return };
            // (GTK measures a hidden widget as nothing: show each one for a moment to measure it.)
            let tall = |f: &Field| {
                f.row.set_visible(true);
                f.row.measure(gtk::Orientation::Vertical, -1).1
            };
            me.tall.set(me.fields.iter().map(tall).max().unwrap_or(-1));
            me.fit(window_w);
        });
        me
    }

    /// Fits the rows to a window this wide.
    pub(super) fn fit(&self, window_w: i32) {
        let (rows, across, cell) = shape(self.most, (window_w - 2 * SIDE - BODY_PAD).min(MOST_W));
        self.rows.set(rows);
        self.across.set(across);
        for f in self.fields.iter() {
            f.row.set_size_request(cell, self.tall.get());
        }
        let (rows, across) = (rows as i32, across as i32);
        let wide = across * (cell + GAP) - GAP;
        let high = rows * (self.tall.get() + ROW_GAP) - ROW_GAP;
        self.room.set_size_request(wide, high.max(-1));
        self.scroller.set_max_content_width(wide);
        self.arrange();
    }

    /// Shows the settings that apply to what is picked, and only those, one after the other. More
    /// than fit make the rows longer (never more of them).
    pub(super) fn arrange(&self) {
        let places = self.grid.layout_manager().and_downcast::<gtk::GridLayout>();
        let shown = self.fields.iter().filter(|f| is_shown(&self.fields, f)).count();
        let across = shown.div_ceil(self.rows.get()).max(self.across.get());
        let mut next = 0;
        for f in self.fields.iter() {
            let show = is_shown(&self.fields, f);
            f.row.set_visible(show);
            // (Moved within the grid, never taken out of it: that would drop the focus.)
            let place = places.as_ref().and_then(|p| p.layout_child(&f.row).downcast::<gtk::GridLayoutChild>().ok());
            if let Some(place) = place.filter(|_| show) {
                place.set_column((next % across) as i32);
                place.set_row((next / across) as i32);
                next += 1;
            }
        }
    }
}
