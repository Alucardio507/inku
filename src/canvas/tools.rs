//! Tool choice and tool settings: colour, size, opacity, the brush presets.

use super::*;

impl InkCanvas {
    /// Everything the dock displays, in one snapshot.
    pub fn tool_panel(&self) -> ToolPanel {
        let st = self.imp().state.borrow();
        let tool = st.panel_tool();
        let base = tool.style().default_width;
        let (lo, hi) = st.scale_range(tool);
        ToolPanel {
            tool,
            lasso: st.selecting,
            size: st.style(tool).default_width,
            size_min: lo * base,
            size_max: hi * base,
            opacity: st.settings[tool.index()].opacity,
            color: st.color,
            picking: st.picking,
            transform: st.transform.is_some(),
        }
    }

    /// Choose the pen's colour (wheel). Choosing a colour means painting with it: the pen returns.
    pub fn set_color(&self, rgb: (u8, u8, u8)) {
        self.set_pen(Some(rgb), None);
    }

    /// The pen's opacity (0..=1), whichever tool is selected now: it belongs to the colour.
    pub fn pen_opacity(&self) -> f64 {
        self.imp().state.borrow().settings[Tool::Pen.index()].opacity
    }

    /// Restore the persisted tool settings before the first frame is drawn.
    pub fn set_tool_settings(&self, settings: [Settings; 3]) {
        self.imp().state.borrow_mut().settings = settings;
        self.queue_draw();
        self.notify_tool_changed();
    }

    /// A snapshot of the current brush, eraser and blend settings for persistence.
    pub fn tool_settings(&self) -> [Settings; 3] {
        self.imp().state.borrow().settings
    }

    /// Choose the pen's colour and / or opacity (the wheel). Like choosing a colour, choosing an
    /// opacity there means painting with it: the pen returns.
    pub fn set_pen(&self, rgb: Option<(u8, u8, u8)>, opacity: Option<f64>) {
        let tool_switched;
        let settings_changed;
        {
            let mut st = self.imp().state.borrow_mut();
            if st.mode != Mode::Idle || st.transform.is_some() {
                return;
            }
            let pen = Tool::Pen.index();
            let rgb = rgb.unwrap_or(st.color);
            let opacity = opacity.map_or(st.settings[pen].opacity, |o| o.clamp(MIN_OPACITY, 1.0));
            let on_pen = st.tool == Tool::Pen && !st.selecting;
            if on_pen && st.color == rgb && st.settings[pen].opacity == opacity {
                return;
            }
            tool_switched = !on_pen;
            settings_changed = st.settings[pen].opacity != opacity;
            st.color = rgb;
            st.settings[pen].opacity = opacity;
            st.tool = Tool::Pen;
            st.selecting = false;
        }
        if settings_changed {
            crate::settings::save_tool_settings(self.tool_settings());
        }
        // Dragging the wheel calls this over and over: only a change of tool needs the cursor and
        // the title (which shows the tool) touched; a new colour alone changes nothing on the canvas.
        if tool_switched {
            self.refresh_cursor();
            self.queue_draw();
            self.notify_changed();
        }
        self.notify_tool_changed();
    }

    /// The pen's eraser end (or its tip) is hovering somewhere the canvas does not see, over the
    /// dock, say: the dock's sliders follow it all the same.
    pub fn set_pen_eraser(&self, eraser: bool) {
        {
            let mut st = self.imp().state.borrow_mut();
            if st.mode != Mode::Idle || st.hover_eraser == eraser {
                return;
            }
            st.hover_eraser = eraser;
        }
        self.queue_draw();
        self.notify_changed(); // the title shows the tool
        self.notify_tool_changed();
    }

    /// Dock: set the brush size (pixels) of the active tool.
    pub fn set_brush_size(&self, px: f64) {
        {
            let mut st = self.imp().state.borrow_mut();
            let tool = st.panel_tool();
            let base = tool.style().default_width;
            st.set_scale(tool, px / base);
            if st.mode == Mode::Draw {
                st.restyle_stroke(tool);
            }
        }
        self.queue_draw(); // the cursor and active stroke show the new size
        self.notify_tool_changed();
    }

    /// Dock: set the opacity (0..=1) of the active tool. Applies to the next stroke.
    pub fn set_opacity(&self, opacity: f64) {
        let mut st = self.imp().state.borrow_mut();
        let tool = st.panel_tool();
        let next = opacity.clamp(MIN_OPACITY, 1.0);
        let changed = st.settings[tool.index()].opacity != next;
        st.settings[tool.index()].opacity = next;
        let settings = st.settings;
        drop(st);
        if changed {
            crate::settings::save_tool_settings(settings);
        }
        self.notify_tool_changed();
    }

    /// E: switch between the pen and eraser. From Blend, E selects the eraser. Not mid-stroke.
    pub fn toggle_tool(&self) {
        {
            let mut st = self.imp().state.borrow_mut();
            if st.mode != Mode::Idle || st.transform.is_some() {
                return;
            }
            if st.picking {
                st.picking = false; // choosing a tool ends the picker
            } else if st.selecting {
                st.selecting = false; // back to whichever drawing tool was selected
            } else {
                st.tool = match st.tool {
                    Tool::Eraser => Tool::Pen,
                    Tool::Pen | Tool::Blend => Tool::Eraser,
                };
            }
        }
        self.refresh_cursor();
        self.queue_draw();
        self.notify_changed(); // the title shows which tool is active
        self.notify_tool_changed();
    }

    /// C: return to the pen brush, whatever tool was active (eraser, blend and lasso included).
    pub fn select_pen(&self) {
        {
            let mut st = self.imp().state.borrow_mut();
            if st.mode != Mode::Idle || st.transform.is_some() || (st.tool == Tool::Pen && !st.selecting && !st.picking) {
                return;
            }
            st.tool = Tool::Pen;
            st.selecting = false;
            st.picking = false;
        }
        self.refresh_cursor();
        self.queue_draw();
        self.notify_changed(); // the title shows which tool is active
        self.notify_tool_changed();
    }

    /// B: activate the smudge/blend brush, which carries colour along the active layer.
    pub fn select_blend(&self) {
        {
            let mut st = self.imp().state.borrow_mut();
            if st.mode != Mode::Idle || st.transform.is_some()
                || (st.tool == Tool::Blend && !st.selecting && !st.picking)
            {
                return;
            }
            st.tool = Tool::Blend;
            st.selecting = false;
            st.picking = false;
        }
        self.refresh_cursor();
        self.queue_draw();
        self.notify_changed();
        self.notify_tool_changed();
    }

    /// What the brush editor shows: the tool in hand (brush, eraser or blend), its options, and the size
    /// range its own defaults have (as fractions of its biggest size).
    pub fn brush_editor_state(&self) -> BrushEditorState {
        let st = self.imp().state.borrow();
        let tool = st.panel_tool();
        let style = tool.style();
        BrushEditorState {
            tool,
            opts: st.settings[tool.index()].brush,
            default_size_range: (style.min_width / style.max_width, 1.0),
        }
    }

    /// Set the options of the tool the editor is showing. The strokes that follow use them.
    pub fn set_brush_options(&self, tool: Tool, opts: BrushPreset) {
        let settings = {
            let mut st = self.imp().state.borrow_mut();
            if st.settings[tool.index()].brush == opts {
                return;
            }
            st.settings[tool.index()].brush = opts;
            st.settings
        };
        crate::settings::save_tool_settings(settings);
        self.queue_draw();
    }

    /// Name of the active tool when it isn't the plain pen (for the title bar).
    pub fn tool_label(&self) -> Option<&'static str> {
        let st = self.imp().state.borrow();
        if st.transform.is_some() {
            Some("transform")
        } else if st.picking {
            Some("picker")
        } else if st.selecting {
            Some("lasso")
        } else if st.tool == Tool::Eraser {
            Some("eraser")
        } else if st.tool == Tool::Blend {
            Some("blend")
        } else {
            None
        }
    }
}
