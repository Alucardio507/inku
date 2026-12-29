//! A virtual mouse and keyboard the compositor takes for real ones (sway and others of wlroots): real
//! input for a window out of sight (`stage` puts a test's there), given call by call or in words (`words`, the program `main.rs`).

pub mod keys;
pub mod stage;
pub mod words;

use std::error::Error;
use std::os::fd::AsFd;
use std::time::Instant;
use wayland_client::globals::{registry_queue_init, GlobalListContents};
use wayland_client::protocol::{wl_keyboard, wl_pointer, wl_registry::WlRegistry, wl_seat::WlSeat};
use wayland_client::{delegate_noop, Connection, Dispatch, EventQueue, QueueHandle};
use wayland_protocols_misc::zwp_virtual_keyboard_v1::client::{zwp_virtual_keyboard_manager_v1::ZwpVirtualKeyboardManagerV1, zwp_virtual_keyboard_v1::ZwpVirtualKeyboardV1};
use wayland_protocols_wlr::virtual_pointer::v1::client::{zwlr_virtual_pointer_manager_v1::ZwlrVirtualPointerManagerV1, zwlr_virtual_pointer_v1::ZwlrVirtualPointerV1};

/// Mouse buttons (Linux codes).
pub const LEFT: u32 = 0x110;
pub const RIGHT: u32 = 0x111;
pub const MIDDLE: u32 = 0x112;

struct Nobody;

/// Lengths are in pixels of the screen.
pub struct Hands {
    queue: EventQueue<Nobody>,
    mouse: ZwlrVirtualPointerV1,
    keys: ZwpVirtualKeyboardV1,
    started: Instant,
    size: (u32, u32),
}

impl Dispatch<WlRegistry, GlobalListContents> for Nobody {
    fn event(_: &mut Self, _: &WlRegistry, _: <WlRegistry as wayland_client::Proxy>::Event, _: &GlobalListContents, _: &Connection, _: &QueueHandle<Self>) {}
}
delegate_noop!(Nobody: ignore WlSeat);
delegate_noop!(Nobody: ZwlrVirtualPointerManagerV1);
delegate_noop!(Nobody: ZwlrVirtualPointerV1);
delegate_noop!(Nobody: ZwpVirtualKeyboardManagerV1);
delegate_noop!(Nobody: ZwpVirtualKeyboardV1);

impl Hands {
    /// In the compositor of `WAYLAND_DISPLAY`, whose screen has this size.
    pub fn new(size: (u32, u32)) -> Result<Hands, Box<dyn Error>> {
        let connection = Connection::connect_to_env()?;
        let (globals, mut queue) = registry_queue_init::<Nobody>(&connection)?;
        let handle = queue.handle();
        let seat: WlSeat = globals.bind(&handle, 1..=1, ())?;
        let mouse = globals.bind::<ZwlrVirtualPointerManagerV1, _, _>(&handle, 1..=1, ())?.create_virtual_pointer(Some(&seat), &handle, ());
        let keys = globals.bind::<ZwpVirtualKeyboardManagerV1, _, _>(&handle, 1..=1, ())?.create_virtual_keyboard(&seat, &handle, ());
        let map = "xkb_keymap { xkb_keycodes { include \"evdev+aliases(qwerty)\" }; xkb_types { include \"complete\" }; xkb_compat { include \"complete\" }; xkb_symbols { include \"pc+us+inet(evdev)\" }; };\0";
        let path = std::path::PathBuf::from(std::env::var("XDG_RUNTIME_DIR")?).join(format!("keymap-{}", std::process::id()));
        std::fs::write(&path, map)?;
        keys.keymap(wl_keyboard::KeymapFormat::XkbV1 as u32, std::fs::File::open(&path)?.as_fd(), map.len() as u32);
        queue.roundtrip(&mut Nobody)?;
        std::fs::remove_file(path)?;
        Ok(Hands { queue, mouse, keys, started: Instant::now(), size })
    }

    fn now(&self) -> u32 {
        self.started.elapsed().as_millis() as u32
    }

    fn send(&self) {
        self.queue.flush().expect("the compositor is there");
    }

    pub fn go(&self, x: f64, y: f64) {
        self.mouse.motion_absolute(self.now(), (x * 16.0) as u32, (y * 16.0) as u32, self.size.0 * 16, self.size.1 * 16);
        self.mouse.frame();
        self.send();
    }

    pub fn button(&self, button: u32, down: bool) {
        self.mouse.button(self.now(), button, if down { wl_pointer::ButtonState::Pressed } else { wl_pointer::ButtonState::Released });
        self.mouse.frame();
        self.send();
    }

    /// One notch, down or up (-1).
    pub fn wheel(&self, way: i32) {
        self.mouse.axis_source(wl_pointer::AxisSource::Wheel);
        self.mouse.axis_discrete(self.now(), wl_pointer::Axis::VerticalScroll, 15.0 * way as f64, way);
        self.mouse.frame();
        self.send();
    }

    /// Two fingers on a touchpad, by so many pixels.
    pub fn fingers(&self, by: f64) {
        self.mouse.axis_source(wl_pointer::AxisSource::Finger);
        self.mouse.axis(self.now(), wl_pointer::Axis::VerticalScroll, by);
        self.mouse.frame();
        self.send();
    }

    /// These modifiers (`keys`) and no others, until told otherwise.
    pub fn hold(&self, mods: u32) {
        self.keys.modifiers(mods, 0, 0, 0);
        self.send();
    }

    pub fn key(&self, key: u32, down: bool) {
        self.keys.key(self.now(), key, down as u32);
        self.send();
    }
}
