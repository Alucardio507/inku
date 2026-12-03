//! Wayland pointer lock for the Ctrl+Alt brush resize: the mouse pointer stays put while it drags
//!
//! An app cannot move the pointer on Wayland, so without this the hidden pointer wanders off during
//! the resize (and stops at the window's edge), and the brush jumps to wherever it ended up. With
//! `zwp_pointer_constraints_v1` the pointer is locked where the gesture began, its movement comes
//! as relative motion (`zwp_relative_pointer_v1`), and a cursor position hint at the same spot asks
//! the compositor to leave the pointer exactly there when the lock is let go.
//!
//! The protocol objects live on an event queue of our own on GTK's Wayland connection: GTK's main
//! loop reads the socket (which files our events on our queue) and `take_motion` dispatches them.
//! Anything missing (X11, a compositor without the protocols) just means no lock: `lock` returns
//! `None` and the resize follows the free pointer as before. Pens are absolute and never locked.

use gtk4 as gtk;
use gtk::prelude::*;
use gdk4_wayland::prelude::*;
use std::cell::RefCell;
use wayland_client::globals::{registry_queue_init, GlobalListContents};
use wayland_client::protocol::wl_registry::WlRegistry;
use wayland_client::{delegate_noop, Connection, Dispatch, EventQueue, Proxy, QueueHandle};
use wayland_protocols::wp::pointer_constraints::zv1::client::zwp_locked_pointer_v1::ZwpLockedPointerV1;
use wayland_protocols::wp::pointer_constraints::zv1::client::zwp_pointer_constraints_v1::{Lifetime, ZwpPointerConstraintsV1};
use wayland_protocols::wp::relative_pointer::zv1::client::zwp_relative_pointer_manager_v1::ZwpRelativePointerManagerV1;
use wayland_protocols::wp::relative_pointer::zv1::client::zwp_relative_pointer_v1::{self, ZwpRelativePointerV1};

/// What our queue's events add up to: the relative motion since it was last taken.
#[derive(Default)]
struct Motion {
    dx: f64,
    dy: f64,
}

impl Dispatch<WlRegistry, GlobalListContents> for Motion {
    fn event(_: &mut Self, _: &WlRegistry, _: <WlRegistry as Proxy>::Event, _: &GlobalListContents, _: &Connection, _: &QueueHandle<Self>) {}
}

impl Dispatch<ZwpRelativePointerV1, ()> for Motion {
    fn event(state: &mut Self, _: &ZwpRelativePointerV1, event: zwp_relative_pointer_v1::Event, _: &(), _: &Connection, _: &QueueHandle<Self>) {
        if let zwp_relative_pointer_v1::Event::RelativeMotion { dx, dy, .. } = event {
            state.dx += dx; // (accelerated, as the pointer itself would have moved)
            state.dy += dy;
        }
    }
}

delegate_noop!(Motion: ignore ZwpLockedPointerV1);
delegate_noop!(Motion: ZwpPointerConstraintsV1);
delegate_noop!(Motion: ZwpRelativePointerManagerV1);

/// The connection's protocol managers, bound once per process.
struct Globals {
    conn: Connection,
    queue: EventQueue<Motion>,
    motion: Motion,
    constraints: ZwpPointerConstraintsV1,
    relative: ZwpRelativePointerManagerV1,
}

thread_local! {
    /// `None` inside: tried and not available (not Wayland, or the compositor lacks a protocol).
    static GLOBALS: RefCell<Option<Option<Globals>>> = const { RefCell::new(None) };
}

fn init(display: &gdk4_wayland::WaylandDisplay) -> Option<Globals> {
    let wl_display = display.wl_display()?;
    let backend = wl_display.backend().upgrade()?;
    let conn = Connection::from_backend(backend);
    let (globals, queue) = registry_queue_init::<Motion>(&conn).ok()?;
    let qh = queue.handle();
    let constraints = globals.bind::<ZwpPointerConstraintsV1, _, _>(&qh, 1..=1, ()).ok()?;
    let relative = globals.bind::<ZwpRelativePointerManagerV1, _, _>(&qh, 1..=1, ()).ok()?;
    Some(Globals { conn, queue, motion: Motion::default(), constraints, relative })
}

/// A held lock. Dropping it lets the pointer go, at the spot it was locked at.
pub struct PointerLock {
    locked: ZwpLockedPointerV1,
    relative: ZwpRelativePointerV1,
}

impl PointerLock {
    /// Lock the pointer at widget point (x, y) of `widget`. `None` where it cannot be done.
    pub fn lock(widget: &impl IsA<gtk::Widget>, x: f64, y: f64) -> Option<PointerLock> {
        let widget = widget.as_ref();
        let display = widget.display().downcast::<gdk4_wayland::WaylandDisplay>().ok()?;
        let native = widget.native()?;
        let surface = native.surface()?.downcast::<gdk4_wayland::WaylandSurface>().ok()?;
        let wl_surface = surface.wl_surface()?;
        let device = display.default_seat()?.pointer()?.downcast::<gdk4_wayland::WaylandDevice>().ok()?;
        let wl_pointer = device.wl_pointer()?;
        // Widget coordinates -> surface coordinates (the hint is surface-local).
        let p = widget.compute_point(&native, &gtk::graphene::Point::new(x as f32, y as f32))?;
        let (tx, ty) = native.surface_transform();
        let (sx, sy) = (p.x() as f64 + tx, p.y() as f64 + ty);
        GLOBALS.with(|g| {
            let mut g = g.borrow_mut();
            let g = g.get_or_insert_with(|| init(&display)).as_mut()?;
            let qh = g.queue.handle();
            let _ = g.queue.dispatch_pending(&mut g.motion);
            g.motion = Motion::default();
            let locked = g.constraints.lock_pointer(&wl_surface, &wl_pointer, None, Lifetime::Oneshot, &qh, ());
            // Applied with GTK's next commit of the surface (the resize guide redraws every frame).
            locked.set_cursor_position_hint(sx, sy);
            let relative = g.relative.get_relative_pointer(&wl_pointer, &qh, ());
            let _ = g.conn.flush();
            Some(PointerLock { locked, relative })
        })
    }

    /// The pointer's movement since the last call (screen pixels, before any lock clamping).
    pub fn take_motion(&self) -> (f64, f64) {
        GLOBALS.with(|g| {
            let mut g = g.borrow_mut();
            let Some(Some(g)) = g.as_mut() else { return (0.0, 0.0) };
            let _ = g.queue.dispatch_pending(&mut g.motion);
            let m = std::mem::take(&mut g.motion);
            (m.dx, m.dy)
        })
    }
}

impl Drop for PointerLock {
    fn drop(&mut self) {
        self.relative.destroy();
        self.locked.destroy(); // (the compositor puts the pointer at the hint)
        GLOBALS.with(|g| {
            if let Some(Some(g)) = g.borrow().as_ref() {
                let _ = g.conn.flush();
            }
        });
    }
}
