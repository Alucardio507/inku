//! What every window of inku shares: its colours (`theme`), title bar (`window`), small drawn icons (`icon`), short messages (`notice`),
//! how a program of it starts (`start`), when its frames do (`pacing`) and what they cost (`perf_hud`).

pub mod icon;
pub mod kept;
pub mod notice;
pub mod pacing;
pub mod perf_hud;
pub mod start;
pub mod theme;
pub mod window;
