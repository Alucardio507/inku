//! The plain maths everything stands on, with no GTK, no GPU and no document: the stored pixel
//! (`pixel`) and image buffers at the boundaries (`pixel_buffer`), rectangles and exact rasters
//! (`raster`), transform geometry (`geometry`), the camera (`view`), colour conversions
//! (`color_math`), the one bounded CPU pool (`compute`), the number-field calculator (`calc`) and
//! small files written whole (`files`).

pub mod raster;
pub mod geometry;
pub mod pixel;
pub mod pixel_buffer;
pub mod color_math;
pub mod compute;
pub mod files;
pub mod view;
pub mod looking;
#[cfg(feature = "testing")]
pub mod testing;
pub mod calc;
