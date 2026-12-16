//! The settings of the effects that exist only on the GPU (`gpu_fx::only`): Fractal, Depth of
//! field, Frost blur and Pixelate (the colour ones are in `perceptual`). They have no CPU kernel:
//! without a GPU device they change nothing.

use super::*;

/// The fractal's colour schemes, each a loop of colours (`Gradient` is the user's own three).
pub(crate) const FRACTAL_SCHEMES: [&[[u8; 3]]; 5] = [
    // Rainbow
    &[[255, 40, 40], [255, 200, 0], [40, 220, 60], [0, 200, 255], [60, 60, 255], [220, 40, 255]],
    // Fire
    &[[12, 0, 0], [170, 20, 0], [255, 130, 0], [255, 235, 150], [255, 130, 0], [170, 20, 0]],
    // Ice
    &[[0, 8, 40], [0, 80, 160], [110, 200, 255], [240, 250, 255], [110, 200, 255], [0, 80, 160]],
    // Neon
    &[[255, 0, 190], [50, 0, 110], [0, 255, 225], [20, 0, 60]],
    // Greyscale
    &[[0, 0, 0], [255, 255, 255]],
];

pub const FRACTAL: &[ParamDef] = &[
    choice("set", "Fractal", &["Mandelbrot", "Julia", "Burning ship", "Tricorn"], 0),
    slider("power", "Power", 2.0, 8.0, 1.0, 2.0, ""),
    slider("cx", "Centre X", 0.0, 100.0, 0.1, 50.0, "%"),
    slider("cy", "Centre Y", 0.0, 100.0, 0.1, 50.0, "%"),
    slider("re", "Looking at (real)", -2.5, 2.5, 0.0001, -0.5, ""),
    slider("im", "Looking at (imaginary)", -2.0, 2.0, 0.0001, 0.0, ""),
    slider("zoom", "Zoom (doublings)", 0.0, 14.0, 0.05, 0.0, ""),
    angle("angle", "Rotation", 0.0),
    shown_for(slider("jre", "Julia c (real)", -2.0, 2.0, 0.0001, -0.8, ""), "set", &[1]),
    shown_for(slider("jim", "Julia c (imaginary)", -2.0, 2.0, 0.0001, 0.156, ""), "set", &[1]),
    slider("iterations", "Detail", 16.0, 2000.0, 1.0, 200.0, " steps"),
    choice("colours", "Colours", &["Rainbow", "Fire", "Ice", "Neon", "Greyscale", "Gradient"], 0),
    shown_for(colour("low", "Gradient start", [20, 10, 60]), "colours", &[5]),
    shown_for(colour("mid", "Gradient middle", [220, 60, 120]), "colours", &[5]),
    shown_for(colour("high", "Gradient end", [255, 230, 170]), "colours", &[5]),
    slider("bands", "Colour bands", 0.1, 20.0, 0.1, 3.0, ""),
    slider("shift", "Colour shift", 0.0, 100.0, 1.0, 0.0, "%"),
    choice("inside", "Inside the set", &["A colour", "Show the layer", "Clear"], 0),
    shown_for(colour("inside_colour", "Inside colour", [0, 0, 0]), "inside", &[0]),
    choice("blend", "Blend", &["Normal", "Multiply", "Screen", "Overlay", "Add", "Difference"], 0),
    slider("opacity", "Opacity", 0.0, 100.0, 1.0, 100.0, "%"),
    toggle("clip", "Only where painted", false),
    choice("aa", "Smoothing", &["Off", "2 × 2", "3 × 3", "4 × 4"], 1),
];

pub const DEPTH: &[ParamDef] = &[
    choice("focus", "In focus", &["Around a point", "Along a band (tilt-shift)", "By brightness"], 0),
    shown_for(slider("cx", "Centre X", 0.0, 100.0, 1.0, 50.0, "%"), "focus", &[0, 1]),
    shown_for(slider("cy", "Centre Y", 0.0, 100.0, 1.0, 50.0, "%"), "focus", &[0, 1]),
    shown_for(angle("angle", "Band direction", 0.0), "focus", &[1]),
    shown_for(slider("sharp", "Sharp area", 0.0, 100.0, 1.0, 20.0, "%"), "focus", &[0, 1]),
    shown_for(slider("level", "Focus on brightness", 0.0, 100.0, 1.0, 50.0, "%"), "focus", &[2]),
    shown_for(slider("range", "In-focus range", 0.0, 100.0, 1.0, 10.0, "%"), "focus", &[2]),
    slider("falloff", "Transition", 1.0, 100.0, 1.0, 40.0, "%"),
    slider_c("radius", "Most blur", 1.0, 200.0, 0.5, 16.0, " px", 0.1),
    choice("shape", "Bokeh", &["Circle", "Polygon"], 0),
    shown_for(slider("blades", "Blades", 3.0, 12.0, 1.0, 6.0, ""), "shape", &[1]),
    shown_for(angle("rotation", "Blade angle", 90.0), "shape", &[1]),
    slider("boost", "Highlights", 0.0, 100.0, 1.0, 30.0, "%"),
    slider("fringe", "Colour fringe", 0.0, 100.0, 1.0, 0.0, "%"),
    slider("samples", "Quality", 16.0, 512.0, 1.0, 96.0, " samples"),
    toggle("map", "Show the blur map", false),
];

pub const FROST: &[ParamDef] = &[
    choice("pattern", "Pattern", &["Grain", "Crystals", "Flowing"], 0),
    slider_c("amount", "Scatter", 0.0, 100.0, 0.5, 6.0, " px", 0.1),
    slider("cell", "Pattern size", 1.0, 200.0, 1.0, 1.0, " px"),
    slider("samples", "Smoothness", 1.0, 16.0, 1.0, 3.0, ""),
    slider("haze", "Haze", 0.0, 32.0, 0.5, 0.0, " px"),
    slider("frost", "Frost", 0.0, 100.0, 1.0, 15.0, "%"),
    colour("tint", "Frost colour", [232, 240, 255]),
    slider("sparkle", "Sparkle", 0.0, 100.0, 1.0, 0.0, "%"),
    choice("area", "Where", &["Everywhere", "Around a clear spot", "Only in a spot"], 0),
    shown_for(slider("cx", "Centre X", 0.0, 100.0, 1.0, 50.0, "%"), "area", &[1, 2]),
    shown_for(slider("cy", "Centre Y", 0.0, 100.0, 1.0, 50.0, "%"), "area", &[1, 2]),
    shown_for(slider("spot", "Spot size", 0.0, 100.0, 1.0, 30.0, "%"), "area", &[1, 2]),
    shown_for(slider("edge", "Spot edge", 1.0, 100.0, 1.0, 20.0, "%"), "area", &[1, 2]),
    slider("seed", "Seed", 0.0, 999.0, 1.0, 1.0, ""),
];

pub const PIXELATE: &[ParamDef] = &[
    choice("shape", "Shape", &["Squares", "Hexagons", "Diamonds", "Bricks", "Dots"], 0),
    slider_c("size", "Cell size", 2.0, 256.0, 1.0, 8.0, " px", 0.25),
    angle("angle", "Grid angle", 0.0),
    choice("mode", "Colour from", &["The average", "The centre pixel"], 0),
    shown_for(slider("gap", "Gaps", 0.0, 60.0, 1.0, 0.0, "%"), "shape", &[0, 1, 2, 3]),
    shown_for(slider("dot", "Dot size", 10.0, 150.0, 1.0, 90.0, "%"), "shape", &[4]),
    choice("behind", "Between the cells", &["Clear", "The layer", "A colour"], 0),
    shown_for(colour("gap_colour", "Gap colour", [24, 22, 28]), "behind", &[2]),
];
