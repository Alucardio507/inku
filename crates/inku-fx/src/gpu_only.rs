//! The settings of the effects written for the GPU alone (`gpu_fx::only`): Fractal, Depth of
//! field, Frost blur, Pixelate, and the maths ones (Kaleidoscope, Conformal map, Turing patterns,
//! Flow paint, Engraving). The colour ones are in `perceptual`.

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
    choice("set", "Fractal", &["Mandelbrot", "Julia", "Burning ship", "Tricorn", "Celtic", "Phoenix", "Newton"], 0),
    slider("power", "Power", 2.0, 8.0, 1.0, 2.0, ""),
    place("cx", "Centre X"),
    place("cy", "Centre Y"),
    slider("re", "Look at X", -2.5, 2.5, 0.0001, -0.5, ""),
    slider("im", "Look at Y", -2.0, 2.0, 0.0001, 0.0, ""),
    slider("zoom", "Zoom", 0.0, 14.0, 0.05, 0.0, ""),
    angle("angle", "Rotation", 0.0),
    shown_for(slider("jre", "Julia X", -2.0, 2.0, 0.0001, -0.8, ""), "set", &[1]),
    shown_for(slider("jim", "Julia Y", -2.0, 2.0, 0.0001, 0.156, ""), "set", &[1]),
    shown_for(slider("pre", "Phoenix c", -2.0, 2.0, 0.0001, 0.5667, ""), "set", &[5]),
    shown_for(slider("pim", "Phoenix memory", -1.0, 1.0, 0.0001, -0.5, ""), "set", &[5]),
    shown_for(slider("nre", "Nudge X", -1.0, 1.0, 0.0001, 0.0, ""), "set", &[6]),
    shown_for(slider("nim", "Nudge Y", -1.0, 1.0, 0.0001, 0.0, ""), "set", &[6]),
    choice("paint", "Coloured by", &["Steps to escape", "Cross in the orbit", "Ring in the orbit", "The layer in the orbit"], 0),
    shown_for(slider("tx", "Trap X", -2.0, 2.0, 0.001, 0.0, ""), "paint", &[1, 2, 3]),
    shown_for(slider("ty", "Trap Y", -2.0, 2.0, 0.001, 0.0, ""), "paint", &[1, 2, 3]),
    shown_for(slider("tsize", "Trap size", 0.02, 2.0, 0.01, 0.5, ""), "paint", &[2, 3]),
    shown_for(angle("tangle", "Trap rotation", 0.0), "paint", &[1, 3]),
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
    toggle("clip", "On paint only", false),
    choice("aa", "Smoothing", &["Off", "2 × 2", "3 × 3", "4 × 4"], 1),
];

pub const DEPTH: &[ParamDef] = &[
    choice("focus", "In focus", &["Around a point", "Along a band (tilt-shift)", "By brightness"], 0),
    shown_for(place("cx", "Centre X"), "focus", &[0, 1]),
    shown_for(place("cy", "Centre Y"), "focus", &[0, 1]),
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
    shown_for(place("cx", "Centre X"), "area", &[1, 2]),
    shown_for(place("cy", "Centre Y"), "area", &[1, 2]),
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

pub const KALEIDOSCOPE: &[ParamDef] = &[
    choice("kind", "Mirrors", &["Around a point", "Square tiles", "Hexagon tiles", "Hyperbolic (Escher)"], 3),
    shown_for(slider("mirrors", "Segments", 1.0, 24.0, 1.0, 6.0, ""), "kind", &[0]),
    shown_for(slider_c("tile", "Tile size", 8.0, 4000.0, 1.0, 400.0, " px", 1.0), "kind", &[1, 2]),
    shown_for(slider("sides", "Sides of a tile", 3.0, 12.0, 1.0, 6.0, ""), "kind", &[3]),
    shown_for(slider("corner", "Tiles at a corner", 3.0, 12.0, 1.0, 4.0, ""), "kind", &[3]),
    shown_for(choice("view", "Seen as", &["Disc", "Endless band", "Half-plane"], 0), "kind", &[3]),
    shown_for(slider("walk_x", "Walk across", -100.0, 100.0, 0.5, 0.0, "%"), "kind", &[3]),
    shown_for(slider("walk_y", "Walk up", -100.0, 100.0, 0.5, 0.0, "%"), "kind", &[3]),
    slider("piece", "Piece size", 10.0, 600.0, 1.0, 220.0, "%"),
    place("cx", "Piece from X"),
    place("cy", "Piece from Y"),
    angle("turn", "Turn the piece", 0.0),
    place("mx", "Middle X"),
    place("my", "Middle Y"),
    slider("zoom", "Zoom", 10.0, 400.0, 1.0, 100.0, "%"),
    angle("angle", "Rotation", 0.0),
    slider("shade", "Shading", 0.0, 100.0, 1.0, 0.0, "%"),
    slider("line", "Tile outlines", 0.0, 20.0, 0.5, 0.0, " px"),
    colour("line_colour", "Outline colour", [20, 18, 24]),
    choice("edge", "Beyond the edge", BEYOND, 0),
];

/// What a map finds where it looks past the layer.
const BEYOND: &[&str] = &["The picture mirrored", "The picture again", "Nothing", "Its edge stretched"];

pub const CONFORMAL: &[ParamDef] = &[
    choice("map", "Map", &["Droste spiral", "Tunnel", "Power", "Möbius stream", "Sine", "Around a cylinder"], 0),
    shown_for(slider("arms", "Spiral arms", -6.0, 6.0, 1.0, 1.0, ""), "map", &[0]),
    shown_for(slider("depth", "Ring depth", 1.1, 20.0, 0.1, 4.0, "×"), "map", &[0]),
    shown_for(toggle("mirrored", "Seamless (mirrored)", true), "map", &[0]),
    shown_for(slider("copies", "Copies around", 1.0, 12.0, 1.0, 2.0, ""), "map", &[1]),
    shown_for(slider("inwards", "Travel inwards", 0.0, 100.0, 0.5, 0.0, "%"), "map", &[0, 1]),
    shown_for(slider("power", "Power", -8.0, 8.0, 1.0, 3.0, ""), "map", &[2]),
    shown_for(slider("apart", "Ends apart", 5.0, 200.0, 1.0, 60.0, "%"), "map", &[3]),
    shown_for(slider("stretch", "Stream", -300.0, 300.0, 1.0, 80.0, "%"), "map", &[3]),
    shown_for(slider("spin", "Swirl", -360.0, 360.0, 1.0, 90.0, "°"), "map", &[3]),
    shown_for(slider("waves", "Waves", 0.5, 12.0, 0.1, 3.0, ""), "map", &[4]),
    shown_for(slider("radius", "Cylinder size", 1.0, 150.0, 1.0, 40.0, "%"), "map", &[5]),
    shown_for(slider("amount", "Amount", 0.0, 100.0, 1.0, 100.0, "%"), "map", &[2, 3, 4, 5]),
    shown_for(slider("piece", "Piece size", 10.0, 400.0, 1.0, 100.0, "%"), "map", &[0, 2, 3, 4, 5]),
    place("cx", "Piece from X"),
    place("cy", "Piece from Y"),
    angle("turn", "Turn the piece", 0.0),
    place("mx", "Middle X"),
    place("my", "Middle Y"),
    slider("zoom", "Zoom", 10.0, 400.0, 1.0, 100.0, "%"),
    angle("angle", "Rotation", 0.0),
    choice("edge", "Beyond the edge", BEYOND, 0),
];

/// The (feed, kill) of each pattern of `REACTION`, in its order, and how far the picture may move
/// the second before the pattern dies out.
pub(crate) const REACTIONS: [(f32, f32, f32); 6] =
    [(0.0545, 0.0624, 0.0034), (0.029, 0.057, 0.005), (0.042, 0.0605, 0.0032), (0.0353, 0.0645, 0.002), (0.039, 0.0588, 0.0016), (0.022, 0.051, 0.004)];

pub const REACTION: &[ParamDef] = &[
    choice("pattern", "Pattern", &["Coral", "Maze", "Fingerprint", "Leopard spots", "Holes", "Restless waves"], 0),
    slider_c("size", "Pattern size", 12.0, 400.0, 1.0, 60.0, " px", 0.25),
    slider("growth", "Growth", 100.0, 8000.0, 50.0, 3000.0, " steps"),
    slider("guide", "The picture steers", -100.0, 100.0, 1.0, 60.0, "%"),
    slider("stretch", "Stretch", 0.0, 100.0, 1.0, 0.0, "%"),
    angle("angle", "Stretch along", 0.0),
    slider("balance", "Thinner / thicker", -100.0, 100.0, 1.0, 0.0, "%"),
    slider("softness", "Softness", 0.0, 100.0, 1.0, 0.0, "%"),
    choice("drawn", "Drawn as", &["Ink on paper", "The picture on paper", "Cut out of the layer", "Relief"], 1),
    shown_for(colour("ink", "Ink", [24, 22, 40]), "drawn", &[0]),
    shown_for(colour("paper", "Paper", [246, 240, 228]), "drawn", &[0, 1]),
    shown_for(angle("light", "Light from", 135.0), "drawn", &[3]),
    slider("seed", "Seed", 0.0, 999.0, 1.0, 1.0, ""),
];

pub const FLOW: &[ParamDef] = &[
    choice("field", "Strokes follow", &["The picture's shapes", "Swirling currents", "Circles round a point", "Vortices"], 0),
    slider_c("length", "Stroke length", 1.0, 400.0, 1.0, 40.0, " px", 0.15),
    slider("bristle", "Bristles", 0.0, 100.0, 1.0, 35.0, "%"),
    slider("width", "Bristle width", 1.0, 40.0, 0.5, 3.0, " px"),
    slider("smooth", "Broad / fine shapes", 4.0, 100.0, 1.0, 24.0, " px"),
    slider("turbulence", "Turbulence", 0.0, 100.0, 1.0, 10.0, "%"),
    slider_c("swirl", "Swirl size", 20.0, 2000.0, 1.0, 300.0, " px", 0.8),
    slider("turn", "Turn the strokes", -90.0, 90.0, 1.0, 0.0, "°"),
    slider("rich", "Richer colours", 0.0, 100.0, 1.0, 20.0, "%"),
    shown_for(place("cx", "Centre X"), "field", &[2]),
    shown_for(place("cy", "Centre Y"), "field", &[2]),
    slider("seed", "Seed", 0.0, 999.0, 1.0, 1.0, ""),
];

pub const ENGRAVE: &[ParamDef] = &[
    choice("lines", "Lines", &["Straight", "Rings", "Spiral", "Waves", "Chladni plate", "Guilloche rosette", "Contours"], 0),
    slider_c("gap", "Spacing", 2.0, 100.0, 0.5, 10.0, " px", 0.05),
    slider("thickness", "Thickness", 10.0, 200.0, 1.0, 100.0, "%"),
    slider("contrast", "Contrast", 20.0, 400.0, 1.0, 120.0, "%"),
    slider("bend", "Bend round the picture", -20.0, 20.0, 0.1, 2.0, ""),
    slider("layers", "Cross-hatching", 1.0, 4.0, 1.0, 1.0, ""),
    angle("angle", "Direction", 45.0),
    shown_for(slider("m", "First number", 1.0, 24.0, 1.0, 3.0, ""), "lines", &[4, 5]),
    shown_for(slider("n", "Second number", 1.0, 24.0, 1.0, 8.0, ""), "lines", &[4, 5]),
    slider("smooth", "Smoothing", 0.0, 60.0, 0.5, 4.0, " px"),
    choice("ink_from", "Ink", &["One colour", "The picture's colours"], 0),
    shown_for(colour("ink", "Ink colour", [22, 24, 38]), "ink_from", &[0]),
    choice("on", "Paper", &["A colour", "Clear", "The layer"], 0),
    shown_for(colour("paper", "Paper colour", [247, 241, 229]), "on", &[0]),
    toggle("negative", "Lines in the light", false),
    shown_for(place("cx", "Centre X"), "lines", &[1, 2, 4, 5]),
    shown_for(place("cy", "Centre Y"), "lines", &[1, 2, 4, 5]),
];
