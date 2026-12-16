// Pixelate (`effects::gpu_only::PIXELATE`): the grid of cells both its passes share.
// g = (shape: 0 squares, 1 hexagons, 2 diamonds, 3 bricks, 4 dots; colour from: 0 the average,
//      1 the centre pixel; in the gaps: 0 clear, 1 the layer, 2 a colour; cells across)
// f0 = (cos angle, sin angle, cell size px, gap from each cell edge px (dots: dot radius px))
// f1 = (grid centre x, y in pixels, first cell column, first cell row)
// f2 = (cells down, how far a cell reaches from its centre px)
// c0 = the gap colour (straight sRGB, 0..1)
struct Op {
    head: vec4<u32>,   // y = width, z = height, w = pixel count
    g: vec4<u32>,
    f: array<vec4<f32>, 6>,
    c: array<vec4<f32>, 8>,
}

struct Cell {
    id: vec2<i32>,
    // The cell's centre in grid space.
    centre: vec2<f32>,
    // How far the point is inside the cell's edge, and from its centre (px).
    edge: f32,
    dist: f32,
}

const SQRT3: f32 = 1.7320508075688772;
const SQRT_HALF: f32 = 0.7071067811865476;

// Grid space: the picture turned about the grid centre so the cells line up with the axes.
fn to_grid(p: vec2<f32>) -> vec2<f32> {
    let d = p - op.f[1].xy;
    let c = op.f[0].x;
    let s = op.f[0].y;
    return vec2<f32>(c * d.x + s * d.y, -s * d.x + c * d.y);
}

fn from_grid(u: vec2<f32>) -> vec2<f32> {
    let c = op.f[0].x;
    let s = op.f[0].y;
    return vec2<f32>(c * u.x - s * u.y, s * u.x + c * u.y) + op.f[1].xy;
}

fn diamond_in(u: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(u.x - u.y, u.x + u.y) * SQRT_HALF;
}

fn diamond_out(v: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(v.x + v.y, v.y - v.x) * SQRT_HALF;
}

fn square_cell(u: vec2<f32>, s: f32) -> Cell {
    let id = floor(u / s);
    let centre = (id + vec2<f32>(0.5)) * s;
    let l = abs(u - centre);
    return Cell(vec2<i32>(id), centre, s * 0.5 - max(l.x, l.y), length(u - centre));
}

fn hex_centre(id: vec2<i32>, s: f32) -> vec2<f32> {
    let r = s / SQRT3;
    return vec2<f32>(r * (SQRT3 * f32(id.x) + SQRT3 * 0.5 * f32(id.y)), r * 1.5 * f32(id.y));
}

fn brick_centre(id: vec2<i32>, s: f32) -> vec2<f32> {
    let off = select(0.0, s, (id.y & 1) != 0);
    return vec2<f32>((f32(id.x) + 0.5) * 2.0 * s + off, (f32(id.y) + 0.5) * s);
}

// The cell a grid-space point is in.
fn cell_of(u: vec2<f32>) -> Cell {
    let s = op.f[0].z;
    switch op.g.x {
        case 1u: {
            // Hexagons, pointed top and bottom, `s` across the flats.
            let r = s / SQRT3;
            let q = (SQRT3 / 3.0 * u.x - u.y / 3.0) / r;
            let z = (2.0 / 3.0 * u.y) / r;
            let y = -q - z;
            var rx = round(q);
            let ry = round(y);
            var rz = round(z);
            let dx = abs(rx - q);
            let dy = abs(ry - y);
            let dz = abs(rz - z);
            if (dx > dy && dx > dz) {
                rx = -ry - rz;
            } else if (dy <= dz) {
                rz = -rx - ry;
            }
            let id = vec2<i32>(i32(rx), i32(rz));
            let centre = hex_centre(id, s);
            let l = u - centre;
            let reach = max(abs(l.x), max(abs(0.5 * l.x + SQRT3 * 0.5 * l.y), abs(-0.5 * l.x + SQRT3 * 0.5 * l.y)));
            return Cell(id, centre, s * 0.5 - reach, length(l));
        }
        case 2u: {
            let c = square_cell(diamond_in(u), s);
            return Cell(c.id, diamond_out(c.centre), c.edge, c.dist);
        }
        case 3u: {
            // Bricks: twice as wide as tall, every other row moved by half a brick.
            let j = i32(floor(u.y / s));
            let off = select(0.0, s, (j & 1) != 0);
            let id = vec2<i32>(i32(floor((u.x - off) / (2.0 * s))), j);
            let centre = brick_centre(id, s);
            let l = abs(u - centre);
            return Cell(id, centre, min(s - l.x, s * 0.5 - l.y), length(u - centre));
        }
        default: {
            return square_cell(u, s);
        }
    }
}

// The grid-space centre of the cell `id`.
fn centre_of(id: vec2<i32>) -> vec2<f32> {
    let s = op.f[0].z;
    switch op.g.x {
        case 1u: { return hex_centre(id, s); }
        case 2u: { return diamond_out((vec2<f32>(id) + vec2<f32>(0.5)) * s); }
        case 3u: { return brick_centre(id, s); }
        default: { return (vec2<f32>(id) + vec2<f32>(0.5)) * s; }
    }
}

// Where cell `id` sits in the cells buffer, or -1 when it is not in the grid.
fn cell_index(id: vec2<i32>) -> i32 {
    let i = id.x - i32(op.f[1].z);
    let j = id.y - i32(op.f[1].w);
    let across = i32(op.g.w);
    if (i < 0 || j < 0 || i >= across || j >= i32(op.f[2].x)) {
        return -1;
    }
    return j * across + i;
}
