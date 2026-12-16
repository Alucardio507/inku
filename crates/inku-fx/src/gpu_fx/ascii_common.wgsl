struct As {
    a: vec4<u32>,   // width, height, cell width, cell height
    b: vec4<u32>,   // columns, rows, edge strength² (0xffffffff: no edges), bold
    c: vec4<u32>,   // ink mode, ink rgb, background mode, paper rgb
    d: vec4<u32>,   // dim, where the font starts in `tab`, pixel count, -
}

fn cell_luma(c: u32) -> u32 {
    return (54u * (c & 255u) + 183u * ((c >> 8u) & 255u) + 18u * ((c >> 16u) & 255u)) / 255u;
}
