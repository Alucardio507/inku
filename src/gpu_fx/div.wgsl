fn div(a: f32, b: f32) -> f32 {
    let q = a / b;
    if (q == 0.0 || abs(q) > 3.0e38) {
        return q;
    }
    let bits = bitcast<u32>(q);
    var best = q;
    var err = abs(fma(-q, b, a));
    for (var k = 0u; k < 2u; k = k + 1u) {
        let c = bitcast<f32>(select(bits - 1u, bits + 1u, k == 1u));
        let e = abs(fma(-c, b, a));
        if (e < err || (e == err && (bitcast<u32>(c) & 1u) == 0u)) {
            best = c;
            err = e;
        }
    }
    return best;
}
