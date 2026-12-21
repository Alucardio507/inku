fn soft_edge(value: f32) -> f32 {
    let t = clamp(value, 0.0, 1.0);
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

// The same maths as `tip::dab_coverage` (see there for why the fade is a product of two).
fn dab_coverage(u: f32, v: f32, roundness_in: f32, hardness: f32) -> f32 {
    let au = abs(u);
    let av = abs(v);
    let roundness = clamp(roundness_in, 0.0, 1.0);
    var radius: f32;
    if roundness <= 0.0 {
        radius = max(au, av);
    } else if roundness >= 1.0 {
        radius = length(vec2<f32>(au, av));
    } else {
        let exponent = 2.0 / roundness;
        let maximum = max(au, av);
        if maximum <= 1.0e-12 {
            radius = 0.0;
        } else {
            radius = maximum * pow(pow(au / maximum, exponent) + pow(av / maximum, exponent), 1.0 / exponent);
        }
    }
    if radius > 1.0 {
        return 0.0;
    }
    if hardness >= 1.0 {
        return 1.0;
    }

    let feather = 1.0 - clamp(hardness, 0.0, 0.999);
    // Exactly nothing for a circle, whatever the rounding.
    let rest = select(sqrt(max(au * au + av * av - radius * radius, 0.0)), 0.0, roundness >= 1.0);
    return soft_edge((1.0 - radius) / feather) * soft_edge((1.0 - rest) / feather);
}

