fn soft_edge(value: f32) -> f32 {
    let t = clamp(value, 0.0, 1.0);
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

fn superellipse_distance(au: f32, av: f32, roundness: f32, radius: f32) -> f32 {
    if radius <= 1.0e-12 {
        return 1.0;
    }
    let exponent = 2.0 / clamp(roundness, 1.0e-6, 1.0);
    let q = 2.0 * exponent - 2.0;
    let grad = sqrt(pow(au / radius, q) + pow(av / radius, q));
    if grad <= 1.0e-12 {
        return 1.0;
    }
    return clamp((1.0 - radius) / grad, 0.0, 1.0);
}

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
    var distance = 1.0;
    if roundness > 0.0 {
        distance = superellipse_distance(au, av, roundness, radius);
    }
    let rounded = soft_edge(distance / feather);
    if roundness >= 0.5 {
        return rounded;
    }
    let separable = soft_edge((1.0 - au) / feather) * soft_edge((1.0 - av) / feather);
    if roundness <= 0.0 {
        return separable;
    }
    let t = clamp(roundness / 0.5, 0.0, 1.0);
    let blend = t * t * (3.0 - 2.0 * t);
    return separable + (rounded - separable) * blend;
}

