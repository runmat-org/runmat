const MIN_ALWAYS_INTEGRAL: f64 = 4_503_599_627_370_496.0;

fn half_turn_mod4(value: f64) -> Option<i32> {
    if !value.is_finite() {
        return None;
    }
    let doubled = value * 2.0;
    if !doubled.is_finite() {
        return (value.abs() >= MIN_ALWAYS_INTEGRAL).then_some(0);
    }
    let rounded = doubled.round();
    if doubled != rounded {
        return None;
    }
    match rounded.rem_euclid(4.0) {
        0.0 => Some(0),
        1.0 => Some(1),
        2.0 => Some(2),
        3.0 => Some(3),
        _ => None,
    }
}

pub(crate) fn sinpi_real(value: f64) -> f64 {
    if !value.is_finite() {
        return f64::NAN;
    }
    match half_turn_mod4(value) {
        Some(0 | 2) => 0.0,
        Some(1) => 1.0,
        Some(3) => -1.0,
        _ => (std::f64::consts::PI * value).sin(),
    }
}

pub(crate) fn cospi_real(value: f64) -> f64 {
    if !value.is_finite() {
        return f64::NAN;
    }
    match half_turn_mod4(value) {
        Some(0) => 1.0,
        Some(1 | 3) => 0.0,
        Some(2) => -1.0,
        _ => {
            let cycle = value.rem_euclid(2.0);
            let reduced = if cycle > 1.0 { 2.0 - cycle } else { cycle };
            (std::f64::consts::PI * reduced).cos()
        }
    }
}

fn mul_preserving_exact_zero(factor: f64, magnitude: f64) -> f64 {
    if factor == 0.0 && !magnitude.is_nan() {
        factor
    } else {
        factor * magnitude
    }
}

pub(crate) fn sinpi_complex(re: f64, im: f64) -> (f64, f64) {
    let scaled_im = std::f64::consts::PI * im;
    let sin_re = sinpi_real(re);
    let cos_re = cospi_real(re);
    (
        mul_preserving_exact_zero(sin_re, scaled_im.cosh()),
        mul_preserving_exact_zero(cos_re, scaled_im.sinh()),
    )
}

pub(crate) fn cospi_complex(re: f64, im: f64) -> (f64, f64) {
    let scaled_im = std::f64::consts::PI * im;
    let cos_re = cospi_real(re);
    let neg_sin_re = -sinpi_real(re);
    (
        mul_preserving_exact_zero(cos_re, scaled_im.cosh()),
        mul_preserving_exact_zero(neg_sin_re, scaled_im.sinh()),
    )
}

#[cfg(test)]
mod tests;
