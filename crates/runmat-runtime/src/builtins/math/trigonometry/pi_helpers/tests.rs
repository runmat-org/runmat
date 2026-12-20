use super::*;

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn sinpi_exact_half_turns() {
    assert_eq!(sinpi_real(0.0), 0.0);
    assert_eq!(sinpi_real(0.5), 1.0);
    assert_eq!(sinpi_real(1.0), 0.0);
    assert_eq!(sinpi_real(1.5), -1.0);
    assert_eq!(sinpi_real(-0.5), -1.0);
    assert_eq!(sinpi_real(-1.0), 0.0);
    assert_eq!(sinpi_real(9_007_199_254_740_991.0), 0.0);
    assert_eq!(sinpi_real(9_007_199_254_740_992.0), 0.0);
    assert_eq!(sinpi_real(1.0e300), 0.0);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn cospi_exact_half_turns() {
    assert_eq!(cospi_real(0.0), 1.0);
    assert_eq!(cospi_real(0.5), 0.0);
    assert_eq!(cospi_real(1.0), -1.0);
    assert_eq!(cospi_real(1.5), 0.0);
    assert_eq!(cospi_real(-0.5), 0.0);
    assert_eq!(cospi_real(-1.0), -1.0);
    assert_eq!(cospi_real(9_007_199_254_740_991.0), -1.0);
    assert_eq!(cospi_real(9_007_199_254_740_992.0), 1.0);
    assert_eq!(cospi_real(1.0e300), 1.0);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn complex_exact_zero_factors_survive_overflowing_imaginary_scale() {
    let (re, im) = sinpi_complex(0.0, f64::INFINITY);
    assert_eq!(re, 0.0);
    assert!(im.is_infinite() && im.is_sign_positive());

    let (re, im) = sinpi_complex(0.5, f64::INFINITY);
    assert!(re.is_infinite() && re.is_sign_positive());
    assert_eq!(im, 0.0);

    let (re, im) = cospi_complex(0.5, f64::INFINITY);
    assert_eq!(re, 0.0);
    assert!(im.is_infinite() && im.is_sign_negative());

    let (re, im) = cospi_complex(1.0, 1.0e300);
    assert!(re.is_infinite() && re.is_sign_negative());
    assert_eq!(im, -0.0);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn real_nonfinite_inputs_return_nan() {
    assert!(sinpi_real(f64::NAN).is_nan());
    assert!(sinpi_real(f64::INFINITY).is_nan());
    assert!(sinpi_real(f64::NEG_INFINITY).is_nan());
    assert!(cospi_real(f64::NAN).is_nan());
    assert!(cospi_real(f64::INFINITY).is_nan());
    assert!(cospi_real(f64::NEG_INFINITY).is_nan());
}
