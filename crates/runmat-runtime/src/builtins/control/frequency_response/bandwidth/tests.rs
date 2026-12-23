use num_complex::Complex64;
use num_traits::ToPrimitive;

use super::{crossing, polynomial};

fn real(value: f64) -> Complex64 {
    Complex64::new(value, 0.0)
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn algebraic_crossing_finds_narrow_notch_and_discrete_lowpass() {
    // A fixed 200-point logarithmic grid can miss this notch entirely.
    let notch = crossing::equation(
        &[real(1.0), real(2.0e-4), real(1.0)],
        &[real(1.0), real(2.0e-2), real(1.0)],
        false,
        10.0_f64.powf(-3.0 / 20.0),
        None,
    )
    .unwrap();
    let first = notch.first_positive_root(None).unwrap().unwrap();
    let frequency = first.upper.to_f64().unwrap();
    assert!(frequency > 0.9 && frequency < 1.0);
    assert_eq!(
        notch
            .sign_at(&polynomial::binary(1.0).unwrap(), None)
            .unwrap(),
        -1
    );
    let point = Complex64::new(0.0, frequency);
    let numerator = point * point + real(2.0e-4) * point + real(1.0);
    let denominator = point * point + real(2.0e-2) * point + real(1.0);
    let ratio = (numerator / denominator).norm();
    assert!((ratio - 10.0_f64.powf(-3.0 / 20.0)).abs() < 1.0e-8);

    // H(z)=(1-a)/(z-a), a=1/2: unit DC gain and a finite Nyquist drop.
    let discrete = crossing::equation(
        &[real(0.5)],
        &[real(1.0), real(-0.5)],
        true,
        10.0_f64.powf(-3.0 / 20.0),
        None,
    )
    .unwrap();
    let first = discrete.first_positive_root(None).unwrap().unwrap();
    let parameter = first.upper.to_f64().unwrap();
    assert!(parameter > 0.3 && parameter < 0.5);
    assert_eq!(
        discrete
            .sign_at(&polynomial::binary(parameter * 2.0).unwrap(), None)
            .unwrap(),
        -1
    );
    let angle = 2.0 * parameter.atan();
    let point = Complex64::new(angle.cos(), angle.sin());
    let ratio = (real(0.5) / (point - real(0.5))).norm();
    assert!((ratio - 10.0_f64.powf(-3.0 / 20.0)).abs() < 1.0e-10);

    let constant = crossing::equation(
        &[real(1.0)],
        &[real(1.0)],
        false,
        10.0_f64.powf(-3.0 / 20.0),
        None,
    )
    .unwrap();
    assert!(constant.first_positive_root(None).unwrap().is_none());
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn represented_large_crossing_is_not_false_infinity() {
    let one = polynomial::binary(1.0).unwrap();
    let tiny = polynomial::binary(1.0e-308).unwrap();
    let equation =
        polynomial::CrossingPolynomial::new(vec![one.clone(), &one - &tiny, -tiny]).unwrap();
    let first = equation.first_positive_root(None).unwrap().unwrap();
    let frequency = first.upper.to_f64().unwrap();
    assert!(frequency.is_finite() && frequency > 9.0e307);

    // A removable squared factor at x=1 is a contact, not a -3dB drop;
    // the first actual descending crossing is the simple root at x=2.
    let contact_then_drop = polynomial::CrossingPolynomial::new(
        [2.0, -5.0, 4.0, -1.0]
            .into_iter()
            .map(|value| polynomial::binary(value).unwrap())
            .collect(),
    )
    .unwrap();
    let first = contact_then_drop
        .first_positive_root(None)
        .unwrap()
        .unwrap();
    assert!(first.lower <= polynomial::binary(2.0).unwrap());
    assert!(first.upper >= polynomial::binary(2.0).unwrap());
    assert_eq!(
        contact_then_drop
            .sign_at(&polynomial::binary(3.0).unwrap(), None)
            .unwrap(),
        -1
    );

    let tangent_only = polynomial::CrossingPolynomial::new(
        [1.0, -2.0, 1.0]
            .into_iter()
            .map(|value| polynomial::binary(value).unwrap())
            .collect(),
    )
    .unwrap();
    assert!(tangent_only.first_positive_root(None).unwrap().is_none());
}
