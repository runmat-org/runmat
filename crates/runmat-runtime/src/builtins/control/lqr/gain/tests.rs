use super::*;

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn shared_gain_solve_pivots_all_rhs_without_a_memory_policy_threshold() {
    for (mut denominator, mut rhs, expected) in [
        (
            [0.0, 1.0, 2.0, 3.0],
            [4.0, 7.0, 8.0, 15.0],
            [1.0, 2.0, 3.0, 4.0],
        ),
        (
            [1.0e-100, 0.0, 0.0, 1.0e100],
            [2.0e-100, 3.0e100, 4.0e-100, 5.0e100],
            [2.0, 3.0, 4.0, 5.0],
        ),
    ] {
        solve_in_place(
            &mut denominator,
            &mut rhs,
            2,
            2,
            RiccatiApi::Care,
            || Ok(()),
        )
        .unwrap();
        for (actual, expected) in rhs.into_iter().zip(expected) {
            assert!((actual - expected).abs() < 1.0e-12);
        }
    }
}
