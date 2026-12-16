use super::*;
use futures::executor::block_on;

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn scalar_dare_solution_has_small_residual_and_stable_closed_loop() {
    // A=B=Q=R=1. Positive stabilizing root solves S²-S-1=0;
    // K=S/(1+S), and |A-BK|<1.
    let _outputs = crate::output_count::push_output_count(Some(3)).expect("output-count scope");
    let outputs = block_on(dlqr_builtin(
        None,
        Value::Num(1.0),
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Num(1.0),
            Value::Num(1.0),
            Value::Num(1.0),
        ]),
    ))
    .expect("standard DARE");
    let Value::OutputList(values) = outputs else {
        panic!("three DARE outputs");
    };
    let Value::Tensor(k) = &values[0] else {
        panic!("gain matrix");
    };
    let gain = k.as_f64_slice().expect("double gain")[0];
    let Value::Tensor(s) = &values[1] else {
        panic!("Riccati matrix");
    };
    let Value::Tensor(poles) = &values[2] else {
        panic!("pole column");
    };
    let solution = s.as_f64_slice().unwrap()[0];
    let expected_s = (1.0 + 5.0_f64.sqrt()) / 2.0;
    assert!((gain - expected_s / (1.0 + expected_s)).abs() < 1e-8);
    assert!((solution * solution - solution - 1.0).abs() < 1e-8);
    assert!((poles.as_f64_slice().unwrap()[0] - (1.0 - gain)).abs() < 1e-8);
    assert!(poles.as_f64_slice().unwrap()[0].abs() < 1.0);
}
