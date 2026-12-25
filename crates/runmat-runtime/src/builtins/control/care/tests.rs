use super::*;
use futures::executor::block_on;

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn one_state_standard_solution_satisfies_riccati_residual_and_stability() {
    // A=-1, B=1, Q=1, R=1. The stabilizing CARE root is sqrt(2)-1,
    // gain equals that root, and the closed-loop pole is -sqrt(2).
    let _outputs = crate::output_count::push_output_count(Some(3)).expect("output-count scope");
    let outputs = block_on(care_builtin(
        None,
        Value::Num(-1.0),
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Num(1.0),
            Value::Num(1.0),
            Value::Num(1.0),
        ]),
    ))
    .expect("standard CARE");
    let Value::OutputList(values) = outputs else {
        panic!("three CARE outputs");
    };
    let Value::Tensor(solution) = &values[0] else {
        panic!("matrix output");
    };
    let x = solution.as_f64_slice().expect("double solution")[0];
    assert!((-2.0 * x - x * x + 1.0).abs() < 1e-8);
    let Value::Tensor(poles) = &values[1] else {
        panic!("pole column");
    };
    let Value::Tensor(gain) = &values[2] else {
        panic!("gain matrix");
    };
    assert!((gain.as_f64_slice().unwrap()[0] - x).abs() < 1e-8);
    assert!((poles.as_f64_slice().unwrap()[0] - (-1.0 - x)).abs() < 1e-8);
    assert!(poles.as_f64_slice().unwrap()[0] < 0.0);

    // CARE is an equation solver, not a nonnegative-cost constraint.
    // Negative R and negative Q each have a real stabilizing branch here.
    for (q, r, expected) in [
        (1.0, -1.0, 2.0 - 3.0_f64.sqrt()),
        (-1.0, 1.0, -2.0 + 3.0_f64.sqrt()),
    ] {
        let output = block_on(care_builtin(
            None,
            Value::Num(-2.0),
            crate::builtins::common::test_support::builtin_arguments(vec![
                Value::Num(1.0),
                Value::Num(q),
                Value::Num(r),
            ]),
        ))
        .expect("standard indefinite CARE has a stabilizing solution");
        let Value::OutputList(values) = output else {
            panic!("three CARE outputs");
        };
        let Value::Tensor(solution) = &values[0] else {
            panic!("matrix solution");
        };
        let x = solution.as_f64_slice().unwrap()[0];
        assert!((x - expected).abs() < 1e-8);
        assert!((-4.0 * x - x * x / r + q).abs() < 1e-8);
        let Value::Tensor(poles) = &values[1] else {
            panic!("pole column");
        };
        let Value::Tensor(gain) = &values[2] else {
            panic!("gain matrix");
        };
        let gain = gain.as_f64_slice().unwrap()[0];
        assert!((gain - x / r).abs() < 1e-8);
        assert!((poles.as_f64_slice().unwrap()[0] - (-2.0 - gain)).abs() < 1e-8);
        assert!(poles.as_f64_slice().unwrap()[0] < 0.0);
    }
}
