use super::*;
use futures::executor::block_on;
use runmat_builtins::PCHIP_DESCRIPTOR;
use runmat_value::Tensor;

fn row(values: &[f64]) -> Value {
    Value::Tensor(Tensor::new(values.to_vec(), vec![1, values.len()]).expect("tensor"))
}

#[test]
fn pchip_three_arg_evaluates_monotone_data() {
    let value = block_on(pchip_builtin(
        row(&[1.0, 2.0, 3.0, 4.0]),
        row(&[0.0, 1.0, 1.5, 1.75]),
        crate::builtins::common::test_support::builtin_arguments(vec![row(&[1.5, 2.5, 3.5])]),
    ))
    .expect("pchip");
    let Value::Tensor(tensor) = value else {
        panic!("expected tensor");
    };
    assert!(tensor
        .materialize_f64()
        .windows(2)
        .all(|pair| pair[1] >= pair[0]));
}

#[test]
fn pchip_documented_example_has_checked_values_and_class() {
    let value = block_on(pchip_builtin(
        row(&[1.0, 2.0, 3.0]),
        row(&[1.0, 4.0, 9.0]),
        crate::builtins::common::test_support::builtin_arguments(vec![row(&[1.5, 2.5])]),
    ))
    .expect("pchip values");
    let Value::Tensor(output) = value else {
        panic!("vector query must return a double tensor");
    };
    assert_eq!(output.materialize_f64(), vec![2.28125, 6.21875]);
}

#[test]
fn pchip_uses_last_sample_axis_and_component_leading_output() {
    let data = (0..4)
        .flat_map(|sample| (0..6).map(move |component| (component * 100 + sample) as f64))
        .collect();
    let value = block_on(pchip_builtin(
        row(&[1.0, 2.0, 3.0, 4.0]),
        Value::Tensor(Tensor::new(data, vec![2, 3, 4]).unwrap()),
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Tensor(
            Tensor::new(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]).unwrap(),
        )]),
    ))
    .expect("array-valued pchip");
    let Value::Tensor(output) = value else {
        panic!("array-valued pchip must return a tensor");
    };
    assert_eq!(output.shape(), vec![2, 3, 2, 2]);
    let values = output.materialize_f64();
    for query in 0..4 {
        for component in 0..6 {
            assert_eq!(
                values[component + query * 6],
                (component * 100 + query) as f64
            );
        }
    }
}

#[test]
fn pchip_descriptor_signatures_cover_surface() {
    let labels: Vec<&str> = PCHIP_DESCRIPTOR
        .signatures
        .iter()
        .map(|signature| signature.label)
        .collect();
    assert!(labels.contains(&"pp = pchip(X, Y)"));
    assert!(labels.contains(&"Vq = pchip(X, Y, Xq)"));
}

#[test]
fn pchip_descriptor_errors_have_stable_codes() {
    let codes: Vec<&str> = PCHIP_DESCRIPTOR
        .errors
        .iter()
        .map(|error| error.code)
        .collect();
    assert!(codes.contains(&"RM.PCHIP.INVALID_ARGUMENT"));
    assert!(codes.contains(&"RM.PCHIP.INVALID_INPUT"));
    assert!(codes.contains(&"RM.PCHIP.INTERNAL"));
}

#[test]
fn pchip_too_many_args_uses_stable_identifier() {
    let err = block_on(pchip_builtin(
        row(&[1.0, 2.0]),
        row(&[1.0, 4.0]),
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Num(1.5),
            Value::Num(2.5),
        ]),
    ))
    .expect_err("expected pchip argument error");
    assert_eq!(err.identifier(), PCHIP_ERROR_INVALID_ARGUMENT.identifier);
}
