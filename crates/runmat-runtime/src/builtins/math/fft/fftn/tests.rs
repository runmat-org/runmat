use super::*;
use crate::builtins::math::fft::fft::fft_complex_tensor;
use futures::executor::block_on;
use runmat_value::Tensor;

fn error_message(error: crate::RuntimeError) -> String {
    error.message().to_string()
}

fn error_identifier(error: &crate::RuntimeError) -> Option<&str> {
    error.identifier()
}

#[test]
fn fftn_descriptor_signatures_and_errors() {
    let builtin =
        runmat_builtins::builtin_catalog_entry_by_name(BUILTIN_NAME).expect("fftn builtin");
    let descriptor = builtin.descriptor;
    let labels: Vec<&str> = descriptor.signatures.iter().map(|sig| sig.label).collect();
    assert!(labels.contains(&"Y = fftn(X)"));
    assert!(labels.contains(&"Y = fftn(X, SIZE)"));
    assert!(descriptor
        .errors
        .iter()
        .any(|err| err.code == "RM.FFTN.INVALID_SIZE"));
}

#[test]
fn fftn_matches_sequential_fft_on_3d() {
    let input = Tensor::new((1..=8).map(|v| v as f64).collect(), vec![2, 2, 2]).unwrap();
    let complex = value_to_complex_tensor(Value::Tensor(input), BUILTIN_NAME).unwrap();
    let got = fftn_complex_tensor(complex.clone(), None).unwrap();

    let a = fft_complex_tensor(complex, None, Some(1)).unwrap();
    let b = fft_complex_tensor(a, None, Some(2)).unwrap();
    let expect = fft_complex_tensor(b, None, Some(3)).unwrap();

    assert_eq!(got.shape(), expect.shape());
    for (lhs, rhs) in got
        .materialize_f64()
        .iter()
        .zip(expect.materialize_f64().iter())
    {
        assert!((lhs.0 - rhs.0).abs() < 1e-12);
        assert!((lhs.1 - rhs.1).abs() < 1e-12);
    }
}

#[test]
fn fftn_rejects_invalid_argument_count() {
    let err = parse_fftn_sizes(
        crate::call::FunctionArgumentView::from_slice(&[Value::Num(2.0), Value::Num(3.0)]),
        2,
    )
    .unwrap_err();
    assert_eq!(error_identifier(&err), FFTN_ERROR_ARG_COUNT.identifier);
    assert!(error_message(err).contains(FFTN_ERROR_ARG_COUNT.message));
}

#[test]
fn fftn_rejects_invalid_size_argument() {
    let err = parse_fftn_sizes(
        crate::call::FunctionArgumentView::from_slice(&[Value::from("bad")]),
        2,
    )
    .unwrap_err();
    assert_eq!(error_identifier(&err), FFTN_ERROR_INVALID_SIZE.identifier);
    assert!(error_message(err).contains(FFTN_ERROR_INVALID_SIZE.message));
}

#[test]
fn fftn_integer_contract_validates_documented_size_vectors() {
    let builtin =
        runmat_builtins::builtin_catalog_entry_by_name(BUILTIN_NAME).expect("fftn builtin");
    assert_eq!(builtin.integer_capabilities.len(), 4);
    assert_eq!(builtin.extensions.len(), 3);

    let logical_sizes =
        runmat_value::LogicalArray::new(vec![1, 1], vec![1, 2]).expect("logical size vector");
    block_on(fftn_builtin(
        Value::Int(runmat_value::IntValue::I16(4)),
        crate::builtins::common::test_support::builtin_arguments(vec![Value::LogicalArray(
            logical_sizes,
        )]),
    ))
    .expect("documented logical SIZE vector");

    let matrix = Tensor::new(vec![1.0, 1.0, 1.0, 1.0], vec![2, 2]).unwrap();
    let error = block_on(fftn_builtin(
        Value::Num(1.0),
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Tensor(matrix)]),
    ))
    .expect_err("SIZE matrix must be rejected");
    assert_eq!(error.identifier(), FFTN_ERROR_INVALID_SIZE.identifier);

    let zero = Tensor::new(vec![1.0, 0.0], vec![1, 2]).unwrap();
    let error = block_on(fftn_builtin(
        Value::Num(1.0),
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Tensor(zero)]),
    ))
    .expect_err("zero SIZE must be rejected");
    assert_eq!(error.identifier(), FFTN_ERROR_INVALID_SIZE.identifier);
}

#[test]
fn fftn_short_size_and_wide_data_extensions_gate_independently() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
    let short = block_on(fftn_builtin(
        Value::Num(1.0),
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Int(
            runmat_value::IntValue::U16(2),
        )]),
    ))
    .expect_err("short SIZE must gate");
    assert_eq!(
        short.identifier(),
        Some("RunMat:compatibility:FftnShortSizeExtension")
    );

    let wide = Tensor::new_integer(runmat_value::IntegerStorage::I64(vec![1]), vec![1, 1]).unwrap();
    let error = block_on(fftn_builtin(
        Value::Tensor(wide),
        crate::builtins::common::test_support::builtin_arguments(Vec::new()),
    ))
    .expect_err("wide data must gate");
    assert_eq!(
        error.identifier(),
        Some("RunMat:compatibility:FftnWideIntegerDataExtension")
    );
}
