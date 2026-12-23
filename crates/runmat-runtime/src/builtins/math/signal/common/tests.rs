use super::*;
use crate::GpuGatherRetry;
use runmat_value::{ComplexTensor, IntegerComplexStorage, IntegerStorage};

fn first_unrepresentable_usize_double() -> f64 {
    if usize::BITS == 64 {
        usize::MAX as f64
    } else {
        (usize::MAX as f64) + 1.0
    }
}

#[test]
fn complex_vector_to_value_treats_near_zero_imaginary_as_real() {
    let value = complex_vector_to_value(
        vec![Complex::new(1.0, EPS / 2.0), Complex::new(2.0, -EPS / 2.0)],
        vec![1, 2],
        false,
    )
    .expect("value");

    let Value::Tensor(tensor) = value else {
        panic!("expected real tensor");
    };
    assert_eq!(tensor.shape(), [1, 2]);
    assert_eq!(tensor.materialize_f64(), vec![1.0, 2.0]);
}

#[test]
fn signal_complex_vector_parser_reads_typed_integer_storage_exactly() {
    let tensor = Tensor::new_integer(IntegerStorage::I16(vec![3, -2, 5]), vec![1, 3]).unwrap();

    let input = tensor_to_complex_vector("test", "x", tensor).expect("vector");

    assert_eq!(
        input.data,
        vec![
            Complex::new(3.0, 0.0),
            Complex::new(-2.0, 0.0),
            Complex::new(5.0, 0.0)
        ]
    );
}

#[test]
fn signal_complex_vector_parser_reads_typed_complex_integer_storage_exactly() {
    let storage = IntegerComplexStorage::new(
        IntegerStorage::I16(vec![3, -2]),
        IntegerStorage::I16(vec![4, -5]),
    )
    .unwrap();
    let tensor = ComplexTensor::new_integer(storage, vec![1, 2]).unwrap();

    let input = complex_tensor_to_complex_vector("test", "x", tensor).expect("vector");

    assert_eq!(
        input.data,
        vec![Complex::new(3.0, 4.0), Complex::new(-2.0, -5.0)]
    );
}

#[test]
fn signal_scalar_parser_reads_typed_integer_storage_exactly() {
    let tensor = Tensor::new_integer(IntegerStorage::U16(vec![7]), vec![1, 1]).unwrap();

    let scalar = parse_scalar_f64("test", "fs", &Value::Tensor(tensor)).expect("scalar");

    assert_eq!(scalar, 7.0);
}

#[test]
fn parse_nonnegative_integer_rejects_values_outside_usize_range() {
    let err = parse_nonnegative_integer("test", "n", &Value::Num((usize::MAX as f64) * 2.0))
        .expect_err("out-of-range integer should fail");

    assert!(err.message().contains("exceeds maximum supported size"));
}

#[test]
fn parse_nonnegative_integer_rejects_unrepresentable_double_boundary() {
    let err = parse_nonnegative_integer(
        "test",
        "n",
        &Value::Num(first_unrepresentable_usize_double()),
    )
    .expect_err("unrepresentable integer should fail");

    assert!(err.message().contains("exceeds maximum supported size"));
}

#[test]
fn scalar_length_arg_rejects_values_outside_usize_range() {
    let err = scalar_length_arg(Value::Num((usize::MAX as f64) * 2.0))
        .expect_err("out-of-range length should fail");

    assert!(matches!(err, WindowArgError::InvalidLength));
}

#[test]
fn scalar_length_arg_rejects_unrepresentable_double_boundary() {
    let err = scalar_length_arg(Value::Num(first_unrepresentable_usize_double()))
        .expect_err("unrepresentable length should fail");

    assert!(matches!(err, WindowArgError::InvalidLength));
}

#[test]
fn scalar_length_arg_reads_typed_integer_storage_exactly() {
    let tensor = Tensor::new_integer(IntegerStorage::U16(vec![4]), vec![1, 1]).unwrap();

    let len = scalar_length_arg(Value::Tensor(tensor)).expect("valid length");

    assert_eq!(len, 4);
}

#[test]
fn scalar_length_arg_accepts_valid_scalar_length() {
    let len = scalar_length_arg(Value::Num(4.0)).expect("valid length");

    assert_eq!(len, 4);
}

#[test]
fn periodic_window_rejects_length_increment_overflow() {
    if usize::BITS != 64 {
        return;
    }
    let error = parse_window_options(
        Value::Int(runmat_value::IntValue::U64(u64::MAX)),
        &[Value::from("periodic")],
        true,
    )
    .expect_err("periodic effective length must not overflow");

    assert!(matches!(error, WindowArgError::InvalidLength));
}

#[test]
fn window_controls_decode_scalar_text_once_and_reject_invalid_roles() {
    use runmat_value::{CharArray, StringArray};
    let single = Value::StringArray(StringArray::new(vec!["single".into()], vec![1, 1]).unwrap());
    let periodic = Value::CharArray(CharArray::new_row("periodic"));
    let controls = parse_window_controls(&[periodic, single], true).unwrap();
    assert_eq!(controls.sampling, WindowSampling::Periodic);
    assert_eq!(controls.output_type, WindowOutputType::Single);
    let misplaced = parse_window_controls(&[Value::from("single"), Value::from("periodic")], true);
    assert!(matches!(misplaced, Err(WindowArgError::UnknownOption(_))));
    let multirow = Value::CharArray(
        CharArray::from_unicode_scalars("periodic".chars().collect(), 2, 4).unwrap(),
    );
    assert!(matches!(
        parse_window_controls(&[multirow], true),
        Err(WindowArgError::InvalidOptionType)
    ));
}

#[test]
fn window_host_capacity_overflow_preserves_original_resource_cause() {
    use runmat_builtins::{BLACKMAN_ERROR_INTERNAL, HAMMING_ERROR_INTERNAL, HANN_ERROR_INTERNAL};
    let options = WindowOptions {
        len: usize::MAX,
        sampling: WindowSampling::Symmetric,
        output_type: WindowOutputType::Double,
    };
    let WindowArgError::Allocation(cause) = futures::executor::block_on(window_tensor(
        options,
        |_, _| panic!("capacity overflow must precede coefficients"),
        &mut SignalCooperation::new(None, "hann"),
    ))
    .expect("capacity validation is a domain failure")
    .expect_err("impossible host vector capacity") else {
        panic!("expected original allocation error");
    };
    for (builtin, descriptor) in [
        ("blackman", &BLACKMAN_ERROR_INTERNAL),
        ("hamming", &HAMMING_ERROR_INTERNAL),
        ("hann", &HANN_ERROR_INTERNAL),
    ] {
        let synthetic = Vec::<f64>::new()
            .try_reserve_exact(usize::MAX)
            .expect_err("impossible host vector capacity");
        let error = window_allocation_error(builtin, descriptor, synthetic);
        assert_eq!(error.identifier(), descriptor.identifier);
        assert_eq!(error.gpu_gather_retry, GpuGatherRetry::Never);
        let source = error.source.as_ref().expect("typed allocation cause");
        assert!(source
            .as_ref()
            .downcast_ref::<std::collections::TryReserveError>()
            .is_some());
    }
    assert!(!cause.to_string().is_empty());
}

#[test]
fn gpu_vector_len_reports_zero_for_empty_vector_shape() {
    let handle = runmat_accelerate_api::test_support::TestAllocationOwner::new()
        .allocate_zeroed(
            vec![1, 0],
            runmat_accelerate_api::NumericElementType::F64,
            runmat_accelerate_api::GpuTensorStorage::Real,
        )
        .expect("admit owned fixture")
        .handle;
    let len = gpu_vector_len("test", "x", &handle).expect("vector length");
    assert_eq!(len, 0);
}
