use super::*;
use futures::executor::block_on;
use runmat_value::{ComplexTensor, IntegerComplexStorage, IntegerStorage, Tensor};

fn row(values: &[f64]) -> Value {
    Value::Tensor(Tensor::new(values.to_vec(), vec![1, values.len()]).expect("tensor"))
}

fn int_row(storage: IntegerStorage) -> Value {
    let len = storage.len();
    let tensor = Tensor::new_integer(storage, vec![1, len]).expect("integer tensor");
    Value::Tensor(tensor)
}

#[test]
fn interp1q_linearly_interpolates() {
    let out = block_on(interp1q_builtin(
        row(&[1.0, 2.0, 3.0]),
        row(&[10.0, 20.0, 40.0]),
        row(&[1.5, 2.5]),
    ))
    .expect("interp1q");
    let Value::Tensor(tensor) = out else {
        panic!("expected tensor");
    };
    assert_eq!(tensor.shape(), &[1, 2]);
    assert_eq!(tensor.materialize_f64(), vec![15.0, 30.0]);
}

#[test]
fn interp1q_reads_typed_integer_x_v_and_query_exactly() {
    let args = || {
        (
            int_row(IntegerStorage::I16(vec![1, 2, 3])),
            int_row(IntegerStorage::U16(vec![10, 20, 40])),
            int_row(IntegerStorage::I16(vec![1, 2])),
        )
    };
    let (x, v, xq) = args();
    let error =
        block_on(interp1q_builtin(x, v, xq)).expect_err("compatible mode rejects integer samples");
    assert_eq!(
        error.identifier(),
        INTERP1Q_INTEGER_DATA_EXTENSION.error_identifier
    );
    let _guard = crate::compatibility::push_runmat_extensions_enabled(true);
    let (x, v, xq) = args();
    let out = block_on(interp1q_builtin(x, v, xq)).expect("RunMat interp1q");
    let Value::Tensor(tensor) = out else {
        panic!("expected tensor");
    };
    assert_eq!(tensor.materialize_f64(), vec![10.0, 20.0]);
}

#[test]
fn interp1q_rejects_typed_complex_integer_inputs() {
    let typed_complex = || {
        Value::ComplexTensor(
            ComplexTensor::new_integer(
                IntegerComplexStorage::new(
                    IntegerStorage::U64(vec![u64::MAX]),
                    IntegerStorage::U64(vec![1]),
                )
                .expect("storage"),
                vec![1, 1],
            )
            .expect("tensor"),
        )
    };

    for (x, v, xq, extension) in [
        (
            typed_complex(),
            row(&[1.0]),
            row(&[1.0]),
            &INTERP1Q_INTEGER_DATA_EXTENSION,
        ),
        (
            row(&[1.0]),
            typed_complex(),
            row(&[1.0]),
            &INTERP1Q_INTEGER_DATA_EXTENSION,
        ),
        (
            row(&[1.0]),
            row(&[1.0]),
            typed_complex(),
            &INTERP1Q_INTEGER_QUERY_EXTENSION,
        ),
    ] {
        let err = block_on(interp1q_builtin(x.clone(), v.clone(), xq.clone()))
            .expect_err("compatible mode must reject the declared integer extension");
        assert_eq!(err.identifier(), extension.error_identifier);
        let _guard = crate::compatibility::push_runmat_extensions_enabled(true);
        let err = block_on(interp1q_builtin(x, v, xq))
            .expect_err("typed complex integer input must reject");
        assert!(err.message().contains("complex numbers with integer types"));
    }
}

#[test]
fn interp1q_out_of_range_returns_nan() {
    let out = block_on(interp1q_builtin(
        row(&[1.0, 2.0]),
        row(&[10.0, 20.0]),
        Value::Num(3.0),
    ))
    .expect("interp1q");
    let Value::Num(value) = out else {
        panic!("expected scalar");
    };
    assert!(value.is_nan());
}

#[test]
fn interp1q_matrix_values_return_query_length_by_series_shape() {
    let x = row(&[1.0, 2.0, 3.0]);
    let v = Value::Tensor(
        Tensor::new(
            vec![
                10.0, 20.0, 40.0, //
                100.0, 200.0, 400.0,
            ],
            vec![3, 2],
        )
        .expect("matrix values"),
    );
    let xq = Value::Tensor(Tensor::new(vec![1.5, 2.5], vec![2, 1]).expect("query"));
    let out = block_on(interp1q_builtin(x, v, xq)).expect("interp1q");
    let Value::Tensor(tensor) = out else {
        panic!("expected tensor");
    };
    assert_eq!(tensor.shape(), &[2, 2]);
    assert_eq!(tensor.materialize_f64(), vec![15.0, 30.0, 150.0, 300.0]);
}

#[test]
fn interp1q_interpolates_complex_vector_values() {
    let v = Value::ComplexTensor(
        ComplexTensor::new(vec![(10.0, 1.0), (20.0, 3.0), (40.0, 7.0)], vec![3, 1])
            .expect("complex values"),
    );
    let out =
        block_on(interp1q_builtin(row(&[1.0, 2.0, 3.0]), v, row(&[1.5, 2.5]))).expect("interp1q");
    let Value::ComplexTensor(tensor) = out else {
        panic!("expected complex tensor");
    };
    assert_eq!(tensor.shape(), &[1, 2]);
    assert_eq!(tensor.materialize_f64(), vec![(15.0, 2.0), (30.0, 5.0)]);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn interp1q_complex_values_preserve_rank_zero_and_rank_one_query_projection() {
    let values = || {
        Value::ComplexTensor(
            ComplexTensor::new(vec![(10.0, 1.0), (20.0, 3.0), (40.0, 7.0)], vec![3, 1]).unwrap(),
        )
    };
    let scalar = block_on(interp1q_builtin(
        row(&[1.0, 2.0, 3.0]),
        values(),
        Value::Tensor(Tensor::new(vec![1.5], Vec::new()).unwrap()),
    ))
    .expect("rank-zero complex interpolation query");
    assert_eq!(scalar, Value::Complex(15.0, 2.0));

    let Value::ComplexTensor(vector) = block_on(interp1q_builtin(
        row(&[1.0, 2.0, 3.0]),
        values(),
        Value::Tensor(Tensor::new(vec![1.5, 2.5], vec![2]).unwrap()),
    ))
    .expect("rank-one complex interpolation query") else {
        panic!("expected rank-one complex tensor");
    };
    assert_eq!(vector.shape(), &[2]);
    assert_eq!(vector.materialize_f64(), vec![(15.0, 2.0), (30.0, 5.0)]);
}

#[test]
fn interp1q_complex_out_of_range_returns_complex_nan() {
    let v = Value::ComplexTensor(
        ComplexTensor::new(vec![(10.0, 1.0), (20.0, 3.0)], vec![2, 1]).expect("complex values"),
    );
    let out = block_on(interp1q_builtin(row(&[1.0, 2.0]), v, Value::Num(3.0))).expect("interp1q");
    let Value::Complex(re, im) = out else {
        panic!("expected complex scalar");
    };
    assert!(re.is_nan());
    assert!(im.is_nan());
}

#[test]
fn interp1q_complex_matrix_values_return_query_length_by_series_shape() {
    let v = Value::ComplexTensor(
        ComplexTensor::new(
            vec![
                (10.0, 1.0),
                (20.0, 3.0),
                (40.0, 7.0),
                (100.0, -1.0),
                (200.0, -3.0),
                (400.0, -7.0),
            ],
            vec![3, 2],
        )
        .expect("complex matrix values"),
    );
    let xq = Value::Tensor(Tensor::new(vec![1.5, 2.5], vec![2, 1]).expect("query"));
    let out = block_on(interp1q_builtin(row(&[1.0, 2.0, 3.0]), v, xq)).expect("interp1q");
    let Value::ComplexTensor(tensor) = out else {
        panic!("expected complex tensor");
    };
    assert_eq!(tensor.shape(), &[2, 2]);
    assert_eq!(
        tensor.materialize_f64(),
        vec![(15.0, 2.0), (30.0, 5.0), (150.0, -2.0), (300.0, -5.0)]
    );
}

#[test]
fn interp1q_accepts_zero_imaginary_complex_coordinates() {
    let x = Value::ComplexTensor(
        ComplexTensor::new(vec![(1.0, 0.0), (2.0, 0.0), (3.0, 0.0)], vec![3, 1])
            .expect("complex x"),
    );
    let xq = Value::Complex(1.5, 0.0);
    let out = block_on(interp1q_builtin(x, row(&[10.0, 20.0, 40.0]), xq)).expect("interp1q");
    let Value::Num(value) = out else {
        panic!("expected scalar");
    };
    assert_eq!(value, 15.0);
}

#[test]
fn interp1q_rejects_nonreal_complex_coordinates() {
    let err = block_on(interp1q_builtin(
        Value::ComplexTensor(
            ComplexTensor::new(vec![(1.0, 0.0), (2.0, 1.0)], vec![2, 1]).expect("complex x"),
        ),
        row(&[10.0, 20.0]),
        Value::Num(1.5),
    ))
    .expect_err("nonreal x should fail");
    assert_eq!(err.identifier(), ERROR_INVALID_INPUT.identifier);
}

#[test]
fn interp1q_rejects_unsorted_x() {
    let err = block_on(interp1q_builtin(
        row(&[2.0, 1.0]),
        row(&[20.0, 10.0]),
        Value::Num(1.5),
    ))
    .expect_err("unsorted x should fail");
    assert_eq!(err.identifier(), ERROR_INVALID_INPUT.identifier);
}
