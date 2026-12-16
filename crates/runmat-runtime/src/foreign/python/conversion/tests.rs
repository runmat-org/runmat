use super::*;

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn python_arrays_preserve_rank_and_share_live_numeric_allocations() {
    let wide = (1_u64 << 53) + 1;
    for shape in [Vec::new(), vec![1]] {
        let tensor = Tensor::new_integer(IntegerStorage::U64(vec![wide]), shape.clone()).unwrap();
        let address = NumericOwner(tensor.host_buffer().clone()).address();
        let PythonValue::Array(array) = value_to_python(Value::Tensor(tensor)).unwrap() else {
            panic!("expected Python array");
        };
        assert_eq!(array.shape, shape);
        assert_eq!(array.dtype, PythonDType::Uint64);
        assert!(array.read_only && array.column_major);
        assert_eq!(array.owner.address(), address);
        assert_eq!(array.owner.copy_bytes(), wide.to_ne_bytes());

        let tensor = ComplexTensor::new(vec![(7.0, -3.0)], shape.clone()).unwrap();
        let ComplexStorage::F64(buffer) = tensor.complex_storage() else {
            panic!("expected double complex storage");
        };
        let address = ComplexF64Owner(buffer.clone()).address();
        let PythonValue::Array(array) = value_to_python(Value::ComplexTensor(tensor)).unwrap()
        else {
            panic!("expected Python complex array");
        };
        assert_eq!(array.shape, shape);
        assert_eq!(array.dtype, PythonDType::Complex128);
        assert!(array.read_only && array.column_major);
        assert_eq!(array.owner.address(), address);
        assert_eq!(
            array.owner.copy_bytes(),
            [7.0_f64.to_ne_bytes(), (-3.0_f64).to_ne_bytes()].concat(),
        );
    }
}

#[test]
fn python_conversion_rejects_nested_transient_sequences_before_recursion() {
    let nested = Value::Cell(
        runmat_value::CellArray::new(vec![Value::output_list(Vec::new())], 1, 1)
            .expect("nested cell"),
    );
    let error = value_to_python(nested).expect_err("transient sequence must not cross Python");
    assert_eq!(
        error.identifier(),
        Some("RunMat:TransientSequenceNotPortable")
    );
}

#[test]
fn python_conversion_rejects_typed_structure_arrays_without_reclassifying_cells() {
    let mut first = runmat_value::UnboundedStructValueBuilder::new();
    first.insert("payload", Value::Num(1.0));
    let mut second = runmat_value::UnboundedStructValueBuilder::new();
    second.insert("payload", Value::Num(2.0));
    let second = second.finish();
    let first = first.finish();
    let array = runmat_value::StructArray::with_fields(
        vec!["payload".into()],
        vec![first.clone(), second.clone()],
        vec![1, 2],
    )
    .expect("structure array");
    let error = value_to_python(Value::StructArray(array))
        .expect_err("unshaped Python tuples must not represent structure arrays");
    assert!(error
        .message()
        .contains("shape-preserving Python conversion"));

    let cell =
        runmat_value::CellArray::new(vec![Value::Struct(first), Value::Struct(second)], 1, 2)
            .expect("cell of structures");
    let PythonValue::Tuple(values) = value_to_python(Value::Cell(cell)).expect("cell") else {
        panic!("expected Python tuple");
    };
    assert_eq!(values.len(), 2);
    assert!(values
        .iter()
        .all(|value| matches!(value, PythonValue::Dict(_))));
}

#[test]
fn datetime_scalar_uses_python_datetime_components() {
    let date = NaiveDate::from_ymd_opt(2026, 8, 27)
        .unwrap()
        .and_hms_micro_opt(12, 34, 56, 654_321)
        .unwrap();
    let tensor = Tensor::new(
        vec![crate::builtins::datetime::datenum_from_naive(date)],
        vec![1, 1],
    )
    .unwrap();
    let value = crate::builtins::datetime::datetime_object_from_serial_tensor(
        None,
        tensor,
        "dd-MMM-yyyy HH:mm:ss",
    )
    .unwrap();
    let PythonValue::DateTime(converted) = value_to_python(value).unwrap() else {
        panic!("expected Python datetime");
    };
    assert_eq!(
        (converted.year, converted.month, converted.day),
        (2026, 8, 27)
    );
    assert_eq!(
        (converted.hour, converted.minute, converted.second),
        (12, 34, 56)
    );
    assert!(converted.microsecond.abs_diff(654_321) <= 10);
}

#[test]
fn python_temporal_values_convert_to_runmat_objects_with_documented_precision() {
    let value = value_from_python(
        PythonValue::DateTime(PythonDateTime {
            year: 1969,
            month: 12,
            day: 31,
            hour: 23,
            minute: 59,
            second: 59,
            microsecond: 123_456,
        }),
        None,
    )
    .unwrap();
    let Value::Object(object) = value else {
        panic!("expected datetime object");
    };
    let serial = crate::builtins::datetime::serial_tensor_for_object(&object).unwrap();
    let round_trip =
        crate::builtins::datetime::naive_from_datenum(serial.materialize_f64()[0]).unwrap();
    assert!(round_trip.and_utc().timestamp_micros().abs_diff(-876_544) <= 10);

    let duration = value_from_python(
        PythonValue::TimeDelta(PythonTimeDelta {
            days: -1,
            seconds: 86_399,
            microseconds: 998_999,
        }),
        None,
    )
    .unwrap();
    let tensor = crate::builtins::duration::duration_tensor_from_duration_value(&duration).unwrap();
    let micros = (tensor.materialize_f64()[0] * MICROS_PER_DAY as f64).round() as i64;
    assert_eq!(micros, -1_000, "Python duration truncates to milliseconds");
}

#[test]
fn numpy_temporal_arrays_keep_shape_and_reject_nat() {
    let dates = PythonArray::from_owned_bytes(
        PythonDType::DateTime64Micros,
        vec![2, 1],
        true,
        false,
        [-876_544_i64, 1_787_834_096_654_321_i64]
            .into_iter()
            .flat_map(i64::to_ne_bytes)
            .collect(),
    );
    let value = value_from_python(PythonValue::Array(dates), None).unwrap();
    let Value::Object(object) = value else {
        panic!("expected datetime object");
    };
    let tensor = crate::builtins::datetime::serial_tensor_for_object(&object).unwrap();
    assert_eq!(tensor.shape(), &[2, 1]);
    assert!(
        crate::builtins::datetime::naive_from_datenum(tensor.materialize_f64()[0])
            .unwrap()
            .and_utc()
            .timestamp_micros()
            .abs_diff(-876_544)
            <= 10
    );

    let nat = PythonArray::from_owned_bytes(
        PythonDType::TimeDelta64Micros,
        vec![1, 1],
        true,
        false,
        i64::MIN.to_ne_bytes().to_vec(),
    );
    let error = value_from_python(PythonValue::Array(nat), None).unwrap_err();
    assert!(error.message().contains("NaT"));
}
