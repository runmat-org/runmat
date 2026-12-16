use super::*;

#[test]
fn all_calendar_unit_helpers_accept_logical_arrays_in_both_modes() {
    let logical =
        Value::LogicalArray(runmat_value::LogicalArray::new(vec![1, 0], vec![1, 2]).unwrap());
    for enabled in [false, true] {
        let _mode = crate::compatibility::push_runmat_extensions_enabled(enabled);
        let results = [
            futures::executor::block_on(caldays_builtin(logical.clone())),
            futures::executor::block_on(calweeks_builtin(logical.clone())),
            futures::executor::block_on(calmonths_builtin(logical.clone())),
            futures::executor::block_on(calquarters_builtin(logical.clone())),
            futures::executor::block_on(calyears_builtin(logical.clone())),
        ];
        for result in results {
            let (months, days) = calendar_duration_tensors_from_value(&result.unwrap()).unwrap();
            assert_eq!(months.shape(), [1, 2]);
            assert_eq!(days.shape(), [1, 2]);
            assert_eq!(
                (months.materialize_f64()[1], days.materialize_f64()[1]),
                (0.0, 0.0)
            );
        }
    }
}

#[test]
fn unit_helpers_keep_months_and_days_separate_and_reject_fractions() {
    let month = futures::executor::block_on(calmonths_builtin(Value::Num(2.0))).unwrap();
    let day = futures::executor::block_on(caldays_builtin(Value::Num(5.0))).unwrap();
    assert_eq!(
        futures::executor::block_on(calmonths_builtin(month.clone())).unwrap(),
        Value::Num(2.0)
    );
    assert_eq!(
        futures::executor::block_on(caldays_builtin(month)).unwrap(),
        Value::Num(0.0)
    );
    assert_eq!(
        futures::executor::block_on(calmonths_builtin(day.clone())).unwrap(),
        Value::Num(0.0)
    );
    assert_eq!(
        futures::executor::block_on(caldays_builtin(day)).unwrap(),
        Value::Num(5.0)
    );
    for fractional in [
        Value::Num(1.5),
        Value::Num(f64::INFINITY),
        Value::Num(f64::NAN),
    ] {
        assert!(futures::executor::block_on(calweeks_builtin(fractional)).is_err());
    }
    let integer = futures::executor::block_on(calmonths_builtin(Value::Int(
        runmat_value::IntValue::I16(3),
    )))
    .unwrap();
    assert_eq!(
        futures::executor::block_on(calmonths_builtin(integer)).unwrap(),
        Value::Num(3.0)
    );
    assert!(futures::executor::block_on(calyears_builtin(Value::Int(
        runmat_value::IntValue::U64(u64::MAX),
    )))
    .is_err());
}

#[test]
fn matrix_constructor_uses_column_major_rows_and_validates_components() {
    let matrix = Tensor::new(vec![1.0, 0.0, 2.0, 4.0, 3.0, 5.0], vec![2, 3]).unwrap();
    let value = futures::executor::block_on(calendar_duration_builtin_source(
        None,
        vec![Value::Tensor(matrix)],
    ))
    .unwrap();
    let (months, days) = calendar_duration_tensors_from_value(&value).unwrap();
    assert_eq!(months.shape(), [2, 1]);
    assert_eq!(months.materialize_f64(), vec![14.0, 4.0]);
    assert_eq!(days.materialize_f64(), vec![3.0, 5.0]);
    assert_eq!(
        iscalendarduration_builtin(value).unwrap(),
        Value::Bool(true)
    );
    assert_eq!(
        iscalendarduration_builtin(Value::Num(1.0)).unwrap(),
        Value::Bool(false)
    );
    let fractional = Tensor::new(vec![1.0, 0.0, 2.5], vec![1, 3]).unwrap();
    assert!(
        futures::executor::block_on(calendar_duration_builtin_source(
            None,
            vec![Value::Tensor(fractional)]
        ))
        .is_err()
    );
    let with_seconds = Tensor::new(vec![0.0, 0.0, 1.0, 1.0, 30.0, 0.5], vec![1, 6]).unwrap();
    let value = futures::executor::block_on(calendar_duration_builtin_source(
        None,
        vec![Value::Tensor(with_seconds)],
    ))
    .unwrap();
    let (_, days) = calendar_duration_tensors_from_value(&value).unwrap();
    let expected = 1.0 + 1.0 / 24.0 + 30.0 / 1440.0 + 0.5 / SECONDS_PER_DAY;
    assert!((days.materialize_f64()[0] - expected).abs() < 1e-12);
}

#[test]
fn empty_component_shapes_and_matrix_rows_are_preserved() {
    let empty_matrix = Value::Tensor(Tensor::new(vec![], vec![0, 3]).unwrap());
    let constructed = futures::executor::block_on(calendar_duration_builtin_source(
        None,
        vec![empty_matrix.clone()],
    ))
    .unwrap();
    let (months, days) = calendar_duration_tensors_from_value(&constructed).unwrap();
    assert_eq!(months.shape(), [0, 1]);
    assert_eq!(days.shape(), [0, 1]);

    let unit = futures::executor::block_on(caldays_builtin(empty_matrix)).unwrap();
    let (months, days) = calendar_duration_tensors_from_value(&unit).unwrap();
    assert_eq!(months.shape(), [0, 3]);
    assert_eq!(days.shape(), [0, 3]);
    let Value::Tensor(extracted) = futures::executor::block_on(caldays_builtin(unit)).unwrap()
    else {
        panic!("expected empty numeric tensor")
    };
    assert_eq!(extracted.shape(), [0, 3]);

    let empty_component = Value::Tensor(Tensor::new(vec![], vec![0, 2]).unwrap());
    let value = futures::executor::block_on(calendar_duration_builtin_source(
        None,
        vec![empty_component.clone(), Value::Num(1.0), Value::Num(2.0)],
    ))
    .unwrap();
    assert_eq!(
        calendar_duration_tensors_from_value(&value)
            .unwrap()
            .0
            .shape(),
        [0, 2]
    );
    assert!(
        futures::executor::block_on(calendar_duration_builtin_source(
            None,
            vec![
                empty_component,
                Value::Tensor(Tensor::new(vec![], vec![0, 3]).unwrap()),
                Value::Num(2.0)
            ]
        ))
        .is_err()
    );
}

#[test]
fn matlab_mode_rejects_runmat_constructor_shortcuts() {
    let _mode = crate::compatibility::push_runmat_extensions_enabled(false);
    assert!(futures::executor::block_on(calendar_duration_builtin_source(None, vec![])).is_err());
    assert!(
        futures::executor::block_on(calendar_duration_builtin_source(
            None,
            vec![Value::Num(2.0)]
        ))
        .is_err()
    );
    assert!(
        futures::executor::block_on(calendar_duration_builtin_source(
            None,
            vec![Value::Bool(true), Value::Num(2.0), Value::Num(3.0)]
        ))
        .is_err()
    );
    let standard = futures::executor::block_on(calendar_duration_builtin_source(
        None,
        vec![Value::Num(1.0), Value::Num(2.0), Value::Num(3.0)],
    ))
    .unwrap();
    assert!(
        futures::executor::block_on(calendar_duration_builtin_source(
            None,
            vec![standard.clone()]
        ))
        .is_err()
    );
    for count in [4, 5] {
        assert!(
            futures::executor::block_on(calendar_duration_builtin_source(
                None,
                vec![Value::Num(1.0); count]
            ))
            .is_err()
        );
    }
    drop(_mode);
    let _runmat = crate::compatibility::push_runmat_extensions_enabled(true);
    for count in [4, 5] {
        assert!(
            futures::executor::block_on(calendar_duration_builtin_source(
                None,
                vec![Value::Num(1.0); count]
            ))
            .is_ok()
        );
    }
    assert!(
        futures::executor::block_on(calendar_duration_builtin_source(None, vec![standard])).is_ok()
    );
}

#[test]
fn resident_inputs_gate_before_access_and_use_the_owner_in_runmat_mode() {
    let owner = runmat_accelerate_api::test_support::TestAllocationOwner::new();
    let allocation = owner
        .allocate_zeroed(
            vec![1, 1],
            runmat_accelerate_api::NumericElementType::F64,
            runmat_accelerate_api::GpuTensorStorage::Real,
        )
        .unwrap();
    let resident = Value::GpuTensor(allocation.handle.clone());
    {
        let _mode = crate::compatibility::push_runmat_extensions_enabled(false);
        let attempts = [
            futures::executor::block_on(caldays_builtin(resident.clone())),
            futures::executor::block_on(calweeks_builtin(resident.clone())),
            futures::executor::block_on(calmonths_builtin(resident.clone())),
            futures::executor::block_on(calquarters_builtin(resident.clone())),
            futures::executor::block_on(calyears_builtin(resident.clone())),
            futures::executor::block_on(calendar_duration_builtin_source(
                None,
                vec![resident.clone()],
            )),
        ];
        for result in attempts {
            assert_eq!(
                result.unwrap_err().identifier(),
                Some("RunMat:compatibility:DatetimeGpuInputExtension")
            );
        }
        assert_eq!(
            iscalendarduration_builtin(resident).unwrap(),
            Value::Bool(false)
        );
        assert_eq!(allocation.probe.retirements(), 0);
    }
    allocation.handle.release().unwrap();

    crate::builtins::common::test_support::with_test_provider(|provider| {
        let values = [2.0, 3.0];
        let shape = [1, 2];
        let handle = provider
            .upload(&runmat_accelerate_api::HostTensorView {
                data: &values,
                shape: &shape,
            })
            .unwrap();
        let _mode = crate::compatibility::push_runmat_extensions_enabled(true);
        let result =
            futures::executor::block_on(calmonths_builtin(Value::GpuTensor(handle))).unwrap();
        let (months, days) = calendar_duration_tensors_from_value(&result).unwrap();
        assert_eq!(months.materialize_f64(), vec![2.0, 3.0]);
        assert_eq!(days.materialize_f64(), vec![0.0, 0.0]);
    });
}
