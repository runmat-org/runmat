use super::*;
fn ensure_grpstats_extensions(value: &Value, group: &Value, rest: &[Value]) -> BuiltinResult<()> {
    super::ensure_grpstats_extensions(
        value,
        group,
        crate::call::FunctionArgumentView::from_slice(rest),
    )
}
fn ensure_groupsummary_extensions(
    table: &Value,
    groups: &Value,
    method: &Value,
    rest: &[Value],
) -> BuiltinResult<()> {
    super::ensure_groupsummary_extensions(
        table,
        groups,
        method,
        crate::call::FunctionArgumentView::from_slice(rest),
    )
}
async fn groupsummary_builtin(
    table: Value,
    groups: Value,
    method: Value,
    rest: Vec<Value>,
) -> BuiltinResult<Value> {
    let rest = crate::call::BuiltinArguments::from_borrowed(&rest, None)?;
    super::groupsummary_builtin(None, table, groups, method, rest).await
}
use runmat_builtins::{
    GROUPSUMMARY_EXTENSIONS, GROUPSUMMARY_INTEGER_CAPABILITIES, GRPSTATS_EXTENSIONS,
    GRPSTATS_INTEGER_CAPABILITIES,
};
use runmat_value::{IntValue, IntegerStorage, Tensor};

#[test]
fn grouping_metadata_distinguishes_documented_groups_from_runmat_data() {
    assert_eq!(GROUPSUMMARY_EXTENSIONS.len(), 2);
    assert_eq!(GRPSTATS_EXTENSIONS.len(), 4);
    assert_eq!(GROUPSUMMARY_INTEGER_CAPABILITIES.len(), 3);
    assert_eq!(GRPSTATS_INTEGER_CAPABILITIES.len(), 3);
    assert_eq!(
        GROUPSUMMARY_INTEGER_CAPABILITIES[0].inputs[0].availability,
        BuiltinIntegerInputAvailability::Documented
    );
    assert_eq!(
        GROUPSUMMARY_INTEGER_CAPABILITIES[1].inputs[0].availability,
        BuiltinIntegerInputAvailability::Documented
    );
    assert_eq!(
        GRPSTATS_INTEGER_CAPABILITIES[0].inputs[0].availability,
        BuiltinIntegerInputAvailability::Documented
    );
    assert_eq!(
        GRPSTATS_INTEGER_CAPABILITIES[1].inputs[0].availability,
        BuiltinIntegerInputAvailability::RunMatOnly
    );
    assert_eq!(
        GRPSTATS_INTEGER_CAPABILITIES[2].inputs[0].availability,
        BuiltinIntegerInputAvailability::Documented
    );
}

#[test]
fn grouping_strict_mode_gates_resident_inputs_before_provider_access() {
    let _strict = crate::compatibility::push_runmat_extensions_enabled(false);
    let allocation = runmat_accelerate_api::test_support::TestAllocationOwner::new()
        .allocate_zeroed(
            vec![2, 1],
            runmat_accelerate_api::NumericElementType::F64,
            runmat_accelerate_api::GpuTensorStorage::Real,
        )
        .unwrap();
    let handle = allocation
        .handle
        .with_provenance(runmat_accelerate_api::GpuHandleProvenance::Explicit)
        .unwrap();
    let resident = Value::GpuTensor(handle.clone());
    let group_summary =
        ensure_groupsummary_extensions(&resident, &Value::from("G"), &Value::from("mean"), &[])
            .expect_err("resident groupsummary must gate");
    assert_eq!(
        group_summary.identifier(),
        GROUPSUMMARY_RESIDENT_INPUT_EXTENSION.error_identifier
    );
    let grpstats = ensure_grpstats_extensions(&resident, &Value::Num(1.0), &[])
        .expect_err("resident grpstats must gate");
    assert_eq!(
        grpstats.identifier(),
        GRPSTATS_RESIDENT_INPUT_EXTENSION.error_identifier
    );
    drop((resident, handle));
    assert_eq!(allocation.probe.retirements(), 0);
    drop(allocation.handle);
    assert_eq!(allocation.probe.retirements(), 1);
}

#[test]
fn grpstats_strict_mode_separates_integer_group_data_selector_and_alpha_roles() {
    let _strict = crate::compatibility::push_runmat_extensions_enabled(false);
    let integer_data =
        Value::Tensor(Tensor::new_integer(IntegerStorage::U16(vec![1, 2]), vec![2, 1]).unwrap());
    let data_error = ensure_grpstats_extensions(
        &integer_data,
        &Value::Tensor(Tensor::new(vec![1.0, 1.0], vec![2, 1]).unwrap()),
        &[],
    )
    .expect_err("integer nongrouping data must gate");
    assert_eq!(
        data_error.identifier(),
        GRPSTATS_INTEGER_DATA_EXTENSION.error_identifier
    );

    let table = table_from_columns(
        vec!["G".into(), "X".into(), "I".into()],
        vec![
            Value::Tensor(Tensor::new(vec![1.0, 1.0], vec![2, 1]).unwrap()),
            Value::Tensor(Tensor::new(vec![2.0, 3.0], vec![2, 1]).unwrap()),
            Value::Tensor(
                Tensor::new_integer(IntegerStorage::U64(vec![u64::MAX, 1]), vec![2, 1]).unwrap(),
            ),
        ],
    )
    .unwrap();
    let selector_error = ensure_grpstats_extensions(
        &table,
        &Value::Int(IntValue::U8(1)),
        &[
            Value::from("DataVars"),
            Value::StringArray(
                runmat_value::StringArray::new(vec!["X".into()], vec![1, 1]).unwrap(),
            ),
        ],
    )
    .expect_err("native integer table selector must gate independently");
    assert_eq!(
        selector_error.identifier(),
        GRPSTATS_INTEGER_SELECTOR_EXTENSION.error_identifier
    );
    ensure_grpstats_extensions(
        &table,
        &Value::Num(1.0),
        &[
            Value::from("DataVars"),
            Value::StringArray(
                runmat_value::StringArray::new(vec!["I".into()], vec![1, 1]).unwrap(),
            ),
        ],
    )
    .expect("double selector selecting an integer data column must remain documented");
    let alpha_error = ensure_grpstats_extensions(
        &Value::Tensor(Tensor::new(vec![1.0, 2.0], vec![2, 1]).unwrap()),
        &Value::Tensor(Tensor::new(vec![1.0, 1.0], vec![2, 1]).unwrap()),
        &[Value::from("Alpha"), Value::Int(IntValue::U8(1))],
    )
    .expect_err("integer Alpha must gate");
    assert_eq!(
        alpha_error.identifier(),
        GRPSTATS_INTEGER_ALPHA_EXTENSION.error_identifier
    );
}

#[test]
fn groupsummary_numeric_bins_preserve_wide_integer_edges_and_empty_bins() {
    let base = 1_u64 << 53;
    let table = table_from_columns(
        vec!["G".into(), "X".into()],
        vec![
            Value::Tensor(
                Tensor::new_integer(IntegerStorage::U64(vec![base, base + 2]), vec![2, 1]).unwrap(),
            ),
            Value::Tensor(Tensor::new(vec![10.0, 30.0], vec![2, 1]).unwrap()),
        ],
    )
    .unwrap();
    let edges = Value::Tensor(
        Tensor::new_integer(
            IntegerStorage::U64(vec![base, base + 1, base + 2, base + 3]),
            vec![4, 1],
        )
        .unwrap(),
    );
    let result = futures::executor::block_on(groupsummary_builtin(
        table,
        Value::from("G"),
        edges,
        vec![
            Value::from("mean"),
            Value::from("X"),
            Value::from("IncludeEmptyGroups"),
            Value::Bool(true),
        ],
    ))
    .expect("numeric groupbins");
    let Value::Object(result) = result else {
        panic!("expected table");
    };
    let variables = table_variables(&result).unwrap();
    let Value::Tensor(counts) = variables.fields.get("GroupCount").unwrap() else {
        panic!("expected GroupCount");
    };
    assert_eq!(counts.materialize_f64(), vec![1.0, 0.0, 1.0]);
    let Value::Tensor(means) = variables.fields.get("mean_X").unwrap() else {
        panic!("expected means");
    };
    let means = means.materialize_f64();
    assert_eq!(means[0], 10.0);
    assert!(means[1].is_nan());
    assert_eq!(means[2], 30.0);
}

#[test]
fn groupsummary_array_form_preserves_wide_integer_groups_and_extrema() {
    let base = 9_007_199_254_740_992_u64;
    let data = Value::Tensor(
        Tensor::new_integer(
            IntegerStorage::U64(vec![base + 3, base + 1, base + 4]),
            vec![3, 1],
        )
        .unwrap(),
    );
    let groups = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U64(vec![base, base + 1, base]), vec![3, 1]).unwrap(),
    );
    let _outputs = crate::output_count::push_output_count(Some(3)).expect("output-count scope");
    let result = futures::executor::block_on(groupsummary_builtin(
        data,
        groups,
        Value::from("max"),
        Vec::new(),
    ))
    .expect("array groupsummary");
    let Value::OutputList(values) = result else {
        panic!("expected three array outputs");
    };
    assert!(matches!(
        &values[0],
        Value::Tensor(tensor)
            if tensor.integer_storage()
                == Some(&IntegerStorage::U64(vec![base + 4, base + 1]))
    ));
    assert!(matches!(
        &values[1],
        Value::Tensor(tensor)
            if tensor.integer_storage()
                == Some(&IntegerStorage::U64(vec![base, base + 1]))
    ));
    assert!(matches!(
        &values[2],
        Value::Tensor(tensor) if tensor.materialize_f64() == vec![2.0, 1.0]
    ));
}

#[test]
fn groupsummary_array_numeric_bins_compare_wide_integer_edges_exactly() {
    let base = 9_007_199_254_740_992_u64;
    let data = Value::Tensor(Tensor::new(vec![10.0, 30.0], vec![2, 1]).unwrap());
    let groups = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U64(vec![base, base + 2]), vec![2, 1]).unwrap(),
    );
    let edges = Value::Tensor(
        Tensor::new_integer(
            IntegerStorage::U64(vec![base, base + 1, base + 2, base + 3]),
            vec![4, 1],
        )
        .unwrap(),
    );
    let _outputs = crate::output_count::push_output_count(Some(3)).expect("output-count scope");
    let result = futures::executor::block_on(groupsummary_builtin(
        data,
        groups,
        edges,
        vec![
            Value::from("mean"),
            Value::from("IncludeEmptyGroups"),
            Value::Bool(true),
        ],
    ))
    .expect("array numeric groupbins");
    let Value::OutputList(values) = result else {
        panic!("expected three array outputs");
    };
    assert!(matches!(
        &values[0],
        Value::Tensor(tensor)
            if tensor.materialize_f64().len() == 3
                && tensor.materialize_f64()[0] == 10.0
                && tensor.materialize_f64()[1].is_nan()
                && tensor.materialize_f64()[2] == 30.0
    ));
    assert!(matches!(
        &values[2],
        Value::Tensor(tensor) if tensor.materialize_f64() == vec![1.0, 0.0, 1.0]
    ));
}

#[test]
fn groupsummary_residency_gate_only_applies_to_explicit_handles() {
    let allocation = runmat_accelerate_api::test_support::TestAllocationOwner::new()
        .allocate_zeroed(
            vec![1, 1],
            runmat_accelerate_api::NumericElementType::F64,
            runmat_accelerate_api::GpuTensorStorage::Real,
        )
        .unwrap();
    let _strict = crate::compatibility::push_runmat_extensions_enabled(false);
    let automatic = allocation
        .handle
        .with_provenance(runmat_accelerate_api::GpuHandleProvenance::Automatic)
        .unwrap();
    ensure_groupsummary_extensions(
        &Value::GpuTensor(automatic.clone()),
        &Value::from("G"),
        &Value::from("mean"),
        &[],
    )
    .expect("automatic residency remains transparent");
    let explicit = automatic
        .with_provenance(runmat_accelerate_api::GpuHandleProvenance::Explicit)
        .unwrap();
    let error = ensure_groupsummary_extensions(
        &Value::GpuTensor(explicit.clone()),
        &Value::from("G"),
        &Value::from("mean"),
        &[],
    )
    .expect_err("explicit residency must gate");
    assert_eq!(
        error.identifier(),
        GROUPSUMMARY_RESIDENT_INPUT_EXTENSION.error_identifier
    );
    drop((automatic, explicit));
    assert_eq!(allocation.probe.retirements(), 0);
    drop(allocation.handle);
    assert_eq!(allocation.probe.retirements(), 1);
}
