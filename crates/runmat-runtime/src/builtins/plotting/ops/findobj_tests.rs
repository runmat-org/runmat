use super::*;
use crate::builtins::plotting::plot::plot_builtin;
use crate::builtins::plotting::set::set_builtin;
use crate::builtins::plotting::tests::{ensure_plot_test_env, lock_plot_registry};
use crate::builtins::plotting::{clear_figure, reset_hold_state_for_run, reset_plot_state};
use futures::executor::block_on;
use runmat_value::{CellArray, IntegerStorage};

fn setup() -> crate::builtins::plotting::state::PlotTestLockGuard {
    let guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_plot_state();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    guard
}

fn tensor(value: Value) -> Tensor {
    match value {
        Value::Tensor(tensor) => tensor,
        other => panic!("expected tensor, got {other:?}"),
    }
}

fn handles(value: Value) -> Vec<f64> {
    tensor(value).materialize_f64()
}

fn row(data: &[f64]) -> Value {
    Value::Tensor(Tensor::new(data.to_vec(), vec![1, data.len()]).expect("tensor"))
}

#[test]
fn findobj_depth_reads_typed_integer_storage_exactly() {
    let tensor = Tensor::new_integer(IntegerStorage::U8(vec![3]), vec![1, 1]).unwrap();

    assert_eq!(depth_from_value(&Value::Tensor(tensor)).unwrap(), 3);
}

#[test]
fn findobj_depth_reads_all_integer_storage_classes_with_poisoned_f64_mirrors() {
    let storages = [
        IntegerStorage::I8(vec![3]),
        IntegerStorage::I16(vec![3]),
        IntegerStorage::I32(vec![3]),
        IntegerStorage::I64(vec![3]),
        IntegerStorage::U8(vec![3]),
        IntegerStorage::U16(vec![3]),
        IntegerStorage::U32(vec![3]),
        IntegerStorage::U64(vec![3]),
    ];

    for storage in storages {
        let tensor = Tensor::new_integer(storage, vec![1, 1]).expect("depth");
        assert_eq!(depth_from_value(&Value::Tensor(tensor)).expect("depth"), 3);
    }
}

#[test]
fn findobj_integer_capabilities_cover_roots_depth_properties_and_residency() {
    assert_eq!(FINDOBJ_INTEGER_CAPABILITIES.len(), 4);
    assert_eq!(
        FINDOBJ_INTEGER_CAPABILITIES[0].inputs[0].availability,
        BuiltinIntegerInputAvailability::RunMatOnly
    );
    assert_eq!(
        FINDOBJ_INTEGER_CAPABILITIES[1].inputs[0].availability,
        BuiltinIntegerInputAvailability::Documented
    );
    assert_eq!(
        FINDOBJ_INTEGER_CAPABILITIES[2].computation_domain,
        BuiltinIntegerComputationDomain::ExactInteger
    );
    assert_eq!(
        FINDOBJ_INTEGER_CAPABILITIES[3].backend,
        BuiltinIntegerBackendRule::GpuRestricted
    );
}

#[test]
fn findobj_integer_root_aliases_are_exact_and_compatibility_gated() {
    for storage in [
        IntegerStorage::I8(vec![3]),
        IntegerStorage::I16(vec![3]),
        IntegerStorage::I32(vec![3]),
        IntegerStorage::I64(vec![3]),
        IntegerStorage::U8(vec![3]),
        IntegerStorage::U16(vec![3]),
        IntegerStorage::U32(vec![3]),
        IntegerStorage::U64(vec![3]),
    ] {
        let tensor = Tensor::new_integer(storage, vec![1, 1]).expect("integer root");
        let values = [Value::Tensor(tensor)];
        let (roots, _) = split_root_handles(crate::call::FunctionArgumentView::from_slice(&values))
            .expect("root parse")
            .expect("root list");
        assert_eq!(roots, vec![3.0]);
    }
    assert!(exact_numeric_root(&runmat_value::IntValue::I64(-1)).is_err());
    assert!(exact_numeric_root(&runmat_value::IntValue::U64((1_u64 << 53) + 1)).is_err());

    let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
    let error = findobj_builtin(vec![Value::Int(runmat_value::IntValue::U8(1))])
        .expect_err("integer root aliases must be gated");
    assert_eq!(
        error.identifier(),
        FINDOBJ_INTEGER_ROOT_EXTENSION.error_identifier
    );
}

#[test]
fn findobj_root_handles_reads_typed_integer_storage_exactly() {
    let roots = Tensor::new_integer(IntegerStorage::U16(vec![11, 13]), vec![1, 2]).unwrap();
    let args = vec![Value::Tensor(roots), Value::String("Type".into())];
    let (handles, rest) = split_root_handles(crate::call::FunctionArgumentView::from_slice(&args))
        .expect("split roots")
        .expect("root handle list");

    assert_eq!(handles, vec![11.0, 13.0]);
    assert_eq!(rest.len(), 1);
}

#[test]
fn findobj_tensor_property_equality_preserves_wide_integer_exactness() {
    let left = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U64(vec![9_007_199_254_740_992]), vec![1, 1]).unwrap(),
    );
    let right = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U64(vec![9_007_199_254_740_993]), vec![1, 1]).unwrap(),
    );

    assert!(!values_match("UserData", &left, &right).unwrap());
    assert!(values_match("UserData", &left, &left).unwrap());
    let raw = Value::CharArray(
        runmat_value::CharArray::from_code_units(
            vec![runmat_value::Utf16CodeUnit::from_raw(0xd800)],
            1,
            1,
        )
        .unwrap(),
    );
    assert!(values_match("UserData", &raw, &raw).unwrap());
    assert!(value_matches_regex(&raw, &[Regex::new(".*").unwrap()]).is_err());

    let other_class = Value::Tensor(
        Tensor::new_integer(IntegerStorage::I64(vec![9_007_199_254_740_992]), vec![1, 1]).unwrap(),
    );
    assert!(!values_match("UserData", &left, &other_class).unwrap());
    assert!(!values_match(
        "UserData",
        &Value::Num(9_007_199_254_740_992.0),
        &Value::Int(runmat_value::IntValue::U64(9_007_199_254_740_992)),
    )
    .unwrap());
}

#[test]
fn findobj_descriptor_signatures_cover_core_forms() {
    let labels: Vec<&str> = FINDOBJ_DESCRIPTOR
        .signatures
        .iter()
        .map(|sig| sig.label)
        .collect();
    assert!(labels.contains(&"h = findobj()"));
    assert!(labels.contains(&"h = findobj(prop, value, ...)"));
    assert!(labels.contains(&"h = findobj(objhandles, '-depth', d, filters...)"));
}

#[test]
fn findobj_returns_root_figure_axes_and_plot_children() {
    let _guard = setup();
    let line = block_on(plot_builtin(vec![row(&[1.0, 2.0, 3.0])])).unwrap();
    let figure = state::current_figure_handle().as_u32() as f64;

    let all = handles(findobj_builtin(Vec::new()).unwrap());
    assert!(all.contains(&0.0));
    assert!(all.contains(&figure));
    assert!(all.contains(&line));
    assert!(all.iter().any(|handle| {
        matches!(
            resolve_plot_handle(&Value::Num(*handle), "test"),
            Ok(PlotHandle::Axes(_, _))
        )
    }));
}

#[test]
fn findobj_filters_by_type_property_and_explicit_root() {
    let _guard = setup();
    let line = block_on(plot_builtin(vec![
        row(&[1.0, 2.0]),
        Value::String("DisplayName".into()),
        Value::String("series-a".into()),
        Value::String("Color".into()),
        Value::String("red".into()),
    ]))
    .unwrap();
    let axes = state::current_axes_state();
    let ax = state::encode_axes_handle(axes.handle, axes.active_index);

    let by_type = handles(
        findobj_builtin(vec![
            Value::String("Type".into()),
            Value::String("line".into()),
        ])
        .unwrap(),
    );
    assert_eq!(by_type, vec![line]);

    let by_name = handles(
        findobj_builtin(vec![
            Value::Num(ax),
            Value::String("DisplayName".into()),
            Value::String("series-a".into()),
        ])
        .unwrap(),
    );
    assert_eq!(by_name, vec![line]);

    let by_rgb_color = handles(
        findobj_builtin(vec![
            Value::String("Color".into()),
            Value::Tensor(Tensor::new(vec![1.0, 0.0, 0.0], vec![1, 3]).expect("rgb tensor")),
        ])
        .unwrap(),
    );
    assert_eq!(by_rgb_color, vec![line]);

    let by_full_color_name = handles(
        findobj_builtin(vec![
            Value::String("Color".into()),
            Value::String("red".into()),
        ])
        .unwrap(),
    );
    assert_eq!(by_full_color_name, vec![line]);

    let rulers = handles(
        findobj_builtin(vec![
            Value::Num(ax),
            Value::String("Type".into()),
            Value::String("numericruler".into()),
        ])
        .unwrap(),
    );
    assert_eq!(
        rulers,
        vec![
            state::decoration_handle(axes.handle, axes.active_index, PlotObjectKind::XAxis)
                .unwrap()
                .unwrap(),
            state::decoration_handle(axes.handle, axes.active_index, PlotObjectKind::YAxis)
                .unwrap()
                .unwrap(),
        ]
    );
}

#[test]
fn findobj_supports_depth_flat_property_not_and_regexp() {
    let _guard = setup();
    let line = block_on(plot_builtin(vec![row(&[1.0, 2.0])])).unwrap();
    let figure = state::current_figure_handle().as_u32() as f64;
    set_builtin(vec![
        Value::Num(line),
        Value::String("DisplayName".into()),
        Value::String("linear".into()),
    ])
    .unwrap();

    let flat =
        handles(findobj_builtin(vec![Value::Num(figure), Value::String("flat".into())]).unwrap());
    assert_eq!(flat, vec![figure]);

    let shallow = handles(
        findobj_builtin(vec![
            Value::Num(figure),
            Value::String("-depth".into()),
            Value::Num(1.0),
        ])
        .unwrap(),
    );
    assert!(shallow.contains(&figure));
    assert!(!shallow.contains(&line));

    let has_display_name = handles(
        findobj_builtin(vec![
            Value::String("-property".into()),
            Value::String("DisplayName".into()),
        ])
        .unwrap(),
    );
    assert_eq!(has_display_name, vec![line]);

    let not_axes = handles(
        findobj_builtin(vec![
            Value::String("-not".into()),
            Value::String("Type".into()),
            Value::String("axes".into()),
        ])
        .unwrap(),
    );
    assert!(not_axes.contains(&line));
    assert!(not_axes.contains(&figure));
    assert!(!not_axes.iter().any(|handle| {
        property_value(*handle, "Type")
            .and_then(|value| single_text(&value).unwrap())
            .is_some_and(|text| text == "axes")
    }));

    let regexp = handles(
        findobj_builtin(vec![
            Value::String("-regexp".into()),
            Value::String("DisplayName".into()),
            Value::String("lin.*".into()),
        ])
        .unwrap(),
    );
    assert_eq!(regexp, vec![line]);
}

#[test]
fn findobj_supports_grouped_logical_expressions() {
    let _guard = setup();
    let line = block_on(plot_builtin(vec![
        row(&[1.0, 2.0]),
        Value::String("DisplayName".into()),
        Value::String("match".into()),
    ]))
    .unwrap();

    let group = Value::Cell(
        CellArray::new(
            vec![
                Value::String("Type".into()),
                Value::String("line".into()),
                Value::String("-and".into()),
                Value::String("DisplayName".into()),
                Value::String("match".into()),
            ],
            1,
            5,
        )
        .expect("cell"),
    );
    let result = handles(findobj_builtin(vec![group]).unwrap());
    assert_eq!(result, vec![line]);
}

#[test]
fn findobj_rejects_malformed_arguments() {
    let _guard = setup();
    let err = findobj_builtin(vec![Value::String("-depth".into())])
        .expect_err("missing depth should fail");
    assert_eq!(err.identifier(), FINDOBJ_ERROR_INVALID_ARGUMENT.identifier);

    let err = findobj_builtin(vec![
        Value::String("-regexp".into()),
        Value::String("Tag".into()),
        Value::String("[".into()),
    ])
    .expect_err("bad regex should fail");
    assert_eq!(err.identifier(), FINDOBJ_ERROR_INVALID_ARGUMENT.identifier);
}
