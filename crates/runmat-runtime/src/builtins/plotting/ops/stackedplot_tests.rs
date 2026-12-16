use super::*;
fn stackedplot_builtin(args: Vec<Value>) -> crate::BuiltinResult<f64> {
    super::stackedplot_builtin(
        crate::context::legacy::active(),
        crate::builtins::common::test_support::builtin_arguments(args),
    )
}

use crate::builtins::plotting::get::get_builtin;
use crate::builtins::plotting::set::set_builtin;
use crate::builtins::plotting::state::{
    clear_figure, clone_figure, PlotChildHandleState, PlotTestLockGuard,
};
use crate::builtins::plotting::tests::{ensure_plot_test_env, lock_plot_registry};
use crate::builtins::table::{table_from_columns, table_variable_names_from_object};

fn setup() -> PlotTestLockGuard {
    let guard = lock_plot_registry();
    ensure_plot_test_env();
    let _ = clear_figure(None);
    guard
}

fn tensor(data: &[f64], shape: Vec<usize>) -> Value {
    Value::Tensor(Tensor::new(data.to_vec(), shape).unwrap())
}

fn stacked_state(handle: f64) -> StackedPlotHandleState {
    match super::super::state::plot_child_handle_snapshot(handle).unwrap() {
        PlotChildHandleState::StackedPlot(state) => state,
        other => panic!("unexpected state {other:?}"),
    }
}

#[test]
fn stackedplot_numeric_vector_reads_typed_integer_storage_exactly() {
    let x = Tensor::new_integer(runmat_value::IntegerStorage::U16(vec![1, 2, 3]), vec![1, 3])
        .expect("typed x vector");

    assert_eq!(
        numeric_vector(&Value::Tensor(x), "X").expect("numeric vector"),
        vec![1.0, 2.0, 3.0]
    );
}

#[test]
fn stackedplot_columns_reads_typed_integer_storage_exactly() {
    let y = Tensor::new_integer(
        runmat_value::IntegerStorage::I16(vec![10, 20, 30, 40]),
        vec![2, 2],
    )
    .expect("typed y matrix");

    assert_eq!(
        tensor_plot_columns(&y).expect("plot columns"),
        vec![vec![10.0, 20.0], vec![30.0, 40.0]]
    );
}

#[test]
fn stackedplot_variable_selectors_decode_every_integer_class_without_floating_rounding() {
    for storage in [
        runmat_value::IntegerStorage::I8(vec![1]),
        runmat_value::IntegerStorage::I16(vec![1]),
        runmat_value::IntegerStorage::I32(vec![1]),
        runmat_value::IntegerStorage::I64(vec![1]),
        runmat_value::IntegerStorage::U8(vec![1]),
        runmat_value::IntegerStorage::U16(vec![1]),
        runmat_value::IntegerStorage::U32(vec![1]),
        runmat_value::IntegerStorage::U64(vec![1]),
    ] {
        let selector = Value::Tensor(Tensor::new_integer(storage, vec![1, 1]).unwrap());
        assert_eq!(variable_selector(&selector).unwrap(), vec!["Var1"]);
    }
    let wide = 9_007_199_254_740_993_u64;
    let selector = Value::Tensor(
        Tensor::new_integer(runmat_value::IntegerStorage::U64(vec![wide]), vec![1, 1]).unwrap(),
    );
    assert_eq!(
        variable_selector(&selector).unwrap(),
        vec![format!("Var{wide}")]
    );
}

#[test]
fn stackedplot_graphics_properties_preserve_wide_integer_source_storage() {
    let _guard = setup();
    let wide = 9_007_199_254_740_993_u64;
    let x = Tensor::new_integer(
        runmat_value::IntegerStorage::U64(vec![wide, wide + 2]),
        vec![1, 2],
    )
    .expect("XData");
    let y = Tensor::new_integer(
        runmat_value::IntegerStorage::I16(vec![-3, 4, 5, 6]),
        vec![2, 2],
    )
    .expect("YData");
    let handle =
        stackedplot_builtin(vec![Value::Tensor(x), Value::Tensor(y)]).expect("stackedplot");
    let Value::Tensor(x) =
        get_builtin(vec![Value::Num(handle), Value::from("XData")]).expect("XData")
    else {
        panic!("expected XData tensor");
    };
    let Value::Tensor(y) =
        get_builtin(vec![Value::Num(handle), Value::from("YData")]).expect("YData")
    else {
        panic!("expected YData tensor");
    };
    assert_eq!(
        x.integer_storage(),
        Some(&runmat_value::IntegerStorage::U64(vec![wide, wide + 2]))
    );
    assert_eq!(
        y.integer_storage(),
        Some(&runmat_value::IntegerStorage::I16(vec![-3, 4, 5, 6]))
    );
    assert_eq!(y.shape(), [2, 2]);
}

#[test]
fn stackedplot_automatic_integer_residency_gathers_exactly_in_compatibility_mode() {
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let _guard = setup();
        let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
        let wide = 9_007_199_254_740_993_u64;
        let source = Tensor::new_integer(
            runmat_value::IntegerStorage::U64(vec![wide, wide + 1]),
            vec![1, 2],
        )
        .unwrap();
        let handle = crate::builtins::common::gpu_helpers::upload_tensor(provider, &source)
            .expect("upload integer source");
        let chart = stackedplot_builtin(vec![Value::GpuTensor(handle.clone())])
            .expect("automatic residency must remain transparent");
        let Value::Tensor(y) =
            get_builtin(vec![Value::Num(chart), Value::from("YData")]).expect("YData")
        else {
            panic!("expected YData tensor");
        };
        assert_eq!(
            y.integer_storage(),
            Some(&runmat_value::IntegerStorage::U64(vec![wide, wide + 1]))
        );
        handle.release().ok();
    });
}

#[test]
fn stackedplot_explicit_gpu_input_is_gated_before_provider_access() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
    let handle = runmat_accelerate_api::test_support::TestAllocationOwner::new()
        .allocate_zeroed(
            vec![1, 2],
            runmat_accelerate_api::NumericElementType::F64,
            runmat_accelerate_api::GpuTensorStorage::Real,
        )
        .unwrap()
        .handle;
    let handle = handle
        .with_provenance(runmat_accelerate_api::GpuHandleProvenance::Explicit)
        .unwrap();
    let error = stackedplot_builtin(vec![Value::GpuTensor(handle)])
        .expect_err("explicit GPU intent must be gated");
    assert_eq!(
        error.identifier(),
        Some("RunMat:compatibility:StackedplotExplicitGpuInputExtension")
    );
}

#[test]
fn stackedplot_matrix_creates_one_axes_per_column() {
    let _guard = setup();
    let handle = stackedplot_builtin(vec![tensor(&[1.0, 2.0, 3.0, 4.0], vec![2, 2])]).unwrap();
    let state = stacked_state(handle);
    assert_eq!(state.axes_indices, vec![0, 1]);
    assert_eq!(state.display_variables, vec!["Y1", "Y2"]);
    let fig = clone_figure(state.figure).unwrap();
    assert_eq!(fig.axes_count(), 2);
    assert_eq!(fig.plots().count(), 2);
}

#[test]
fn stackedplot_row_vector_is_one_series() {
    let _guard = setup();
    let handle = stackedplot_builtin(vec![tensor(&[1.0, 2.0, 3.0], vec![1, 3])]).unwrap();
    let state = stacked_state(handle);
    assert_eq!(state.axes_indices.len(), 1);
    assert_eq!(state.line_plot_indices.len(), 1);
    assert_eq!(state.x_data, vec![1.0, 2.0, 3.0]);
    assert_eq!(state.y_data, vec![vec![1.0, 2.0, 3.0]]);
}

#[test]
fn stackedplot_scalar_input_is_data_not_parent() {
    let _guard = setup();
    let handle = stackedplot_builtin(vec![Value::Num(1.0)]).unwrap();
    let state = stacked_state(handle);
    assert_eq!(state.axes_indices.len(), 1);
    assert_eq!(state.x_data, vec![1.0]);
    assert_eq!(state.y_data, vec![vec![1.0]]);
}

#[test]
fn stackedplot_explicit_x_y_vectors_stay_one_series() {
    let _guard = setup();
    let handle = stackedplot_builtin(vec![
        tensor(&[10.0, 20.0, 30.0], vec![3, 1]),
        tensor(&[1.0, 4.0, 9.0], vec![1, 3]),
    ])
    .unwrap();
    let state = stacked_state(handle);
    assert_eq!(state.axes_indices.len(), 1);
    assert_eq!(state.x_data, vec![10.0, 20.0, 30.0]);
    assert_eq!(state.y_data, vec![vec![1.0, 4.0, 9.0]]);
}

#[test]
fn stackedplot_accepts_table_selector_and_xvariable() {
    let _guard = setup();
    let table = table_from_columns(
        vec!["T".into(), "A".into(), "B".into()],
        vec![
            Tensor::new(vec![10.0, 20.0, 30.0], vec![3, 1])
                .map(Value::Tensor)
                .unwrap(),
            Tensor::new(vec![1.0, 2.0, 3.0], vec![3, 1])
                .map(Value::Tensor)
                .unwrap(),
            Tensor::new(vec![4.0, 5.0, 6.0], vec![3, 1])
                .map(Value::Tensor)
                .unwrap(),
        ],
    )
    .unwrap();
    let names = table_variable_names_from_object(match &table {
        Value::Object(object) => object,
        _ => unreachable!(),
    })
    .unwrap();
    assert!(names.contains(&"A".into()));
    let handle = stackedplot_builtin(vec![
        table,
        Value::StringArray(StringArray::new(vec!["A".into(), "B".into()], vec![1, 2]).unwrap()),
        Value::String("XVariable".into()),
        Value::String("T".into()),
    ])
    .unwrap();
    let x = get_builtin(vec![Value::Num(handle), Value::String("XData".into())]).unwrap();
    match x {
        Value::Tensor(tensor) => assert_eq!(tensor.materialize_f64(), vec![10.0, 20.0, 30.0]),
        other => panic!("unexpected XData {other:?}"),
    }
}

#[test]
fn stackedplot_uses_table_numeric_and_logical_selectors() {
    let _guard = setup();
    let table = table_from_columns(
        vec!["T".into(), "A".into(), "B".into()],
        vec![
            Tensor::new(vec![10.0, 20.0], vec![2, 1])
                .map(Value::Tensor)
                .unwrap(),
            Tensor::new(vec![1.0, 2.0], vec![2, 1])
                .map(Value::Tensor)
                .unwrap(),
            Tensor::new(vec![3.0, 4.0], vec![2, 1])
                .map(Value::Tensor)
                .unwrap(),
        ],
    )
    .unwrap();
    let numeric = stackedplot_builtin(vec![
        table.clone(),
        tensor(&[2.0, 3.0], vec![1, 2]),
        Value::String("XVariable".into()),
        Value::String("T".into()),
    ])
    .unwrap();
    assert_eq!(stacked_state(numeric).display_variables, vec!["A", "B"]);

    let logical = stackedplot_builtin(vec![
        table,
        Value::LogicalArray(runmat_value::LogicalArray::new(vec![0, 1, 1], vec![1, 3]).unwrap()),
        Value::String("XVariable".into()),
        Value::String("T".into()),
    ])
    .unwrap();
    assert_eq!(stacked_state(logical).display_variables, vec!["A", "B"]);
}

#[test]
fn stackedplot_plots_logical_table_variables() {
    let _guard = setup();
    let table = table_from_columns(
        vec!["Flag".into()],
        vec![Value::LogicalArray(
            runmat_value::LogicalArray::new(vec![1, 0, 1], vec![3, 1]).unwrap(),
        )],
    )
    .unwrap();
    let handle = stackedplot_builtin(vec![table]).unwrap();
    let state = stacked_state(handle);
    assert_eq!(state.display_variables, vec!["Flag"]);
    assert_eq!(state.y_data, vec![vec![1.0, 0.0, 1.0]]);
}

#[test]
fn stackedplot_accepts_per_table_xvariable_names() {
    let _guard = setup();
    let table1 = table_from_columns(
        vec!["T1".into(), "A".into()],
        vec![
            Tensor::new(vec![1.0, 2.0], vec![2, 1])
                .map(Value::Tensor)
                .unwrap(),
            Tensor::new(vec![10.0, 20.0], vec![2, 1])
                .map(Value::Tensor)
                .unwrap(),
        ],
    )
    .unwrap();
    let table2 = table_from_columns(
        vec!["T2".into(), "A".into()],
        vec![
            Tensor::new(vec![3.0, 4.0], vec![2, 1])
                .map(Value::Tensor)
                .unwrap(),
            Tensor::new(vec![30.0, 40.0], vec![2, 1])
                .map(Value::Tensor)
                .unwrap(),
        ],
    )
    .unwrap();
    let handle = stackedplot_builtin(vec![
        table1,
        table2,
        Value::String("A".into()),
        Value::String("XVariable".into()),
        Value::StringArray(StringArray::new(vec!["T1".into(), "T2".into()], vec![1, 2]).unwrap()),
    ])
    .unwrap();
    let state = stacked_state(handle);
    assert_eq!(state.x_variable, vec!["T1", "T2"]);
    assert_eq!(state.line_group_counts, vec![2]);
}

#[test]
fn stackedplot_rejects_timetable_xvariable() {
    let _guard = setup();
    let table = match table_from_columns(
        vec!["A".into()],
        vec![Tensor::new(vec![1.0, 2.0], vec![2, 1])
            .map(Value::Tensor)
            .unwrap()],
    )
    .unwrap()
    {
        Value::Object(object) => object,
        _ => unreachable!(),
    };
    let mut timetable = runmat_value::UnboundedObjectBuilder::with_property_capacity(
        "timetable",
        table.property_count() + 1,
    );
    for entry in table.properties().entries() {
        timetable.insert_text(entry.key().clone(), entry.value().clone());
    }
    timetable.insert(
        "RowTimes".into(),
        Tensor::new(vec![10.0, 20.0], vec![2, 1])
            .map(Value::Tensor)
            .unwrap(),
    );
    let table = timetable.finish();
    let err = stackedplot_builtin(vec![
        Value::Object(table),
        Value::String("A".into()),
        Value::String("XVariable".into()),
        Value::String("A".into()),
    ])
    .unwrap_err();
    assert!(err.to_string().contains("XVariable is only supported"));
}

#[test]
fn stackedplot_ydata_handles_unequal_table_lengths() {
    let _guard = setup();
    let table1 = table_from_columns(
        vec!["A".into()],
        vec![Tensor::new(vec![1.0, 2.0], vec![2, 1])
            .map(Value::Tensor)
            .unwrap()],
    )
    .unwrap();
    let table2 = table_from_columns(
        vec!["A".into()],
        vec![Tensor::new(vec![3.0, 4.0, 5.0], vec![3, 1])
            .map(Value::Tensor)
            .unwrap()],
    )
    .unwrap();
    let handle = stackedplot_builtin(vec![table1, table2, Value::String("A".into())]).unwrap();
    let y = get_builtin(vec![Value::Num(handle), Value::String("YData".into())]).unwrap();
    match y {
        Value::Cell(cell) => assert_eq!(cell.data().len(), 2),
        other => panic!("expected cell YData for unequal lengths, got {other:?}"),
    }
}

#[test]
fn stackedplot_multiple_tables_combine_matching_names() {
    let _guard = setup();
    let table1 = table_from_columns(
        vec!["A".into(), "B".into()],
        vec![
            Tensor::new(vec![1.0, 2.0], vec![2, 1])
                .map(Value::Tensor)
                .unwrap(),
            Tensor::new(vec![10.0, 20.0], vec![2, 1])
                .map(Value::Tensor)
                .unwrap(),
        ],
    )
    .unwrap();
    let table2 = table_from_columns(
        vec!["A".into(), "B".into()],
        vec![
            Tensor::new(vec![3.0, 4.0], vec![2, 1])
                .map(Value::Tensor)
                .unwrap(),
            Tensor::new(vec![30.0, 40.0], vec![2, 1])
                .map(Value::Tensor)
                .unwrap(),
        ],
    )
    .unwrap();
    let handle = stackedplot_builtin(vec![table1, table2, Value::String("A".into())]).unwrap();
    let state = stacked_state(handle);
    assert_eq!(state.display_variables, vec!["A"]);
    assert_eq!(state.line_group_counts, vec![2]);
    assert_eq!(state.line_plot_indices.len(), 2);
}

#[test]
fn stackedplot_combine_matching_names_false_separates_tables() {
    let _guard = setup();
    let table1 = table_from_columns(
        vec!["A".into()],
        vec![Tensor::new(vec![1.0, 2.0], vec![2, 1])
            .map(Value::Tensor)
            .unwrap()],
    )
    .unwrap();
    let table2 = table_from_columns(
        vec!["A".into()],
        vec![Tensor::new(vec![3.0, 4.0], vec![2, 1])
            .map(Value::Tensor)
            .unwrap()],
    )
    .unwrap();
    let handle = stackedplot_builtin(vec![
        table1,
        table2,
        Value::String("A".into()),
        Value::String("CombineMatchingNames".into()),
        Value::Bool(false),
    ])
    .unwrap();
    let state = stacked_state(handle);
    assert_eq!(state.display_variables, vec!["A (Input 1)", "A (Input 2)"]);
    assert_eq!(state.line_group_counts, vec![1, 1]);
}

#[test]
fn stackedplot_rejects_axes_parent() {
    let _guard = setup();
    let axes =
        super::super::subplot::subplot_builtin(Value::Num(1.0), Value::Num(1.0), Value::Num(1.0))
            .unwrap();
    let err =
        stackedplot_builtin(vec![Value::Num(axes), tensor(&[1.0, 2.0], vec![1, 2])]).unwrap_err();
    assert!(err.to_string().contains("parent must be a figure handle"));
}

#[test]
fn stackedplot_set_updates_labels_and_visibility() {
    let _guard = setup();
    let handle = stackedplot_builtin(vec![tensor(&[1.0, 2.0, 3.0, 4.0], vec![2, 2])]).unwrap();
    set_builtin(vec![
        Value::Num(handle),
        Value::String("DisplayLabels".into()),
        Value::StringArray(StringArray::new(vec!["A".into(), "B".into()], vec![1, 2]).unwrap()),
        Value::String("Visible".into()),
        Value::String("off".into()),
        Value::String("GridVisible".into()),
        Value::String("off".into()),
        Value::String("XLimits".into()),
        tensor(&[f64::NEG_INFINITY, 10.0], vec![1, 2]),
    ])
    .unwrap();
    let state = stacked_state(handle);
    assert_eq!(state.display_variables, vec!["A", "B"]);
    assert!(!state.visible);
    assert!(!state.grid_visible);
    assert_eq!(state.x_limits, Some((f64::NEG_INFINITY, 10.0)));
}
