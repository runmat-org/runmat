use super::*;
use crate::builtins::plotting::plot::plot_builtin;
use crate::builtins::plotting::subplot::subplot_builtin;
use crate::builtins::plotting::tests::{ensure_plot_test_env, lock_plot_registry};
use crate::builtins::plotting::{clear_figure, clone_figure, reset_hold_state_for_run};
use runmat_value::{IntegerStorage, StringArray};

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn colororder_numeric_rgb_preserves_dense_rank_boundaries() {
    let row = Tensor::new(vec![1.0, 0.0, 0.0], vec![3]).unwrap();
    assert_eq!(
        colors_from_tensor(&row).unwrap(),
        vec![Vec4::new(1.0, 0.0, 0.0, 1.0)]
    );

    let scalar = Tensor::new(vec![1.0], Vec::new()).unwrap();
    assert!(colors_from_tensor(&scalar)
        .expect_err("rank-zero tensor has no RGB columns")
        .message()
        .contains("m-by-3"));
}

fn setup_plot_tests() -> crate::builtins::plotting::state::PlotTestLockGuard {
    let guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    guard
}

fn rgb_matrix(data: Vec<f64>, rows: usize) -> Value {
    Value::Tensor(Tensor::new(data, vec![rows, 3]).expect("RGB matrix"))
}

fn integer_rgb_matrix(data: Vec<u8>, rows: usize) -> Value {
    let tensor =
        Tensor::new_integer(runmat_value::IntegerStorage::U8(data), vec![rows, 3]).unwrap();
    Value::Tensor(tensor)
}

fn tensor_data(value: Value) -> Vec<f64> {
    Tensor::try_from(&value).unwrap().materialize_f64()
}

fn assert_close(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (idx, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!((a - e).abs() < 1.0e-6, "value {idx}: expected {e}, got {a}");
    }
}

#[test]
fn colororder_sets_and_queries_current_figure_matrix() {
    let _guard = setup_plot_tests();
    let colors = rgb_matrix(vec![1.0, 0.0, 0.0, 0.5, 0.0, 1.0], 2);
    let set = colororder_builtin(vec![colors]).unwrap();
    assert_eq!(tensor_data(set), vec![1.0, 0.0, 0.0, 0.5, 0.0, 1.0]);
    let queried = colororder_builtin(Vec::new()).unwrap();
    assert_eq!(tensor_data(queried), vec![1.0, 0.0, 0.0, 0.5, 0.0, 1.0]);
}

#[test]
fn colororder_reads_typed_integer_rgb_storage_exactly() {
    let _guard = setup_plot_tests();
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let colors = integer_rgb_matrix(vec![1, 0, 0, 0, 1, 0], 2);
    let set = colororder_builtin(vec![colors]).unwrap();
    assert_eq!(tensor_data(set), vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
}

#[test]
fn colororder_runmat_integer_extension_covers_all_eight_classes() {
    let _guard = setup_plot_tests();
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let storages = [
        IntegerStorage::I8(vec![1, 0, 1]),
        IntegerStorage::I16(vec![1, 0, 1]),
        IntegerStorage::I32(vec![1, 0, 1]),
        IntegerStorage::I64(vec![1, 0, 1]),
        IntegerStorage::U8(vec![1, 0, 1]),
        IntegerStorage::U16(vec![1, 0, 1]),
        IntegerStorage::U32(vec![1, 0, 1]),
        IntegerStorage::U64(vec![1, 0, 1]),
    ];
    for storage in storages {
        let colors = Value::Tensor(Tensor::new_integer(storage, vec![1, 3]).unwrap());
        colororder_builtin(vec![colors]).expect("RunMat integer RGB extension");
        let queried = colororder_builtin(Vec::new()).unwrap();
        assert_eq!(tensor_data(queried), vec![1.0, 0.0, 1.0]);
    }
}

#[test]
fn colororder_integer_extension_is_gated_before_conversion() {
    let _guard = setup_plot_tests();
    let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
    let colors =
        Value::Tensor(Tensor::new_integer(IntegerStorage::U8(vec![1, 0, 1]), vec![1, 3]).unwrap());
    let err = colororder_builtin(vec![colors]).unwrap_err();
    assert_eq!(
        err.identifier(),
        Some("RunMat:compatibility:ColororderIntegerRgbExtension")
    );
}

#[test]
fn colororder_integer_extension_rejects_channels_outside_zero_one() {
    let _guard = setup_plot_tests();
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let colors = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U64(vec![u64::MAX, 0, 1]), vec![1, 3]).unwrap(),
    );
    let err = colororder_builtin(vec![colors]).unwrap_err();
    assert!(err.to_string().contains("values in [0, 1]"));
}

#[test]
fn colororder_rejects_typed_integer_targets_without_f64_aliasing() {
    let _guard = setup_plot_tests();
    let colors = rgb_matrix(vec![1.0, 0.0, 0.0], 1);
    let err = colororder_builtin(vec![
        Value::Int(runmat_value::IntValue::U64(u64::MAX)),
        colors,
    ])
    .unwrap_err();
    assert!(err.to_string().contains("not a typed integer"));
}

#[test]
fn colororder_descriptor_distinguishes_query_and_setter_outputs() {
    let query = COLORORDER_DESCRIPTOR
        .signatures
        .iter()
        .find(|signature| signature.label == "C = colororder()")
        .unwrap();
    assert_eq!(query.outputs.len(), 1);
    for label in [
        "colororder(colors)",
        "colororder(palettename)",
        "colororder(target, colors)",
    ] {
        let setter = COLORORDER_DESCRIPTOR
            .signatures
            .iter()
            .find(|signature| signature.label == label)
            .unwrap();
        assert!(setter.outputs.is_empty());
    }
    assert_eq!(COLORORDER_INTEGER_INPUTS[0].classes.len(), 8);
    assert_eq!(
        COLORORDER_INTEGER_CAPABILITIES[0].output_class,
        BuiltinIntegerOutputClassRule::NotApplicable
    );
}

#[test]
fn colororder_accepts_names_hex_cells_and_palettes() {
    let _guard = setup_plot_tests();
    let strings = Value::StringArray(
        StringArray::new(vec!["red".into(), "#0F0".into(), "b".into()], vec![1, 3]).unwrap(),
    );
    let set = colororder_builtin(vec![strings]).unwrap();
    assert_eq!(
        tensor_data(set),
        vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    );

    let cell = Value::Cell(
        CellArray::new(
            vec![
                Value::String("cyan".into()),
                Value::String("#ff00ff".into()),
            ],
            1,
            2,
        )
        .unwrap(),
    );
    let set = colororder_builtin(vec![cell]).unwrap();
    assert_eq!(tensor_data(set), vec![0.0, 1.0, 1.0, 0.0, 1.0, 1.0]);

    let gem = colororder_builtin(vec![Value::String("default".into())]).unwrap();
    let tensor = Tensor::try_from(&gem).unwrap();
    assert_eq!(tensor.cols(), 3);
    assert!(tensor.rows() >= 7);
}

#[test]
fn colororder_rejects_gpu_color_arrays_without_gathering() {
    let _guard = setup_plot_tests();
    let handle = runmat_accelerate_api::test_support::TestAllocationOwner::new()
        .allocate_zeroed(
            vec![1, 3],
            runmat_accelerate_api::NumericElementType::F64,
            runmat_accelerate_api::GpuTensorStorage::Real,
        )
        .unwrap()
        .handle;
    let err = colororder_builtin(vec![Value::GpuTensor(handle)])
        .expect_err("gpu color arrays must stay unsupported at the API boundary");
    assert!(err
        .to_string()
        .contains("color arrays must be host scalars"));
}

#[test]
fn colororder_target_axes_does_not_change_active_axes() {
    let _guard = setup_plot_tests();
    let ax1 = subplot_builtin(Value::Num(1.0), Value::Num(2.0), Value::Num(1.0)).unwrap();
    let ax2 = subplot_builtin(Value::Num(1.0), Value::Num(2.0), Value::Num(2.0)).unwrap();
    let _ = subplot_builtin(Value::Num(1.0), Value::Num(2.0), Value::Num(1.0)).unwrap();

    let colors = rgb_matrix(vec![0.2, 0.4, 0.6], 1);
    let _ = colororder_builtin(vec![Value::Num(ax2), colors]).unwrap();
    let active = crate::builtins::plotting::gca::gca_builtin(Vec::new()).unwrap();
    assert_eq!(active, Value::Num(ax1));

    let queried = colororder_builtin(vec![Value::Num(ax2)]).unwrap();
    assert_close(&tensor_data(queried), &[0.2, 0.4, 0.6]);
    {
        let _strict = crate::compatibility::push_runmat_extensions_enabled(false);
        let _outputs = crate::output_count::push_output_count(Some(1)).expect("output-count scope");
        let error = colororder_builtin(vec![Value::Num(ax2), rgb_matrix(vec![1.0, 0.0, 0.0], 1)])
            .expect_err("assigned targeted setter rejects before recoloring");
        assert_eq!(
            error.identifier(),
            runmat_builtins::AXES_CONTROL_SETTER_OUTPUT_EXTENSION.error_identifier
        );
        let queried = colororder_builtin(vec![Value::Num(ax2)]).unwrap();
        assert_close(&tensor_data(queried), &[0.2, 0.4, 0.6]);
        assert_eq!(
            crate::builtins::plotting::gca::gca_builtin(Vec::new()).unwrap(),
            Value::Num(ax1)
        );
    }
}

#[test]
fn colororder_recolors_existing_and_future_implicit_lines() {
    let _guard = setup_plot_tests();
    let y = Value::Tensor(Tensor::new(vec![1.0, 2.0, 3.0], vec![1, 3]).expect("line data"));
    let _ = futures::executor::block_on(plot_builtin(vec![y.clone()])).unwrap();
    let colors = rgb_matrix(vec![1.0, 0.0, 0.0], 1);
    let _ = colororder_builtin(vec![colors]).unwrap();

    let fig = clone_figure(crate::builtins::plotting::current_figure_handle()).unwrap();
    let first = fig.plots().next().unwrap();
    let runmat_plot::plots::PlotElement::Line(line) = first else {
        panic!("expected line");
    };
    assert_eq!(line.color, Vec4::new(1.0, 0.0, 0.0, 1.0));

    let _ = futures::executor::block_on(plot_builtin(vec![y])).unwrap();
    let fig = clone_figure(crate::builtins::plotting::current_figure_handle()).unwrap();
    let second = fig.plots().next().unwrap();
    let runmat_plot::plots::PlotElement::Line(line) = second else {
        panic!("expected line");
    };
    assert_eq!(line.color, Vec4::new(1.0, 0.0, 0.0, 1.0));
}
