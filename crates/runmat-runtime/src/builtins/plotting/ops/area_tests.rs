use runmat_builtins::{AREA_DESCRIPTOR, AREA_EXTENSIONS, AREA_INTEGER_CAPABILITIES};
fn area_builtin(args: Vec<Value>) -> crate::BuiltinResult<Value> {
    futures::executor::block_on(super::area_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(args),
    ))
}
fn parse_area_style_args(args: &[Value]) -> crate::BuiltinResult<super::ParsedAreaStyle> {
    futures::executor::block_on(super::parse_area_style_args(args))
}
use super::*;
use crate::builtins::common::{gpu_helpers, test_support};
use crate::builtins::plotting::get::get_builtin;
use crate::builtins::plotting::tests::{ensure_plot_test_env, lock_plot_registry};
use crate::builtins::plotting::{
    clear_figure, clone_figure, current_figure_handle, reset_hold_state_for_run,
};
use runmat_plot::plots::PlotElement;

#[cfg(feature = "wgpu")]
fn register_wgpu_provider_available() -> bool {
    runmat_accelerate::backend::wgpu::provider::register_wgpu_provider(
        runmat_accelerate::backend::wgpu::provider::WgpuProviderOptions::default(),
    )
    .is_ok()
        && runmat_accelerate_api::provider().is_some()
}

fn setup() -> crate::builtins::plotting::state::PlotTestLockGuard {
    let guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    guard
}

fn matrix_tensor(data: Vec<f64>, rows: usize, cols: usize) -> Tensor {
    Tensor::new(data, vec![rows, cols]).expect("area test matrix")
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn area_series_preserves_dense_rank_zero_and_rank_one_policy() {
    let scalar_x = Tensor::new(vec![3.0], Vec::new()).expect("scalar X");
    let scalar_y = Tensor::new(vec![5.0], Vec::new()).expect("scalar Y");
    let scalar = area_series_from_tensors(&scalar_x, &scalar_y).expect("scalar area series");
    assert_eq!(scalar, vec![(vec![3.0], vec![5.0], None)]);

    let vector_x = Tensor::new(vec![1.0, 2.0, 3.0], vec![3]).expect("rank-one X");
    let vector_y = Tensor::new(vec![4.0, 5.0, 6.0], vec![3]).expect("rank-one Y");
    let vector = area_series_from_tensors(&vector_x, &vector_y).expect("vector area series");
    assert_eq!(
        vector,
        vec![(vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0], None)]
    );

    let empty_matrix = Tensor::new(Vec::new(), vec![0, 0]).expect("empty matrix");
    assert!(vector_from_tensor(&empty_matrix).is_err());
    assert_eq!(area_shape_from_tensor(&empty_matrix), (1, 1));
    let error = area_series_from_tensors(&empty_matrix, &scalar_y)
        .expect_err("empty matrix X must not become a normalized one-element series");
    assert_eq!(error.identifier(), AREA_ERROR_INVALID_ARGUMENT.identifier);
}

fn first_handle(value: &Value) -> Value {
    match value {
        Value::Num(_) => value.clone(),
        Value::Tensor(tensor) => Value::Num(
            tensor
                .numeric_value_at(0)
                .expect("area handle vector is nonempty")
                .materialize_f64(),
        ),
        other => panic!("expected area handle output, got {other:?}"),
    }
}

fn tensor_data(value: Value) -> Vec<f64> {
    match value {
        Value::Tensor(tensor) => tensor.materialize_f64(),
        other => panic!("expected tensor, got {other:?}"),
    }
}

fn integer_value(storage: IntegerStorage) -> Value {
    let len = storage.len();
    Value::Tensor(Tensor::new_integer(storage, vec![1, len]).expect("integer vector"))
}

fn all_integer_storages() -> [IntegerStorage; 8] {
    [
        IntegerStorage::I8(vec![1, 2]),
        IntegerStorage::I16(vec![1, 2]),
        IntegerStorage::I32(vec![1, 2]),
        IntegerStorage::I64(vec![1, 2]),
        IntegerStorage::U8(vec![1, 2]),
        IntegerStorage::U16(vec![1, 2]),
        IntegerStorage::U32(vec![1, 2]),
        IntegerStorage::U64(vec![1, 2]),
    ]
}

fn all_integer_scalar_storages(value: u8) -> [IntegerStorage; 8] {
    [
        IntegerStorage::I8(vec![value as i8]),
        IntegerStorage::I16(vec![value as i16]),
        IntegerStorage::I32(vec![value as i32]),
        IntegerStorage::I64(vec![value as i64]),
        IntegerStorage::U8(vec![value]),
        IntegerStorage::U16(vec![value as u16]),
        IntegerStorage::U32(vec![value as u32]),
        IntegerStorage::U64(vec![value as u64]),
    ]
}

#[test]
fn area_vector_from_tensor_reads_typed_integer_storage_exactly() {
    let x = Tensor::new_integer(
        runmat_value::IntegerStorage::I16(vec![-1, 0, 1]),
        vec![1, 3],
    )
    .expect("typed area x vector");

    assert_eq!(
        vector_from_tensor(&x).expect("area vector"),
        vec![-1.0, 0.0, 1.0]
    );
    assert_eq!(area_shape_from_tensor(&x), (3, 1));
}

#[test]
fn area_series_reads_typed_integer_storage_without_mirror() {
    let y = Tensor::new_integer(
        runmat_value::IntegerStorage::U64(vec![1, 2, 3, 4]),
        vec![2, 2],
    )
    .expect("typed area matrix");
    let x = Tensor::new(vec![1.0, 2.0], vec![2]).expect("area x");

    let series = area_series_from_tensors(&x, &y).expect("area series");
    assert_eq!(series[0], (vec![1.0, 2.0], vec![1.0, 2.0], None));
    assert_eq!(
        series[1],
        (vec![1.0, 2.0], vec![4.0, 6.0], Some(vec![1.0, 2.0]))
    );
}

#[test]
fn area_descriptor_signatures_cover_core_forms() {
    let labels: Vec<&str> = AREA_DESCRIPTOR
        .signatures
        .iter()
        .map(|sig| sig.label)
        .collect();
    assert!(labels.contains(&"h = area(Y)"));
    assert!(labels.contains(&"h = area(X, Y)"));
    assert!(labels.contains(&"h = area(Y, basevalue)"));
    assert!(labels.contains(&"h = area(ax, X, Y, basevalue)"));
    assert!(labels.contains(&"h = area(ax, X, Y, Name, Value, ...)"));
    assert_eq!(AREA_INTEGER_CAPABILITIES.len(), 4);
    assert_eq!(AREA_EXTENSIONS, [AREA_LINESPEC_EXTENSION]);
}

#[test]
fn area_invalid_argument_uses_stable_identifier() {
    let err = area_builtin(vec![]).expect_err("missing args should fail");
    assert_eq!(err.identifier(), AREA_ERROR_INVALID_ARGUMENT.identifier);
}

#[test]
fn area_builds_stacked_series_from_matrix() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    let handle = area_builtin(vec![Value::Tensor(matrix_tensor(
        vec![1.0, 2.0, 0.5, 0.5],
        2,
        2,
    ))])
    .unwrap();
    let fig = clone_figure(current_figure_handle()).unwrap();
    assert_eq!(fig.plots().count(), 2);
    let axes = fig.axes_metadata(0).expect("area axes");
    assert_eq!(axes.title, None);
    assert_eq!(axes.x_label, None);
    assert_eq!(axes.y_label, None);
    let PlotElement::Area(first) = fig.plots().next().unwrap() else {
        panic!("expected area")
    };
    let PlotElement::Area(second) = fig.plots().nth(1).unwrap() else {
        panic!("expected area")
    };
    assert_eq!(first.y, vec![1.0, 2.0]);
    assert_eq!(second.lower_y, Some(vec![1.0, 2.0]));
    let Value::Tensor(handles) = &handle else {
        panic!("matrix Y should return a handle row vector")
    };
    assert_eq!(handles.shape(), [1, 2]);
    assert_eq!(
        get_builtin(vec![first_handle(&handle), Value::String("Type".into())]).unwrap(),
        Value::String("area".into())
    );
}

#[test]
fn area_accepts_explicit_x_with_matrix_series() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    let handle = area_builtin(vec![
        Value::Tensor(Tensor::new(vec![1.0, 2.0, 3.0, 4.0, 5.0], vec![5]).expect("area x vector")),
        Value::Tensor(matrix_tensor(
            vec![
                1.0, 2.0, 3.0, 2.0, 1.0, 2.0, 1.0, 2.0, 3.0, 2.0, 1.0, 2.0, 1.0, 2.0, 3.0,
            ],
            5,
            3,
        )),
    ])
    .unwrap();
    let fig = clone_figure(current_figure_handle()).unwrap();
    assert_eq!(fig.plots().count(), 3);
    let colors = fig
        .plots()
        .take(3)
        .map(|plot| match plot {
            PlotElement::Area(area) => area.color,
            _ => panic!("expected area"),
        })
        .collect::<Vec<_>>();
    assert_eq!(colors[0], MATLAB_COLOR_ORDER[0]);
    assert_eq!(colors[1], MATLAB_COLOR_ORDER[1]);
    assert_eq!(colors[2], MATLAB_COLOR_ORDER[2]);
    let Value::Tensor(handles) = &handle else {
        panic!("matrix Y should return a handle row vector")
    };
    assert_eq!(handles.shape(), [1, 3]);
    assert_eq!(
        get_builtin(vec![first_handle(&handle), Value::String("Type".into())]).unwrap(),
        Value::String("area".into())
    );
}

#[test]
fn area_accepts_explicit_x_with_row_vector_y() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    let _ = area_builtin(vec![
        Value::Tensor(Tensor::new(vec![0.0, 0.2, 0.4, 0.6], vec![4]).expect("area x vector")),
        Value::Tensor(Tensor::new(vec![2.0, 2.2, 2.4, 2.6], vec![1, 4]).expect("area row vector")),
    ])
    .unwrap();
    let fig = clone_figure(current_figure_handle()).unwrap();
    assert_eq!(fig.plots().count(), 1);
    let PlotElement::Area(plot) = fig.plots().next().unwrap() else {
        panic!("expected area")
    };
    assert_eq!(plot.x, vec![0.0, 0.2, 0.4, 0.6]);
    assert_eq!(plot.y, vec![2.0, 2.2, 2.4, 2.6]);
}

#[test]
fn area_accepts_all_integer_x_and_y_classes() {
    let _guard = setup();
    for storage in all_integer_storages() {
        let implicit = area_builtin(vec![integer_value(storage.clone())])
            .expect("implicit X with documented integer Y");
        assert_eq!(
            tensor_data(
                get_builtin(vec![first_handle(&implicit), Value::String("YData".into())]).unwrap()
            ),
            vec![1.0, 2.0]
        );
        let explicit = area_builtin(vec![integer_value(storage.clone()), integer_value(storage)])
            .expect("documented integer X and Y");
        assert_eq!(
            tensor_data(
                get_builtin(vec![first_handle(&explicit), Value::String("XData".into())]).unwrap()
            ),
            vec![1.0, 2.0]
        );
    }
}

#[test]
fn area_accepts_all_integer_basevalue_and_linewidth_classes() {
    for storage in all_integer_scalar_storages(3) {
        let value = integer_value(storage);
        let positional = parse_area_style_args(std::slice::from_ref(&value))
            .expect("integer positional BaseValue");
        assert_eq!(positional.base_value, 3.0);
        let named = parse_area_style_args(&[Value::String("BaseValue".into()), value.clone()])
            .expect("integer BaseValue property");
        assert_eq!(named.base_value, 3.0);
        let width = parse_area_style_args(&[Value::String("LineWidth".into()), value])
            .expect("integer LineWidth property");
        assert_eq!(width.base_value, 0.0);
    }
}

#[test]
fn area_positional_basevalue_applies_to_every_returned_series() {
    let _guard = setup();
    let handles = area_builtin(vec![
        Value::Tensor(matrix_tensor(vec![1.0, 2.0, 3.0, 4.0], 2, 2)),
        Value::Int(runmat_value::IntValue::I16(-2)),
    ])
    .expect("positional integer BaseValue");
    let Value::Tensor(handles) = handles else {
        panic!("stacked matrix should return handles")
    };
    for index in 0..handles.len() {
        let handle = Value::Num(
            handles
                .numeric_value_at(index)
                .expect("handle")
                .materialize_f64(),
        );
        assert_eq!(
            get_builtin(vec![handle, Value::String("BaseValue".into())]).unwrap(),
            Value::Num(-2.0)
        );
    }
}

#[test]
fn area_sorts_wide_integer_x_before_graphics_conversion() {
    let x = Tensor::new_integer(
        IntegerStorage::U64(vec![9_007_199_254_740_993, 9_007_199_254_740_992]),
        vec![2],
    )
    .expect("wide integer X");
    let y = Tensor::new_integer(IntegerStorage::I64(vec![10, 20]), vec![2]).expect("integer Y");
    let series = area_series_from_tensors(&x, &y).expect("area series");
    assert_eq!(series[0].1, vec![20.0, 10.0]);
}

#[test]
fn area_supports_matrix_x_with_independent_exact_column_ordering() {
    let x =
        Tensor::new_integer(IntegerStorage::I16(vec![2, 1, 4, 3]), vec![2, 2]).expect("matrix X");
    let y = Tensor::new_integer(IntegerStorage::U16(vec![20, 10, 40, 30]), vec![2, 2])
        .expect("matrix Y");
    let series = area_series_from_tensors(&x, &y).expect("matrix X series");
    assert_eq!(series[0].0, vec![1.0, 2.0]);
    assert_eq!(series[0].1, vec![10.0, 20.0]);
    assert_eq!(series[1].0, vec![3.0, 4.0]);
    assert_eq!(series[1].1, vec![40.0, 60.0]);
    assert_eq!(series[1].2, Some(vec![10.0, 20.0]));
}

#[test]
fn area_gathers_all_resident_integer_y_classes_on_the_client() {
    let _guard = setup();
    test_support::with_test_provider(|provider| {
        for (storage, baseline) in all_integer_storages()
            .into_iter()
            .zip(all_integer_scalar_storages(3))
        {
            let tensor = Tensor::new_integer(storage, vec![1, 2]).expect("resident integer Y");
            let handle = gpu_helpers::upload_tensor(provider, &tensor).expect("integer Y upload");
            let implicit = area_builtin(vec![Value::GpuTensor(handle.clone())])
                .expect("resident documented integer Y");
            assert_eq!(
                tensor_data(get_builtin(vec![implicit, Value::String("YData".into())]).unwrap()),
                vec![1.0, 2.0]
            );
            let baseline =
                Tensor::new_integer(baseline, vec![1, 1]).expect("resident integer baseline");
            let baseline =
                gpu_helpers::upload_tensor(provider, &baseline).expect("baseline upload");
            let explicit = area_builtin(vec![
                Value::GpuTensor(handle.clone()),
                Value::GpuTensor(handle),
                Value::GpuTensor(baseline),
            ])
            .expect("resident documented integer X, Y, and BaseValue");
            assert_eq!(
                tensor_data(
                    get_builtin(vec![explicit.clone(), Value::String("XData".into())]).unwrap()
                ),
                vec![1.0, 2.0]
            );
            assert_eq!(
                get_builtin(vec![explicit, Value::String("BaseValue".into())]).unwrap(),
                Value::Num(3.0)
            );
        }
    });
}

#[test]
#[cfg(feature = "wgpu")]
fn area_wgpu_gathers_all_resident_integer_y_classes_on_the_client() {
    let _plot_guard = setup();
    let _accel_guard = test_support::accel_test_lock();
    if !register_wgpu_provider_available() {
        return;
    }
    let provider = runmat_accelerate_api::provider().expect("WGPU provider");
    for (storage, baseline) in all_integer_storages()
        .into_iter()
        .zip(all_integer_scalar_storages(3))
    {
        let tensor = Tensor::new_integer(storage, vec![1, 2]).expect("resident integer Y");
        let handle = gpu_helpers::upload_tensor(provider, &tensor).expect("integer Y upload");
        let implicit =
            area_builtin(vec![Value::GpuTensor(handle.clone())]).expect("resident WGPU integer Y");
        assert_eq!(
            tensor_data(get_builtin(vec![implicit, Value::String("YData".into())]).unwrap()),
            vec![1.0, 2.0]
        );
        let baseline =
            Tensor::new_integer(baseline, vec![1, 1]).expect("resident integer baseline");
        let baseline = gpu_helpers::upload_tensor(provider, &baseline).expect("baseline upload");
        let explicit = area_builtin(vec![
            Value::GpuTensor(handle.clone()),
            Value::GpuTensor(handle),
            Value::GpuTensor(baseline),
        ])
        .expect("resident WGPU integer X, Y, and BaseValue");
        assert_eq!(
            tensor_data(
                get_builtin(vec![explicit.clone(), Value::String("XData".into())]).unwrap()
            ),
            vec![1.0, 2.0]
        );
        assert_eq!(
            get_builtin(vec![explicit, Value::String("BaseValue".into())]).unwrap(),
            Value::Num(3.0)
        );
    }
}

#[test]
fn area_rejects_logical_data() {
    let error = area_builtin(vec![Value::LogicalArray(
        runmat_value::LogicalArray::new(vec![1, 0], vec![1, 2]).expect("logical array"),
    )])
    .expect_err("logical Y is undocumented");
    assert_eq!(error.identifier(), AREA_ERROR_INVALID_ARGUMENT.identifier);
}

#[test]
fn area_linespec_is_an_explicit_runmat_extension() {
    let _guard = setup();
    let args = || {
        vec![
            Value::Tensor(Tensor::new(vec![1.0, 2.0], vec![2]).expect("area Y")),
            Value::String("--r".into()),
        ]
    };
    {
        let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
        let error = area_builtin(args()).expect_err("LineSpec extension should be gated");
        assert_eq!(error.identifier(), AREA_LINESPEC_EXTENSION.error_identifier);
    }
    {
        let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
        area_builtin(args()).expect("LineSpec extension enabled");
    }
}
