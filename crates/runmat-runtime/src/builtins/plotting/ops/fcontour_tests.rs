use super::*;
use runmat_builtins::{FCONTOUR_EXTENSIONS, FCONTOUR_INTEGER_CAPABILITIES};
fn parse_fcontour_args(args: Vec<Value>) -> crate::BuiltinResult<super::ParsedFcontour> {
    super::parse_fcontour_args(crate::builtins::common::test_support::builtin_arguments(
        args,
    ))
}

async fn fcontour_builtin(args: Vec<Value>) -> crate::BuiltinResult<f64> {
    super::fcontour_builtin(
        crate::context::legacy::active(),
        crate::builtins::common::test_support::builtin_arguments(args),
    )
    .await
}

use crate::builtins::plotting::get::get_builtin;
use crate::builtins::plotting::tests::{ensure_plot_test_env, lock_plot_registry};
use crate::builtins::plotting::{clear_figure, clone_figure, current_figure_handle};
use futures::executor::block_on;
use runmat_plot::plots::PlotElement;
use std::sync::Arc;

fn every_integer_one() -> Vec<IntValue> {
    vec![
        IntValue::I8(1),
        IntValue::I16(1),
        IntValue::I32(1),
        IntValue::I64(1),
        IntValue::U8(1),
        IntValue::U16(1),
        IntValue::U32(1),
        IntValue::U64(1),
    ]
}

struct TestFunction {
    runtime: crate::context::RuntimeContext,
    binding: runmat_value::BoundFunctionBinding,
    _bound: crate::user_functions::BoundFunctionInvokerGuard,
    _numeric: crate::user_functions::FunctionInvokerGuard,
}

impl TestFunction {
    fn value(&self) -> Value {
        crate::user_functions::test_support::exact_local_value("surface", self.binding.clone())
    }
}

fn with_test_function(f: impl Fn(f64, f64) -> f64 + Send + Sync + 'static) -> TestFunction {
    let runtime = crate::user_functions::test_support::exact_fixture_runtime();
    let binding = crate::user_functions::test_support::exact_local_binding(&runtime, 1);
    let entry = runtime.enter();
    let f = Arc::new(f);
    let bound = crate::user_functions::test_support::install_bound_forwarder(binding.clone());
    let numeric = crate::user_functions::install_semantic_function_invoker(Some(Arc::new(
        move |function, args, _requested_outputs| {
            assert_eq!(function, 1);
            let f = Arc::clone(&f);
            let x = match &args[0] {
                Value::Num(value) => *value,
                other => panic!("expected first scalar argument, got {other:?}"),
            };
            let y = match &args[1] {
                Value::Num(value) => *value,
                other => panic!("expected second scalar argument, got {other:?}"),
            };
            Box::pin(async move {
                crate::user_functions::test_support::rooted_single_value_sequence(Value::Num(f(
                    x, y,
                )))
            })
        },
    )))
    .expect("call-port scope");
    drop(entry);
    TestFunction {
        runtime,
        binding,
        _bound: bound,
        _numeric: numeric,
    }
}

#[test]
fn fcontour_numeric_vector_reads_typed_integer_storage_exactly() {
    let domain = Tensor::new_integer(runmat_value::IntegerStorage::I16(vec![-4, 4]), vec![1, 2])
        .expect("typed domain vector");

    assert_eq!(
        numeric_vector(&Value::Tensor(domain)).expect("numeric vector"),
        vec![-4.0, 4.0]
    );
}

#[test]
fn fcontour_samples_function_and_returns_function_contour_handle() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    let _ = clear_figure(None);
    let fixture = with_test_function(|x, y| x * x + y);
    let _entry = fixture.runtime.enter();

    let handle = block_on(fixture.runtime.scope(fcontour_builtin(vec![
        fixture.value(),
        Value::Tensor(runmat_value::Tensor::new(vec![0.0, 1.0, 0.0, 2.0], vec![1, 4]).unwrap()),
        Value::String("MeshDensity".into()),
        Value::Num(5.0),
        Value::String("LevelList".into()),
        Value::Tensor(runmat_value::Tensor::new(vec![1.0, 2.0], vec![1, 2]).unwrap()),
        Value::String("LineWidth".into()),
        Value::Num(2.0),
        Value::String("DisplayName".into()),
        Value::String("parabola".into()),
    ])))
    .unwrap();

    let ty = get_builtin(vec![Value::Num(handle), Value::String("Type".into())]).unwrap();
    assert_eq!(ty, Value::String("functioncontour".into()));
    let mesh_density = get_builtin(vec![
        Value::Num(handle),
        Value::String("MeshDensity".into()),
    ])
    .unwrap();
    assert_eq!(mesh_density, Value::Num(5.0));
    let display_name = get_builtin(vec![
        Value::Num(handle),
        Value::String("DisplayName".into()),
    ])
    .unwrap();
    assert_eq!(display_name, Value::String("parabola".into()));

    let fig = clone_figure(current_figure_handle()).unwrap();
    let PlotElement::Contour(contour) = fig.plots().next().unwrap() else {
        panic!("expected contour plot");
    };
    assert_eq!(contour.label.as_deref(), Some("parabola"));
    assert_eq!(contour.line_width, 2.0);
}

#[test]
fn fcontour_supports_axes_target_and_linespec() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    let _ = clear_figure(None);
    let ax = crate::builtins::plotting::subplot::subplot_builtin(
        Value::Num(1.0),
        Value::Num(2.0),
        Value::Num(2.0),
    )
    .unwrap();
    let fixture = with_test_function(|x, y| x - y);
    let _entry = fixture.runtime.enter();

    let handle = block_on(fixture.runtime.scope(fcontour_builtin(vec![
        Value::Num(ax),
        fixture.value(),
        Value::Tensor(runmat_value::Tensor::new(vec![-1.0, 1.0, -1.0, 1.0], vec![1, 4]).unwrap()),
        Value::String("r--".into()),
        Value::String("MeshDensity".into()),
        Value::Num(3.0),
    ])))
    .unwrap();

    let ty = get_builtin(vec![Value::Num(handle), Value::String("Type".into())]).unwrap();
    assert_eq!(ty, Value::String("functioncontour".into()));
    let fig = clone_figure(current_figure_handle()).unwrap();
    assert_eq!(fig.plot_axes_indices()[0], 1);
}

#[test]
fn fcontour_fill_adds_filled_bands_and_reports_handle_property() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    let _ = clear_figure(None);
    let fixture = with_test_function(|x, y| x + y);
    let _entry = fixture.runtime.enter();

    let handle = block_on(fixture.runtime.scope(fcontour_builtin(vec![
        fixture.value(),
        Value::String("MeshDensity".into()),
        Value::Int(IntValue::U8(3)),
        Value::String("Fill".into()),
        Value::Int(IntValue::U16(1)),
    ])))
    .unwrap();

    let fill = get_builtin(vec![Value::Num(handle), Value::String("Fill".into())]).unwrap();
    assert_eq!(fill, Value::Bool(true));
    let fig = clone_figure(current_figure_handle()).unwrap();
    assert!(fig
        .plots()
        .any(|plot| matches!(plot, PlotElement::ContourFill(_))));
    assert!(fig
        .plots()
        .any(|plot| matches!(plot, PlotElement::Contour(_))));
}

#[test]
fn fcontour_rejects_invalid_mesh_density() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    let fixture = with_test_function(|x, y| x + y);
    let _entry = fixture.runtime.enter();
    let err = block_on(fixture.runtime.scope(fcontour_builtin(vec![
        fixture.value(),
        Value::String("MeshDensity".into()),
        Value::Num(1.0),
    ])))
    .expect_err("expected mesh-density validation error");
    assert_eq!(err.identifier(), FCONTOUR_ERROR_INVALID_ARGUMENT.identifier);
}

#[test]
fn fcontour_mesh_density_accepts_three_and_rejects_two() {
    assert_eq!(parse_mesh_density(&Value::Int(IntValue::U8(3))).unwrap(), 3);
    assert!(parse_mesh_density(&Value::Int(IntValue::U8(2))).is_err());
}

#[test]
fn fcontour_domain_requires_row_or_column_vector_shape() {
    let column =
        Tensor::new_integer(runmat_value::IntegerStorage::I8(vec![-2, 2]), vec![2, 1]).unwrap();
    let parsed = parse_domain(&Value::Tensor(column)).unwrap();
    assert_eq!((parsed.x_min, parsed.x_max), (-2.0, 2.0));

    let matrix = Tensor::new_integer(
        runmat_value::IntegerStorage::I8(vec![-2, 2, -3, 3]),
        vec![2, 2],
    )
    .unwrap();
    assert!(parse_domain(&Value::Tensor(matrix)).is_err());
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn fcontour_domain_rejects_low_rank_tensor_vectors() {
    for (shape, data) in [(Vec::new(), vec![-2.0]), (vec![2], vec![-2.0, 2.0])] {
        let value = Value::Tensor(Tensor::new(data, shape).expect("domain tensor"));
        let error = parse_domain(&value)
            .err()
            .expect("low-rank domain tensor must be rejected");
        assert!(error.message().contains("row or column vector"));
    }
}

#[test]
fn fcontour_level_list_treats_scalar_as_one_level_and_preserves_descending_order() {
    match parse_fcontour_level_list(&Value::Int(IntValue::I16(7))).unwrap() {
        ContourLevelSpec::Values(values) => assert_eq!(values, vec![7.0]),
        other => panic!("expected explicit values, got {other:?}"),
    }
    let descending =
        Tensor::new_integer(runmat_value::IntegerStorage::I16(vec![3, 2, 1]), vec![1, 3]).unwrap();
    match parse_fcontour_level_list(&Value::Tensor(descending)).unwrap() {
        ContourLevelSpec::Values(values) => assert_eq!(values, vec![3.0, 2.0, 1.0]),
        other => panic!("expected explicit values, got {other:?}"),
    }
}

#[test]
fn fcontour_level_list_rejects_matrix_shape() {
    let matrix = Tensor::new_integer(
        runmat_value::IntegerStorage::U8(vec![1, 2, 3, 4]),
        vec![2, 2],
    )
    .unwrap();
    assert!(parse_fcontour_level_list(&Value::Tensor(matrix)).is_err());
}

#[test]
fn fcontour_level_step_uses_zero_for_auto_and_positive_integer_for_spacing() {
    assert!(matches!(
        parse_fcontour_level_step(&Value::Int(IntValue::U64(0))).unwrap(),
        ContourLevelSpec::Auto
    ));
    match parse_fcontour_level_step(&Value::Int(IntValue::I8(2))).unwrap() {
        ContourLevelSpec::Step(step) => assert_eq!(step, 2.0),
        other => panic!("expected step, got {other:?}"),
    }
}

#[test]
fn fcontour_fill_accepts_zero_or_one_for_every_integer_class() {
    for one in every_integer_one() {
        assert!(parse_fcontour_fill(&Value::Int(one)).unwrap());
    }
    for zero in [
        IntValue::I8(0),
        IntValue::I16(0),
        IntValue::I32(0),
        IntValue::I64(0),
        IntValue::U8(0),
        IntValue::U16(0),
        IntValue::U32(0),
        IntValue::U64(0),
    ] {
        assert!(!parse_fcontour_fill(&Value::Int(zero)).unwrap());
    }
    assert!(parse_fcontour_fill(&Value::Int(IntValue::U8(2))).is_err());
}

#[test]
fn fcontour_positional_integer_levels_require_runmat_extension_mode() {
    let fixture = with_test_function(|x, y| x + y);
    let args = vec![fixture.value(), Value::Int(IntValue::U8(5))];
    {
        let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
        let err = parse_fcontour_args(args.clone())
            .err()
            .expect("strict mode rejects extension");
        assert_eq!(
            err.identifier(),
            FCONTOUR_POSITIONAL_LEVEL_EXTENSION.error_identifier
        );
    }
    {
        let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
        assert!(matches!(
            parse_fcontour_args(args).unwrap().level_spec,
            ContourLevelSpec::Count(5)
        ));
    }
}

#[test]
fn fcontour_declares_all_integer_roles_and_extensions() {
    assert_eq!(FCONTOUR_INTEGER_CAPABILITIES.len(), 8);
    assert_eq!(FCONTOUR_EXTENSIONS.len(), 3);
    assert!(FCONTOUR_INTEGER_CAPABILITIES
        .iter()
        .all(|capability| capability
            .inputs
            .iter()
            .all(|input| input.classes.len() == 8)));
}

#[test]
fn fcontour_mesh_density_reads_typed_integer_tensor_exactly() {
    let exact =
        runmat_value::Tensor::new_integer(runmat_value::IntegerStorage::U64(vec![400]), vec![1, 1])
            .expect("typed density");
    assert_eq!(parse_mesh_density(&Value::Tensor(exact)).unwrap(), 400);

    let too_large =
        runmat_value::Tensor::new_integer(runmat_value::IntegerStorage::U64(vec![401]), vec![1, 1])
            .expect("large density");
    assert!(parse_mesh_density(&Value::Tensor(too_large)).is_err());

    let negative =
        runmat_value::Tensor::new_integer(runmat_value::IntegerStorage::I64(vec![-1]), vec![1, 1])
            .expect("negative density");
    assert!(parse_mesh_density(&Value::Tensor(negative)).is_err());

    let boundary = if usize::BITS == 64 {
        usize::MAX as f64
    } else {
        (usize::MAX as f64) + 1.0
    };
    assert!(parse_mesh_density(&Value::Num(boundary)).is_err());
}

#[test]
fn fcontour_function_scalar_reads_typed_integer_storage_exactly() {
    let tensor =
        runmat_value::Tensor::new_integer(runmat_value::IntegerStorage::I16(vec![12]), vec![1, 1])
            .unwrap();

    assert_eq!(
        contour_value_to_scalar(Value::Tensor(tensor)).unwrap(),
        12.0
    );
}
