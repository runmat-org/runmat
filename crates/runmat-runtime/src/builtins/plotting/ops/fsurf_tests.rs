use super::*;
use runmat_builtins::{
    FSURF_DESCRIPTOR, FSURF_EXTENSIONS as EXTENSIONS,
    FSURF_INTEGER_CAPABILITIES as INTEGER_CAPABILITIES,
};
fn preflight_fsurf_extensions(args: &[Value]) -> crate::BuiltinResult<()> {
    super::preflight_fsurf_extensions(crate::call::FunctionArgumentView::from_slice(args))
}

async fn fsurf_builtin(args: Vec<Value>) -> crate::BuiltinResult<f64> {
    super::fsurf_builtin(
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

struct TestFunctions {
    runtime: crate::context::RuntimeContext,
    bindings: Vec<runmat_value::BoundFunctionBinding>,
    _bound: crate::user_functions::BoundFunctionInvokerGuard,
}

impl TestFunctions {
    fn value(&self, name: &str, function: usize) -> Value {
        let binding = self
            .bindings
            .iter()
            .find(|binding| binding.function == function)
            .expect("selected surface callback");
        crate::user_functions::test_support::exact_local_value(name, binding.clone())
    }
}

fn selected_functions(functions: &[usize]) -> TestFunctions {
    let runtime = crate::user_functions::test_support::exact_fixture_runtime();
    let bindings = functions
        .iter()
        .map(|function| {
            crate::user_functions::test_support::exact_local_binding(&runtime, *function)
        })
        .collect::<Vec<_>>();
    let entry = runtime.enter();
    let bound = crate::user_functions::test_support::install_bound_forwarders(bindings.clone());
    drop(entry);
    TestFunctions {
        runtime,
        bindings,
        _bound: bound,
    }
}

fn with_test_function(
    f: impl Fn(f64, f64) -> f64 + Send + Sync + 'static,
) -> (TestFunctions, crate::user_functions::FunctionInvokerGuard) {
    let fixture = selected_functions(&[1]);
    let entry = fixture.runtime.enter();
    let f = Arc::new(f);
    let numeric = crate::user_functions::install_semantic_function_invoker(Some(Arc::new(
        move |function, args, _requested_outputs| {
            assert_eq!(function, 1);
            let f = Arc::clone(&f);
            let a = match &args[0] {
                Value::Num(value) => *value,
                other => panic!("expected first scalar argument, got {other:?}"),
            };
            let b = match &args[1] {
                Value::Num(value) => *value,
                other => panic!("expected second scalar argument, got {other:?}"),
            };
            Box::pin(async move {
                crate::user_functions::test_support::rooted_single_value_sequence(Value::Num(f(
                    a, b,
                )))
            })
        },
    )))
    .expect("call-port scope");
    drop(entry);
    (fixture, numeric)
}

#[test]
fn fsurf_numeric_vector_reads_typed_integer_storage_exactly() {
    let domain = runmat_value::Tensor::new_integer(
        runmat_value::IntegerStorage::I16(vec![-2, 2]),
        vec![1, 2],
    )
    .expect("typed domain vector");

    assert_eq!(
        numeric_vector(&Value::Tensor(domain)).expect("numeric vector"),
        vec![-2.0, 2.0]
    );

    let wide = runmat_value::Tensor::new_integer(
        runmat_value::IntegerStorage::U64(vec![(1_u64 << 53) + 1, (1_u64 << 53) + 3]),
        vec![1, 2],
    )
    .expect("wide typed domain vector");
    assert!(numeric_vector(&Value::Tensor(wide)).is_err());
}

#[test]
fn fsurf_gates_integer_forms_independently() {
    let function = Value::BoundFunctionHandle(runmat_value::BoundFunctionHandle::from_data(
        runmat_value::BoundFunctionHandleData {
            name: "surface".into(),
            function: 1,
            authority: runmat_value::BoundFunctionAuthority::unavailable(1),
            source_role: runmat_types::FunctionSourceRole::Unknown,
            source_file: None,
        },
    ));
    let domain = Value::Tensor(
        runmat_value::Tensor::new_integer(
            runmat_value::IntegerStorage::I16(vec![-2, 2]),
            vec![1, 2],
        )
        .unwrap(),
    );
    let mesh = Value::Int(IntValue::U8(35));
    let _compat = crate::compatibility::push_runmat_extensions_enabled(false);

    let domain_err = preflight_fsurf_extensions(&[function.clone(), domain])
        .expect_err("strict mode rejects integer domain");
    assert_eq!(
        domain_err.identifier(),
        INTEGER_DOMAIN_EXTENSION.error_identifier
    );

    let mesh_err =
        preflight_fsurf_extensions(&[function, Value::String("MeshDensity".into()), mesh])
            .expect_err("strict mode rejects integer mesh density");
    assert_eq!(
        mesh_err.identifier(),
        INTEGER_MESH_DENSITY_EXTENSION.error_identifier
    );

    let callback_err = surface_value_to_scalar(Value::Int(IntValue::I8(1)))
        .expect_err("strict mode rejects integer callback result");
    assert_eq!(
        callback_err.identifier(),
        INTEGER_CALLBACK_OUTPUT_EXTENSION.error_identifier
    );

    let padded_mesh_err = preflight_fsurf_extensions(&[
        Value::BoundFunctionHandle(runmat_value::BoundFunctionHandle::from_data(
            runmat_value::BoundFunctionHandleData {
                name: "surface".into(),
                function: 1,
                authority: runmat_value::BoundFunctionAuthority::unavailable(1),
                source_role: runmat_types::FunctionSourceRole::Unknown,
                source_file: None,
            },
        )),
        Value::String(" MeshDensity ".into()),
        Value::Int(IntValue::U8(35)),
    ])
    .expect_err("normalized integer mesh density remains gated");
    assert_eq!(
        padded_mesh_err.identifier(),
        INTEGER_MESH_DENSITY_EXTENSION.error_identifier
    );

    let style_err = preflight_fsurf_extensions(&[
        Value::BoundFunctionHandle(runmat_value::BoundFunctionHandle::from_data(
            runmat_value::BoundFunctionHandleData {
                name: "surface".into(),
                function: 1,
                authority: runmat_value::BoundFunctionAuthority::unavailable(1),
                source_role: runmat_types::FunctionSourceRole::Unknown,
                source_file: None,
            },
        )),
        Value::String("FaceAlpha".into()),
        Value::Int(IntValue::U8(1)),
    ])
    .expect_err("integer style remains independently gated");
    assert_eq!(
        style_err.identifier(),
        INTEGER_STYLE_PROPERTY_EXTENSION.error_identifier
    );
}

#[test]
fn fsurf_declares_all_integer_roles_and_extensions() {
    assert_eq!(INTEGER_CAPABILITIES.len(), 5);
    assert_eq!(EXTENSIONS.len(), 8);
    assert!(INTEGER_CAPABILITIES.iter().all(|capability| capability
        .inputs
        .iter()
        .all(|input| input.classes.len() == 8)));
}

#[test]
fn fsurf_all_integer_classes_use_exact_domain_and_callback_boundaries() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    for storage in [
        runmat_value::IntegerStorage::I8(vec![1, 2]),
        runmat_value::IntegerStorage::I16(vec![1, 2]),
        runmat_value::IntegerStorage::I32(vec![1, 2]),
        runmat_value::IntegerStorage::I64(vec![1, 2]),
        runmat_value::IntegerStorage::U8(vec![1, 2]),
        runmat_value::IntegerStorage::U16(vec![1, 2]),
        runmat_value::IntegerStorage::U32(vec![1, 2]),
        runmat_value::IntegerStorage::U64(vec![1, 2]),
    ] {
        let tensor = runmat_value::Tensor::new_integer(storage, vec![1, 2]).unwrap();
        assert_eq!(
            numeric_vector(&Value::Tensor(tensor)).unwrap(),
            vec![1.0, 2.0]
        );
    }
    for value in [
        IntValue::I8(2),
        IntValue::I16(2),
        IntValue::I32(2),
        IntValue::I64(2),
        IntValue::U8(2),
        IntValue::U16(2),
        IntValue::U32(2),
        IntValue::U64((1_u64 << 53) + 2),
    ] {
        let expected = value.to_f64();
        assert_eq!(
            surface_value_to_scalar(Value::Int(value)).unwrap(),
            expected
        );
    }
}

#[test]
fn fsurf_integer_axes_alias_must_be_canonical() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    let _ = clear_figure(None);
    let axes = crate::builtins::plotting::gca::gca_builtin(Vec::new()).unwrap();
    let Value::Num(encoded) = axes else {
        panic!("numeric axes representation");
    };
    let function = Value::BoundFunctionHandle(runmat_value::BoundFunctionHandle::from_data(
        runmat_value::BoundFunctionHandleData {
            name: "surface".into(),
            function: 1,
            authority: runmat_value::BoundFunctionAuthority::unavailable(1),
            source_role: runmat_types::FunctionSourceRole::Unknown,
            source_file: None,
        },
    ));
    {
        let _strict = crate::compatibility::push_runmat_extensions_enabled(false);
        let error = preflight_fsurf_extensions(&[
            Value::Int(IntValue::U64(encoded as u64)),
            function.clone(),
        ])
        .expect_err("canonical typed axes alias is gated");
        assert_eq!(error.identifier(), INTEGER_AXES_EXTENSION.error_identifier);
    }
    {
        let _enabled = crate::compatibility::push_runmat_extensions_enabled(true);
        let wrapped = (encoded as u64) + (1_u64 << 52);
        let error = preflight_fsurf_extensions(&[Value::Int(IntValue::U64(wrapped)), function])
            .expect_err("wrapped axes aliases are noncanonical");
        assert_eq!(error.identifier(), FSURF_ERROR_INVALID_ARGUMENT.identifier);
    }
}

#[test]
fn fsurf_resident_integer_callback_is_gated_before_provider_access() {
    let fixture = selected_functions(&[1]);
    let _entry = fixture.runtime.enter();
    let _invoker = crate::user_functions::install_semantic_function_invoker(Some(Arc::new(
        |function, _args, _requested_outputs| {
            assert_eq!(function, 1);
            Box::pin(async {
                let handle = runmat_accelerate_api::test_support::TestAllocationOwner::new()
                    .allocate_zeroed(
                        vec![1, 1],
                        runmat_accelerate_api::NumericElementType::U64,
                        runmat_accelerate_api::GpuTensorStorage::Real,
                    )
                    .unwrap()
                    .handle;
                crate::user_functions::test_support::rooted_single_value_sequence(Value::GpuTensor(
                    handle,
                ))
            })
        },
    )))
    .expect("call-port scope");
    let _strict = crate::compatibility::push_runmat_extensions_enabled(false);
    let work =
        super::super::coordinate_admission::CoordinateWork::admit(Some(&fixture.runtime), "fsurf")
            .unwrap();
    let error = block_on(fixture.runtime.scope(call_surface_function(
        Some(&fixture.runtime),
        &work,
        &fixture.value("surface", 1),
        0.0,
        0.0,
    )))
    .expect_err("resident integer callback is rejected before gather");
    assert_eq!(
        error.identifier(),
        INTEGER_CALLBACK_OUTPUT_EXTENSION.error_identifier
    );
}

#[test]
fn fsurf_logical_and_single_callback_samples_are_gated() {
    let single = runmat_value::Tensor::from_numeric_storage(
        runmat_value::NumericStorage::F32(vec![1.0]),
        vec![1, 1],
    )
    .unwrap();
    let _strict = crate::compatibility::push_runmat_extensions_enabled(false);
    let logical_error =
        surface_value_to_scalar(Value::Bool(true)).expect_err("logical callback sample is gated");
    assert_eq!(
        logical_error.identifier(),
        LOGICAL_NUMERIC_INPUT_EXTENSION.error_identifier
    );
    let single_error = surface_value_to_scalar(Value::Tensor(single))
        .expect_err("single callback sample is gated");
    assert_eq!(
        single_error.identifier(),
        SINGLE_NUMERIC_INPUT_EXTENSION.error_identifier
    );
}

#[test]
fn fsurf_style_preflight_is_property_specific() {
    let _enabled = crate::compatibility::push_runmat_extensions_enabled(true);
    preflight_surface_style_extension("FaceAlpha", &Value::Int(IntValue::U8(1)))
        .expect("integer alpha extension");
    preflight_surface_style_extension("Visible", &Value::Int(IntValue::U64(u64::MAX)))
        .expect("boolean-style integers do not cross binary64");
    preflight_surface_style_extension("DisplayName", &Value::Int(IntValue::U8(1)))
        .expect("unsupported text value is not misclassified as an integer style extension");

    let defaults = SurfaceStyleDefaults::new(
        ColorMap::Parula,
        ShadingMode::Smooth,
        false,
        1.0,
        false,
        true,
    );
    let style = parse_surface_style_args(
        BUILTIN_NAME,
        crate::call::FunctionArgumentView::from_slice(&[
            Value::String("FaceAlpha".into()),
            Value::Int(IntValue::U8(1)),
            Value::String("Visible".into()),
            Value::Int(IntValue::U64(u64::MAX)),
        ]),
        defaults,
    )
    .expect("enabled supported integer styles");
    assert_eq!(style.alpha, 1.0);
    assert_eq!(style.visible, Some(true));
}

#[test]
fn fsurf_samples_explicit_function_surface() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    let _ = clear_figure(None);
    let (fixture, _numeric) = with_test_function(|x, y| x * x + y);
    let _entry = fixture.runtime.enter();
    let prior_roots = fixture.runtime.plot_callback_root_count();
    let prior_direct_roots = super::super::state::callbacks::direct_root_count();

    let handle = block_on(fixture.runtime.scope(fsurf_builtin(vec![
        fixture.value("surface", 1),
        Value::Tensor(runmat_value::Tensor::new(vec![0.0, 1.0, 0.0, 2.0], vec![1, 4]).unwrap()),
        Value::String("MeshDensity".into()),
        Value::Num(3.0),
        Value::String("DisplayName".into()),
        Value::String("parabola".into()),
    ])))
    .unwrap();

    let ty = get_builtin(vec![Value::Num(handle), Value::String("Type".into())]).unwrap();
    assert_eq!(ty, Value::String("functionsurface".into()));
    let callback = get_builtin(vec![Value::Num(handle), Value::String("Function".into())])
        .expect("owning session callback");
    assert_eq!(callback, fixture.value("surface", 1));
    assert_eq!(
        super::super::state::callbacks::direct_root_count(),
        prior_direct_roots
    );
    assert_eq!(fixture.runtime.plot_callback_root_count(), prior_roots + 1);
    let mesh_density = get_builtin(vec![
        Value::Num(handle),
        Value::String("MeshDensity".into()),
    ])
    .unwrap();
    assert_eq!(mesh_density, Value::Num(3.0));
    let fig = clone_figure(current_figure_handle()).unwrap();
    let PlotElement::Surface(surface) = fig.plots().next().unwrap() else {
        panic!("expected surface plot");
    };
    assert_eq!(surface.x_data.len(), 3);
    assert_eq!(surface.y_data.len(), 3);
    assert_eq!(surface.label.as_deref(), Some("parabola"));
    let z = surface.z_data.as_ref().unwrap();
    assert!((z[2][2] - 3.0).abs() < 1.0e-12);
    clear_figure(Some(current_figure_handle())).expect("clear callback scene");
    assert_eq!(fixture.runtime.plot_callback_root_count(), prior_roots);
}

#[test]
fn sibling_session_clear_revokes_scene_callback_without_owning_its_value() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    let _ = clear_figure(None);
    let (fixture, _numeric) = with_test_function(|x, y| x + y);
    let first = fixture.runtime.clone();
    let second = crate::context::RuntimeContext::new(std::rc::Rc::new(
        crate::execution::RuntimeExecutionService::new(),
    ));
    let handle = block_on(first.scope(fsurf_builtin(vec![
        fixture.value("surface", 1),
        Value::Tensor(runmat_value::Tensor::new(vec![0.0, 1.0, 0.0, 1.0], vec![1, 4]).unwrap()),
        Value::String("MeshDensity".into()),
        Value::Num(3.0),
    ])))
    .expect("first session surface");
    assert_eq!(first.plot_callback_root_count(), 1);
    {
        let _active = second.enter();
        let error = get_builtin(vec![Value::Num(handle), Value::String("Function".into())])
            .expect_err("sibling cannot observe original callable");
        assert!(error.message().contains("another or ended session"));
        clear_figure(Some(current_figure_handle())).expect("sibling clears shared scene");
    }
    assert_eq!(first.plot_callback_root_count(), 0);
}

#[test]
fn fsurf_supports_axes_target_and_parametric_surface() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    let _ = clear_figure(None);
    let ax = crate::builtins::plotting::subplot::subplot_builtin(
        Value::Num(1.0),
        Value::Num(2.0),
        Value::Num(2.0),
    )
    .unwrap();
    let fixture = selected_functions(&[11, 12, 13]);
    let _entry = fixture.runtime.enter();
    let _invoker = crate::user_functions::install_semantic_function_invoker(Some(Arc::new(
        |function, args, _requested_outputs| {
            let u = match &args[0] {
                Value::Num(value) => *value,
                other => panic!("expected first scalar argument, got {other:?}"),
            };
            let v = match &args[1] {
                Value::Num(value) => *value,
                other => panic!("expected second scalar argument, got {other:?}"),
            };
            Box::pin(async move {
                crate::user_functions::test_support::rooted_single_value_sequence(match function {
                    11 => Value::Num(u),
                    12 => Value::Num(v),
                    13 => Value::Num(u + v),
                    other => panic!("unexpected function id {other}"),
                })
            })
        },
    )))
    .expect("call-port scope");

    let handle = block_on(fixture.runtime.scope(fsurf_builtin(vec![
        Value::Num(ax),
        fixture.value("x", 11),
        fixture.value("y", 12),
        fixture.value("z", 13),
        Value::Tensor(runmat_value::Tensor::new(vec![-1.0, 1.0, 2.0, 4.0], vec![1, 4]).unwrap()),
        Value::String("MeshDensity".into()),
        Value::Num(2.0),
    ])))
    .unwrap();

    let ty = get_builtin(vec![Value::Num(handle), Value::String("Type".into())]).unwrap();
    assert_eq!(ty, Value::String("functionsurface".into()));
    let fig = clone_figure(current_figure_handle()).unwrap();
    assert_eq!(fig.plot_axes_indices()[0], 1);
    let PlotElement::Surface(surface) = fig.plots().next().unwrap() else {
        panic!("expected surface plot");
    };
    assert!(surface.x_grid.is_some());
    assert!(surface.y_grid.is_some());
    let z = surface.z_data.as_ref().unwrap();
    assert!((z[0][0] - 1.0).abs() < 1.0e-12);
    assert!((z[1][1] - 5.0).abs() < 1.0e-12);
}

#[test]
fn fsurf_allows_nonfinite_explicit_samples() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    let _ = clear_figure(None);
    let (fixture, _numeric) = with_test_function(|x, y| {
        if x == 0.0 && y == 0.0 {
            f64::NAN
        } else {
            x + y
        }
    });
    let _entry = fixture.runtime.enter();

    let handle = block_on(fixture.runtime.scope(fsurf_builtin(vec![
        fixture.value("surface", 1),
        Value::Tensor(runmat_value::Tensor::new(vec![0.0, 1.0, 0.0, 1.0], vec![1, 4]).unwrap()),
        Value::String("MeshDensity".into()),
        Value::Num(2.0),
    ])))
    .unwrap();

    let ty = get_builtin(vec![Value::Num(handle), Value::String("Type".into())]).unwrap();
    assert_eq!(ty, Value::String("functionsurface".into()));
    let fig = clone_figure(current_figure_handle()).unwrap();
    let PlotElement::Surface(surface) = fig.plots().next().unwrap() else {
        panic!("expected surface plot");
    };
    let z = surface.z_data.as_ref().unwrap();
    assert!(z[0][0].is_nan());
    assert_eq!(z[1][1], 2.0);
}

#[test]
fn fsurf_rejects_invalid_mesh_density() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    let (fixture, _numeric) = with_test_function(|x, y| x + y);
    let _entry = fixture.runtime.enter();
    let err = block_on(fixture.runtime.scope(fsurf_builtin(vec![
        Value::BoundFunctionHandle(runmat_value::BoundFunctionHandle::from_data(
            runmat_value::BoundFunctionHandleData {
                name: "surface".into(),
                function: 1,
                authority: runmat_value::BoundFunctionAuthority::unavailable(1),
                source_role: runmat_types::FunctionSourceRole::Unknown,
                source_file: None,
            },
        )),
        Value::String("MeshDensity".into()),
        Value::Num(1.0),
    ])))
    .expect_err("expected mesh-density validation error");
    assert_eq!(err.identifier(), FSURF_ERROR_INVALID_ARGUMENT.identifier);
}

#[test]
fn fsurf_mesh_density_reads_typed_integer_tensor_exactly() {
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
fn fsurf_function_scalar_reads_typed_integer_storage_exactly() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let tensor =
        runmat_value::Tensor::new_integer(runmat_value::IntegerStorage::I16(vec![12]), vec![1, 1])
            .unwrap();

    assert_eq!(
        surface_value_to_scalar(Value::Tensor(tensor)).unwrap(),
        12.0
    );

    let wide = runmat_value::Tensor::new_integer(
        runmat_value::IntegerStorage::U64(vec![(1_u64 << 53) + 1]),
        vec![1, 1],
    )
    .unwrap();
    assert!(surface_value_to_scalar(Value::Tensor(wide)).is_err());
}

#[test]
fn fsurf_descriptor_covers_parametric_and_axes_forms() {
    let labels: Vec<&str> = FSURF_DESCRIPTOR
        .signatures
        .iter()
        .map(|sig| sig.label)
        .collect();
    assert!(labels.contains(&"h = fsurf(f)"));
    assert!(labels.contains(&"h = fsurf(fx, fy, fz)"));
    assert!(labels.contains(&"h = fsurf(ax, ___)"));
}
