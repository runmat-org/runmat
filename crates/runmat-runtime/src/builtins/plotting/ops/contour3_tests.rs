use super::*;
async fn contour3_builtin(args: Vec<Value>) -> crate::BuiltinResult<f64> {
    super::contour3_builtin(
        crate::context::legacy::active(),
        crate::builtins::common::test_support::builtin_arguments(args),
    )
    .await
}

use crate::builtins::plotting::tests::{ensure_plot_test_env, lock_plot_registry};
use crate::builtins::plotting::{clear_figure, clone_figure, current_figure_handle};
use runmat_value::{Tensor, Value};

fn tensor_from(data: &[f64], rows: usize, cols: usize) -> Tensor {
    Tensor::new(data.to_vec(), vec![rows, cols]).expect("contour3 test tensor")
}

#[test]
fn contour3_returns_contour_handle_and_level_height_vertices() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    let _ = clear_figure(None);
    let handle = futures::executor::block_on(contour3_builtin(vec![
        Value::Tensor(tensor_from(&[0.0, 1.0, 1.0, 0.0], 2, 2)),
        Value::Tensor(tensor_from(&[0.5, 0.5], 1, 2)),
        Value::String("k".into()),
    ]))
    .expect("contour3 should return handle");
    assert!(handle.is_finite());

    let fig = clone_figure(current_figure_handle()).expect("figure");
    let PlotElement::Contour(contour) = fig.plots().next().expect("contour") else {
        panic!("expected contour plot");
    };
    assert!(contour.force_3d);
    let vertices = contour.cpu_vertices().expect("cpu vertices");
    assert!(!vertices.is_empty());
    assert!(vertices
        .iter()
        .all(|vertex| (vertex.position[2] - 0.5).abs() < f32::EPSILON));
    assert!(vertices
        .iter()
        .all(|vertex| vertex.color == [0.0, 0.0, 0.0, 1.0]));
}

#[test]
fn contour3_accepts_explicit_axes_and_linewidth() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    let _ = clear_figure(None);
    let handle = futures::executor::block_on(contour3_builtin(vec![
        Value::Tensor(tensor_from(&[0.0, 1.0], 2, 1)),
        Value::Tensor(tensor_from(&[0.0, 1.0], 2, 1)),
        Value::Tensor(tensor_from(&[0.0, 1.0, 1.0, 0.0], 2, 2)),
        Value::Tensor(tensor_from(&[1.0], 1, 1)),
        Value::String("k".into()),
        Value::String("LineWidth".into()),
        Value::Num(1.0),
    ]))
    .expect("contour3 should accept explicit axes and style");
    assert!(handle.is_finite());
    let ax = crate::builtins::plotting::subplot::subplot_builtin(
        Value::Num(1.0),
        Value::Num(1.0),
        Value::Num(1.0),
    )
    .unwrap();
    let handle = futures::executor::block_on(contour3_builtin(vec![
        Value::Num(ax),
        Value::Tensor(tensor_from(&[0.0, 1.0, 1.0, 0.0], 2, 2)),
        Value::Tensor(tensor_from(&[0.5, 0.5], 1, 2)),
    ]))
    .expect("leading axes uses shared contour grammar");
    assert_eq!(
        crate::builtins::plotting::get::get_builtin(vec![
            Value::Num(handle),
            Value::from("Parent")
        ])
        .unwrap(),
        Value::Num(ax)
    );
}

#[test]
fn contour3_catalog_infers_host_double_handle() {
    use runmat_types::*;
    let numeric = ValueKindFact::Numeric(NumericFact {
        class: NumericClass::Double,
        domain: NumericDomain::Real,
    });
    let input = ValueFact::proven(
        numeric.clone(),
        ShapeFact::from(vec![Some(3), Some(2)]),
        StorageFact::Dense,
    );
    let request = CallRequest {
        arguments: vec![input; 1],
        literals: LiteralContext::default(),
        outputs: OutputSelection::new(RequestedOutputCount::One),
    };
    let result =
        runmat_builtins::infer_catalog_call(&runmat_builtins::CONTOUR3_CATALOG_ENTRY, &request);
    assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
    assert_eq!(result.outputs.len(), 1);
    let output = &result.outputs[0];
    assert_eq!(output.kind, numeric);
    assert_eq!(output.shape, ShapeFact::Scalar);
    assert_eq!(output.storage, StorageFact::Dense);
    assert_eq!(output.residency, ResidencyFact::Host);
}
