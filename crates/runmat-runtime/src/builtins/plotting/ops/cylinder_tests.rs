use super::*;
use futures::executor::block_on;

async fn cylinder_builtin(args: Vec<Value>) -> BuiltinResult<Value> {
    super::cylinder_builtin(crate::call::BuiltinArguments::from_borrowed(&args, None)?).await
}

#[test]
fn default_and_profile_coordinates_have_height_and_closed_seam() {
    let (x, y, z) = block_on(make_coordinates(
        &RadiusProfile::Constant(1.0),
        20,
        3,
        false,
    ))
    .unwrap();
    let y = y.unwrap();
    let z = z.unwrap();
    assert_eq!(x.shape(), &[2, 21]);
    assert_eq!(y.shape(), &[2, 21]);
    assert_eq!(z.shape(), &[2, 21]);
    let profile = RadiusProfile::Vector(Tensor::new(vec![0.0, 2.0, 0.5], vec![1, 3]).unwrap());
    let (x, y, z) = block_on(make_coordinates(&profile, 4, 3, false)).unwrap();
    let y = y.unwrap();
    let z = z.unwrap();
    for row in 0..3 {
        let i = row;
        let seam = row + 4 * 3;
        assert_eq!(x.materialize_f64()[i], x.materialize_f64()[seam]);
        assert_eq!(y.materialize_f64()[i], y.materialize_f64()[seam]);
        assert!((z.materialize_f64()[i] - row as f64 / 2.0).abs() < 1e-12);
        for col in 0..5 {
            let p = row + col * 3;
            let radius = x.materialize_f64()[p].hypot(y.materialize_f64()[p]);
            assert!((radius - [0.0, 2.0, 0.5][row]).abs() < 1e-12);
        }
    }
}

#[test]
fn output_count_and_empty_profile_preserve_shapes() {
    let _outputs = crate::output_count::push_output_count(Some(3)).expect("output-count scope");
    let result = block_on(cylinder_builtin(vec![Value::Num(2.0), Value::Num(4.0)])).unwrap();
    let Value::OutputList(outputs) = result else {
        panic!("expected XYZ")
    };
    assert_eq!(outputs.len(), 3);
    assert!(matches!(&outputs[0], Value::Tensor(tensor) if tensor.shape() == [2,5]));
    let empty = RadiusProfile::Vector(Tensor::new(Vec::new(), vec![1, 0]).unwrap());
    let (x, _, _) = block_on(make_coordinates(&empty, 4, 1, false)).unwrap();
    assert_eq!(x.shape(), &[0, 5]);
}

#[test]
fn invalid_resolution_and_explicit_gpu_are_rejected() {
    for n in [0.0, -1.0, 2.5, f64::INFINITY] {
        assert!(block_on(parse_resolution(&Value::Num(n))).is_err());
    }
    assert!(grid_size(usize::MAX, 1).is_err());
}

#[test]
fn statement_form_publishes_surface_without_outputs() {
    let _plot_guard = crate::builtins::plotting::lock_plot_test_context();
    crate::builtins::plotting::reset_plot_state();
    let _outputs = crate::output_count::push_output_count(Some(0)).expect("output-count scope");
    let result =
        block_on(cylinder_builtin(vec![Value::Num(2.0), Value::Num(8.0)])).expect("cylinder plot");
    assert!(matches!(result, Value::OutputList(outputs) if outputs.is_empty()));
    let figure =
        crate::builtins::plotting::clone_figure(crate::builtins::plotting::current_figure_handle())
            .expect("figure");
    assert!(figure.axis_equal);
}

#[test]
fn typed_resolution_requires_extension() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
    let n = Tensor::new_integer(runmat_value::IntegerStorage::U8(vec![6]), vec![1, 1])
        .expect("typed resolution");
    let err = block_on(cylinder_builtin(vec![Value::Num(1.0), Value::Tensor(n)]))
        .expect_err("typed n is gated");
    assert_eq!(
        err.identifier(),
        Some("RunMat:compatibility:CylinderTypedResolutionExtension")
    );
}
