use super::*;
async fn sphere_builtin(args: Vec<Value>) -> crate::BuiltinResult<Value> {
    super::sphere_builtin(
        crate::context::legacy::active(),
        crate::builtins::common::test_support::builtin_arguments(args),
    )
    .await
}

use futures::executor::block_on;

fn call(args: Vec<Value>) -> BuiltinResult<Value> {
    block_on(sphere_builtin(args))
}

fn output_tensors(value: Value) -> Vec<Tensor> {
    let Value::OutputList(outputs) = value else {
        panic!("expected output list, got {value:?}");
    };
    outputs
        .try_into_owned()
        .expect("unique unbounded sphere fixture outputs")
        .into_iter()
        .map(|value| match value {
            Value::Tensor(tensor) => tensor,
            other => panic!("expected tensor output, got {other:?}"),
        })
        .collect()
}

#[test]
fn sphere_default_single_output_shape() {
    let value = call(vec![]).expect("sphere");
    let Value::Tensor(tensor) = value else {
        panic!("expected X tensor");
    };
    assert_eq!(tensor.shape(), &[21, 21]);
}

#[test]
fn sphere_n_reads_typed_integer_tensor_exactly() {
    let n =
        runmat_value::Tensor::new_integer(runmat_value::IntegerStorage::U64(vec![42]), vec![1, 1])
            .expect("typed n");
    assert_eq!(block_on(parse_n_value(&Value::Tensor(n))).unwrap(), 42);

    let negative =
        runmat_value::Tensor::new_integer(runmat_value::IntegerStorage::I64(vec![-1]), vec![1, 1])
            .expect("negative n");
    assert!(block_on(parse_n_value(&Value::Tensor(negative))).is_err());

    let too_large = runmat_value::Tensor::new_integer(
        runmat_value::IntegerStorage::U64(vec![u64::MAX]),
        vec![1, 1],
    )
    .expect("large n");
    assert!(block_on(parse_n_value(&Value::Tensor(too_large))).is_err());
}

#[test]
fn sphere_typed_integer_dimension_is_gated_before_generation() {
    let n =
        runmat_value::Tensor::new_integer(runmat_value::IntegerStorage::U8(vec![4]), vec![1, 1])
            .expect("typed n");
    let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
    let err = call(vec![Value::Tensor(n)]).expect_err("typed n must be gated");
    assert_eq!(
        err.identifier(),
        Some("RunMat:compatibility:SphereTypedFaceCountExtension")
    );
}

#[test]
fn sphere_three_outputs_are_unit_sphere_coordinates() {
    let _guard = crate::output_count::push_output_count(Some(3)).expect("output-count scope");
    let outputs = output_tensors(call(vec![Value::Num(4.0)]).expect("sphere"));
    assert_eq!(outputs.len(), 3);
    for tensor in &outputs {
        assert_eq!(tensor.shape(), &[5, 5]);
    }

    let x = &outputs[0];
    let y = &outputs[1];
    let z = &outputs[2];
    for i in 0..x.materialize_f64().len() {
        let radius = (x.materialize_f64()[i] * x.materialize_f64()[i]
            + y.materialize_f64()[i] * y.materialize_f64()[i]
            + z.materialize_f64()[i] * z.materialize_f64()[i])
            .sqrt();
        assert!(
            (radius - 1.0).abs() < 1e-12,
            "point {i} is not on unit sphere: {radius}"
        );
    }

    let rows = 5;
    assert_eq!(z.materialize_f64()[0], -1.0);
    assert_eq!(z.materialize_f64()[rows - 1], 1.0);
    for row in 0..rows {
        assert!((x.materialize_f64()[row] - x.materialize_f64()[row + 4 * rows]).abs() < 1e-12);
        assert!((y.materialize_f64()[row] - y.materialize_f64()[row + 4 * rows]).abs() < 1e-12);
        assert!((z.materialize_f64()[row] - z.materialize_f64()[row + 4 * rows]).abs() < 1e-12);
    }
}

#[test]
fn sphere_two_outputs_return_x_and_y_only() {
    let _guard = crate::output_count::push_output_count(Some(2)).expect("output-count scope");
    let outputs = output_tensors(call(vec![Value::Num(3.0)]).expect("sphere"));
    assert_eq!(outputs.len(), 2);
    assert_eq!(outputs[0].shape(), &[4, 4]);
    assert_eq!(outputs[1].shape(), &[4, 4]);
}

#[test]
fn sphere_zero_faces_is_single_unit_point() {
    let _guard = crate::output_count::push_output_count(Some(3)).expect("output-count scope");
    let outputs = output_tensors(call(vec![Value::Num(0.0)]).expect("sphere"));
    assert_eq!(outputs[0].shape(), &[1, 1]);
    assert_eq!(outputs[0].materialize_f64(), vec![0.0]);
    assert_eq!(outputs[1].materialize_f64(), vec![0.0]);
    assert_eq!(outputs[2].materialize_f64(), vec![-1.0]);
}

#[test]
fn sphere_statement_form_plots_and_returns_no_outputs() {
    let _plot_guard = crate::builtins::plotting::lock_plot_test_context();
    crate::builtins::plotting::reset_plot_state();
    let _output_guard =
        crate::output_count::push_output_count(Some(0)).expect("output-count scope");
    let value = call(vec![Value::Num(4.0)]).expect("sphere plot");
    assert!(matches!(value, Value::OutputList(outputs) if outputs.is_empty()));
    let figure =
        crate::builtins::plotting::clone_figure(crate::builtins::plotting::current_figure_handle())
            .expect("figure");
    assert!(figure.axis_equal);
}

#[test]
fn sphere_rejects_invalid_n() {
    let err = call(vec![Value::Num(2.5)]).unwrap_err();
    assert_eq!(err.identifier(), Some("RunMat:sphere:InvalidArgument"));

    let err = call(vec![Value::Num(-1.0)]).unwrap_err();
    assert_eq!(err.identifier(), Some("RunMat:sphere:InvalidArgument"));

    let err = call(vec![Value::Num(f64::INFINITY)]).unwrap_err();
    assert_eq!(err.identifier(), Some("RunMat:sphere:InvalidArgument"));

    let boundary = if usize::BITS == 64 {
        usize::MAX as f64
    } else {
        (usize::MAX as f64) + 1.0
    };
    let err = call(vec![Value::Num(boundary)]).unwrap_err();
    assert_eq!(err.identifier(), Some("RunMat:sphere:InvalidArgument"));
}

#[test]
fn sphere_rejects_too_many_args_and_outputs() {
    let err = call(vec![Value::Num(1.0), Value::Num(2.0)]).unwrap_err();
    assert_eq!(err.identifier(), Some("RunMat:sphere:InvalidArgument"));

    let _guard = crate::output_count::push_output_count(Some(4)).expect("output-count scope");
    let err = call(vec![]).unwrap_err();
    assert_eq!(err.identifier(), Some("RunMat:sphere:OutputCount"));
}

#[test]
fn sphere_rejects_unbounded_grid_size() {
    let err = call(vec![Value::Num(10_000.0)]).unwrap_err();
    assert_eq!(err.identifier(), Some("RunMat:sphere:OutOfMemory"));
}

#[test]
fn sphere_type_infers_default_and_literal_shapes() {
    use runmat_types::*;
    for (arguments, literals, size) in [
        (vec![], vec![], 21),
        (
            vec![ValueFact::scalar(ValueKindFact::Numeric(NumericFact {
                class: NumericClass::Double,
                domain: NumericDomain::Real,
            }))],
            vec![LiteralValue::Number(4.0)],
            5,
        ),
    ] {
        let request = CallRequest {
            arguments,
            literals: LiteralContext::new(literals),
            outputs: OutputSelection::new(RequestedOutputCount::Exactly(3)),
        };
        let result =
            runmat_builtins::infer_catalog_call(&runmat_builtins::SPHERE_CATALOG_ENTRY, &request);
        assert!(result.diagnostics.is_empty());
        assert_eq!(result.outputs.len(), 3);
        assert!(result.outputs.iter().all(|fact| fact.shape
            == ShapeFact::from(vec![Some(size), Some(size)])
            && fact.residency == ResidencyFact::Host));
    }
}
