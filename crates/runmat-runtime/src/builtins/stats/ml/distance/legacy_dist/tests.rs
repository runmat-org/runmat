use super::*;
use crate::context::host_effect::ManagedHostEffectLedger;
use crate::context::{
    ParallelCapability, RuntimeParallelResources, RuntimeParallelService, RuntimeServicePorts,
};
use crate::execution::RuntimeExecutionService;
use runmat_value::{StructValue, Tensor};
use std::rc::Rc;

fn double(data: Vec<f64>, shape: &[usize]) -> Value {
    Value::Tensor(Tensor::new(data, shape.to_vec()).unwrap())
}

fn tensor(value: &RootedValue) -> &Tensor {
    let Value::Tensor(value) = value.value() else {
        panic!("expected dense numeric output");
    };
    value
}

#[test]
fn legacy_dist_reads_weight_rows_and_neuron_columns() {
    // Rectangular W and P distinguish every extent; the raw slices are column-major.
    let w = double(vec![0., 3., 5., 0., 4., 12.], &[3, 2]);
    let p = double(vec![0., 0., 3., 4., 0., 4., 5., 12.], &[2, 4]);
    let weights = weights(None, &w, &p).unwrap();
    let z = tensor(&weights);
    assert_eq!(z.shape(), &[3, 4]);
    let expected = [
        0.,
        5.,
        13.,
        5.,
        0.,
        68.0_f64.sqrt(),
        4.,
        3.,
        89.0_f64.sqrt(),
        13.,
        68.0_f64.sqrt(),
        0.,
    ];
    for (actual, exact) in z.as_f64_slice().unwrap().iter().zip(expected) {
        assert!((actual - exact).abs() < 1e-13);
    }

    let neurons = double(vec![0., 0., 3., 4., 0., 4.], &[2, 3]);
    let positions = positions(None, &neurons).unwrap();
    let d = tensor(&positions);
    assert_eq!(d.shape(), &[3, 3]);
    assert_eq!(
        d.as_f64_slice().unwrap(),
        &[0., 5., 4., 5., 0., 3., 4., 3., 0.]
    );
}

#[test]
fn legacy_dist_numeric_kernel_retains_shape_and_stable_euclidean_math() {
    let data = double(vec![0., 0., 3e200, 4e200], &[2, 2]);
    let positions_result = positions(None, &data).unwrap();
    let result = tensor(&positions_result).as_f64_slice().unwrap();
    assert!((result[1] / 5e200 - 1.).abs() < 1e-14);
    assert_eq!(result[1].to_bits(), result[2].to_bits());

    // These establish the current kernel conventions, not a MATLAB oracle result.
    let empty = positions(None, &double(vec![], &[0, 3])).unwrap();
    assert_eq!(tensor(&empty).shape(), &[3, 3]);
    assert_eq!(tensor(&empty).as_f64_slice().unwrap(), &[0.; 9]);
    let no_observations = positions(None, &double(vec![], &[2, 0])).unwrap();
    assert_eq!(tensor(&no_observations).shape(), &[0, 0]);
    let no_features = weights(None, &double(vec![], &[3, 0]), &double(vec![], &[0, 4])).unwrap();
    assert_eq!(tensor(&no_features).shape(), &[3, 4]);
    assert_eq!(tensor(&no_features).as_f64_slice().unwrap(), &[0.; 12]);

    let nonfinite = positions(None, &double(vec![0., f64::INFINITY, f64::NAN], &[1, 3])).unwrap();
    let values = tensor(&nonfinite).as_f64_slice().unwrap();
    assert_eq!(values[1], f64::INFINITY);
    assert!(values[4].is_nan() && values[5].is_nan());

    let huge = double(vec![], &[0, usize::MAX]);
    let failed = positions(None, &huge).unwrap_err();
    assert_eq!(failed.identifier(), Some("RunMat:dist:AllocationFailed"));
    assert!(positions(None, &double(vec![0.; 8], &[2, 2, 2])).is_err());
    assert!(weights(None, &double(vec![0.; 6], &[2, 3]), &data).is_err());
    assert!(positions(
        None,
        &Value::Tensor(Tensor::from_f32(vec![1.], vec![1, 1]).unwrap())
    )
    .is_err());
}

#[test]
fn legacy_dist_size_is_a_row_and_does_not_allocate_the_requested_weight_matrix() {
    let fp = Value::Struct(StructValue::new());
    let dimensions = weight_size(
        None,
        &Value::Num(0.),
        &Value::Num(9_007_199_254_740_992.),
        &fp,
    )
    .unwrap();
    assert_eq!(tensor(&dimensions).shape(), &[1, 2]);
    assert_eq!(
        tensor(&dimensions).as_f64_slice().unwrap(),
        &[0., 9_007_199_254_740_992.]
    );
    for bad in [-1., 3.5, f64::INFINITY, f64::NAN] {
        assert!(weight_size(None, &Value::Num(bad), &Value::Num(2.), &fp).is_err());
    }
    assert!(weight_size(None, &Value::Num(3.), &Value::Num(2.), &Value::Num(0.)).is_err());

    for control in DistControl::ALL
        .into_iter()
        .filter(|control| *control != DistControl::Size)
    {
        let command = Value::CharArray(runmat_value::CharArray::new_row(control.keyword()));
        let values = if control == DistControl::WeightDerivative {
            vec![
                command,
                Value::Num(1.),
                Value::Num(2.),
                Value::Num(1.),
                fp.clone(),
            ]
        } else {
            vec![command]
        };
        let args = crate::call::BuiltinArguments::from_borrowed(&values, None).unwrap();
        let error = evaluate(None, args.view()).unwrap_err();
        assert_eq!(error.identifier(), DIST_UNSUPPORTED_FORM.identifier);
    }

    let selected = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let _selected_outputs = {
        let _active = selected.enter();
        crate::output_count::push_output_count(Some(2)).unwrap()
    };
    let foreign = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let _active = foreign.enter();
    let _foreign_outputs = crate::output_count::push_output_count(Some(1)).unwrap();
    let input = [Value::Num(1.)];
    let arguments = crate::call::BuiltinArguments::from_borrowed(&input, Some(&selected)).unwrap();
    let error = super::super::dist_builtin_registered(Some(selected), arguments).unwrap_err();
    assert_eq!(
        error.identifier(),
        runmat_builtins::DIST_TOO_MANY_OUTPUTS.identifier
    );
}

struct Finite(ManagedHostEffectLedger);

impl RuntimeParallelService for Finite {
    fn supports(&self, _: ParallelCapability) -> bool {
        false
    }

    fn placement_resources(&self) -> RuntimeParallelResources {
        let resources = self.0.snapshot();
        RuntimeParallelResources {
            memory_available_bytes: Some(resources.free_bytes()),
            epoch: resources.epoch,
            ..Default::default()
        }
    }

    fn managed_host_effect_ledger(&self) -> Option<ManagedHostEffectLedger> {
        Some(self.0.clone())
    }
}

fn managed(ledger: &ManagedHostEffectLedger) -> RuntimeContext {
    RuntimeContext::new(Rc::new(RuntimeExecutionService::new())).with_service_ports(
        RuntimeServicePorts::default().with_parallel(Rc::new(Finite(ledger.clone()))),
    )
}

#[test]
fn legacy_dist_managed_output_is_retained_and_cancelled_output_is_retired() {
    let limited = ManagedHostEffectLedger::new(1);
    let input = double(vec![0., 1., 2., 5.], &[2, 2]);
    assert!(positions(Some(&managed(&limited)), &input).is_err());
    assert_eq!(limited.snapshot().live_reserved_bytes, 0);

    let ledger = ManagedHostEffectLedger::new(1 << 16);
    let runtime = managed(&ledger);
    let result = positions(Some(&runtime), &input).unwrap();
    assert_eq!(tensor(&result).shape(), &[2, 2]);
    assert!(ledger.snapshot().live_claimed_bytes >= 4 * 8);
    drop(result);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);

    let cancellation = runmat_execution::cancellation::CancellationSource::new();
    let runtime = runtime.with_cancellation_token(cancellation.token());
    runtime.set_error_namespace("DistFixture");
    let error = output::double_matrix(Some(&runtime), [2, 2], |_, checkpoint| {
        // The final storage has been admitted by the owning builder. Cancel
        // before any value can escape and verify the reservation retires.
        assert!(ledger.snapshot().live_reserved_bytes > 0);
        cancellation.cancel(runmat_execution::CancellationReason::User);
        checkpoint()?;
        Ok(0.)
    })
    .unwrap_err();
    assert_eq!(error.identifier(), Some("DistFixture:Cancelled"));
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
}
