use super::*;
use crate::context::RuntimeContext;
use crate::execution::RuntimeExecutionService;
use runmat_value::Tensor;
use std::rc::Rc;

#[test]
fn resident_description_distinguishes_logical_views_from_numeric_storage() {
    use runmat_accelerate_api::{test_support::TestAllocationOwner, ProviderPrecision};

    let owner = TestAllocationOwner::new();
    for (element, precision, class) in [
        (
            NumericElementType::F32,
            ProviderPrecision::F32,
            NumericClass::Single,
        ),
        (
            NumericElementType::F64,
            ProviderPrecision::F64,
            NumericClass::Double,
        ),
    ] {
        let numeric = owner
            .allocate_zeroed(vec![2, 1], element, GpuTensorStorage::Real)
            .unwrap();
        let logical = owner
            .allocate_logical_zeroed(vec![2, 1], precision)
            .unwrap();
        assert!(matches!(
            state_description(&Value::GpuTensor(numeric.handle)),
            Some((shape, actual_class, StorageFact::Opaque))
                if shape == [2, 1] && actual_class == class
        ));
        assert!(state_description(&Value::GpuTensor(logical.handle)).is_none());
    }
}

#[test]
fn default_noise_does_not_inherit_single_state_class() {
    let context = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let state = Value::Tensor(Tensor::from_f32(vec![1.0, 2.0], vec![2, 1]).unwrap());
    let drift = Value::Num(0.1);
    let scale = Value::Num(0.2);
    let steps = Value::Num(3.0);
    let noise_dimensions = [Value::Num(2.0), Value::Num(1.0)];
    let prepared = prepare_stochastic_source(
        &context,
        StochasticSourceControls {
            state: &state,
            steps: ValueControlRef::Borrowed(&steps),
            drift: ValueControlRef::Borrowed(&drift),
            scale: ValueControlRef::Borrowed(&scale),
            randn_arg_count: noise_dimensions.len(),
            randn_arg: &|index| noise_dimensions.get(index).map(ValueControlRef::Borrowed),
        },
    )
    .expect("admitted source preparation")
    .expect("ordinary mixed-class source should be described");
    let plan = prepared.pattern();
    assert_eq!(plan.state_class(), NumericClass::Single);
    assert_eq!(plan.state_storage(), StorageFact::Dense);
    assert_eq!(plan.noise_class(), NumericClass::Double);
    assert_eq!(plan.noise_storage(), StorageFact::Dense);
    assert_eq!(plan.scale_noise().computation_class(), NumericClass::Double);
    assert_eq!(plan.scale_noise().result_class(), NumericClass::Double);
    assert_eq!(plan.drift_scaled().result_class(), NumericClass::Double);
    assert_eq!(
        plan.first_state_factor().computation_class(),
        NumericClass::Double
    );
    assert_eq!(
        plan.first_state_factor().result_class(),
        NumericClass::Single
    );
    assert_eq!(
        plan.continuing_state_factor().result_class(),
        NumericClass::Single
    );
    assert_eq!(plan.steps(), 3);
    assert_eq!(plan.last_counter(), 3.0);

    let zero_steps = Value::Num(0.0);
    let zero = prepare_stochastic_source(
        &context,
        StochasticSourceControls {
            state: &state,
            steps: ValueControlRef::Borrowed(&zero_steps),
            drift: ValueControlRef::Borrowed(&drift),
            scale: ValueControlRef::Borrowed(&scale),
            randn_arg_count: noise_dimensions.len(),
            randn_arg: &|index| noise_dimensions.get(index).map(ValueControlRef::Borrowed),
        },
    )
    .expect("zero-step preparation");
    assert!(zero.is_none());

    let scalar_state = Value::Num(2.0);
    let scalar_steps = Value::Num(1.0);
    let scalar = prepare_stochastic_source(
        &context,
        StochasticSourceControls {
            state: &scalar_state,
            steps: ValueControlRef::Borrowed(&scalar_steps),
            drift: ValueControlRef::Borrowed(&drift),
            scale: ValueControlRef::Borrowed(&scale),
            randn_arg_count: 0,
            randn_arg: &|_| None,
        },
    )
    .expect("scalar source preparation")
    .expect("ordinary scalar source should be described");
    let scalar = scalar.pattern();
    assert_eq!(scalar.shape(), &[1, 1]);
    assert_eq!(scalar.state_storage(), StorageFact::Scalar);
    assert_eq!(scalar.noise_storage(), StorageFact::Scalar);
    assert_eq!(scalar.result_class(), NumericClass::Double);
}
