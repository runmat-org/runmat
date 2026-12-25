use super::*;
use runmat_value::{ComplexTensor, LogicalArray, Tensor};

#[test]
fn borrowed_owned_work_plan_bounds_existing_inline_presentations() {
    let values = [
        Value::Tensor(Tensor::from_f32(vec![0.125, -0.25], vec![1, 2]).unwrap()),
        Value::ComplexTensor(ComplexTensor::from_f32(vec![(0.5, -0.5)], vec![1, 1]).unwrap()),
        Value::LogicalArray(LogicalArray::new(vec![1, 0], vec![1, 2]).unwrap()),
        Value::String("quoted \" text\n".into()),
    ];
    let borrowed = values.iter().collect::<Vec<_>>();
    let contracts = vec![
        OwnedBuiltinDenseOutputContract {
            shape: vec![1, 2],
            allowed_element_types: vec![runmat_execution::value::ElementType::F32],
        };
        2
    ];
    let plan = OwnedInlineTransportPlan::for_values(&borrowed, 128, &contracts).unwrap();
    let encoded = values
        .iter()
        .map(super::super::encode_inline_value)
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    let actual_wire = serde_json::to_vec(&encoded).unwrap();
    assert!(u64::try_from(actual_wire.len()).unwrap() <= plan.input_wire_bound());
    assert!(plan.coordinator_peak_bytes().unwrap() > plan.input_wire_bound());
    assert!(plan.worker_peak_bytes().unwrap() > plan.input_wire_bound());
}
