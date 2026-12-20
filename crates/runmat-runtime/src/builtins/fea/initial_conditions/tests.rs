use super::*;
use crate::builtins::geometry::region::{ensure_region_class_registered, GEOMETRY_REGION_CLASS};
use futures::executor::block_on;

fn region() -> Value {
    ensure_region_class_registered();
    let mut object = ObjectInstance::new(GEOMETRY_REGION_CLASS);
    crate::builtins::fea::object_api::replace(
        "fea.fixture",
        &mut object,
        "geometry_id",
        Value::String("geom".into()),
    )
    .expect("ordinary fixture property edit");
    crate::builtins::fea::object_api::replace(
        "fea.fixture",
        &mut object,
        "geometry_revision",
        Value::Int(IntValue::U32(4)),
    )
    .expect("ordinary fixture property edit");
    crate::builtins::fea::object_api::replace(
        "fea.fixture",
        &mut object,
        "region_id",
        Value::String("fluid".into()),
    )
    .expect("ordinary fixture property edit");
    crate::builtins::fea::object_api::replace(
        "fea.fixture",
        &mut object,
        "name",
        Value::String("Fluid".into()),
    )
    .expect("ordinary fixture property edit");
    Value::Object(object)
}

fn velocity_signal() -> Value {
    block_on(super::super::signals::velocity_constant(
        "initial.velocity".into(),
        Value::Tensor(Tensor::new_2d(vec![1.0, 2.0, 3.0], 1, 3).unwrap()),
    ))
    .unwrap()
}

#[test]
fn whole_model_initial_state_is_typed_and_portable() {
    let condition = block_on(structural_velocity(
        "initial".into(),
        block_on(whole_model_target()).unwrap(),
        velocity_signal(),
        Value::Num(0.0),
        block_on(super::super::signal_policies::sample_approach_at()).unwrap(),
        "transient".into(),
    ))
    .unwrap();
    let decoded = initial_condition_vec_from_value("test", &condition).unwrap();
    assert!(decoded[0].geometry_id.is_none());
    assert!(matches!(
        decoded[0].condition,
        InitialCondition::Velocity(InitialConditionValue {
            target: InitialConditionTarget::WholeModel,
            ..
        })
    ));
    let encoded = crate::execution::value_codec::encode_inline_value(&condition).unwrap();
    assert_eq!(
        crate::execution::value_codec::decode_inline_value(&encoded).unwrap(),
        condition
    );
}

#[test]
fn region_initial_state_retains_geometry_and_rejects_wrong_quantity() {
    let condition = block_on(fluid_velocity(
        "initial".into(),
        region(),
        velocity_signal(),
        Value::Num(0.0),
        block_on(super::super::signal_policies::sample_approach_at()).unwrap(),
        "transient".into(),
    ))
    .unwrap();
    let decoded = initial_condition_vec_from_value("test", &condition).unwrap();
    assert_eq!(decoded[0].geometry_id.as_deref(), Some("geom"));
    assert_eq!(decoded[0].geometry_revision, Some(4));

    let pressure = block_on(super::super::signals::pressure_constant(
        "pressure".into(),
        Value::Num(2.0),
    ))
    .unwrap();
    assert!(block_on(fluid_velocity(
        "bad".into(),
        region(),
        pressure,
        Value::Num(0.0),
        block_on(super::super::signal_policies::sample_approach_at()).unwrap(),
        "transient".into(),
    ))
    .is_err());
}
