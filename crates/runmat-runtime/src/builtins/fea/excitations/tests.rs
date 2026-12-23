use super::*;
use crate::builtins::fea::signals::force_constant;
use crate::builtins::geometry::region::{ensure_region_class_registered, GEOMETRY_REGION_CLASS};
use futures::executor::block_on;
use runmat_value::CellArray;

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
        Value::Int(IntValue::U32(2)),
    )
    .expect("ordinary fixture property edit");
    crate::builtins::fea::object_api::replace(
        "fea.fixture",
        &mut object,
        "region_id",
        Value::String("load_face".into()),
    )
    .expect("ordinary fixture property edit");
    crate::builtins::fea::object_api::replace(
        "fea.fixture",
        &mut object,
        "name",
        Value::String("Load Face".into()),
    )
    .expect("ordinary fixture property edit");
    Value::Object(object)
}

#[test]
fn volume_flow_action_retains_total_quantity_policy_and_portable_class() {
    let signal = block_on(super::super::signals::volume_flow_constant(
        "flow".into(),
        Value::Num(-0.25),
    ))
    .unwrap();
    let value = block_on(acoustic_volume_velocity("speaker".into(), region(), signal)).unwrap();
    let decoded = crate::execution::value_codec::decode_inline_value(
        &crate::execution::value_codec::encode_inline_value(&value).unwrap(),
    )
    .unwrap();
    assert_eq!(decoded, value);
    let actions = bound_excitation_vec_from_value("test", &decoded).unwrap();
    let ExcitationAction::VolumeVelocity(action) = &actions[0].action else {
        panic!("volume flow must remain a typed total-flow action");
    };
    assert_eq!(action.signal_id.0, "flow");
    assert_eq!(
        action.distribution,
        ExcitationDistribution::PreserveResultant
    );
    assert!(action.projection.preserve_resultant && !action.projection.preserve_moment);
    assert!(action.direction.is_none());
    let wrong = block_on(super::super::signals::velocity_constant(
        "speed".into(),
        Value::Tensor(Tensor::new_2d(vec![1.0, 0.0, 0.0], 1, 3).unwrap()),
    ))
    .unwrap();
    assert!(block_on(acoustic_volume_velocity("bad".into(), region(), wrong)).is_err());
}

#[test]
fn force_action_and_case_preserve_separate_typed_roles() {
    let signal = block_on(force_constant(
        "tip.signal".into(),
        Value::Tensor(Tensor::new_2d(vec![0.0, -1250.0, 0.0], 1, 3).unwrap()),
    ))
    .unwrap();
    let action = block_on(structural_force("tip".into(), region(), signal)).unwrap();
    let case = block_on(excitation_case_always("service".into(), action.clone())).unwrap();
    for value in [&action, &case] {
        assert_eq!(
            crate::execution::value_codec::decode_inline_value(
                &crate::execution::value_codec::encode_inline_value(value).unwrap()
            )
            .unwrap(),
            value.clone()
        );
    }
    let actions = bound_excitation_vec_from_value("test", &action).unwrap();
    assert_eq!(actions[0].action.excitation().signal_id.0, "tip.signal");
    let cases = excitation_case_vec_from_value("test", &case).unwrap();
    assert_eq!(cases[0].action_ids, vec![ExcitationId("tip".into())]);
}

#[test]
fn action_rejects_wrong_signal_quantity_and_cases_own_membership() {
    let pressure = block_on(super::super::signals::pressure_constant(
        "pressure.signal".into(),
        Value::Num(2.0),
    ))
    .unwrap();
    assert!(block_on(structural_force("tip".into(), region(), pressure,)).is_err());

    let force = block_on(force_constant(
        "tip.signal".into(),
        Value::Tensor(Tensor::new_2d(vec![0.0, -1.0, 0.0], 1, 3).unwrap()),
    ))
    .unwrap();
    let action = block_on(structural_force("tip".into(), region(), force)).unwrap();
    assert!(block_on(excitation_case_always("other".into(), action)).is_ok());

    let malformed = Value::Cell(
        CellArray::new(vec![Value::Num(1.0)], 1, 1).expect("test cell should be valid"),
    );
    assert!(bound_excitation_vec_from_value("test", &malformed).is_err());
}

#[test]
fn model_composition_accepts_the_separate_signal_action_and_case_objects() {
    let temp = tempfile::TempDir::new().unwrap();
    let geometry =
        super::super::test_support::load_stl_fixture(&temp.path().join("loaded.stl"), 1.0);
    let asset =
        crate::builtins::geometry::geometry_asset_from_value_with_builtin(&geometry, "test")
            .unwrap();
    let region_id = asset.regions[0].region_id.clone();
    let region = block_on(crate::builtins::geometry::region::geometry_region_builtin(
        geometry.clone(),
        region_id,
    ))
    .unwrap();
    let signal = block_on(force_constant(
        "tip.signal".into(),
        Value::Tensor(Tensor::new_2d(vec![0.0, -1250.0, 0.0], 1, 3).unwrap()),
    ))
    .unwrap();
    let action = block_on(structural_force("tip".into(), region, signal.clone())).unwrap();
    let case = block_on(excitation_case_always("service".into(), action.clone())).unwrap();
    let model = super::super::modeling::create_model_object_from_args(
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::String("bracket".into()),
            geometry,
            Value::String("Steps".into()),
            super::super::modeling::static_test_steps_value(),
            Value::String("Signals".into()),
            signal,
            Value::String("Excitations".into()),
            action,
            Value::String("ExcitationCases".into()),
            case,
        ]),
    )
    .unwrap();
    let model: AnalysisModel = object_payload("test", &model, FEA_MODEL_CLASS).unwrap();
    assert_eq!(model.signals.len(), 1);
    assert_eq!(model.excitations.len(), 1);
    assert_eq!(model.excitation_cases.len(), 1);
}
