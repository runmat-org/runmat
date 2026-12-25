use super::*;
use crate::builtins::fea::test_support::load_stl_fixture;
use crate::builtins::fea::values::{
    friction_coefficient_builtin, heat_transfer_coefficient_builtin,
    thermal_contact_resistance_builtin,
};
use crate::builtins::geometry::geometry_asset_from_value_with_builtin;
use crate::builtins::geometry::region::geometry_region_builtin;
use futures::executor::block_on;

fn regions(asset: &Value) -> (Value, Value) {
    let decoded = geometry_asset_from_value_with_builtin(asset, "fea.typed-interface.test")
        .expect("geometry should decode");
    let primary = block_on(geometry_region_builtin(
        asset.clone(),
        decoded.regions[0].region_id.clone(),
    ))
    .expect("region should resolve");
    let mut secondary = primary.clone();
    let Value::Object(object) = &mut secondary else {
        panic!("geometry.region should be an object")
    };
    crate::builtins::fea::object_api::replace(
        "fea.fixture",
        object,
        "region_id",
        Value::String("secondary".into()),
    )
    .expect("ordinary fixture property edit");
    (primary, secondary)
}

#[test]
fn concrete_interfaces_are_geometry_bound_portable_and_class_checked() {
    let tmp = tempfile::TempDir::new().unwrap();
    let asset = load_stl_fixture(&tmp.path().join("part.stl"), 1.0);
    let geometry = geometry_asset_from_value_with_builtin(&asset, "fea.typed-interface.test")
        .expect("geometry should decode");
    let (primary, secondary) = regions(&asset);
    let friction = block_on(friction_coefficient_builtin(Value::Num(0.2))).unwrap();
    let conductance = block_on(heat_transfer_coefficient_builtin(Value::Num(500.0))).unwrap();
    let resistance = block_on(thermal_contact_resistance_builtin(Value::Num(0.002))).unwrap();
    let values = [
        (
            block_on(contact_interface_frictionless_builtin(
                Value::String("frictionless".into()),
                primary.clone(),
                secondary.clone(),
            ))
            .unwrap(),
            FEA_CONTACT_INTERFACE_CLASS,
        ),
        (
            block_on(contact_interface_coulomb_builtin(
                Value::String("contact".into()),
                primary.clone(),
                secondary.clone(),
                friction,
            ))
            .unwrap(),
            FEA_CONTACT_INTERFACE_CLASS,
        ),
        (
            block_on(fluid_structure_interface_builtin(
                Value::String("fsi".into()),
                primary.clone(),
                secondary.clone(),
            ))
            .unwrap(),
            FEA_FLUID_STRUCTURE_INTERFACE_CLASS,
        ),
        (
            block_on(conjugate_heat_transfer_interface_perfect_builtin(
                Value::String("perfect".into()),
                primary.clone(),
                secondary.clone(),
            ))
            .unwrap(),
            FEA_CONJUGATE_HEAT_TRANSFER_INTERFACE_CLASS,
        ),
        (
            block_on(conjugate_heat_transfer_interface_conductance_builtin(
                Value::String("cht".into()),
                primary.clone(),
                secondary.clone(),
                conductance,
            ))
            .unwrap(),
            FEA_CONJUGATE_HEAT_TRANSFER_INTERFACE_CLASS,
        ),
        (
            block_on(conjugate_heat_transfer_interface_resistance_builtin(
                Value::String("resistance".into()),
                primary,
                secondary,
                resistance,
            ))
            .unwrap(),
            FEA_CONJUGATE_HEAT_TRANSFER_INTERFACE_CLASS,
        ),
    ];

    for (value, class_name) in values {
        assert!(
            matches!(&value, Value::Object(object) if object.class_name().display_name() == class_name)
        );
        let interface: GeometryBoundInterface =
            object_payload("fea.typed-interface.test", &value, class_name).unwrap();
        interface
            .require_geometry("fea.typed-interface.test", &geometry)
            .unwrap();
        interface
            .require_class("fea.typed-interface.test", class_name)
            .unwrap();
        let encoded = crate::execution::value_codec::encode_inline_value(&value).unwrap();
        assert_eq!(
            crate::execution::value_codec::decode_inline_value(&encoded).unwrap(),
            value
        );
    }
}

#[test]
fn interface_construction_rejects_invalid_identity_and_pairing() {
    let tmp = tempfile::TempDir::new().unwrap();
    let asset = load_stl_fixture(&tmp.path().join("part.stl"), 1.0);
    let (primary, secondary) = regions(&asset);

    let numeric_id = block_on(contact_interface_frictionless_builtin(
        Value::Int(IntValue::U8(7)),
        primary.clone(),
        secondary,
    ))
    .expect_err("numeric ids must not stringify");
    assert_eq!(numeric_id.identifier(), Some("RunMat:fea:InvalidInput"));

    let same_region = block_on(contact_interface_frictionless_builtin(
        Value::String("contact".into()),
        primary.clone(),
        primary,
    ))
    .expect_err("an interface must join distinct regions");
    assert!(same_region.message().contains("distinct"));
}

#[test]
fn interface_parameter_classes_enforce_semantic_ranges() {
    assert!(block_on(friction_coefficient_builtin(Value::Num(-0.1))).is_err());
    assert!(block_on(thermal_contact_resistance_builtin(Value::Num(-0.1))).is_err());

    let tmp = tempfile::TempDir::new().unwrap();
    let asset = load_stl_fixture(&tmp.path().join("part.stl"), 1.0);
    let (primary, secondary) = regions(&asset);
    let zero_friction = block_on(friction_coefficient_builtin(Value::Num(0.0))).unwrap();
    assert!(block_on(contact_interface_coulomb_builtin(
        Value::String("contact".into()),
        primary.clone(),
        secondary.clone(),
        zero_friction,
    ))
    .is_err());
    let zero_resistance = block_on(thermal_contact_resistance_builtin(Value::Num(0.0))).unwrap();
    assert!(
        block_on(conjugate_heat_transfer_interface_resistance_builtin(
            Value::String("cht".into()),
            primary,
            secondary,
            zero_resistance,
        ))
        .is_err()
    );
}

#[test]
fn model_composition_accepts_matching_interfaces_and_rejects_foreign_geometry() {
    let tmp = tempfile::TempDir::new().unwrap();
    let asset = load_stl_fixture(&tmp.path().join("part-a.stl"), 1.0);
    let (primary, secondary) = regions(&asset);
    let interface = block_on(contact_interface_frictionless_builtin(
        Value::String("contact".into()),
        primary,
        secondary,
    ))
    .unwrap();

    let model = create_model_object_from_args(
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::String("model".into()),
            asset,
            Value::String("Steps".into()),
            super::super::modeling::static_test_steps_value(),
            Value::String("Interfaces".into()),
            interface.clone(),
        ]),
    )
    .expect("matching interface should compose");
    let model: AnalysisModel = object_payload(MODEL_NAME, &model, FEA_MODEL_CLASS).unwrap();
    assert_eq!(model.interfaces.len(), 1);
    assert!(!model.interfaces[0].primary.region_id.is_empty());
    assert_eq!(model.interfaces[0].secondary.region_id, "secondary");

    let foreign = load_stl_fixture(&tmp.path().join("part-b.stl"), 2.0);
    let error = create_model_object_from_args(
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::String("foreign".into()),
            foreign,
            Value::String("Steps".into()),
            super::super::modeling::static_test_steps_value(),
            Value::String("Interfaces".into()),
            interface,
        ]),
    )
    .expect_err("foreign interface must be rejected");
    assert!(error.message().contains("belongs to geometry"));
}
