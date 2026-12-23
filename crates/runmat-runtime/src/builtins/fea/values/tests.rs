use super::*;
use crate::execution::value_codec::{decode_inline_value, encode_inline_value};
use futures::executor::block_on;

#[test]
fn scalar_quantities_convert_to_canonical_si_and_remain_portable() {
    let millimeters = block_on(displacement_millimeters_builtin(Value::Int(IntValue::U16(
        25,
    ))))
    .expect("displacement");
    assert_eq!(
        quantity_scalar("test", &millimeters, DISPLACEMENT_CLASS, "meters").unwrap(),
        0.025
    );
    assert_eq!(
        decode_inline_value(&encode_inline_value(&millimeters).expect("encode")).expect("decode"),
        millimeters
    );

    let celsius = block_on(temperature_celsius_builtin(Value::Num(20.0))).expect("temperature");
    assert_eq!(
        quantity_scalar("test", &celsius, TEMPERATURE_CLASS, "kelvin").unwrap(),
        293.15
    );
    let difference = block_on(temperature_difference_celsius_builtin(Value::Num(-20.0)))
        .expect("temperature difference");
    assert_eq!(
        quantity_scalar("test", &difference, TEMPERATURE_DIFFERENCE_CLASS, "kelvin").unwrap(),
        -20.0
    );
}

#[test]
fn quantity_classes_reject_wrong_dimensions_and_invalid_values() {
    let pressure = block_on(pressure_pascals_builtin(Value::Num(5.0))).expect("pressure");
    assert!(quantity_scalar("test", &pressure, DISPLACEMENT_CLASS, "meters").is_err());
    assert!(block_on(rotation_radians_builtin(Value::Num(f64::NAN))).is_err());
    assert!(block_on(temperature_kelvin_builtin(Value::Num(-0.01))).is_err());
    assert!(block_on(length_meters_builtin(Value::Num(-1.0))).is_err());
    assert!(block_on(heat_transfer_coefficient_builtin(Value::Num(-1.0))).is_err());
    assert!(block_on(specific_acoustic_impedance_builtin(Value::Num(0.0))).is_err());
    assert!(block_on(position_meters_builtin(Value::Tensor(
        Tensor::new_2d(vec![1.0, 2.0], 1, 2).unwrap()
    )))
    .is_err());
}

#[test]
fn positions_preserve_vector_shape_and_unit_conversion() {
    let value = block_on(position_millimeters_builtin(Value::Tensor(
        Tensor::new_2d(vec![1000.0, 2000.0, 3000.0], 1, 3).unwrap(),
    )))
    .expect("position");
    let Value::Object(object) = value else {
        panic!("expected position object")
    };
    let Some(Value::Tensor(coordinates)) = object.properties().get("meters") else {
        panic!("expected coordinate tensor")
    };
    assert_eq!(coordinates.shape(), vec![1, 3]);
    assert_eq!(coordinates.materialize_f64(), vec![1.0, 2.0, 3.0]);
}
