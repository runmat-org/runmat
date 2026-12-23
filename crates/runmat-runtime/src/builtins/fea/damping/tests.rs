use super::*;
use crate::builtins::fea::values::{
    rayleigh_mass_coefficient_builtin, rayleigh_stiffness_coefficient_builtin,
};
use crate::execution::value_codec::{decode_inline_value, encode_inline_value};
use futures::executor::block_on;

#[test]
fn typed_damping_laws_are_portable_and_reject_a_zero_rayleigh_pair() {
    let undamped = block_on(mechanical_damping_undamped_builtin()).expect("undamped law");
    assert_eq!(
        decode_inline_value(&encode_inline_value(&undamped).expect("encode undamped"))
            .expect("decode undamped"),
        undamped
    );

    let zero_mass = block_on(rayleigh_mass_coefficient_builtin(Value::Num(0.0)))
        .expect("zero mass coefficient");
    let zero_stiffness = block_on(rayleigh_stiffness_coefficient_builtin(Value::Num(0.0)))
        .expect("zero stiffness coefficient");
    assert!(block_on(mechanical_damping_rayleigh_builtin(
        zero_mass,
        zero_stiffness
    ))
    .is_err());

    let mass =
        block_on(rayleigh_mass_coefficient_builtin(Value::Num(0.1))).expect("mass coefficient");
    let stiffness = block_on(rayleigh_stiffness_coefficient_builtin(Value::Num(0.002)))
        .expect("stiffness coefficient");
    let rayleigh =
        block_on(mechanical_damping_rayleigh_builtin(mass, stiffness)).expect("Rayleigh law");
    assert_eq!(
        decode_inline_value(&encode_inline_value(&rayleigh).expect("encode Rayleigh"))
            .expect("decode Rayleigh"),
        rayleigh
    );
}
