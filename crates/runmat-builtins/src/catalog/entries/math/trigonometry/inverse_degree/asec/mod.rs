use super::contract::define_degree_inverse_contract;

define_degree_inverse_contract!(
    "asec",
    "ASEC",
    super::inference::Function::Arcsec,
    "Elementwise inverse secant in radians with the same shape as the input."
);
