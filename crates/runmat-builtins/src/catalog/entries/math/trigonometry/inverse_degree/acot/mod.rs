use super::contract::define_degree_inverse_contract;

define_degree_inverse_contract!(
    "acot",
    "ACOT",
    super::inference::Function::Arccot,
    "Elementwise inverse cotangent in radians with the same shape as the input."
);
