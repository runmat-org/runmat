use super::contract::define_degree_inverse_contract;

define_degree_inverse_contract!(
    "acsc",
    "ACSC",
    super::inference::Function::Arccsc,
    "Elementwise inverse cosecant in radians with the same shape as the input."
);
