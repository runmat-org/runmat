use super::contract::define_degree_inverse_contract;

define_degree_inverse_contract!(
    "acoth",
    "ACOTH",
    super::inference::Function::Acoth,
    "Elementwise inverse hyperbolic cotangent with the same shape as the input."
);
