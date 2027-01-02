use super::contract::define_degree_inverse_contract;

define_degree_inverse_contract!(
    "acsch",
    "ACSCH",
    super::inference::Function::Acsch,
    "Elementwise inverse hyperbolic cosecant with the same shape as the input."
);
