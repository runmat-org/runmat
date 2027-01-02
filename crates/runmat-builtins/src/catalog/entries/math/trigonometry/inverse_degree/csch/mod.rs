use super::contract::define_degree_inverse_contract;

define_degree_inverse_contract!(
    "csch",
    "CSCH",
    super::inference::Function::Csch,
    "Elementwise hyperbolic cosecant with the same shape as the input."
);
