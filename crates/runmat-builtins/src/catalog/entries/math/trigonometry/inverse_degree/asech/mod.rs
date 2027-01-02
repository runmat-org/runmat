use super::contract::define_degree_inverse_contract;

define_degree_inverse_contract!(
    "asech",
    "ASECH",
    super::inference::Function::Asech,
    "Elementwise inverse hyperbolic secant with the same shape as the input."
);
