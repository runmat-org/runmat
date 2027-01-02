use super::super::reciprocal_docs::documentation;

pub(super) const DOCUMENTATION: crate::BuiltinDocumentation = documentation!(
    "acsch", "Compute the inverse hyperbolic cosecant of each element.", "asinh",
    "y = acsch(0.5)", "assert(abs(y - (asinh(2))) < 1e-12);",
    "https://www.mathworks.com/help/matlab/ref/double.acsch.html",
    "https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/math/trigonometry/inverse_degree/acsch.rs",
);
