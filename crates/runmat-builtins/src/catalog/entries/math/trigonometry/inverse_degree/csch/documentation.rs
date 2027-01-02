use super::super::reciprocal_docs::documentation;

pub(super) const DOCUMENTATION: crate::BuiltinDocumentation = documentation!(
    "csch", "Compute the hyperbolic cosecant of each element.", "sinh",
    "y = csch(1)", "assert(abs(y - (1/sinh(1))) < 1e-12);",
    "https://www.mathworks.com/help/matlab/ref/double.csch.html",
    "https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/math/trigonometry/inverse_degree/csch.rs",
);
