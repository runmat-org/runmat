use super::super::reciprocal_docs::documentation;

pub(super) const DOCUMENTATION: crate::BuiltinDocumentation = documentation!(
    "acsc", "Compute the inverse cosecant in radians of each element.", "asin",
    "y = acsc(2)", "assert(abs(y - (pi/6)) < 1e-12);",
    "https://www.mathworks.com/help/matlab/ref/double.acsc.html",
    "https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/math/trigonometry/inverse_degree/acsc.rs",
);
