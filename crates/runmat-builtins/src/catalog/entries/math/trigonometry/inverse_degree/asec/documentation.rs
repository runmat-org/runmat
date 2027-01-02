use super::super::reciprocal_docs::documentation;

pub(super) const DOCUMENTATION: crate::BuiltinDocumentation = documentation!(
    "asec", "Compute the inverse secant in radians of each element.", "acos",
    "y = asec(2)", "assert(abs(y - (pi/3)) < 1e-12);",
    "https://www.mathworks.com/help/matlab/ref/double.asec.html",
    "https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/math/trigonometry/inverse_degree/asec.rs",
);
