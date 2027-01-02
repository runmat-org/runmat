use super::super::reciprocal_docs::documentation;

pub(super) const DOCUMENTATION: crate::BuiltinDocumentation = documentation!(
    "acot", "Compute the inverse cotangent in radians of each element.", "atan",
    "y = acot(1)", "assert(abs(y - (pi/4)) < 1e-12);",
    "https://www.mathworks.com/help/matlab/ref/double.acot.html",
    "https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/math/trigonometry/inverse_degree/acot.rs",
);
