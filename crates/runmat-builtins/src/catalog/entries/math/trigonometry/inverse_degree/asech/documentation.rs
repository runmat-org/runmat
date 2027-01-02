use super::super::reciprocal_docs::documentation;

pub(super) const DOCUMENTATION: crate::BuiltinDocumentation = documentation!(
    "asech", "Compute the inverse hyperbolic secant of each element.", "acosh",
    "y = asech(0.5)", "assert(abs(y - (acosh(2))) < 1e-12);",
    "https://www.mathworks.com/help/matlab/ref/double.asech.html",
    "https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/math/trigonometry/inverse_degree/asech.rs",
);
