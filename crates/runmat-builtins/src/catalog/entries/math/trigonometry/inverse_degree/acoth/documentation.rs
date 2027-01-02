use super::super::reciprocal_docs::documentation;

pub(super) const DOCUMENTATION: crate::BuiltinDocumentation = documentation!(
    "acoth", "Compute the inverse hyperbolic cotangent of each element.", "atanh",
    "y = acoth(2)", "assert(abs(y - (atanh(0.5))) < 1e-12);",
    "https://www.mathworks.com/help/matlab/ref/double.acoth.html",
    "https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/math/trigonometry/inverse_degree/acoth.rs",
);
