use super::{fea, geometry};

// Exercise the authored Portfolio value before enabling class registration.
#[cfg(any(test, feature = "portfolio-qualification"))]
#[path = "finance/portfolio.rs"]
mod portfolio_constructor;
#[cfg(feature = "portfolio-qualification")]
pub(crate) use portfolio_constructor::qualification;

/// Register immutable value classes that are part of the runtime itself.
///
/// Execution workers call this before encoding or decoding portable values so
/// class availability never depends on which builtins happened to run first in
/// that process.
pub(crate) fn ensure_builtin_value_classes_registered() {
    super::math::optim::integer_constraint::ensure_registered();
    fea::ensure_value_classes_registered();
    geometry::region::ensure_region_class_registered();
}
