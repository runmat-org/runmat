mod acceleration_semantics;
mod array;
pub(in crate::catalog) mod deep_learning;
mod distributed;
pub(in crate::catalog) mod field_path;
mod introspection_semantics;
mod logical;
mod math;
mod math_degree_trigonometric;
mod math_hyperbolic;
mod math_reduction;
mod math_rounding;
mod math_trigonometric;
mod metadata_predicate;
mod numeric_classification;
mod parallel_semantics;
mod routing;
mod scalar_logical_reduction;
mod stats_random;
mod support;
mod unary_logical_scalar;

pub(crate) fn is_duration(value: &runmat_types::ValueFact) -> bool {
    matches!(&value.kind,runmat_types::ValueKindFact::Object(obj) if obj.runtime_class.as_ref().is_some_and(|class|class.is(runmat_types::standard::DURATION)))
}
pub(crate) fn is_temporal(value: &runmat_types::ValueFact) -> bool {
    is_duration(value)
        || matches!(&value.kind,runmat_types::ValueKindFact::Object(obj) if obj.runtime_class.as_ref().is_some_and(|class|class.is(runmat_types::standard::DATETIME)))
}

pub use distributed::infer_partition_local_call;
pub use routing::infer as infer_catalog_call;
pub use routing::{finite_fusion_fact_route, infer_fusion_numeric_fact};
pub(crate) use support::facts::{
    intrinsic_half_fact, is_intrinsic_half, materialize, materialize_floating_class,
};
pub use support::materialization::gathered_value_fact;
pub(crate) use support::object_handle::{
    app_parent_diagnostic, known_axes_target, known_invalid_scalar_object_handle,
    leading_axes_target_offset, possible_axes_target,
};
pub(crate) use support::text::{
    character_row_or_empty, known_invalid_text_scalar, possible_character_row,
};
pub(crate) use support::text::{invalid_text_comparison_container, text_comparison_result};
pub(crate) use support::{argument_error, finish_fixed};
pub(super) use support::{
    default_double_scalar, finish_fixed_outputs, literal_text, numeric_kind,
    preserved_binary_residency,
};

pub(crate) use support::finish_positional;
