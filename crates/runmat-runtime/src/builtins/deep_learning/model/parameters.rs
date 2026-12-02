//! One canonical network parameter authority in `Layers`.
//!
//! The public Learnables table is a derived projection. Typed keys, borrowed
//! admission, presentation, and atomic replacement live in bounded modules.
use super::*;

mod projection;
mod precision;
mod schema;
mod tape_values;
mod update;
mod validation;
mod view;

pub(in crate::builtins::deep_learning) use precision::floating_precision;
pub(in crate::builtins::deep_learning) use schema::{
    AttentionParameter, ParameterKey, ParameterRole, ParameterShape, ParameterView,
};
pub(in crate::builtins::deep_learning) use tape_values::install_annotated;
pub(in crate::builtins::deep_learning) use validation::numeric_payload_shape;
use validation::{empty_parameter, parameter_data, validate_parameter};
pub(in crate::builtins::deep_learning) use view::{view, view_layers, view_layers_with_dag};

pub(in crate::builtins) use projection::project;
pub(super) use projection::public_value;
pub(in crate::builtins) use update::apply;
pub(in crate::builtins::deep_learning) use update::{
    apply_batch_statistics, apply_updates, ParameterUpdate,
};
pub(in crate::builtins) use view::validate_matching_networks;

pub(in crate::builtins::deep_learning) fn validate_initialized_parameter(
    value: &Value,
    expected: &ParameterShape,
    role: ParameterRole,
    function: &'static str,
) -> BuiltinResult<()> {
    validate_parameter(value, expected, role, function)
}

pub(super) fn all_filled(network: &ObjectInstance, function: &'static str) -> BuiltinResult<bool> {
    Ok(first_empty(network, function)?.is_none())
}

/// The first learnable parameter of `network` that is absent or empty.
pub(in crate::builtins::deep_learning) fn first_empty(
    network: &ObjectInstance,
    function: &'static str,
) -> BuiltinResult<Option<ParameterKey>> {
    for parameter in view(network, function)? {
        let empty = match parameter.value {
            None => true,
            Some(value) => empty_parameter(parameter_data(value, function)?),
        };
        if empty {
            return Ok(Some(parameter.key));
        }
    }
    Ok(None)
}
