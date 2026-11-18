//! Whole-network host admission and post-admission preparation.

mod controls;
mod geometry;
mod prepare;

pub(in crate::builtins::deep_learning) use controls::Controls;
pub(in crate::builtins::deep_learning) use geometry::{
    admit_initialization_examples, admit_training_geometry, HostNetworkPlan, StepDescriptor,
};

/// Decode persisted controls with the same validator used during inference.
pub(in crate::builtins::deep_learning) fn validate_serialized_controls(
    layer: &runmat_value::ObjectInstance,
    kind: runmat_builtins::DeepLearningLayerKind,
    function: &'static str,
) -> crate::BuiltinResult<()> {
    controls::decode(layer, kind, function).map(drop)
}

impl HostNetworkPlan<'_> {
    pub(in crate::builtins::deep_learning) fn output_axes(&self) -> &super::axes::AxisPlan {
        &self.output_axes
    }
}

use crate::builtins::deep_learning::deep_learning_error;
use crate::builtins::deep_learning::model::execution::host::network::{
    self, HostBackwardResult, HostError, HostTrace, HostValue,
};
use crate::builtins::deep_learning::model::state::StateUpdate;
use crate::BuiltinResult;

/// The saved forward trace pins its own admitted parameters and may be
/// differentiated repeatedly without consulting mutable network properties.
pub(in crate::builtins::deep_learning) fn reverse(
    trace: &HostTrace,
    output_gradient: HostValue,
    state_gradients: &[StateUpdate],
) -> BuiltinResult<HostBackwardResult> {
    network::backward(trace, output_gradient, state_gradients).map_err(|error| match error {
        HostError::ImageNormalization(error) => error,
        other => deep_learning_error("dlgradient", format!("dlgradient: {other}")),
    })
}

#[cfg(test)]
mod default_tests;
#[cfg(test)]
mod tests;
