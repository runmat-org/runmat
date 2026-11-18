//! Canonical affine evaluation order. Old and ordinary Dense layers lead
//! with the bias; imports can retain an explicitly separate addition.
use runmat_builtins::DeepLearningLayerStructuralProperty as P;
use runmat_value::ObjectInstance;

use crate::builtins::deep_learning::{deep_learning_error, layer_helpers, logical_scalar};
use crate::BuiltinResult;

#[derive(Clone, Copy, Eq, PartialEq)]
pub(in crate::builtins::deep_learning) enum BiasMode {
    Absent,
    Leading,
    AfterDot,
}

impl BiasMode {
    pub fn from_layer(layer: &ObjectInstance, function: &'static str) -> BuiltinResult<Self> {
        let has_bias = layer_helpers::layer_has_bias(layer, function)?;
        let key = P::DenseBiasAfterDot.canonical_name();
        let after_dot = layer
            .property(key)
            .map(|value| logical_scalar(value, function, key))
            .transpose()?
            .unwrap_or(false);
        match (has_bias, after_dot) {
            (true, false) => Ok(Self::Leading),
            (true, true) => Ok(Self::AfterDot),
            (false, false) => Ok(Self::Absent),
            (false, true) => Err(deep_learning_error(
                function,
                format!("{function}: post-dot Dense addition requires a Bias slot"),
            )),
        }
    }

    pub fn has_bias(self) -> bool {
        self != Self::Absent
    }
}
