//! Attach admitted tape values to canonical layer parameters without
//! materializing the derived public Learnables table.

use super::super::layer_collection::{EditedLayers, LayerSlots as _};
use super::*;
use crate::builtins::deep_learning::arguments::DeepLearningObjectEdit as _;

/// The keys came from `view` before any tape leaf was created. The network is
/// still owned by the caller and has not changed between admission and commit.
pub(in crate::builtins::deep_learning) fn install_annotated(
    network: &mut ObjectInstance,
    values: Vec<(ParameterKey, Value)>,
) -> BuiltinResult<()> {
    let context = crate::context::legacy::active();
    let mut layers = EditedLayers::copy(network, context.as_ref(), "dlgradient")?;
    for (key, value) in values {
        layers.edit_layer(key.layer_index, |layer| {
            layer.replace_dl_property(key.role.name(), value)?;
            Ok(())
        })?;
    }
    layers.publish(network)
}
