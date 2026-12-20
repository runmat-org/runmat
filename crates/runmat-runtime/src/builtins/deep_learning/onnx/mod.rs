use runmat_builtins::{ExportOnnxOptionKey, ExportOnnxOptionValueRole};
use runmat_macros::runtime_builtin;
use runmat_value::{NumericDType, NumericStorage, ObjectInstance, Tensor, Value};
use std::collections::BTreeSet;
use std::path::PathBuf;

use crate::BuiltinResult;

use super::layer_identity::ForwardLayerKind;
use super::{
    deep_learning_error, layer_names, logical_scalar, model, numeric_scalar, parse_name_values,
    positive_i64, scalar_text, unsupported_error, DLARRAY_CLASS, FEATURE_INPUT_LAYER_CLASS,
};

const EXPORT_ONNX: &str = "exportONNXNetwork";
const DEFAULT_OPSET_VERSION: i64 = 14;
const MIN_SUPPORTED_OPSET_VERSION: i64 = 13;
const MAX_SUPPORTED_OPSET_VERSION: i64 = 20;
const ONNX_FLOAT: i32 = 1;
const ONNX_DOUBLE: i32 = 11;

mod admission;
mod encode;
mod graph;
mod image_graph;
mod import;
mod options;
mod read;
mod types;

use admission::admit_export_call;
use encode::encode_model;
#[cfg(test)]
use encode::{encode_initializer, put_varint};
use graph::build_export_graph;
#[cfg(test)]
use graph::{merge_export_dtype, tensor_to_row_major_2d};
#[cfg(test)]
pub(super) use options::integer_scalar;
use options::{parse_export_options, parse_option_inputs, unsupported_option, validate_option};
use types::*;

#[runtime_builtin(
    name = "exportONNXNetwork",
    binding_variant = "default",
    builtin_path = "crate::builtins::deep_learning::onnx"
)]
pub(super) async fn export_onnx_network_builtin(
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    if matches!(crate::output_count::current_output_count(), Some(n) if n > 0) {
        return Err(deep_learning_error(
            EXPORT_ONNX,
            "exportONNXNetwork does not return output arguments",
        ));
    }

    let admitted = admit_export_call(args).await?;
    let graph = build_export_graph(&admitted.network, &admitted.layers, &admitted.options)?;
    let bytes = encode_model(&graph, admitted.options.opset_version);
    runmat_filesystem::write_async(PathBuf::from(&admitted.filename), &bytes)
        .await
        .map_err(|err| {
            crate::build_runtime_error(format!(
                "exportONNXNetwork: failed to write '{}': {err}",
                admitted.filename
            ))
            .with_builtin(EXPORT_ONNX)
            .with_identifier("RunMat:deepLearning:InvalidInput")
            .with_source(err)
            .build()
        })?;
    Ok(Value::output_list(Vec::new()))
}

#[runtime_builtin(
    name = "importONNXLayers",
    binding_variant = "default",
    context = true,
    requested_outputs = true,
    builtin_path = "crate::builtins::deep_learning::onnx"
)]
pub(super) async fn import_onnx_layers_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    requested_outputs: Option<usize>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<crate::execution::RootedValue> {
    import::from_file(
        runtime.as_ref(),
        requested_outputs,
        args.view(),
        import::ResultKind::Layers,
    )
    .await
}

#[runtime_builtin(
    name = "importONNXNetwork",
    binding_variant = "default",
    context = true,
    requested_outputs = true,
    builtin_path = "crate::builtins::deep_learning::onnx"
)]
pub(super) async fn import_onnx_network_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    requested_outputs: Option<usize>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<crate::execution::RootedValue> {
    import::from_file(
        runtime.as_ref(),
        requested_outputs,
        args.view(),
        import::ResultKind::Network,
    )
    .await
}

#[cfg(test)]
mod tests;
