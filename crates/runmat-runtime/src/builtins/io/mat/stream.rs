//! In-memory value streams use the same validated payload as durable preferences.
//! The version prefix identifies the RunMat encoding independently of MAT files.
use crate::execution::value_codec::{
    decode_durable_value, decode_durable_value_cooperatively_in_context, encode_durable_value,
    validate_durable_preparation, CooperativeValueCodecError,
};
use crate::{context::RuntimeContext, runtime_error::semantic_error, BuiltinResult};
use runmat_execution::value::ValuePayload;
use runmat_macros::runtime_builtin;
use runmat_value::{IntegerStorage, Tensor, Value};
const MAGIC: &[u8] = b"RunMatValue\x01";

fn check(
    runtime: Option<&RuntimeContext>,
    args: &crate::call::BuiltinArguments,
    name: &'static str,
) -> BuiltinResult<()> {
    if args.len() != 1 {
        return Err(semantic_error(
            "InvalidInput",
            format!("{name}: expected one argument"),
        ));
    }
    if crate::current_requested_outputs() > 1 {
        return Err(semantic_error(
            "TooManyOutputs",
            format!("{name}: expected one output"),
        ));
    }
    crate::context::host_allocation::require_unbounded_workspace(
        runtime,
        name,
        "value serialization requires an unrestricted workspace",
    )?;
    Ok(())
}
fn invalid(error: impl std::fmt::Display) -> crate::RuntimeError {
    semantic_error(
        "InvalidByteStream",
        format!("Cannot restore value stream: {error}"),
    )
}

#[runtime_builtin(
    name = "getByteStreamFromArray",
    binding_variant = "default",
    builtin_path = "crate::builtins::io::mat::stream",
    context = true
)]
pub async fn get_byte_stream_from_array_builtin(
    runtime: Option<RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    check(runtime.as_ref(), &args, "getByteStreamFromArray")?;
    let unsupported = |e: crate::execution::value_codec::ValueCodecError| {
        semantic_error("UnsupportedValue", format!("Cannot save value stream: {e}"))
    };
    validate_durable_preparation(&args.view()[0]).map_err(unsupported)?;
    let values = crate::dispatcher::gather_builtin_arguments_async(args, runtime.as_ref()).await?;
    let payload = encode_durable_value(&values.view()[0]).map_err(unsupported)?;
    let mut bytes = MAGIC.to_vec();
    serde_json::to_writer(&mut bytes, &payload)
        .map_err(|e| semantic_error("SerializationError", e.to_string()))?;
    let n = bytes.len();
    Tensor::new_integer(IntegerStorage::U8(bytes), vec![1, n])
        .map(Value::Tensor)
        .map_err(|e| semantic_error("SerializationError", e.to_string()))
}
#[runtime_builtin(
    name = "getArrayFromByteStream",
    binding_variant = "default",
    builtin_path = "crate::builtins::io::mat::stream",
    context = true
)]
pub async fn get_array_from_byte_stream_builtin(
    runtime: Option<RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    check(runtime.as_ref(), &args, "getArrayFromByteStream")?;
    let values = crate::dispatcher::gather_builtin_arguments_async(args, runtime.as_ref()).await?;
    let inputs = values.view();
    let expected = || invalid("expected a uint8 vector");
    let Value::Tensor(tensor) = &inputs[0] else {
        return Err(expected());
    };
    if tensor.shape().len() > 2 || tensor.shape().iter().filter(|&&d| d > 1).count() > 1 {
        return Err(expected());
    }
    let Some(IntegerStorage::U8(bytes)) = tensor.integer_storage() else {
        return Err(expected());
    };
    let data = bytes
        .strip_prefix(MAGIC)
        .ok_or_else(|| invalid("unknown stream format or version"))?;
    let payload: ValuePayload = serde_json::from_slice(data).map_err(invalid)?;
    if let Some(runtime) = runtime.as_ref() {
        let mut budget = runtime.cpu_cooperation();
        let decoded = decode_durable_value_cooperatively_in_context(&payload, &mut budget, runtime)
            .await
            .map_err(|e| match e {
                CooperativeValueCodecError::Value(e) => invalid(e),
                CooperativeValueCodecError::Execution(e) => e.into_runtime_error(),
            })?;
        Ok(decoded.value().clone())
    } else {
        decode_durable_value(&payload).map_err(invalid)
    }
}
