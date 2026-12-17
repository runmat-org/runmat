//! Runtime binding for canonical handle/listener validity query.
use crate::context::RuntimeContext;
use runmat_builtins::ISVALID_ERROR_INVALID_INPUT;
use runmat_macros::runtime_builtin;
use runmat_types::standard::HTML_VIEWER;
use runmat_value::Value;

#[runtime_builtin(
    name = "isvalid",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::introspection::isvalid"
)]
pub async fn isvalid_builtin(
    runtime: Option<RuntimeContext>,
    v: Value,
) -> crate::BuiltinResult<Value> {
    match &v {
        Value::ObjectArray(array) if supports_validity(&v) => {
            let mut data = Vec::new();
            data.try_reserve_exact(array.data().len())
                .map_err(|_| crate::build_runtime_error("isvalid: result too large").build())?;
            for item in array.data() {
                data.push(u8::from(valid(runtime.as_ref(), item)?));
            }
            runmat_value::LogicalArray::new(data, array.shape().to_vec())
                .map(Value::LogicalArray)
                .map_err(|message| {
                    crate::build_runtime_error(message)
                        .with_builtin("isvalid")
                        .build()
                })
        }
        _ => valid(runtime.as_ref(), &v).map(Value::Bool),
    }
}

pub(crate) fn supports_validity(value: &Value) -> bool {
    match value {
        Value::HandleObject(_) | Value::Listener(_) => true,
        Value::ObjectArray(array) if array.is_empty() => {
            let facts = array.selected_provenance();
            if facts.is_empty() {
                crate::class_registry::is_class_or_subclass(
                    array.class_name(),
                    &runmat_types::standard::HANDLE.owned(),
                )
            } else {
                facts.iter().all(|f| f.is_handle_class())
            }
        }
        Value::ObjectArray(array) => array
            .data()
            .iter()
            .all(|item| matches!(item, Value::HandleObject(_) | Value::Listener(_))),
        _ => false,
    }
}

fn valid(runtime: Option<&RuntimeContext>, v: &Value) -> crate::BuiltinResult<bool> {
    match v {
        #[cfg(not(target_arch = "wasm32"))]
        Value::HandleObject(handle)
            if handle.class_name == runmat_types::standard::MATLAB_PROJECT =>
        {
            Ok(runtime.is_some_and(|rt| rt.matlab_project_inspection_is_live(handle)))
        }
        Value::HandleObject(handle) if handle.class_name == HTML_VIEWER => {
            Ok(runtime.is_some_and(|rt| rt.web_viewer_receiver_is_live(handle)))
        }
        Value::HandleObject(handle) => Ok(crate::is_handle_valid(handle)),
        Value::Listener(listener) => Ok(crate::listener_is_valid(listener)),
        _ => Err(
            crate::build_runtime_error(ISVALID_ERROR_INVALID_INPUT.message)
                .with_builtin("isvalid")
                .with_identifier(
                    ISVALID_ERROR_INVALID_INPUT
                        .identifier
                        .expect("isvalid error identifier"),
                )
                .build()
                .into(),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builtins::common::test_support;
    use futures::executor::block_on;
    use runmat_value::{IntValue, IntegerStorage, Tensor};

    #[test]
    fn all_integer_classes_reject_as_invalid_handle_inputs() {
        for value in [
            IntValue::I8(-1),
            IntValue::I16(-2),
            IntValue::I32(-3),
            IntValue::I64(i64::MIN),
            IntValue::U8(1),
            IntValue::U16(2),
            IntValue::U32(3),
            IntValue::U64(u64::MAX),
        ] {
            let error = block_on(isvalid_builtin(None, Value::Int(value)))
                .expect_err("integer is not a handle input");
            assert_eq!(error.identifier(), ISVALID_ERROR_INVALID_INPUT.identifier);
        }
    }

    #[test]
    fn resident_integer_rejects_without_gather() {
        test_support::with_test_provider(|provider| {
            let tensor = Tensor::new_integer(IntegerStorage::U64(vec![u64::MAX]), vec![1, 1])
                .expect("integer tensor");
            let handle = crate::builtins::common::gpu_helpers::upload_tensor(provider, &tensor)
                .expect("upload integer");
            let error = block_on(isvalid_builtin(None, Value::GpuTensor(handle)))
                .expect_err("resident integer is not a handle input");
            assert_eq!(error.identifier(), ISVALID_ERROR_INVALID_INPUT.identifier);
        });
    }
}
