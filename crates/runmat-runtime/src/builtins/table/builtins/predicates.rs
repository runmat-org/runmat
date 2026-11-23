use super::*;
use runmat_macros::runtime_builtin;

#[runtime_builtin(
    name = "istabular",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn istabular_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    value: Value,
) -> BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        &runmat_builtins::ISTABULAR_DESCRIPTOR,
        &runmat_builtins::ISTABULAR_TOO_MANY_OUTPUTS,
        "istabular",
    )?;
    if let Value::Object(object) = &value {
        if object.is_class(runmat_types::standard::TALL) {
            return super::tall::istabular_tall(runtime.as_ref(), object);
        }
    }
    Ok(Value::Bool(is_table_value(&value)))
}

fn ensure_resident_predicate(value: &Value, caller: &'static str) -> BuiltinResult<()> {
    if matches!(value, Value::Object(object) if object.is_class(runmat_types::standard::TALL)) {
        return Err(crate::build_runtime_error(format!(
            "{caller}: tall predicates are not available; gather the value first"
        ))
        .with_builtin(caller)
        .with_identifier("RunMat:tall:PredicateUnsupported")
        .build()
        .into());
    }
    Ok(())
}

#[runtime_builtin(
    name = "istable",
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn istable_builtin(value: Value) -> BuiltinResult<Value> {
    ensure_resident_predicate(&value, "istable")?;
    Ok(Value::Bool(matches!(
        value,
        Value::Object(ref object) if object.is_class(TABLE_CLASS)
    )))
}

#[runtime_builtin(
    name = "istimetable",
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn istimetable_builtin(value: Value) -> BuiltinResult<Value> {
    ensure_resident_predicate(&value, "istimetable")?;
    Ok(Value::Bool(matches!(
        value,
        Value::Object(ref object) if object.is_class(TIMETABLE_CLASS)
    )))
}

#[runtime_builtin(
    name = "iscategorical",
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn iscategorical_builtin(value: Value) -> BuiltinResult<Value> {
    Ok(Value::Bool(matches!(
        value,
        Value::Object(ref object) if object.is_class(CATEGORICAL_CLASS)
    )))
}

#[runtime_builtin(
    name = "isordinal",
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn isordinal_builtin(value: Value) -> BuiltinResult<Value> {
    Ok(Value::Bool(matches!(
        value,
        Value::Object(ref object)
            if object.is_class(CATEGORICAL_CLASS)
                && matches!(object.properties().get("Ordinal"), Some(Value::Bool(true)))
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builtins::common::test_support;
    use futures::executor::block_on;
    use runmat_value::{IntValue, IntegerStorage};

    #[test]
    fn universal_table_predicates_return_false_for_all_integer_classes() {
        for integer in [
            IntValue::I8(-1),
            IntValue::I16(-2),
            IntValue::I32(-3),
            IntValue::I64(i64::MIN),
            IntValue::U8(1),
            IntValue::U16(2),
            IntValue::U32(3),
            IntValue::U64(u64::MAX),
        ] {
            let value = Value::Int(integer);
            assert_eq!(
                block_on(istabular_builtin(None, value.clone())).unwrap(),
                Value::Bool(false)
            );
            assert_eq!(
                block_on(istable_builtin(value.clone())).unwrap(),
                Value::Bool(false)
            );
            assert_eq!(
                block_on(istimetable_builtin(value.clone())).unwrap(),
                Value::Bool(false)
            );
            assert_eq!(
                block_on(iscategorical_builtin(value.clone())).unwrap(),
                Value::Bool(false)
            );
            assert_eq!(
                block_on(isordinal_builtin(value)).unwrap(),
                Value::Bool(false)
            );
        }
    }

    #[test]
    fn universal_table_predicates_do_not_gather_resident_integer() {
        test_support::with_test_provider(|provider| {
            let tensor = Tensor::new_integer(IntegerStorage::U64(vec![u64::MAX]), vec![1, 1])
                .expect("integer tensor");
            let handle = crate::builtins::common::gpu_helpers::upload_tensor(provider, &tensor)
                .expect("upload integer");
            let value = Value::GpuTensor(handle);
            let err = block_on(crate::call_builtin_async_with_outputs(
                "istabular",
                std::slice::from_ref(&value),
                2,
            ))
            .expect_err("istabular has only one output");
            assert_eq!(
                err.identifier(),
                runmat_builtins::ISTABULAR_TOO_MANY_OUTPUTS.identifier
            );
            assert_eq!(
                block_on(crate::call_builtin_async(
                    "istabular",
                    std::slice::from_ref(&value),
                ))
                .unwrap()
                .value(),
                &Value::Bool(false)
            );
            assert_eq!(
                block_on(istable_builtin(value.clone())).unwrap(),
                Value::Bool(false)
            );
            assert_eq!(
                block_on(istimetable_builtin(value.clone())).unwrap(),
                Value::Bool(false)
            );
            assert_eq!(
                block_on(iscategorical_builtin(value.clone())).unwrap(),
                Value::Bool(false)
            );
            assert_eq!(
                block_on(isordinal_builtin(value)).unwrap(),
                Value::Bool(false)
            );
        });
    }
}
