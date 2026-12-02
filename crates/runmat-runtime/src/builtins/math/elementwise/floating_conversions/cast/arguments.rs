use super::*;

/// Target classes named by `newtype`, spelled exactly (case-sensitive since R2021b).
const TARGET_CLASSES: &[&str] = &[
    "double", "single", "half", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32",
    "uint64", "logical", "char",
];

pub(super) fn text_of(value: &Value) -> Option<String> {
    match value {
        Value::String(text) => text.as_str().map(str::to_owned),
        Value::StringArray(array) if array.data().len() == 1 => {
            array.data()[0].as_str().map(str::to_owned)
        }
        Value::CharArray(array) if array.rows == 1 => array.try_row_string().ok().flatten(),
        _ => None,
    }
}

pub(super) fn is_like_keyword(value: &Value) -> bool {
    text_of(value).is_some_and(|text| text.eq_ignore_ascii_case("like"))
}

pub(super) fn target_class(value: &Value) -> BuiltinResult<&'static str> {
    let Some(text) = text_of(value) else {
        return Err(error(
            "RunMat:cast:InvalidClassName",
            "cast: newtype must be a character vector or string scalar naming a class",
        ));
    };
    TARGET_CLASSES
        .iter()
        .copied()
        .find(|class| *class == text)
        .ok_or_else(|| {
            error(
                "RunMat:cast:UnsupportedClass",
                format!("cast: unsupported data type '{text}'"),
            )
        })
}

/// `A` must be numeric, logical, char or half, on the host, a device or a
/// distributed owner.
pub(super) fn validate_source(value: &Value) -> BuiltinResult<()> {
    let admitted = match value {
        Value::Num(_)
        | Value::Complex(_, _)
        | Value::Int(_)
        | Value::Bool(_)
        | Value::Tensor(_)
        | Value::ComplexTensor(_)
        | Value::LogicalArray(_)
        | Value::SparseTensor(_)
        | Value::CharArray(_)
        | Value::GpuTensor(_) => true,
        Value::Distributed(handle) => matches!(
            handle.value.kind,
            ValueKindFact::Numeric(_)
                | ValueKindFact::Logical
                | ValueKindFact::Character
                | ValueKindFact::Unknown
        ),
        Value::Object(_) => crate::execution::half::prototype(value).is_some(),
        _ => false,
    };
    if admitted {
        Ok(())
    } else {
        Err(error(
            "RunMat:cast:InvalidInput",
            format!(
                "cast: A must be numeric, logical, char or half, not {}",
                crate::builtins::introspection::class_identity::class_name_view(value)
            ),
        ))
    }
}
