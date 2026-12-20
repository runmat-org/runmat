//! MATLAB-compatible `dataTipTextRow` data-tip row constructor.
use runmat_types::MemberAccess;

use std::collections::HashMap;

use runmat_builtins::BuiltinErrorDescriptor;
#[cfg(test)]
use runmat_builtins::{BuiltinIntegerComputationDomain, BuiltinIntegerOverloadKind};

use runmat_macros::runtime_builtin;
#[cfg(test)]
use runmat_value::ObjectInstance;
use runmat_value::{CharArray, HandleRef, StringArray, Value};

use crate::{build_runtime_error, BuiltinResult, RuntimeError};

const BUILTIN_NAME: &str = "dataTipTextRow";
const CLASS_IDENTITY: runmat_types::StaticClassIdentity =
    runmat_types::StaticClassIdentity::new("matlab.graphics.datatip.DataTipTextRow");

static DATA_TIP_TEXT_ROW_CLASS_REGISTERED: crate::class_registry::ClassRegistration =
    crate::class_registry::ClassRegistration::new(CLASS_IDENTITY);

pub use runmat_builtins::DATA_TIP_ERROR_INVALID_ARGUMENT;

pub use runmat_builtins::DATA_TIP_ERROR_INTERNAL;

#[cfg(test)]
use runmat_builtins::DATA_TIP_TEXT_ROW_DESCRIPTOR;

pub use runmat_builtins::DATA_TIP_NONVECTOR_VALUE_EXTENSION;
pub use runmat_builtins::DATA_TIP_RESIDENT_VALUE_EXTENSION;

#[cfg(test)]
use runmat_builtins::DATA_TIP_TEXT_ROW_INTEGER_CAPABILITIES;

fn error(descriptor: &'static BuiltinErrorDescriptor, detail: impl AsRef<str>) -> RuntimeError {
    let mut builder = build_runtime_error(format!("{}: {}", descriptor.message, detail.as_ref()))
        .with_builtin(BUILTIN_NAME);
    if let Some(identifier) = descriptor.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn ensure_class_registered() {
    DATA_TIP_TEXT_ROW_CLASS_REGISTERED.ensure(|| {
        let mut properties = HashMap::new();
        for name in ["Label", "Value", "Format"] {
            properties.insert(
                name.into(),
                crate::class_registry::RuntimeProperty {
                    display: None,
                    name: name.into(),
                    is_static: false,
                    is_constant: false,
                    is_dependent: false,
                    get_access: MemberAccess::Public,
                    set_access: MemberAccess::Public,
                    default_value: None,
                },
            );
        }

        let methods: HashMap<runmat_types::MethodName, crate::class_registry::RuntimeMethod> =
            HashMap::new();
        crate::class_registry::register_builtin_class(
            CLASS_IDENTITY,
            crate::class_registry::RuntimeClass {
                display: None,
                events: Default::default(),
                name: CLASS_IDENTITY.into(),
                parent: Some(runmat_types::standard::HANDLE.into()),
                properties,
                methods,
            },
        );
    });
}

fn scalar_text(value: &Value, name: &str) -> BuiltinResult<String> {
    match value {
        Value::String(runmat_value::StringElement::Text(text)) => Ok(text.as_str().to_owned()),
        Value::CharArray(chars) => char_array_text(chars, name),
        Value::StringArray(array) => string_array_text(array, name),
        _ => Err(error(
            &DATA_TIP_ERROR_INVALID_ARGUMENT,
            format!("{name} must be a string scalar or character vector"),
        )),
    }
}

fn char_array_text(chars: &CharArray, name: &str) -> BuiltinResult<String> {
    if chars.rows > 1 {
        return Err(error(
            &DATA_TIP_ERROR_INVALID_ARGUMENT,
            format!("{name} must be a character vector"),
        ));
    }
    runmat_value::decode_utf16_code_units(chars.data()).map_err(|source| {
        let mut error = error(&DATA_TIP_ERROR_INVALID_ARGUMENT, source.to_string());
        error.source = Some(Box::new(source));
        error
    })
}

fn string_array_text(array: &StringArray, name: &str) -> BuiltinResult<String> {
    if array.data().len() != 1 {
        return Err(error(
            &DATA_TIP_ERROR_INVALID_ARGUMENT,
            format!("{name} must be a scalar string"),
        ));
    }
    array.data()[0].as_str().map(str::to_owned).ok_or_else(|| {
        error(
            &DATA_TIP_ERROR_INVALID_ARGUMENT,
            format!("{name} must be a scalar string"),
        )
    })
}

#[runtime_builtin(
    name = "dataTipTextRow",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::plotting::data_tip_text_row"
)]
pub fn data_tip_text_row_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    if !(2..=3).contains(&args.len()) {
        return Err(error(
            &DATA_TIP_ERROR_INVALID_ARGUMENT,
            "expected label, value, and optional format",
        ));
    }

    ensure_class_registered();

    let label = scalar_text(&args[0], "label")?;
    validate_value_source(&args[1])?;
    let value = args[1].clone();
    let format = match args.get(2) {
        Some(value) => scalar_text(value, "format")?,
        None => "auto".to_string(),
    };

    let fields = [
        ("Label", Value::string(label)),
        ("Value", value),
        ("Format", Value::string(format)),
    ];
    let object = crate::execution::object::construct_object_from_borrowed_fields(
        runtime.as_ref(),
        CLASS_IDENTITY.display_name(),
        fields.iter().map(|(name, value)| (*name, value)),
    )?;
    let (object, _roots) = object.into_value_and_lease();
    let Value::Object(object) = object else {
        unreachable!("data-tip constructor publishes an object")
    };
    let class_name = object.class_name_owner().clone();
    let target = runmat_gc::gc_allocate(Value::Object(object)).map_err(|err| {
        error(
            &DATA_TIP_ERROR_INTERNAL,
            format!("failed to allocate data-tip row handle: {err}"),
        )
    })?;
    Ok(Value::HandleObject(HandleRef {
        class_name,
        target,
        valid: true,
    }))
}

fn vector_shape(shape: &[usize]) -> bool {
    matches!(shape, [] | [_] | [1, _] | [_, 1])
}

fn validate_value_source(value: &Value) -> BuiltinResult<()> {
    match value {
        Value::String(_) | Value::CharArray(_) => Ok(()),
        Value::StringArray(array) if array.data().len() == 1 && !array.data()[0].is_missing() => {
            Ok(())
        }
        Value::FunctionHandle(_)
        | Value::ExternalFunctionHandle(_)
        | Value::MethodFunctionHandle(_)
        | Value::BoundFunctionHandle(_)
        | Value::ScopedFunctionHandle(_) => Ok(()),
        Value::Num(_) | Value::Int(_) | Value::Bool(_) => Ok(()),
        Value::Tensor(tensor) => validate_host_vector_shape(tensor.shape()),
        Value::LogicalArray(array) => validate_host_vector_shape(&array.shape),
        Value::ComplexTensor(tensor) => validate_host_vector_shape(tensor.shape()),
        Value::Complex(_, _) => Ok(()),
        Value::GpuTensor(handle) => {
            crate::compatibility::ensure_builtin_extension_enabled(
                &DATA_TIP_RESIDENT_VALUE_EXTENSION,
                BUILTIN_NAME,
            )?;
            if !vector_shape(handle.shape()) {
                crate::compatibility::ensure_builtin_extension_enabled(
                    &DATA_TIP_NONVECTOR_VALUE_EXTENSION,
                    BUILTIN_NAME,
                )?;
            }
            Ok(())
        }
        _ => Err(error(
            &DATA_TIP_ERROR_INVALID_ARGUMENT,
            "value must be text, a scalar/vector, or a function handle",
        )),
    }
}

fn validate_host_vector_shape(shape: &[usize]) -> BuiltinResult<()> {
    if vector_shape(shape) {
        return Ok(());
    }
    crate::compatibility::ensure_builtin_extension_enabled(
        &DATA_TIP_NONVECTOR_VALUE_EXTENSION,
        BUILTIN_NAME,
    )
}

#[cfg(test)]
#[path = "data_tip_text_row_tests.rs"]
mod tests;
