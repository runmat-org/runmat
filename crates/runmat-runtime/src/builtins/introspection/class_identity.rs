//! Typed runtime class identity shared by reflection, validation and metadata
//! consumers. No query materializes resident payloads or changes ownership.

use runmat_types::{standard, ClassIdentity};
use runmat_value::Value;

/// User-facing size and class of a value for error messages, such as
/// `1x3 double` or `1x1 Point`. Error text names values this way and never
/// prints a value's internal representation.
pub(crate) fn describe_value(value: &Value) -> String {
    let dims = crate::builtins::common::shape::stored_dimensions_borrowed(value);
    let mut size = dims
        .as_slice()
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>();
    while size.len() < 2 {
        size.push("1".to_owned());
    }
    format!("{} {}", size.join("x"), class_name_view(value))
}

/// Presentation boundary for a runtime value's canonical class identity.
pub(crate) fn class_name_for_value(value: &Value) -> String {
    class_name_view(value).to_owned()
}

pub(crate) fn class_identity_for_value(value: &Value) -> ClassIdentity {
    ClassIdentity::from(class_name_view(value))
}

/// Test a concrete class designation using the reflection spelling rules.
/// Registry lookup uses the value's canonical identity at each step.
pub(crate) fn value_is_instance_of(value: &Value, requested: &ClassIdentity) -> bool {
    let actual = match value {
        Value::Pool(_)
            if requested
                .display_name()
                .eq_ignore_ascii_case("parallel.Pool") =>
        {
            return true
        }
        Value::ObjectArray(array) => array.class_name(),
        Value::Object(object) => object.class_name(),
        Value::HandleObject(handle) => handle.class_name.as_identity(),
        _ => return class_name_view(value).eq_ignore_ascii_case(requested.display_name()),
    };
    crate::class_registry::is_class_or_subclass_ignore_ascii_case(actual, requested)
}

/// Borrow the canonical spelling for classification without constructing an
/// owned identity or a second display buffer. Static names stay static; object
/// and foreign names stay backed by their original value owners.
pub(crate) fn class_name_view(value: &Value) -> &str {
    match value {
        Value::Num(_) | Value::Complex(_, _) => standard::DOUBLE.display_name(),
        Value::ComplexTensor(tensor) => tensor.numeric_dtype().class_name(),
        Value::Tensor(tensor) => tensor.numeric_dtype().class_name(),
        Value::SparseTensor(sparse) => sparse.class_name(),
        Value::Int(iv) => iv.class_name(),
        Value::Bool(_) | Value::LogicalArray(_) => standard::LOGICAL.display_name(),
        Value::String(_) | Value::StringArray(_) => standard::STRING.display_name(),
        Value::CharArray(_) => standard::CHAR.display_name(),
        Value::Symbolic(_) | Value::SymbolicArray(_) => standard::SYMBOLIC.display_name(),
        Value::Cell(_) => standard::CELL.display_name(),
        Value::Struct(_) | Value::StructArray(_) => standard::STRUCT.display_name(),
        Value::GpuTensor(handle) => {
            if runmat_accelerate_api::handle_is_explicit(handle) {
                standard::GPU_ARRAY.display_name()
            } else if runmat_accelerate_api::handle_is_logical(handle) {
                standard::LOGICAL.display_name()
            } else {
                // The owner-admitted physical element type is authoritative;
                // an absent preferred precision must not invent double.
                handle.physical().element_type().class_name()
            }
        }
        Value::ScopedFunctionHandle(_)
        | Value::FunctionHandle(_)
        | Value::ExternalFunctionHandle(_)
        | Value::MethodFunctionHandle(_)
        | Value::BoundFunctionHandle(_)
        | Value::Closure(_) => standard::FUNCTION_HANDLE.display_name(),
        Value::HandleObject(handle) => handle.class_name.as_identity().display_name(),
        Value::Listener(_) => standard::EVENT_LISTENER.display_name(),
        Value::ObjectArray(array) => array.class_name().display_name(),
        Value::Object(object) => object.class_name().display_name(),
        Value::ClassRef(_) => standard::META_CLASS.display_name(),
        Value::MException(_) => standard::MEXCEPTION.display_name(),
        Value::OutputList(_) => "output_list",
        Value::Future(_) => "parallel.Future",
        Value::Task(_) => "parallel.Task",
        Value::Pool(pool) if pool.handle.is_background() => "parallel.BackgroundPool",
        Value::Pool(pool) if pool.backend == runmat_execution::PoolBackend::LocalThreads => {
            "parallel.ThreadPool"
        }
        Value::Pool(_) => "parallel.Pool",
        Value::Job(_) => "parallel.Job",
        Value::Distributed(_) => "distributed",
        Value::Composite(_) => "Composite",
        Value::Foreign(reference) => &reference.type_identity.name,
    }
}
