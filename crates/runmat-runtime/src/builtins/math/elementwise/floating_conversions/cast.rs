//! `cast(A, newtype)` and `cast(A, "like", p)`.
//!
//! `cast` selects a target representation and delegates every element
//! conversion to the class owners (`double`, `single`, `half`, the integer
//! conversions, `logical` and `char`). Sparsity, complexity, device residency
//! and distribution follow the prototype through the `sparse`/`full`,
//! `complex`, `gpuArray`/`gather` and distributed owners. No conversion table
//! lives here.

use runmat_types::{NumericClass, NumericDomain, ResidencyFact, StorageFact, ValueKindFact};
use runmat_value::Value;

use crate::context::RuntimeContext;
use crate::execution::RootedValue;
use crate::BuiltinResult;

const NAME: &str = "cast";

/// Target classes named by `newtype`, spelled exactly (case-sensitive since R2021b).
const TARGET_CLASSES: &[&str] = &[
    "double", "single", "half", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32",
    "uint64", "logical", "char",
];

pub(crate) fn error(identifier: &'static str, message: impl Into<String>) -> crate::RuntimeError {
    crate::build_runtime_error(message)
        .with_builtin(NAME)
        .with_identifier(identifier)
        .build()
}

#[runmat_macros::runtime_builtin(
    name = "cast",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::elementwise::floating_conversions::cast",
    context = true
)]
async fn cast_builtin(
    runtime: Option<RuntimeContext>,
    value: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    let runtime = runtime.ok_or_else(|| {
        error(
            "RunMat:cast:RuntimeContextUnavailable",
            "cast requires a selected runtime context",
        )
    })?;
    validate_source(&value)?;
    let rest: Vec<&Value> = rest.iter().collect();
    match rest.as_slice() {
        [newtype] => {
            let class = target_class(newtype)?;
            convert_to_class(&runtime, value, class).await
        }
        [keyword, prototype] if is_like_keyword(keyword) => {
            convert_like(&runtime, value, (*prototype).clone()).await
        }
        [_, _] => Err(error(
            "RunMat:cast:InvalidArgument",
            "cast: the three-input form is cast(A, \"like\", p)",
        )),
        _ => Err(error(
            "RunMat:cast:InvalidArgument",
            "cast: expected cast(A, newtype) or cast(A, \"like\", p)",
        )),
    }
}

fn text_of(value: &Value) -> Option<String> {
    match value {
        Value::String(text) => text.as_str().map(str::to_owned),
        Value::StringArray(array) if array.data().len() == 1 => {
            array.data()[0].as_str().map(str::to_owned)
        }
        Value::CharArray(array) if array.rows == 1 => array.try_row_string().ok().flatten(),
        _ => None,
    }
}

fn is_like_keyword(value: &Value) -> bool {
    text_of(value).is_some_and(|text| text.eq_ignore_ascii_case("like"))
}

fn target_class(value: &Value) -> BuiltinResult<&'static str> {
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
fn validate_source(value: &Value) -> BuiltinResult<()> {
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

async fn call(runtime: &RuntimeContext, name: &str, args: &[Value]) -> BuiltinResult<RootedValue> {
    crate::call_builtin_async_in_context(runtime, name, args).await
}

async fn convert_to_class(
    runtime: &RuntimeContext,
    value: Value,
    class: &str,
) -> BuiltinResult<RootedValue> {
    let source_complex = !is_real(runtime, &value).await?;
    let converted = call(runtime, class, std::slice::from_ref(&value)).await?;
    // R2026a: cast(A, newtype) keeps complex storage for complex A, even when
    // the converted imaginary part is zero.
    if source_complex && is_real(runtime, converted.value()).await? {
        return call(runtime, "complex", &[converted.value().clone()]).await;
    }
    Ok(converted)
}

/// The representation a `like` prototype selects.
struct Representation {
    class: String,
    complex: bool,
    sparse: bool,
    device: bool,
    distributed: bool,
}

async fn representation(
    runtime: &RuntimeContext,
    prototype: &Value,
) -> BuiltinResult<Representation> {
    if let Value::Distributed(handle) = prototype {
        let (class, complex) = distributed_class(handle)?;
        return Ok(Representation {
            class,
            complex,
            sparse: handle.value.storage == StorageFact::Sparse,
            device: matches!(handle.value.residency, ResidencyFact::Device { .. }),
            distributed: true,
        });
    }
    validate_source(prototype).map_err(|_| {
        error(
            "RunMat:cast:InvalidPrototype",
            format!(
                "cast: p must be numeric, logical, char or half, not {}",
                crate::builtins::introspection::class_identity::class_name_view(prototype)
            ),
        )
    })?;
    let class = crate::builtins::introspection::underlying_type::underlying_class_identity_for_value_checked(
        prototype,
    )?
    .display_name()
    .to_owned();
    Ok(Representation {
        class,
        complex: !is_real(runtime, prototype).await?,
        sparse: matches!(prototype, Value::SparseTensor(_)),
        device: matches!(prototype, Value::GpuTensor(_)),
        distributed: false,
    })
}

/// Class and complexity recorded in a distributed value's semantic metadata.
fn distributed_class(
    handle: &runmat_value::SharedDistributedHandle,
) -> BuiltinResult<(String, bool)> {
    let (class, complex) = match handle.value.kind {
        ValueKindFact::Numeric(fact) => (
            NumericClass::class_name(fact.class),
            fact.domain == NumericDomain::Complex,
        ),
        ValueKindFact::Logical => ("logical", false),
        ValueKindFact::Character => ("char", false),
        _ => {
            return Err(error(
                "RunMat:cast:InvalidPrototype",
                "cast: the distributed value's class is not numeric, logical or char",
            ))
        }
    };
    Ok((class.to_owned(), complex))
}

async fn is_real(runtime: &RuntimeContext, value: &Value) -> BuiltinResult<bool> {
    if let Value::Distributed(handle) = value {
        return Ok(!matches!(
            handle.value.kind,
            ValueKindFact::Numeric(fact) if fact.domain == NumericDomain::Complex
        ));
    }
    let answer = call(runtime, "isreal", std::slice::from_ref(value)).await?;
    Ok(matches!(answer.value(), Value::Bool(true)))
}

async fn convert_like(
    runtime: &RuntimeContext,
    value: Value,
    prototype: Value,
) -> BuiltinResult<RootedValue> {
    let target = representation(runtime, &prototype).await?;
    let source_complex = !is_real(runtime, &value).await?;
    // B is distributed iff p is distributed, and a gpuArray iff p is a gpuArray.
    let mut current = match &value {
        Value::Distributed(_) if !target.distributed => {
            call(runtime, "gather", std::slice::from_ref(&value)).await?
        }
        Value::Distributed(_) => RootedValue::new(value.clone())
            .map_err(|cause| cause.into_runtime_error())?,
        _ if target.distributed => {
            return Err(error(
                "RunMat:cast:DistributedPrototype",
                "cast: converting a non-distributed A to a distributed prototype requires distributed construction; use distributed(cast(A, \"like\", gather(p)))",
            ))
        }
        Value::GpuTensor(_) if !target.device => {
            call(runtime, "gather", std::slice::from_ref(&value)).await?
        }
        _ => RootedValue::new(value.clone()).map_err(|cause| cause.into_runtime_error())?,
    };
    let current_class = match current.value() {
        Value::Distributed(handle) => distributed_class(handle).ok().map(|(class, _)| class),
        other => crate::builtins::introspection::underlying_type::underlying_class_identity_for_value_checked(other)
            .ok()
            .map(|identity| identity.display_name().to_owned()),
    }
    .unwrap_or_default();
    // Same-class distributed values keep their partitions; every other value
    // goes through its class owner, which shares same-class storage.
    if !(matches!(current.value(), Value::Distributed(_)) && current_class == target.class) {
        current = call(runtime, &target.class, &[current.value().clone()]).await?;
    }
    let sparse_now = matches!(current.value(), Value::SparseTensor(_));
    if target.sparse && !sparse_now {
        current = call(runtime, "sparse", &[current.value().clone()]).await?;
    } else if !target.sparse && sparse_now {
        current = call(runtime, "full", &[current.value().clone()]).await?;
    }
    if (target.complex || source_complex) && is_real(runtime, current.value()).await? {
        current = call(runtime, "complex", &[current.value().clone()]).await?;
    }
    if target.device && !matches!(current.value(), Value::GpuTensor(_)) {
        current = call(runtime, "gpuArray", &[current.value().clone()]).await?;
    }
    Ok(current)
}
