use super::*;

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

pub(super) async fn is_real(runtime: &RuntimeContext, value: &Value) -> BuiltinResult<bool> {
    if let Value::Distributed(handle) = value {
        return Ok(!matches!(
            handle.value.kind,
            ValueKindFact::Numeric(fact) if fact.domain == NumericDomain::Complex
        ));
    }
    let answer = call(runtime, "isreal", std::slice::from_ref(value)).await?;
    Ok(matches!(answer.value(), Value::Bool(true)))
}

pub(super) async fn convert_like(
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
