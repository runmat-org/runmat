use std::collections::BTreeMap;
use std::fmt::Write as _;

use runmat_types::{
    AliasFact, CallableFact, CallableIdentity, CellFact, CertaintyFact, ContiguityFact,
    DimensionFact, DynamicReason, ExceptionFact, ExecutionFact, ForeignAffinity,
    ForeignAffinityFact, ForeignFact, ForeignLifetime, ForeignLifetimeFact, ForeignOwnership,
    ForeignOwnershipFact, InvalidationVector, LayoutFact, MutationFact, NumericClass,
    NumericDomain, NumericFact, ObjectFact, OutputListFact, QualifiedName, ResidencyFact,
    ShapeFact, StorageFact, StructFact, SymbolName, ValueFact, ValueKindFact, ViewFact,
};
use runmat_value::{IntValue, NumericDType, Value};

mod borrowed;
pub use borrowed::BorrowedValueFacts;

/// Adapt one live runtime value into the dependency-neutral static fact schema.
///
/// This is deliberately owned by the runtime: `runmat-types` never imports or
/// inspects live values. The exhaustive match is also the coverage guard for
/// additions to `Value`.
pub fn value_fact(value: &Value) -> ValueFact {
    match value {
        Value::Int(value) => numeric_scalar(int_class(value), NumericDomain::Real),
        Value::Num(_) => numeric_scalar(NumericClass::Double, NumericDomain::Real),
        Value::Complex(_, _) => numeric_scalar(NumericClass::Double, NumericDomain::Complex),
        Value::Bool(_) => scalar(ValueKindFact::Logical),
        Value::LogicalArray(value) => dense(ValueKindFact::Logical, &value.shape),
        Value::String(_) => scalar(ValueKindFact::String),
        Value::StringArray(value) => dense(ValueKindFact::String, &value.shape),
        Value::CharArray(value) => dense(ValueKindFact::Character, &value.shape),
        Value::Tensor(value) => dense(
            numeric_kind(dtype_class(value.numeric_dtype()), NumericDomain::Real),
            value.shape(),
        ),
        Value::SparseTensor(value) => {
            let kind = value
                .numeric_dtype()
                .map_or(ValueKindFact::Logical, |dtype| {
                    numeric_kind(
                        dtype_class(dtype),
                        if value.is_complex() {
                            NumericDomain::Complex
                        } else {
                            NumericDomain::Real
                        },
                    )
                });
            sparse(kind, &value.shape())
        }
        Value::ComplexTensor(value) => dense(
            numeric_kind(dtype_class(value.numeric_dtype()), NumericDomain::Complex),
            value.shape(),
        ),
        Value::Symbolic(_) => scalar(ValueKindFact::Symbolic),
        Value::SymbolicArray(value) => dense(ValueKindFact::Symbolic, &value.shape),
        Value::Cell(value) => {
            let elements = value
                .iter_column_major()
                .map(value_fact)
                .collect::<Vec<_>>();
            let element = elements
                .iter()
                .cloned()
                .reduce(|left, right| runmat_types::FactJoin::join(&left, &right))
                .unwrap_or_else(|| ValueFact::unknown(DynamicReason::RuntimeValue));
            dense(
                ValueKindFact::Cell(CellFact {
                    element: Box::new(element),
                    elements,
                    elements_complete: true,
                }),
                &value.shape,
            )
        }
        Value::Struct(value) => scalar(ValueKindFact::Struct(StructFact::scalar(
            value
                .fields
                .iter()
                .map(|(name, value)| (name.to_owned(), value_fact(value)))
                .collect(),
            true,
        ))),
        Value::StructArray(value) => {
            let fields = value
                .field_names()
                .map(|name| {
                    let joined = value
                        .field_values(name)
                        .into_iter()
                        .flatten()
                        .map(value_fact)
                        .reduce(|left, right| runmat_types::FactJoin::join(&left, &right))
                        .unwrap_or_else(|| ValueFact::unknown(DynamicReason::RuntimeValue));
                    (name.to_owned(), joined)
                })
                .collect();
            dense(
                ValueKindFact::Struct(StructFact::array(
                    fields,
                    true,
                    value
                        .elements()
                        .map(|element| {
                            element
                                .fields
                                .iter()
                                .map(|(name, value)| (name.to_owned(), value_fact(value)))
                                .collect()
                        })
                        .collect(),
                    true,
                )),
                value.shape(),
            )
        }
        Value::GpuTensor(value) => {
            let kind = gpu_kind(value);
            ValueFact {
                kind: kind.clone().unwrap_or(ValueKindFact::Unknown),
                shape: shape(value.shape()),
                storage: StorageFact::Opaque,
                layout: LayoutFact::Unknown,
                contiguity: ContiguityFact::Unknown,
                view: ViewFact::Unknown,
                residency: ResidencyFact::Device {
                    provider: Some(device_provider_name(value.device_id())),
                },
                alias: AliasFact::Identity,
                mutation: MutationFact::HandleSemantics,
                certainty: if kind.is_some() {
                    CertaintyFact::Proven
                } else {
                    CertaintyFact::Dynamic(DynamicReason::UnsupportedRepresentation)
                },
                invalidation: InvalidationVector::default(),
            }
        }
        Value::Object(value) if value.deferred_tall().is_some() => object(
            value.class_name().clone(),
            BTreeMap::new(),
            false,
            false,
            ShapeFact::Unknown,
        ),
        Value::Object(value) if value.optimization_variable_shape().is_some() => object(
            value.class_name().clone(),
            BTreeMap::new(),
            false,
            true,
            ShapeFact::from(
                value
                    .optimization_variable_shape()
                    .expect("native reference shape")
                    .iter()
                    .copied()
                    .map(Some)
                    .collect::<Vec<_>>(),
            ),
        ),
        Value::Object(value) if value.optimization_model_shape().is_some() => object(
            value.class_name().clone(),
            BTreeMap::new(),
            false,
            false,
            shape(
                value
                    .optimization_model_shape()
                    .expect("native model shape"),
            ),
        ),
        Value::Object(value) if value.half_array().is_some() => object(
            value.class_name().clone(),
            BTreeMap::new(),
            false,
            false,
            shape(value.half_array().expect("issued half backing").shape()),
        ),
        Value::Object(value) => object(
            value.class_name().clone(),
            value
                .properties()
                .iter()
                .map(|(name, value)| (name.to_owned(), value_fact(value)))
                .collect(),
            true,
            false,
            ShapeFact::Scalar,
        ),
        Value::ObjectArray(value) => object(
            value.class_name().clone(),
            BTreeMap::new(),
            false,
            value
                .data()
                .iter()
                .any(|element| matches!(element, Value::HandleObject(_))),
            shape(value.shape()),
        ),
        Value::HandleObject(value) => object(
            value.class_name.as_identity().clone(),
            BTreeMap::new(),
            false,
            true,
            ShapeFact::Scalar,
        ),
        Value::Listener(value) => object(
            value.target_class_name.as_identity().clone(),
            BTreeMap::new(),
            false,
            true,
            ShapeFact::Scalar,
        ),
        Value::OutputList(values) => scalar(ValueKindFact::OutputList(OutputListFact {
            outputs: values.iter().map(value_fact).collect(),
            variadic: false,
        })),
        Value::ScopedFunctionHandle(_) => scalar(ValueKindFact::Callable(CallableFact {
            identity: None,
            capabilities: Default::default(),
            parameters: Vec::new(),
            parameters_complete: false,
            outputs: Vec::new(),
            outputs_complete: false,
            variadic_inputs: true,
            variadic_outputs: true,
            captures: Vec::new(),
            captures_complete: false,
        })),
        Value::FunctionHandle(name) => callable(CallableIdentity::DynamicName(SymbolName(
            name.name().to_owned(),
        ))),
        Value::ExternalFunctionHandle(name) => {
            callable(CallableIdentity::ExternalName(qualified_name(name)))
        }
        Value::MethodFunctionHandle(name) => callable(CallableIdentity::Method(
            runmat_types::MethodId(name.name().to_owned()),
        )),
        Value::BoundFunctionHandle(handle) => callable(CallableIdentity::BoundFunction(
            runmat_types::FunctionId(handle.function),
        )),
        Value::Closure(value) => {
            let mut fact = callable_kind(CallableIdentity::DynamicName(SymbolName(
                value.function_name.to_string(),
            )));
            fact.captures = value.captures.iter().map(value_fact).collect();
            scalar(ValueKindFact::Callable(fact))
        }
        Value::ClassRef(name) => scalar(ValueKindFact::ClassReference(
            runmat_types::ClassReferenceFact {
                class: None,
                runtime_class: Some(name.as_identity().clone()),
            },
        )),
        Value::MException(value) => scalar(ValueKindFact::Exception(ExceptionFact {
            identifier: Some(value.identifier.to_string()),
        })),
        Value::Future(_) => execution(ExecutionFact::Future {
            output: runmat_types::ValueSequenceFact::single(ValueFact::unknown(
                DynamicReason::RuntimeValue,
            )),
            state: runmat_types::FutureStateFact::Unknown,
        }),
        Value::Task(_) => execution(ExecutionFact::Task {
            output: runmat_types::ValueSequenceFact::single(ValueFact::unknown(
                DynamicReason::RuntimeValue,
            )),
            spawn_safety: runmat_types::SpawnSafetyFact::RequiresIsolation,
        }),
        Value::Pool(_) => execution(ExecutionFact::Pool),
        Value::Job(_) => execution(ExecutionFact::Job {
            output: runmat_types::ValueSequenceFact::single(ValueFact::unknown(
                DynamicReason::RuntimeValue,
            )),
        }),
        Value::Distributed(handle) => ValueFact {
            kind: ValueKindFact::Distributed(runmat_types::DistributedFact {
                id: handle.contract,
                owner: handle.owner,
                scheme: Some(handle.scheme.clone()),
                value: Box::new(handle.value.clone()),
                materializable: handle.materializable,
            }),
            shape: shape_u64(&handle.global_shape),
            storage: StorageFact::Opaque,
            layout: LayoutFact::Unknown,
            contiguity: ContiguityFact::Unknown,
            view: ViewFact::Unknown,
            residency: ResidencyFact::Remote {
                pool: Some(handle.pool.id.to_string()),
            },
            alias: AliasFact::Identity,
            mutation: MutationFact::HandleSemantics,
            certainty: CertaintyFact::Proven,
            invalidation: InvalidationVector::default(),
        },
        Value::Composite(handle) => runmat_types::composite_fact(
            handle.owner_region,
            handle.gang.labs,
            handle.value.clone(),
            Some(handle.gang.pool.id.to_string()),
        ),
        Value::Foreign(reference) => {
            let mut fact = fact(
                ValueKindFact::Foreign(ForeignFact {
                    family: reference.type_identity.family.clone(),
                    type_name: Some(reference.type_identity.name.clone()),
                    type_version: Some(reference.type_identity.version),
                    ownership: match reference.ownership {
                        ForeignOwnership::Borrowed => ForeignOwnershipFact::Borrowed,
                        ForeignOwnership::Owned => ForeignOwnershipFact::Owned,
                        ForeignOwnership::Shared => ForeignOwnershipFact::Shared,
                    },
                    affinity: match reference.affinity {
                        ForeignAffinity::AnyThread => ForeignAffinityFact::AnyThread,
                        ForeignAffinity::OriginThread => ForeignAffinityFact::OriginThread,
                        ForeignAffinity::OriginProcess => ForeignAffinityFact::OriginProcess,
                        ForeignAffinity::RemoteHost => ForeignAffinityFact::RemoteHost,
                    },
                    lifetime: match reference.lifetime {
                        ForeignLifetime::Call => ForeignLifetimeFact::Call,
                        ForeignLifetime::Session => ForeignLifetimeFact::Session,
                        ForeignLifetime::Persistent => ForeignLifetimeFact::Persistent,
                        ForeignLifetime::External => ForeignLifetimeFact::External,
                    },
                }),
                ShapeFact::Scalar,
                StorageFact::Opaque,
            );
            fact.alias = AliasFact::Identity;
            fact.mutation = MutationFact::HandleSemantics;
            fact
        }
    }
}

fn device_provider_name(device_id: u32) -> String {
    // `device:` plus the maximum ten decimal digits of u32. A checked
    // request-local resource preflight can reserve this exact requested
    // capacity before a resident ValueFact is constructed.
    let mut name = String::with_capacity(17);
    write!(&mut name, "device:{device_id}").expect("writing to String cannot fail");
    name
}

fn numeric_scalar(class: NumericClass, domain: NumericDomain) -> ValueFact {
    scalar(numeric_kind(class, domain))
}

/// Describe one host scalar read from numeric runtime storage without cloning
/// or materializing the value that owns that storage.
pub(crate) fn numeric_storage_scalar_fact(class: NumericDType, domain: NumericDomain) -> ValueFact {
    numeric_scalar(dtype_class(class), domain)
}

fn numeric_kind(class: NumericClass, domain: NumericDomain) -> ValueKindFact {
    ValueKindFact::Numeric(NumericFact { class, domain })
}

fn scalar(kind: ValueKindFact) -> ValueFact {
    fact(kind, ShapeFact::Scalar, StorageFact::Scalar)
}

fn dense(kind: ValueKindFact, dimensions: &[usize]) -> ValueFact {
    fact(kind, shape(dimensions), StorageFact::Dense)
}

fn shape_u64(dimensions: &[u64]) -> ShapeFact {
    ShapeFact::Shaped {
        dims: dimensions
            .iter()
            .copied()
            .map(|dimension| {
                usize::try_from(dimension)
                    .map(DimensionFact::Known)
                    .unwrap_or(DimensionFact::Unknown)
            })
            .collect(),
    }
}

fn sparse(kind: ValueKindFact, dimensions: &[usize]) -> ValueFact {
    fact(kind, shape(dimensions), StorageFact::Sparse)
}

fn fact(kind: ValueKindFact, shape: ShapeFact, storage: StorageFact) -> ValueFact {
    ValueFact {
        kind,
        shape,
        storage,
        layout: LayoutFact::ColumnMajor,
        contiguity: ContiguityFact::Contiguous,
        view: ViewFact::Materialized,
        residency: ResidencyFact::Host,
        alias: AliasFact::Unique,
        mutation: MutationFact::ValueSemantics,
        certainty: CertaintyFact::Proven,
        invalidation: InvalidationVector::default(),
    }
}

fn object(
    class_name: runmat_types::ClassIdentity,
    properties: BTreeMap<String, ValueFact>,
    properties_complete: bool,
    handle_semantics: bool,
    shape: ShapeFact,
) -> ValueFact {
    let mut fact = fact(
        ValueKindFact::Object(ObjectFact {
            class: None,
            runtime_class: Some(class_name),
            properties,
            properties_complete,
            handle_semantics: Some(handle_semantics),
        }),
        shape,
        StorageFact::Opaque,
    );
    if handle_semantics {
        fact.alias = AliasFact::Identity;
        fact.mutation = MutationFact::HandleSemantics;
    }
    fact
}

fn callable(identity: CallableIdentity) -> ValueFact {
    scalar(ValueKindFact::Callable(callable_kind(identity)))
}

fn callable_kind(identity: CallableIdentity) -> CallableFact {
    let capabilities = match &identity {
        CallableIdentity::Builtin(name) => runmat_builtins::builtin_required_capabilities(&name.0),
        _ => Default::default(),
    };
    CallableFact {
        identity: Some(identity),
        capabilities,
        parameters: Vec::new(),
        parameters_complete: false,
        outputs: Vec::new(),
        outputs_complete: false,
        variadic_inputs: true,
        variadic_outputs: true,
        captures: Vec::new(),
        captures_complete: true,
    }
}

fn execution(execution: ExecutionFact) -> ValueFact {
    let mut fact = scalar(ValueKindFact::Execution(execution));
    fact.alias = AliasFact::Identity;
    fact.mutation = MutationFact::HandleSemantics;
    fact
}

fn shape(dimensions: &[usize]) -> ShapeFact {
    ShapeFact::Shaped {
        dims: dimensions
            .iter()
            .copied()
            .map(DimensionFact::Known)
            .collect(),
    }
}

fn qualified_name(name: &str) -> QualifiedName {
    QualifiedName(
        name.split('.')
            .map(|segment| SymbolName(segment.to_owned()))
            .collect(),
    )
}

fn int_class(value: &IntValue) -> NumericClass {
    match value {
        IntValue::I8(_) => NumericClass::Int8,
        IntValue::I16(_) => NumericClass::Int16,
        IntValue::I32(_) => NumericClass::Int32,
        IntValue::I64(_) => NumericClass::Int64,
        IntValue::U8(_) => NumericClass::UInt8,
        IntValue::U16(_) => NumericClass::UInt16,
        IntValue::U32(_) => NumericClass::UInt32,
        IntValue::U64(_) => NumericClass::UInt64,
    }
}

fn dtype_class(value: NumericDType) -> NumericClass {
    match value {
        NumericDType::F64 => NumericClass::Double,
        NumericDType::F32 => NumericClass::Single,
        NumericDType::I8 => NumericClass::Int8,
        NumericDType::I16 => NumericClass::Int16,
        NumericDType::I32 => NumericClass::Int32,
        NumericDType::I64 => NumericClass::Int64,
        NumericDType::U8 => NumericClass::UInt8,
        NumericDType::U16 => NumericClass::UInt16,
        NumericDType::U32 => NumericClass::UInt32,
        NumericDType::U64 => NumericClass::UInt64,
    }
}

fn gpu_kind(handle: &runmat_accelerate_api::GpuTensorHandle) -> Option<ValueKindFact> {
    use runmat_accelerate_api::{GpuTensorStorage, IntegerElementType, ProviderPrecision};

    if runmat_accelerate_api::handle_is_logical(handle) {
        return Some(ValueKindFact::Logical);
    }
    let class = runmat_accelerate_api::handle_integer_type(handle)
        .map(|integer| match integer {
            IntegerElementType::I8 => NumericClass::Int8,
            IntegerElementType::I16 => NumericClass::Int16,
            IntegerElementType::I32 => NumericClass::Int32,
            IntegerElementType::I64 => NumericClass::Int64,
            IntegerElementType::U8 => NumericClass::UInt8,
            IntegerElementType::U16 => NumericClass::UInt16,
            IntegerElementType::U32 => NumericClass::UInt32,
            IntegerElementType::U64 => NumericClass::UInt64,
        })
        .or_else(|| match runmat_accelerate_api::handle_precision(handle) {
            Some(ProviderPrecision::F32) => Some(NumericClass::Single),
            Some(ProviderPrecision::F64) => Some(NumericClass::Double),
            None => runmat_accelerate_api::handle_class_identity(handle)
                .as_ref()
                .and_then(NumericClass::from_class_identity),
        })?;
    let domain = match runmat_accelerate_api::handle_storage(handle) {
        GpuTensorStorage::Real => NumericDomain::Real,
        GpuTensorStorage::ComplexInterleaved => NumericDomain::Complex,
    };
    Some(numeric_kind(class, domain))
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_accelerate_api::test_support::TestAllocationOwner;
    use runmat_accelerate_api::{GpuTensorStorage, NumericElementType};
    use runmat_value::{
        CellArray, ComplexTensor, ForeignRef, ForeignResourceKey, SparseTensor, Tensor,
    };

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn numeric_facts_preserve_storage_class_shape_and_domain() {
        for dimensions in [Vec::new(), vec![2]] {
            let len = dimensions.iter().product::<usize>();
            let real = Value::Tensor(Tensor::from_f32(vec![1.0; len], dimensions.clone()).unwrap());
            let complex = Value::ComplexTensor(
                ComplexTensor::new(vec![(1.0, 2.0); len], dimensions.clone()).unwrap(),
            );
            for (value, class, domain) in [
                (real, NumericClass::Single, NumericDomain::Real),
                (complex, NumericClass::Double, NumericDomain::Complex),
            ] {
                let fact = value_fact(&value);
                assert_eq!(fact.shape, shape(&dimensions));
                assert_eq!(
                    fact.kind,
                    ValueKindFact::Numeric(NumericFact { class, domain })
                );
                assert_eq!(fact.storage, StorageFact::Dense);
            }
        }
        for (rows, columns) in [(0, 2), (2, 3)] {
            for (value, class, domain) in [
                (
                    SparseTensor::zeros(rows, columns),
                    NumericClass::Double,
                    NumericDomain::Real,
                ),
                (
                    SparseTensor::zeros_f32(rows, columns),
                    NumericClass::Single,
                    NumericDomain::Real,
                ),
                (
                    SparseTensor::zeros_complex(rows, columns),
                    NumericClass::Double,
                    NumericDomain::Complex,
                ),
                (
                    SparseTensor::zeros_complex_f32(rows, columns),
                    NumericClass::Single,
                    NumericDomain::Complex,
                ),
            ] {
                let fact = value_fact(&Value::SparseTensor(value));
                assert_eq!(fact.kind, numeric_kind(class, domain));
                assert_eq!(fact.shape, shape(&[rows, columns]));
                assert_eq!(fact.storage, StorageFact::Sparse);
                assert_eq!(fact.residency, ResidencyFact::Host);
            }
        }
    }

    #[test]
    fn preserves_recursive_numeric_class_and_shape() {
        let value = Value::Cell(
            CellArray::new_with_shape(
                vec![
                    Value::Tensor(Tensor::from_f32(vec![1.0, 2.0], vec![1, 2]).unwrap()),
                    Value::Tensor(Tensor::from_f32(vec![3.0, 4.0], vec![1, 2]).unwrap()),
                ],
                vec![1, 2],
            )
            .unwrap(),
        );
        let fact = value_fact(&value);
        let ValueKindFact::Cell(cell) = fact.kind else {
            panic!("expected cell fact");
        };
        assert!(matches!(
            cell.element.kind,
            ValueKindFact::Numeric(NumericFact {
                class: NumericClass::Single,
                domain: NumericDomain::Real
            })
        ));
        assert_eq!(fact.shape, shape(&[1, 2]));
        assert_eq!(cell.elements.len(), 2);
        assert!(cell.elements_complete);
    }

    #[test]
    fn preserves_device_integer_class_domain_shape_and_residency() {
        let allocation = TestAllocationOwner::new()
            .allocate_zeroed(
                vec![2, 3],
                NumericElementType::U64,
                GpuTensorStorage::ComplexInterleaved,
            )
            .unwrap();
        let handle = allocation.handle;
        let fact = value_fact(&Value::GpuTensor(handle.clone()));
        assert_eq!(
            fact.kind,
            ValueKindFact::Numeric(NumericFact {
                class: NumericClass::UInt64,
                domain: NumericDomain::Complex,
            })
        );
        assert_eq!(fact.shape, shape(&[2, 3]));
        assert_eq!(
            fact.residency,
            ResidencyFact::Device {
                provider: Some(format!("device:{}", handle.device_id()))
            }
        );
        assert_eq!(fact.certainty, CertaintyFact::Proven);
        drop(handle);
        assert_eq!(allocation.probe.retirements(), 1);
    }

    #[test]
    fn device_class_remains_authoritative_when_another_view_is_released() {
        // Owning handles cannot represent missing physical type metadata.
        // Releasing one view must not erase the surviving view's type facts.
        let allocation = TestAllocationOwner::new()
            .allocate_zeroed(vec![1, 4], NumericElementType::F32, GpuTensorStorage::Real)
            .unwrap();
        let alias = allocation.handle.clone();
        allocation.handle.release().unwrap();
        assert_eq!(allocation.probe.retirements(), 0);
        let fact = value_fact(&Value::GpuTensor(alias));
        assert_eq!(
            fact.kind,
            ValueKindFact::Numeric(NumericFact {
                class: NumericClass::Single,
                domain: NumericDomain::Real,
            })
        );
        assert_eq!(fact.shape, shape(&[1, 4]));
        assert_eq!(fact.certainty, CertaintyFact::Proven);
        assert_eq!(allocation.probe.retirements(), 1);
    }

    #[test]
    fn foreign_reference_preserves_static_type_and_lifecycle_without_live_identity() {
        let value = Value::Foreign(ForeignRef::detached(
            ForeignResourceKey {
                host_identity: "worker-7".into(),
                handle: 91,
                generation: 4,
            },
            runmat_types::ForeignTypeIdentity {
                family: "java".into(),
                name: "java.lang.StringBuilder".into(),
                version: 2,
            },
            ForeignOwnership::Shared,
            ForeignAffinity::OriginProcess,
            ForeignLifetime::Session,
        ));

        let fact = value_fact(&value);
        assert_eq!(
            fact.kind,
            ValueKindFact::Foreign(ForeignFact {
                family: "java".into(),
                type_name: Some("java.lang.StringBuilder".into()),
                type_version: Some(2),
                ownership: ForeignOwnershipFact::Shared,
                affinity: ForeignAffinityFact::OriginProcess,
                lifetime: ForeignLifetimeFact::Session,
            })
        );
        assert_eq!(fact.shape, ShapeFact::Scalar);
        assert_eq!(fact.storage, StorageFact::Opaque);
        assert_eq!(fact.alias, AliasFact::Identity);
        assert_eq!(fact.mutation, MutationFact::HandleSemantics);
    }
}
