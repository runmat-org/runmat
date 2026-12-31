use runmat_accelerate_api::{GpuTensorHandle, GpuTensorStorage};
use runmat_builtins::{BuiltinCatalogEntry, BuiltinErrorDescriptor, MetadataPredicate};
use runmat_types::{NumericDomain, StorageFact, ValueFact, ValueKindFact};
use runmat_value::Value;

use crate::builtins::common::gpu_helpers;
use crate::{build_runtime_error, BuiltinResult, RuntimeError};

pub(in crate::builtins) struct MetadataBoundary {
    entry: &'static BuiltinCatalogEntry,
    internal: &'static BuiltinErrorDescriptor,
    too_many_outputs: &'static BuiltinErrorDescriptor,
    predicate: MetadataPredicate,
}

impl MetadataBoundary {
    pub(in crate::builtins) const fn new(entry: &'static BuiltinCatalogEntry) -> Self {
        let runmat_builtins::BuiltinInferenceRule::Logical(
            runmat_builtins::LogicalInferenceRule::MetadataPredicate(predicate),
        ) = entry.contract.inference_rule
        else {
            panic!("expected a metadata predicate")
        };
        let [internal, too_many_outputs] = entry.descriptor.errors else {
            panic!("expected internal and output errors")
        };
        Self {
            entry,
            internal,
            too_many_outputs,
            predicate,
        }
    }

    pub(in crate::builtins) fn execute(&self, value: Value) -> BuiltinResult<Value> {
        self.reject_excess_outputs()?;
        let result = match &value {
            Value::GpuTensor(handle) => self.classify_resident(handle)?,
            host => self.classify_host(host),
        };
        Ok(Value::Bool(result))
    }

    fn classify_resident(&self, handle: &GpuTensorHandle) -> BuiltinResult<bool> {
        match self.predicate {
            MetadataPredicate::Object | MetadataPredicate::GpuArray => {
                return Ok(runmat_accelerate_api::handle_is_explicit(handle));
            }
            MetadataPredicate::Character
            | MetadataPredicate::String
            | MetadataPredicate::Enumeration
            | MetadataPredicate::Cell
            | MetadataPredicate::CellString
            | MetadataPredicate::Struct => return Ok(false),
            MetadataPredicate::Float
            | MetadataPredicate::Integer
            | MetadataPredicate::Logical
            | MetadataPredicate::Numeric
            | MetadataPredicate::Real
            | MetadataPredicate::Sparse => {}
        }
        validate_resident_numeric_metadata(handle).map_err(|detail| self.internal(detail))?;
        let storage = runmat_accelerate_api::handle_storage(handle);
        let logical = runmat_accelerate_api::handle_is_logical(handle);
        Ok(match self.predicate {
            MetadataPredicate::Object | MetadataPredicate::GpuArray => {
                unreachable!("handled before metadata validation")
            }
            MetadataPredicate::Character
            | MetadataPredicate::String
            | MetadataPredicate::Enumeration
            | MetadataPredicate::Cell
            | MetadataPredicate::CellString
            | MetadataPredicate::Struct => {
                unreachable!("handled before metadata validation")
            }
            MetadataPredicate::Float => {
                !logical && runmat_accelerate_api::handle_integer_type(handle).is_none()
            }
            MetadataPredicate::Integer => {
                runmat_accelerate_api::handle_integer_type(handle).is_some()
            }
            MetadataPredicate::Logical => logical,
            MetadataPredicate::Numeric => !logical,
            MetadataPredicate::Real => storage == GpuTensorStorage::Real,
            MetadataPredicate::Sparse => false,
        })
    }

    fn classify_host(&self, value: &Value) -> bool {
        match self.predicate {
            MetadataPredicate::Cell => match value {
                Value::Cell(_) => true,
                Value::Distributed(handle) => fact_is_cell(&handle.value),
                _ => false,
            },
            MetadataPredicate::CellString => match value {
                Value::Cell(cell) => cell
                    .data()
                    .iter()
                    .all(|element| matches!(element, Value::CharArray(_))),
                _ => false,
            },
            MetadataPredicate::Struct => match value {
                Value::Struct(_) | Value::StructArray(_) => true,
                Value::Distributed(handle) => fact_is_struct(&handle.value),
                _ => false,
            },
            MetadataPredicate::GpuArray => false,
            MetadataPredicate::Character => matches!(value, Value::CharArray(_)),
            MetadataPredicate::String => matches!(value, Value::String(_) | Value::StringArray(_)),
            MetadataPredicate::Float => crate::builtins::introspection::isa::is_float(value),
            MetadataPredicate::Integer => crate::builtins::introspection::isa::is_integer(value),
            MetadataPredicate::Object => {
                crate::builtins::introspection::isobject::isobject_value(value)
            }
            MetadataPredicate::Enumeration => {
                crate::builtins::introspection::isobject::is_enumeration(value)
            }
            MetadataPredicate::Logical => match value {
                Value::Bool(_) | Value::LogicalArray(_) => true,
                Value::SparseTensor(value) => value.is_logical(),
                Value::Distributed(handle) => fact_is_logical(&handle.value),
                _ => false,
            },
            MetadataPredicate::Numeric => match value {
                Value::Num(_)
                | Value::Int(_)
                | Value::Complex(_, _)
                | Value::Tensor(_)
                | Value::ComplexTensor(_) => true,
                Value::SparseTensor(value) => !value.is_logical(),
                Value::Distributed(handle) => fact_is_numeric(&handle.value),
                Value::Object(value) => value.half_array().is_some(),
                _ => false,
            },
            MetadataPredicate::Real => match value {
                Value::Num(_)
                | Value::Int(_)
                | Value::Bool(_)
                | Value::Tensor(_)
                | Value::LogicalArray(_)
                | Value::CharArray(_)
                | Value::Symbolic(_)
                | Value::SymbolicArray(_) => true,
                Value::SparseTensor(value) => !value.is_complex(),
                Value::Object(value) => match value.half_array() {
                    Some(half) => half.is_real(),
                    None => {
                        value.is_class(runmat_types::standard::DURATION)
                            || value.is_class(runmat_types::standard::CALENDAR_DURATION)
                    }
                },
                Value::ObjectArray(value)
                    if value.class_name().is(runmat_types::standard::DURATION)
                        || value
                            .class_name()
                            .is(runmat_types::standard::CALENDAR_DURATION) =>
                {
                    true
                }
                Value::Distributed(handle) => fact_is_real(&handle.value),
                _ => false,
            },
            MetadataPredicate::Sparse => match value {
                Value::SparseTensor(_) => true,
                Value::Distributed(handle) => handle.value.storage == StorageFact::Sparse,
                _ => false,
            },
        }
    }

    fn reject_excess_outputs(&self) -> BuiltinResult<()> {
        if crate::output_count::current_output_count()
            .is_some_and(|count| !self.entry.descriptor.accepts_counts(1, count))
        {
            return Err(self.error(self.too_many_outputs, "only one output is defined"));
        }
        Ok(())
    }

    fn internal(&self, detail: impl std::fmt::Display) -> RuntimeError {
        self.error(self.internal, detail)
    }

    fn error(
        &self,
        descriptor: &'static BuiltinErrorDescriptor,
        detail: impl std::fmt::Display,
    ) -> RuntimeError {
        let mut builder = build_runtime_error(format!("{}: {detail}", descriptor.message))
            .with_builtin(self.entry.identity.name);
        if let Some(identifier) = descriptor.identifier {
            builder = builder.with_identifier(identifier);
        }
        builder.build()
    }
}

pub(super) fn validate_resident_numeric_metadata(handle: &GpuTensorHandle) -> Result<(), String> {
    if gpu_helpers::exact_provider_for_handle(handle).is_none() {
        return Err("no acceleration provider owns the input handle".into());
    }
    let storage = runmat_accelerate_api::handle_storage(handle);
    let integer = runmat_accelerate_api::handle_integer_type(handle);
    let logical = runmat_accelerate_api::handle_is_logical(handle);
    let precision = runmat_accelerate_api::handle_precision(handle);
    let coherent = if logical {
        integer.is_none()
            && precision.is_some()
            && storage == GpuTensorStorage::Real
            && gpu_helpers::gpu_class_metadata_matches(handle, precision, None, true)
    } else if let Some(integer) = integer {
        precision.is_none()
            && matches!(
                storage,
                GpuTensorStorage::Real | GpuTensorStorage::ComplexInterleaved
            )
            && gpu_helpers::gpu_class_metadata_matches(handle, None, Some(integer), false)
    } else {
        precision.is_some()
            && matches!(
                storage,
                GpuTensorStorage::Real | GpuTensorStorage::ComplexInterleaved
            )
            && gpu_helpers::gpu_class_metadata_matches(handle, precision, None, false)
    };
    if coherent {
        return Ok(());
    }
    Err(format!(
        "resident class metadata contradicts physical storage (storage={storage:?}, integer={integer:?}, logical={logical}, precision={precision:?}, class={:?})",
        runmat_accelerate_api::handle_class_identity(handle)
    ))
}

fn fact_is_logical(value: &ValueFact) -> bool {
    matches!(value.kind, ValueKindFact::Logical)
}

fn fact_is_cell(value: &ValueFact) -> bool {
    matches!(value.kind, ValueKindFact::Cell(_))
}

fn fact_is_struct(value: &ValueFact) -> bool {
    matches!(value.kind, ValueKindFact::Struct(_))
}

fn fact_is_numeric(value: &ValueFact) -> bool {
    matches!(value.kind, ValueKindFact::Numeric(_))
}

fn fact_is_real(value: &ValueFact) -> bool {
    matches!(
        value.kind,
        ValueKindFact::Numeric(runmat_types::NumericFact {
            domain: NumericDomain::Real,
            ..
        }) | ValueKindFact::Logical
            | ValueKindFact::Character
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::executor::block_on;
    use runmat_builtins::{infer_catalog_call, BuiltinInferenceRule, LogicalInferenceRule};
    use runmat_types::{CallRequest, OutputSelection, RequestedOutputCount};
    use runmat_value::CharArray;

    #[test]
    fn metadata_predicates_agree_with_dispatch_on_counts_and_scalar_results() {
        let cases: [(Value, &[&str]); 5] = [
            (Value::Num(2.0), &["isfloat", "isnumeric", "isreal"]),
            (Value::from(u64::MAX), &["isinteger", "isnumeric", "isreal"]),
            (Value::Bool(false), &["islogical", "isreal"]),
            (
                Value::CharArray(CharArray::new_row("text")),
                &["ischar", "isreal"],
            ),
            (Value::String("text".to_string().into()), &["isstring"]),
        ];
        let mut tested = Vec::new();
        for &entry in runmat_builtins::builtin_catalog_entries() {
            if !matches!(
                entry.contract.inference_rule,
                BuiltinInferenceRule::Logical(LogicalInferenceRule::MetadataPredicate(_))
            ) {
                continue;
            }
            let name = entry.identity.name;
            tested.push(name);
            for (input, positives) in &cases {
                for (inputs, outputs) in [(1, 1), (1, 0), (0, 1), (2, 1), (1, 2)] {
                    let args = vec![input.clone(); inputs];
                    let expected = inputs == 1 && outputs <= 1;
                    let request = CallRequest {
                        arguments: args.iter().map(crate::value_fact::value_fact).collect(),
                        literals: Default::default(),
                        outputs: OutputSelection::new(RequestedOutputCount::Exactly(outputs)),
                    };
                    let inferred = infer_catalog_call(entry, &request);
                    let actual = block_on(crate::call_builtin_sequence_async_with_outputs(
                        name, &args, outputs,
                    ));
                    assert_eq!(
                        entry.descriptor.accepts_counts(inputs, outputs),
                        expected,
                        "{name}"
                    );
                    assert_eq!(
                        inferred.diagnostics.is_empty(),
                        expected,
                        "{name}({inputs}) -> {outputs} {:?}",
                        inferred.diagnostics
                    );
                    assert_eq!(
                        actual.is_ok(),
                        expected,
                        "{name}({inputs}) -> {outputs} {:?}",
                        actual.as_ref().err()
                    );
                    if expected && outputs == 1 {
                        assert_eq!(
                            inferred.outputs,
                            vec![ValueFact::scalar(ValueKindFact::Logical)],
                            "{name}"
                        );
                        let result = actual.unwrap().try_into_single().unwrap();
                        assert!(
                            matches!(result.value(), Value::Bool(v) if *v == positives.contains(&name)),
                            "{name}({input:?})"
                        );
                    }
                }
            }
        }
        for name in [
            "ischar",
            "isstring",
            "isfloat",
            "isinteger",
            "isobject",
            "isenum",
        ] {
            assert!(tested.contains(&name), "{name}");
        }
    }
}
