//! Execution after implementation selection, shared by normal and admitted calls.
use super::*;
use crate::call::BuiltinArguments;
use futures::{future::Either, FutureExt};

/// Legacy inventory remains an explicit ordinary-only adapter.
#[derive(Clone, Copy)]
pub(super) enum SelectedImplementation {
    Canonical(crate::builtin::RuntimeBuiltinBinding),
    Legacy(fn(&[Value]) -> runmat_builtins::BuiltinFuture),
}

impl SelectedImplementation {
    /// Only the selected canonical binding's declared role can bypass object
    /// method selection. Neither requested spelling nor receiver class grants
    /// query authority; legacy and undeclared binding variants remain ordinary.
    pub(super) fn is_handle_validity_query(self, receiver: Option<&Value>) -> bool {
        // Sealing belongs to the canonical handle/listener domain, not to
        // arbitrary value classes that may declare an ordinary isvalid method.
        if !matches!(receiver, Some(Value::HandleObject(_) | Value::Listener(_))) {
            return false;
        }
        let Self::Canonical(binding) = self else {
            return false;
        };
        runmat_builtins::builtin_catalog_entry_by_name(binding.identity.builtin.name).is_some_and(
            |entry| {
                entry.identity == binding.identity.builtin
                    && entry
                        .bindings
                        .iter()
                        .any(|declared| entry.binding_identity(declared) == binding.identity)
                    && entry.contract.semantic_kind
                        == runmat_builtins::BuiltinSemanticKind::HandleValidityQuery
            },
        )
    }

    fn invoke_retained(
        self,
        args: BuiltinArguments,
        context: Option<crate::context::RuntimeContext>,
        requested_outputs: Option<usize>,
        observation: Option<direct_call_observation::CallAdmissionSink>,
    ) -> crate::builtin::RuntimeBuiltinFuture {
        match self {
            Self::Canonical(binding) => (binding.implementation)(
                crate::builtin::RuntimeBuiltinInvocation::retained(
                    args,
                    context.map(|context| {
                        context.with_vm_fusion_selected_binding(Some(binding.identity))
                    }),
                    requested_outputs,
                )
                .with_call_observation(observation),
            ),
            Self::Legacy(implementation) => crate::builtin::admitted_builtin_future_with(
                context,
                "legacy inventory",
                move |context| async move {
                    let ordinary = args.materialize_legacy_contiguous(context.as_ref())?;
                    let sequence = crate::call::arguments::adapt_legacy_builtin_result(
                        implementation(&ordinary).await?,
                    )?;
                    let result = crate::execution::RootedValueSequence::new(sequence)
                        .map_err(|error| error.into_runtime_error());
                    drop(ordinary);
                    drop(args);
                    result
                },
            ),
        }
    }
}

/// Borrowed API retained solely for embedding and direct test fixtures.
#[cfg(test)]
pub(super) async fn execute(
    implementation: SelectedImplementation,
    execution: &[Value],
    context: Option<crate::context::RuntimeContext>,
    requested_outputs: Option<usize>,
    observation: Option<&direct_call_observation::CallObservation>,
    authority: Option<direct_call_observation::RegistrationAuthority>,
) -> Result<crate::execution::RootedValueSequence, RuntimeError> {
    let args = BuiltinArguments::from_borrowed(execution, context.as_ref())?;
    execute_retained(
        implementation,
        args,
        context,
        requested_outputs,
        observation,
        authority,
    )
    .await
}

pub(super) fn execute_retained<'a>(
    implementation: SelectedImplementation,
    execution: BuiltinArguments,
    context: Option<crate::context::RuntimeContext>,
    requested_outputs: Option<usize>,
    observation: Option<&'a direct_call_observation::CallObservation>,
    authority: Option<direct_call_observation::RegistrationAuthority>,
) -> impl std::future::Future<Output = Result<crate::execution::RootedValueSequence, RuntimeError>> + 'a
{
    // A half operand of a builtin whose half form is its double owner plus
    // one rounding runs that owner on widened operands (no placement route).
    if let SelectedImplementation::Canonical(binding) = implementation {
        let emulation = execution
            .iter()
            .any(|value| crate::execution::half::prototype(value).is_some())
            .then(|| {
                crate::execution::half::HalfEmulation::for_builtin(binding.identity.builtin.name)
            })
            .flatten();
        if let Some(emulation) = emulation {
            return Either::Left(Box::pin(emulation.execute(
                binding.identity.builtin.name,
                execution,
                context,
                move |widened, context| {
                    implementation.invoke_retained(widened, context, requested_outputs, None)
                },
            ))
                as std::pin::Pin<Box<dyn std::future::Future<Output = _> + 'a>>);
        }
    }
    // Selection/admission remains lazy. Retire ordinary invocation before
    // constructing a gather retry, so its cold preparation frame does not
    // surround every nested CPU call. Both phases retain the original roots.
    let first_execution = execution.fork();
    let first_context = context.clone();
    let first = futures::future::lazy(move |_| {
        // Half values have no placement-selected or prepared host numeric
        // route: a call with a half operand is never admitted to one, so its
        // canonical body runs the ordinary half implementation.
        let half_operand = first_execution
            .iter()
            .any(|value| crate::execution::half::prototype(value).is_some());
        let sink = match (observation, implementation, authority) {
            (Some(observation), SelectedImplementation::Canonical(binding), Some(authority))
                if !half_operand =>
            {
                observation.sink(binding, authority, requested_outputs)
            }
            _ => None,
        };
        implementation.invoke_retained(first_execution, first_context, requested_outputs, sink)
    })
    .flatten();
    Either::Right(crate::execution::after_result(
        first.map(Ok),
        move |result| match result {
            Err(error) if should_retry_with_gpu_gather_values(&error, execution.iter()) => {
                if let Some(observation) = observation {
                    observation.invalidate_retry();
                }
                if let Some(recorder) =
                    runmat_accelerate_api::observation::current_provider_observation()
                {
                    recorder.execution_disposition(runmat_accelerate_api::observation::ProviderExecutionDisposition::SharedRuntimeFallback);
                }
                // The gather retry is rare. Boxing it keeps its state out of the
                // ordinary call future, which every builtin call constructs.
                Either::Right(Box::pin(async move {
                    retry(implementation, execution, context, requested_outputs).await
                })
                    as std::pin::Pin<Box<dyn std::future::Future<Output = _> + 'a>>)
            }
            Err(error)
                if should_retry_with_sparse_densify(
                    implementation,
                    &error,
                    &execution,
                    requested_outputs,
                ) =>
            {
                if let Some(observation) = observation {
                    observation.invalidate_retry();
                }
                Either::Right(Box::pin(async move {
                    sparse_retry(implementation, execution, context, requested_outputs).await
                })
                    as std::pin::Pin<Box<dyn std::future::Future<Output = _> + 'a>>)
            }
            result => Either::Left(std::future::ready(result)),
        },
    ))
}

/// Builtins whose MATLAB result is sparse when an operand is sparse.
const SPARSE_RESULT_BUILTINS: &[&str] = &[
    "abs",
    "all",
    "and",
    "angle",
    "any",
    "ceil",
    "circshift",
    "conj",
    "ctranspose",
    "cumprod",
    "cumsum",
    "diag",
    "fix",
    "flip",
    "fliplr",
    "flipud",
    "floor",
    "imag",
    "isfinite",
    "isinf",
    "isnan",
    "kron",
    "ldivide",
    "max",
    "min",
    "minus",
    "mod",
    "not",
    "or",
    "plus",
    "power",
    "prod",
    "rdivide",
    "real",
    "rem",
    "repmat",
    "reshape",
    "rot90",
    "round",
    "sign",
    "sqrt",
    "sum",
    "times",
    "transpose",
    "tril",
    "triu",
    "uminus",
    "uplus",
    "xor",
];

/// Builtins in `SPARSE_RESULT_BUILTINS` whose first two arguments are both data.
const SPARSE_BINARY_BUILTINS: &[&str] = &[
    "and", "kron", "ldivide", "max", "min", "minus", "mod", "or", "plus", "power", "rdivide",
    "rem", "times", "xor",
];

/// Largest full operand or result, in elements, that the fallback creates.
const SPARSE_DENSIFY_MAX_ELEMENTS: usize = 1 << 26;

/// Builtins that must see sparse operands, that reject them in MATLAB too, or that forward to a callee.
const SPARSE_NATIVE_BUILTINS: &[&str] = &[
    "sparse",
    "issparse",
    "full",
    "nnz",
    "class",
    "isa",
    "cast",
    "single",
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "builtin",
    "cat",
    "feval",
    "horzcat",
    "mustBeNonsparse",
    "vertcat",
    "validateattributes",
];

/// Whether a cancellation or a refused memory claim caused `error`; a full copy cannot repair either.
fn stopped_by_execution_control(error: &RuntimeError) -> bool {
    if crate::runtime_error::error_has_control_cancellation_origin(error) {
        return true;
    }
    let mut current: Option<&(dyn std::error::Error + 'static)> = Some(error);
    while let Some(cause) = current {
        if cause.is::<crate::context::host_allocation::HostAllocationError>()
            || cause.is::<crate::execution::ExecutionServiceError>()
        {
            return true;
        }
        current = cause.source();
    }
    false
}

#[cfg(test)]
mod sparse_fallback_control_tests {
    use super::stopped_by_execution_control;
    use crate::context::host_allocation::{host_allocation_runtime_error, HostAllocationError};
    use crate::runtime_error::{semantic_error, semantic_error_with_source};

    #[test]
    fn refused_claims_and_cancellations_do_not_start_the_full_copy() {
        for source in [
            HostAllocationError::Overflow,
            HostAllocationError::Cancelled,
        ] {
            let error = host_allocation_runtime_error(None, "RunMat:Test", "refused", source);
            assert!(stopped_by_execution_control(&error));
            let outer = semantic_error_with_source("RunMat:Outer", "outer", error);
            assert!(stopped_by_execution_control(&outer));
        }
        assert!(!stopped_by_execution_control(&semantic_error(
            "RunMat:Test",
            "no sparse kernel"
        )));
    }
}

fn should_retry_with_sparse_densify(
    implementation: SelectedImplementation,
    error: &RuntimeError,
    args: &BuiltinArguments,
    requested_outputs: Option<usize>,
) -> bool {
    let SelectedImplementation::Canonical(binding) = implementation else {
        return false;
    };
    let name = binding.identity.builtin.name;
    if SPARSE_NATIVE_BUILTINS.contains(&name)
        || error
            .identifier()
            .is_some_and(|identifier| identifier.starts_with("RunMat:compatibility:"))
        || stopped_by_execution_control(error)
    {
        return false;
    }
    let mut any_sparse = false;
    for value in args.iter() {
        if let Value::SparseTensor(sparse) = value {
            any_sparse = true;
            if sparse.rows.saturating_mul(sparse.cols) > SPARSE_DENSIFY_MAX_ELEMENTS {
                return false;
            }
        }
    }
    let outputs = requested_outputs.or_else(crate::output_count::current_output_count);
    any_sparse && full_result_elements(name, args, outputs) <= SPARSE_DENSIFY_MAX_ELEMENTS
}

fn numeric_shape(value: &Value) -> Vec<usize> {
    match value {
        Value::SparseTensor(sparse) => vec![sparse.rows, sparse.cols],
        Value::Tensor(tensor) => tensor.shape().to_vec(),
        Value::ComplexTensor(tensor) => tensor.shape().to_vec(),
        Value::LogicalArray(array) => array.shape.to_vec(),
        _ => vec![1, 1],
    }
}

fn element_count(shape: &[usize]) -> usize {
    shape
        .iter()
        .fold(1usize, |count, extent| count.saturating_mul(*extent))
}

/// Values of a short control argument such as an offset or a size; infinite when they are not known.
fn control_values(value: &Value) -> Vec<f64> {
    match value {
        Value::Num(value) => vec![*value],
        Value::Int(value) => vec![value.to_f64()],
        Value::Bool(value) => vec![f64::from(u8::from(*value))],
        Value::LogicalArray(array) => array.data.iter().map(|&flag| f64::from(flag)).collect(),
        Value::Tensor(tensor) => tensor.materialize_f64(),
        Value::SparseTensor(_) => match densify_sparse_value(value) {
            Ok(dense @ (Value::Tensor(_) | Value::LogicalArray(_))) => control_values(&dense),
            _ => vec![f64::INFINITY],
        },
        _ => vec![f64::INFINITY],
    }
}

fn control_magnitudes(value: &Value) -> Vec<usize> {
    control_values(value)
        .into_iter()
        .map(|value| value.abs() as usize)
        .collect()
}

/// Size arguments up to the first class name or option.
fn size_magnitudes<'a>(sizes: impl Iterator<Item = &'a Value>) -> Vec<usize> {
    sizes
        .take_while(|value| {
            !matches!(
                value,
                Value::String(_) | Value::StringArray(_) | Value::CharArray(_)
            )
        })
        .flat_map(control_magnitudes)
        .collect()
}

/// Elements of the full result for builtins that can expand their operands; zero when no expansion is known.
fn full_result_elements(name: &str, args: &BuiltinArguments, outputs: Option<usize>) -> usize {
    let shapes = args.iter().map(numeric_shape).collect::<Vec<_>>();
    let counts = shapes.iter().map(|shape| element_count(shape));
    let square = |extent: usize| extent.saturating_mul(extent);
    match name {
        "diag" if shapes[0].contains(&1) => {
            let offset = args
                .iter()
                .nth(1)
                .and_then(|value| control_magnitudes(value).first().copied())
                .unwrap_or(0);
            square(element_count(&shapes[0]).saturating_add(offset))
        }
        "vander" | "compan" => square(element_count(&shapes[0])),
        "meshgrid" | "ndgrid" if shapes.len() == 1 => {
            let axis = element_count(&shapes[0]);
            let rank = outputs
                .unwrap_or(1)
                .max(if name == "meshgrid" { 2 } else { 1 });
            (0..rank).fold(1, |count, _| count.saturating_mul(axis))
        }
        "kron" | "toeplitz" | "hankel" | "meshgrid" | "ndgrid" => {
            if shapes.len() == 1 {
                square(element_count(&shapes[0]))
            } else {
                counts.fold(1, usize::saturating_mul)
            }
        }
        "cell" | "eye" | "false" | "inf" | "magic" | "nan" | "ones" | "peaks" | "rand"
        | "randi" | "randn" | "true" | "zeros" => {
            let sizes = size_magnitudes(args.iter().skip(usize::from(name == "randi")));
            match sizes.as_slice() {
                [extent] => square(*extent),
                sizes => element_count(sizes),
            }
        }
        "primes" | "randperm" => size_magnitudes(args.iter().take(1))
            .into_iter()
            .fold(0, usize::max),
        "linspace" | "logspace" => args.iter().nth(2).map_or(100, |points| {
            control_magnitudes(points).into_iter().fold(0, usize::max)
        }),
        "colon" => {
            let bounds = args.iter().flat_map(control_values).collect::<Vec<_>>();
            let steps = match bounds.as_slice() {
                [start, stop] => (stop - start).abs(),
                [start, step, stop] => ((stop - start) / step).abs(),
                _ => f64::INFINITY,
            };
            (steps as usize).saturating_add(1)
        }
        "perms" => {
            let count = element_count(&shapes[0]);
            (1..=count.min(64)).fold(count, usize::saturating_mul)
        }
        "repmat" => {
            let factors = args
                .iter()
                .skip(1)
                .flat_map(control_magnitudes)
                .collect::<Vec<_>>();
            let copies = match factors.as_slice() {
                [factor] => square(*factor),
                factors => element_count(factors),
            };
            element_count(&shapes[0]).saturating_mul(copies)
        }
        "repelem" => {
            let total = |counts: &[usize], extent: usize| match counts {
                [count] => extent.saturating_mul(*count),
                counts => counts
                    .iter()
                    .fold(0usize, |sum, count| sum.saturating_add(*count)),
            };
            let counts = args
                .iter()
                .skip(1)
                .map(control_magnitudes)
                .collect::<Vec<_>>();
            match counts.as_slice() {
                [counts] => total(counts, element_count(&shapes[0])),
                counts => (0..counts.len().max(shapes[0].len()))
                    .map(|axis| {
                        let extent = shapes[0].get(axis).copied().unwrap_or(1);
                        counts
                            .get(axis)
                            .map_or(extent, |count| total(count, extent))
                    })
                    .fold(1, usize::saturating_mul),
            }
        }
        _ => {
            let rank = shapes.iter().map(Vec::len).max().unwrap_or(0);
            let mut result = vec![1usize; rank];
            for shape in &shapes {
                for (extent, &operand) in result.iter_mut().zip(shape) {
                    if *extent == 1 {
                        *extent = operand;
                    } else if operand != 1 && operand != *extent {
                        return 0;
                    }
                }
            }
            element_count(&result)
        }
    }
}

/// Whether MATLAB keeps the first result sparse: a data operand, not only a control, must be sparse.
fn keeps_sparse_result(name: &str, args: &BuiltinArguments) -> bool {
    let data = if SPARSE_BINARY_BUILTINS.contains(&name) {
        2
    } else {
        1
    };
    SPARSE_RESULT_BUILTINS.contains(&name)
        && args
            .iter()
            .take(data)
            .any(|value| matches!(value, Value::SparseTensor(_)))
}

/// Whether a scalar result comes from one-element sparse data; a sum with a full operand is full.
fn keeps_sparse_scalar(name: &str, args: &BuiltinArguments) -> bool {
    let sparse = |value: &Value| matches!(value, Value::SparseTensor(_));
    args.iter()
        .filter(|value| sparse(value))
        .all(|value| element_count(&numeric_shape(value)) == 1)
        && (!matches!(name, "plus" | "minus") || args.iter().take(2).all(sparse))
}

fn densify_sparse_value(value: &Value) -> Result<Value, RuntimeError> {
    let Value::SparseTensor(sparse) = value else {
        return Ok(value.clone());
    };
    let dense = if sparse.is_complex() {
        sparse.to_dense_complex().map(Value::ComplexTensor)
    } else if sparse.is_logical() {
        sparse.to_dense_logical().map(Value::LogicalArray)
    } else {
        sparse.to_dense().map(Value::Tensor)
    };
    dense.map_err(|error| {
        crate::runtime_error::semantic_error("SparseFallback", format!("sparse fallback: {error}"))
    })
}

/// Retries on full copies of sparse operands; the first result returns to sparse where MATLAB keeps it sparse.
async fn sparse_retry(
    implementation: SelectedImplementation,
    execution: BuiltinArguments,
    context: Option<crate::context::RuntimeContext>,
    requested_outputs: Option<usize>,
) -> Result<crate::execution::RootedValueSequence, RuntimeError> {
    let name = match implementation {
        SelectedImplementation::Canonical(binding) => binding.identity.builtin.name,
        SelectedImplementation::Legacy(_) => "",
    };
    let preparation =
        execution.try_map_preserving_roots_async(execution.len(), context.as_ref(), |index| {
            let value = &execution[index];
            async move { densify_sparse_value(value) }
        });
    let matrix_operation = matches!(execution.iter().next(), Some(Value::SparseTensor(_)))
        && execution
            .iter()
            .all(|value| numeric_shape(value).len() <= 2);
    let sparse_result = keeps_sparse_result(name, &execution);
    let sparse_scalar = keeps_sparse_scalar(name, &execution);
    let dense = match &context {
        Some(context) => context.scope(preparation).await?,
        None => preparation.await?,
    };
    let result = implementation
        .invoke_retained(dense, context, requested_outputs, None)
        .await?;
    if !sparse_result {
        return Ok(result);
    }
    result.try_map_owned(
        |sequence| {
            let mut first = true;
            sequence.try_map(
                |value| {
                    let numeric = matches!(
                        value,
                        Value::Tensor(_) | Value::ComplexTensor(_) | Value::LogicalArray(_)
                    ) || sparse_scalar
                        && matches!(
                            value,
                            Value::Num(_) | Value::Int(_) | Value::Complex(..) | Value::Bool(_)
                        );
                    let convert = std::mem::take(&mut first) && numeric;
                    let matrix = numeric_shape(&value).len() <= 2;
                    if convert && !matrix && matrix_operation {
                        Err(crate::runtime_error::semantic_error(
                            "SparseFallback",
                            format!("{name}: sparse arrays must have two dimensions"),
                        ))
                    } else if convert && matrix {
                        crate::builtins::array::creation::sparse::sparse_from_value(value)
                            .map(Value::SparseTensor)
                    } else {
                        Ok(value)
                    }
                },
                crate::sequence::sequence_error_to_runtime,
            )
        },
        |error| error.into_runtime_error(),
    )
}

async fn retry(
    implementation: SelectedImplementation,
    execution: BuiltinArguments,
    context: Option<crate::context::RuntimeContext>,
    requested_outputs: Option<usize>,
) -> Result<crate::execution::RootedValueSequence, RuntimeError> {
    // Gather changes numeric backings, not GC identities. Build each
    // successor directly in its final admitted slot and retain the
    // original registration forest through all suspended downloads.
    let preparation =
        execution.try_map_preserving_roots_async(execution.len(), context.as_ref(), |index| {
            let value = &execution[index];
            async move {
                if value_contains_gpu(value) {
                    gather_if_needed_async(value).await
                } else {
                    Ok(value.clone())
                }
            }
        });
    let gathered = match &context {
        Some(context) => context.scope(preparation).await?,
        None => preparation.await?,
    };
    implementation
        .invoke_retained(gathered, context, requested_outputs, None)
        .await
}

#[cfg(test)]
mod tests {
    use super::{execute, SelectedImplementation};
    use crate::builtin::{RuntimeBuiltinBinding, RuntimeBuiltinInvocation};
    use runmat_builtins::{BuiltinBindingIdentity, BuiltinCatalogIdentity};
    use runmat_value::{Value, ValueSequence};

    fn fixture(invocation: RuntimeBuiltinInvocation<'_>) -> crate::builtin::RuntimeBuiltinFuture {
        let requested_outputs = invocation.requested_outputs;
        crate::builtin::admitted_builtin_future(None, "fixture", async move {
            let sequence = ValueSequence::single(Value::Num(requested_outputs.unwrap_or(0) as f64))
                .map_err(crate::sequence::sequence_error_to_runtime)?;
            crate::execution::RootedValueSequence::new(sequence)
                .map_err(|error| error.into_runtime_error())
        })
    }

    fn selected_identity_fixture(
        invocation: RuntimeBuiltinInvocation<'_>,
    ) -> crate::builtin::RuntimeBuiltinFuture {
        let selected = invocation
            .context
            .as_ref()
            .and_then(|context| context.vm_fusion_selected_binding());
        let exact = selected
            == Some(BuiltinBindingIdentity {
                builtin: BuiltinCatalogIdentity {
                    name: "__selected_binding_identity_fixture",
                },
                variant: "alternate",
            });
        crate::builtin::admitted_builtin_future(None, "fixture", async move {
            let sequence = ValueSequence::single(Value::Num(if exact { 1.0 } else { 0.0 }))
                .map_err(crate::sequence::sequence_error_to_runtime)?;
            crate::execution::RootedValueSequence::new(sequence)
                .map_err(|error| error.into_runtime_error())
        })
    }

    #[cfg_attr(not(target_arch = "wasm32"), test)]
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    fn selected_canonical_binding_retains_nondefault_variant_through_invocation() {
        let identity = BuiltinBindingIdentity {
            builtin: BuiltinCatalogIdentity {
                name: "__selected_binding_identity_fixture",
            },
            variant: "alternate",
        };
        let selected =
            SelectedImplementation::Canonical(RuntimeBuiltinBinding::new(identity, fixture));
        let SelectedImplementation::Canonical(binding) = selected else {
            panic!("selected canonical binding became legacy");
        };
        assert_eq!(binding.identity, identity);
        let result = futures::executor::block_on(execute(selected, &[], None, Some(2), None, None))
            .expect("selected implementation executes without a global inventory");
        assert_eq!(result.as_slice(), &[Value::Num(2.0)]);
        let SelectedImplementation::Canonical(binding) = selected else {
            panic!("selected canonical binding became legacy after invocation");
        };
        assert_eq!(binding.identity, identity);
    }

    #[cfg_attr(not(target_arch = "wasm32"), test)]
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    fn only_selected_dispatch_projects_binding_identity_into_explicit_context() {
        let identity = BuiltinBindingIdentity {
            builtin: BuiltinCatalogIdentity {
                name: "__selected_binding_identity_fixture",
            },
            variant: "alternate",
        };
        let binding = RuntimeBuiltinBinding::new(identity, selected_identity_fixture);
        let runtime = crate::context::RuntimeContext::new(std::rc::Rc::new(
            crate::execution::RuntimeExecutionService::new(),
        ));
        assert!(runtime.vm_fusion_selected_binding().is_none());
        let selected = futures::executor::block_on(execute(
            SelectedImplementation::Canonical(binding),
            &[],
            Some(runtime.clone()),
            Some(1),
            None,
            None,
        ))
        .expect("selected canonical implementation");
        assert_eq!(selected.as_slice(), &[Value::Num(1.0)]);
        assert!(runtime.vm_fusion_selected_binding().is_none());
        let unauthenticated = futures::executor::block_on((binding.implementation)(
            RuntimeBuiltinInvocation::new(&[], Some(runtime), Some(1)),
        ))
        .expect("direct invocation remains unauthenticated");
        assert_eq!(unauthenticated.as_slice(), &[Value::Num(0.0)]);
    }
}
