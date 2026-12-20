use serde::{Deserialize, Serialize};

use crate::context::RuntimeContext;
use crate::execution::{RootedValue, RootedValueSequence, RootedValues};
use crate::object::indexing::{ObjectIndexSelector, ObjectSubscript, ObjectSubscriptPath};
use crate::{runtime_error::semantic_error, RuntimeError};
use runmat_value::{CellArray, IntValue, OutputListStorage, Value, ValueSequence};

pub(crate) mod roots;

/// Describes one source-level call argument after lowering.
///
/// The descriptor is shared by bytecode and native execution. It captures only
/// language-level expansion semantics and deliberately contains no operand-stack
/// or instruction-decoding state.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ArgumentSpec {
    Single,
    Expansion(ArgumentExpansionSpec),
    CapturedSequence { slot: usize },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ArgumentExpansionSpec {
    CellContents {
        num_indices: usize,
        expand_all: bool,
    },
    ReturnedOutputs,
    Member(runmat_types::MemberName),
    DynamicMember,
}

impl ArgumentSpec {
    pub const fn stack_operand_count(&self) -> usize {
        match self {
            Self::Single => 1,
            Self::Expansion(ArgumentExpansionSpec::CellContents { num_indices, .. }) => {
                1 + *num_indices
            }
            Self::Expansion(ArgumentExpansionSpec::ReturnedOutputs)
            | Self::Expansion(ArgumentExpansionSpec::Member(_)) => 1,
            Self::Expansion(ArgumentExpansionSpec::DynamicMember) => 2,
            Self::CapturedSequence { .. } => 0,
        }
    }
}

/// One source-level argument after an executor has materialized its operands.
///
/// VM stack order and Native IR value identities stay in their executors; the
/// expansion rules themselves are shared Runtime language semantics.
#[derive(Debug)]
pub enum MaterializedArgument {
    Single(Value),
    Expansion(MaterializedExpansionSource),
    Sequence(RootedValueSequence),
}

#[derive(Debug, Clone)]
pub enum MaterializedExpansionSource {
    CellContents {
        base: Value,
        indices: OutputListStorage,
        expand_all: bool,
    },
    ReturnedOutputs(RootedValueSequence),
    Member {
        base: Value,
        member: runmat_value::Utf8Text,
    },
    DynamicMember {
        base: Value,
        member: Value,
    },
}

pub type PreparedMaterializedArguments =
    crate::context::host_allocation::PreparedHostArray<MaterializedArgument>;
pub fn prepare_materialized_arguments_in_context(
    runtime: &RuntimeContext,
    count: usize,
) -> Result<PreparedMaterializedArguments, RuntimeError> {
    crate::context::host_allocation::prepare_host_array(runtime, count)
}
fn raw_expansion_values(
    source: &MaterializedExpansionSource,
) -> impl Iterator<Item = &Value> + Clone {
    let (base, member, indices): (Option<&Value>, Option<&Value>, &[Value]) = match source {
        MaterializedExpansionSource::CellContents { base, indices, .. } => {
            (Some(base), None, indices.as_slice())
        }
        MaterializedExpansionSource::Member { base, .. } => (Some(base), None, &[]),
        MaterializedExpansionSource::DynamicMember { base, member } => {
            (Some(base), Some(member), &[])
        }
        MaterializedExpansionSource::ReturnedOutputs(_) => (None, None, &[]),
    };
    [base, member].into_iter().flatten().chain(indices.iter())
}
fn raw_argument_values(argument: &MaterializedArgument) -> impl Iterator<Item = &Value> + Clone {
    let (single, source) = match argument {
        MaterializedArgument::Single(value) => (Some(value), None),
        MaterializedArgument::Expansion(source) => (None, Some(source)),
        MaterializedArgument::Sequence(_) => (None, None),
    };
    single
        .into_iter()
        .chain(source.into_iter().flat_map(raw_expansion_values))
}
pub fn retain_materialized_arguments_in_context(
    runtime: &RuntimeContext,
    arguments: &[MaterializedArgument],
) -> Result<crate::execution::RootedValueLease, RuntimeError> {
    crate::execution::RootedValueLease::for_values_iterator_in_context(
        arguments.iter().flat_map(raw_argument_values),
        runtime,
    )
}
fn prepare_root_leases(
    runtime: &RuntimeContext,
    count: usize,
) -> Result<
    crate::context::host_allocation::PreparedHostArray<crate::execution::RootedValueLease>,
    RuntimeError,
> {
    crate::context::host_allocation::prepare_host_array(runtime, count)
}
impl runmat_gc::Trace for MaterializedArgument {
    fn trace(&self, tracer: &mut dyn runmat_gc::Tracer) {
        match self {
            Self::Sequence(value) => runmat_gc::Trace::trace(value.value(), tracer),
            Self::Expansion(source) => runmat_gc::Trace::trace(source, tracer),
            Self::Single(value) => runmat_gc::Trace::trace(value, tracer),
        }
    }
}
impl runmat_gc::Trace for MaterializedExpansionSource {
    fn trace(&self, tracer: &mut dyn runmat_gc::Tracer) {
        if let Self::ReturnedOutputs(sequence) = self {
            runmat_gc::Trace::trace(sequence.value(), tracer);
        }
        for value in raw_expansion_values(self) {
            runmat_gc::Trace::trace(value, tracer);
        }
    }
}

pub async fn expand_arguments<A>(
    runtime: &RuntimeContext,
    arguments: A,
) -> Result<RootedValues, RuntimeError>
where
    A: AsRef<[MaterializedArgument]>
        + AsMut<[MaterializedArgument]>
        + IntoIterator<Item = MaterializedArgument>,
{
    expand_arguments_inner(runtime, arguments, None).await
}

/// Collect positional widths while the same materializer still owns every
/// retained segment. The final argument collection owns the proof and values.
pub async fn expand_authored_arguments<A>(
    runtime: &RuntimeContext,
    arguments: A,
    layout: &runmat_types::AuthoredCallLayout,
) -> Result<super::BuiltinArguments, RuntimeError>
where
    A: AsRef<[MaterializedArgument]>
        + AsMut<[MaterializedArgument]>
        + IntoIterator<Item = MaterializedArgument>,
{
    layout
        .validate(arguments.as_ref().len())
        .map_err(authored_layout_error)?;
    let mut widths =
        crate::context::host_allocation::prepare_host_array(runtime, arguments.as_ref().len())?;
    let values = expand_arguments_inner(runtime, arguments, Some(&mut widths)).await?;
    let expanded = layout
        .expand(widths.initialized())
        .map_err(authored_layout_error)?;
    Ok(super::RootedFunctionArguments::ordinary(values)
        .with_authored_arguments(expanded, 0, Some(runtime))?
        .into())
}

pub fn authored_layout_error(error: runmat_types::AuthoredCallLayoutError) -> RuntimeError {
    semantic_error("RunMat:Call:AuthoredArguments", error.to_string())
}

async fn expand_arguments_inner<A>(
    runtime: &RuntimeContext,
    arguments: A,
    mut authored_widths: Option<&mut crate::context::host_allocation::PreparedHostArray<usize>>,
) -> Result<RootedValues, RuntimeError>
where
    A: AsRef<[MaterializedArgument]>
        + AsMut<[MaterializedArgument]>
        + IntoIterator<Item = MaterializedArgument>,
{
    let _input_roots = retain_materialized_arguments_in_context(runtime, arguments.as_ref())?;
    let mut sequence_roots = prepare_root_leases(runtime, arguments.as_ref().len())?;
    // Reuse the input descriptor vector as the segment ledger. Each source
    // expression completes exactly once; its returned owner remains present
    // until actual final width is known and the final backing is admitted.
    let mut arguments = arguments;
    for index in 0..arguments.as_ref().len() {
        let argument = std::mem::replace(
            &mut arguments.as_mut()[index],
            MaterializedArgument::Single(Value::Num(0.0)),
        );
        match argument {
            MaterializedArgument::Single(value) => {
                arguments.as_mut()[index] = MaterializedArgument::Single(value);
            }
            MaterializedArgument::Expansion(source) => {
                let sequence = materialize_expansion(runtime, source).await?;
                sequence_roots
                    .try_push(sequence.root_lease())
                    .map_err(|_| {
                        semantic_error("RunMat:Call:Arguments", "argument root capacity changed")
                    })?;
                arguments.as_mut()[index] = MaterializedArgument::Sequence(sequence);
            }
            MaterializedArgument::Sequence(sequence) => {
                sequence_roots
                    .try_push(sequence.root_lease())
                    .map_err(|_| {
                        semantic_error("RunMat:Call:Arguments", "argument root capacity changed")
                    })?;
                arguments.as_mut()[index] = MaterializedArgument::Sequence(sequence);
            }
        }
    }
    let width = arguments
        .as_ref()
        .iter()
        .try_fold(0usize, |width, argument| {
            let next = match argument {
                MaterializedArgument::Single(_) => 1,
                MaterializedArgument::Sequence(sequence) => sequence.len(),
                MaterializedArgument::Expansion(_) => unreachable!("expansions are materialized"),
            };
            if let Some(widths) = authored_widths.as_deref_mut() {
                widths.try_push(next).map_err(|_| {
                    semantic_error("RunMat:Call:Arguments", "argument width capacity changed")
                })?;
            }
            width.checked_add(next).ok_or_else(|| {
                semantic_error("RunMat:Call:Arguments", "expanded argument count overflows")
            })
        })?;
    let mut arguments = arguments.into_iter();
    let mut current: Option<crate::execution::RootedValuesIntoIter> = None;
    let mut next_value = || -> Result<Value, RuntimeError> {
        loop {
            if let Some(value) = current.as_mut().and_then(Iterator::next) {
                return Ok(value);
            }
            current = None;
            match arguments.next() {
                Some(MaterializedArgument::Single(value)) => return Ok(value),
                Some(MaterializedArgument::Sequence(sequence)) => {
                    current = Some(sequence.try_into_values()?);
                }
                Some(MaterializedArgument::Expansion(_)) => unreachable!("materialized source"),
                None => unreachable!("validated expanded argument width"),
            }
        }
    };
    RootedValues::try_initialize_in_context(width, runtime, |_| next_value())
}

pub(crate) fn is_python_container(reference: &runmat_value::ForeignRef) -> bool {
    reference.type_identity.family == "python"
        && matches!(
            reference.type_identity.name.as_str(),
            "dict" | "list" | "tuple"
        )
}

pub(crate) async fn python_brace_item(
    reference: runmat_value::ForeignRef,
    indices: &[Value],
) -> Result<RootedValueSequence, RuntimeError> {
    if indices.len() != 1 {
        return Err(semantic_error(
            "CellIndexType",
            "Python container selection requires one key and produces one result",
        ));
    }
    crate::foreign::index_foreign_resource(reference, indices.to_vec())
        .await?
        .try_map_owned(
            |value| {
                ValueSequence::comma_separated(vec![value])
                    .map_err(crate::sequence::sequence_error_to_runtime)
            },
            |error| error.into_runtime_error(),
        )
}

pub async fn materialize_expansion(
    runtime: &RuntimeContext,
    source: MaterializedExpansionSource,
) -> Result<RootedValueSequence, RuntimeError> {
    let _source_roots = crate::execution::RootedValueLease::for_values_iterator_in_context(
        raw_expansion_values(&source),
        runtime,
    )?;
    let values = match source {
        MaterializedExpansionSource::CellContents {
            base,
            indices,
            expand_all,
        } => {
            if expand_all {
                match base {
                    Value::Cell(cell) => crate::object::cell::expand_all_cell_values(&cell)?,
                    Value::Composite(handle) => {
                        return expand_composite_values(runtime, handle, &[], true)
                            .await?
                            .with_owned_output_storage(rooted_sequence_from_storage);
                    }
                    base @ (Value::Object(_)
                    | Value::HandleObject(_)
                    | Value::String(_)
                    | Value::StringArray(_)) => {
                        return expand_brace_values(base, &[], None)
                            .await?
                            .with_owned_output_storage(rooted_sequence_from_storage);
                    }
                    _ => {
                        return Err(semantic_error(
                            "InvalidExpandAllTarget",
                            "Comma-separated-list expansion requires a cell array, string or object",
                        ));
                    }
                }
            } else {
                match (base, indices.len()) {
                    (Value::Foreign(reference), _) if is_python_container(&reference) => {
                        return python_brace_item(reference, &indices).await;
                    }
                    (Value::Cell(cell), 1..) => {
                        let host = crate::indexing::selectors::gather_cell_selectors(
                            Some(runtime),
                            &indices,
                        )
                        .await?;
                        crate::object::cell::expand_cell_indices(
                            &cell,
                            host.as_ref()
                                .map(|values| values.as_slice())
                                .unwrap_or(&indices),
                        )?
                    }
                    (Value::Composite(handle), _) => {
                        return expand_composite_values(runtime, handle, &indices, false)
                            .await?
                            .with_owned_output_storage(rooted_sequence_from_storage);
                    }
                    (
                        base @ (Value::Object(_)
                        | Value::HandleObject(_)
                        | Value::String(_)
                        | Value::StringArray(_)),
                        _,
                    ) => {
                        return expand_brace_values(base, &indices, None)
                            .await?
                            .with_owned_output_storage(rooted_sequence_from_storage);
                    }
                    _ => {
                        return Err(semantic_error(
                            "InvalidExpandTarget",
                            "Indexed comma-separated-list expansion requires a cell array, string or object",
                        ));
                    }
                }
            }
        }
        MaterializedExpansionSource::ReturnedOutputs(sequence) => {
            return Ok(sequence);
        }
        MaterializedExpansionSource::Member { base, member } => {
            return crate::object::resolve::read_member_sequence_text_with_context(
                Some(runtime),
                base,
                member,
                false,
                None,
            )
            .await;
        }
        MaterializedExpansionSource::DynamicMember { base, member } => {
            let member = crate::call::argument_text::convert(&member, Some(runtime))?;
            return crate::object::resolve::read_member_sequence_text_with_context(
                Some(runtime),
                base,
                member,
                false,
                None,
            )
            .await;
        }
    };
    rooted_sequence_from_values(values)
}

fn rooted_sequence_from_values(values: Vec<Value>) -> Result<RootedValueSequence, RuntimeError> {
    rooted_sequence_from_storage(OutputListStorage::unbounded(values))
}

pub async fn read_string_brace(
    base: Value,
    indices: &[Value],
) -> Result<crate::execution::RootedValue, RuntimeError> {
    expand_brace_values(base, indices, None)
        .await?
        .with_owned_output_storage(rooted_sequence_from_storage)?
        .try_into_single()
}

fn rooted_sequence_from_storage(
    values: OutputListStorage,
) -> Result<RootedValueSequence, RuntimeError> {
    RootedValueSequence::new(
        crate::sequence::ValueSequence::from_output_storage(values)
            .map_err(crate::sequence::sequence_error_to_runtime)?,
    )
    .map_err(|error| error.into_runtime_error())
}

/// The sole executor bridge from legacy builtin multi-output values into the
/// transient sequence carrier. Builtins remain unmigrated for now, but an
/// OutputList can never be accepted as one of another OutputList's outputs.
pub fn adapt_legacy_builtin_result(value: Value) -> Result<ValueSequence, RuntimeError> {
    match value {
        Value::OutputList(values) => ValueSequence::from_output_storage(values)
            .map_err(crate::sequence::sequence_error_to_runtime),
        value => ValueSequence::single(value).map_err(crate::sequence::sequence_error_to_runtime),
    }
}

/// Raw projection for the legacy builtin `Value` shape. Managed outputs may
/// pass through this function only while a rooted source owner remains live and
/// a rooted replacement is registered before that owner retires.
pub(crate) fn project_legacy_builtin_value_abi(sequence: ValueSequence) -> Value {
    sequence.into_legacy_value()
}

/// Project an owning sequence at the legacy scalar ABI boundary and transfer
/// its existing managed roots to the new carrier.
pub(crate) fn project_rooted_legacy_builtin_value_abi(
    sequence: RootedValueSequence,
) -> Result<RootedValue, RuntimeError> {
    Ok(sequence.into_legacy_value_with_roots())
}

async fn expand_composite_values(
    runtime: &RuntimeContext,
    handle: runmat_value::SharedCompositeHandle,
    indices: &[Value],
    expand_all: bool,
) -> Result<RootedValues, RuntimeError> {
    crate::parallel::lease::validate_composite(runtime, &handle)?;
    if !expand_all && indices.len() != 1 {
        return Err(semantic_error(
            "CompositeIndexArity",
            "Composite brace indexing requires one lab index",
        ));
    }

    let lab_count = handle.gang.labs.0;
    let rank_values = (1..=lab_count)
        .map(|rank| Value::Int(IntValue::U32(rank)))
        .collect::<Vec<_>>();
    let rank_cell = CellArray::new(rank_values, 1, lab_count as usize).map_err(|error| {
        semantic_error(
            "ShapeMismatch",
            format!("Composite lab selector construction failed: {error}"),
        )
    })?;
    let selected_ranks = if expand_all {
        crate::object::cell::expand_all_cell_values(&rank_cell)?
    } else {
        let host =
            crate::indexing::selectors::gather_cell_selectors(Some(runtime), indices).await?;
        crate::object::cell::expand_cell_indices(
            &rank_cell,
            host.as_ref()
                .map(|values| values.as_slice())
                .unwrap_or(indices),
        )?
    };

    let distributed = runtime
        .service_ports()
        .require_distributed("Composite comma-separated-list expansion")
        .map_err(|error| semantic_error("RuntimeCapabilityUnavailable", error.to_string()))?;
    let mut values = crate::execution::RootedValuesBuilder::with_capacity(selected_ranks.len());
    for selected_rank in selected_ranks {
        let Value::Int(IntValue::U32(rank)) = selected_rank else {
            return Err(semantic_error(
                "CompositeIndexType",
                "Composite lab selector did not resolve to an exact lab rank",
            ));
        };
        let value = distributed
            .composite_entry(handle.clone(), runmat_types::LabRank(rank))
            .await?
            .ok_or_else(|| {
                semantic_error(
                    "CompositeEntryUnavailable",
                    "the selected lab did not assign this Composite value",
                )
            })?;
        values.push_owned(value);
    }
    values.finish().map_err(|error| error.into_runtime_error())
}

pub async fn expand_brace_values(
    base: Value,
    indices: &[Value],
    pad_to_outputs: Option<usize>,
) -> Result<RootedValues, RuntimeError> {
    let input_roots = roots::ExpansionRoots::new()?;
    input_roots.retain_iter(std::iter::once(&base).chain(indices.iter()));
    let mut values = match base {
        text @ (Value::String(_) | Value::StringArray(_)) => {
            use crate::builtins::strings::core::conversion::string_scalar_to_chars;
            use crate::object::indexing::{plan_for_components, ObjectIndexComponent};
            let selected = if indices.is_empty() {
                text
            } else {
                let shape = crate::indexing::value::shape(&text).expect("string shape");
                let components: Vec<_> = indices
                    .iter()
                    .cloned()
                    .map(ObjectIndexComponent::from_protocol_value)
                    .collect();
                let plan = plan_for_components(&shape, &components, false).await?;
                crate::indexing::value::read_with_plan(text, &plan)?
            };
            let elements = match &selected {
                Value::String(value) => std::slice::from_ref(value),
                Value::StringArray(array) => array.data(),
                _ => {
                    return Err(semantic_error(
                        "InvalidStringSelection",
                        "Expected a string selection",
                    ))
                }
            };
            elements
                .iter()
                .map(|text| Value::CharArray(string_scalar_to_chars(text)))
                .collect()
        }
        Value::Cell(cell) => {
            let values = if indices.is_empty() {
                crate::object::cell::expand_all_cell_values(&cell)?
            } else {
                let context = crate::context::legacy::active();
                let host =
                    crate::indexing::selectors::gather_cell_selectors(context.as_ref(), indices)
                        .await?;
                crate::object::cell::expand_cell_indices(
                    &cell,
                    host.as_ref()
                        .map(|values| values.as_slice())
                        .unwrap_or(indices),
                )?
            };
            if let Some(count) = pad_to_outputs {
                crate::sequence::resolved_output_count(
                    values.len(),
                    runmat_types::SequenceUse::SelectPrefix { count },
                    crate::sequence::SequenceResolutionContext::default(),
                )?;
            }
            values
        }
        base @ (Value::Object(_) | Value::HandleObject(_)) => {
            let path = ObjectSubscriptPath::single(ObjectSubscript::braces(
                ObjectIndexSelector::IndexValues {
                    components: runmat_value::ExactArrayStorage::shared_unbounded(
                        indices.iter().cloned().map(Into::into).collect(),
                    ),
                },
            ));
            let resolution = crate::object::protocol::resolve_brace_protocol(
                &base,
                crate::object::indexing::ObjectIndexOp::Subsref,
            )?;
            let value = crate::object::dispatch::invoke_resolved_object_index_path_method(
                &resolution,
                base,
                path,
                pad_to_outputs.unwrap_or(1),
            )
            .await?;
            return value.with_owned_sequence(|sequence| {
                let mut values = sequence.into_output_storage();
                if let Some(output_count) = pad_to_outputs {
                    if values.len() > output_count {
                        values.truncate(output_count);
                    } else if values.len() < output_count {
                        let owned = values.try_into_owned().map_err(|_| {
                            crate::sequence::sequence_error_to_runtime(
                                runmat_value::ValueSequenceError::SharedOutputStorage,
                            )
                        })?;
                        let mut unbounded = owned.try_into_unbounded_vec().map_err(|_| {
                            crate::sequence::sequence_error_to_runtime(
                                runmat_value::ValueSequenceError::SharedOutputStorage,
                            )
                        })?;
                        unbounded.resize(output_count, Value::Num(0.0));
                        values = OutputListStorage::unbounded(unbounded);
                    }
                }
                RootedValues::from_output_storage(values)
                    .map_err(|error| error.into_runtime_error())
            });
        }
        _ => {
            return Err(semantic_error(
                "CellExpansionOnNonCell",
                "Cell expansion on non-cell",
            ));
        }
    };
    pad_brace_values(&mut values, pad_to_outputs);
    RootedValues::new(values).map_err(|error| error.into_runtime_error())
}

fn pad_brace_values(values: &mut Vec<Value>, pad_to_outputs: Option<usize>) {
    if let Some(output_count) = pad_to_outputs {
        if values.len() > output_count {
            values.truncate(output_count);
        } else {
            values.resize(output_count, Value::Num(0.0));
        }
    }
}

#[cfg(test)]
mod tests {
    use futures::executor::block_on;
    use runmat_value::{CellArray, HandleRef, Value, ValueSequence};

    use super::{
        expand_arguments, MaterializedArgument, MaterializedExpansionSource, OutputListStorage,
        RootedValueSequence,
    };

    fn runtime() -> crate::context::RuntimeContext {
        crate::context::RuntimeContext::new(std::rc::Rc::new(
            crate::execution::RuntimeExecutionService::new(),
        ))
    }

    #[test]
    fn indexed_expansion_still_rejects_zero_selectors_and_noncell_values() {
        let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
        for (base, indices) in [
            (Value::Cell(CellArray::new(vec![], 0, 0).unwrap()), vec![]),
            (Value::Num(1.0), vec![Value::Num(1.0); 3]),
        ] {
            let error = block_on(expand_arguments(
                &runtime(),
                vec![MaterializedArgument::Expansion(
                    MaterializedExpansionSource::CellContents {
                        base,
                        indices: indices.into(),
                        expand_all: false,
                    },
                )],
            ))
            .expect_err("invalid expansion remains rejected");
            assert_eq!(error.identifier(), Some("RunMat:InvalidExpandTarget"));
        }
    }

    #[test]
    fn expansion_preserves_source_and_comma_list_order() {
        let cell = CellArray::new(vec![Value::Num(2.0), Value::Num(3.0)], 1, 2).unwrap();
        let values = block_on(expand_arguments(
            &runtime(),
            vec![
                MaterializedArgument::Single(Value::Num(1.0)),
                MaterializedArgument::Expansion(MaterializedExpansionSource::CellContents {
                    base: Value::Cell(cell),
                    indices: OutputListStorage::empty(),
                    expand_all: true,
                }),
                MaterializedArgument::Single(Value::Num(4.0)),
            ],
        ))
        .expect("expand arguments");
        assert_eq!(
            values,
            vec![
                Value::Num(1.0),
                Value::Num(2.0),
                Value::Num(3.0),
                Value::Num(4.0),
            ]
        );
    }

    #[test]
    fn returned_output_sequence_expands_without_becoming_a_value() {
        let values = block_on(expand_arguments(
            &runtime(),
            vec![MaterializedArgument::Expansion(
                MaterializedExpansionSource::ReturnedOutputs(
                    RootedValueSequence::new(
                        ValueSequence::comma_separated(vec![Value::Num(9.0), Value::Num(2.0)])
                            .unwrap(),
                    )
                    .unwrap(),
                ),
            )],
        ))
        .expect("expand output list");
        assert_eq!(values, vec![Value::Num(9.0), Value::Num(2.0)]);
    }

    #[test]
    fn legacy_builtin_adapter_rejects_nested_output_lists() {
        let error = super::adapt_legacy_builtin_result(Value::output_list(vec![
            Value::output_list(vec![Value::Num(1.0)]),
        ]))
        .unwrap_err();
        assert_eq!(error.identifier(), Some("RunMat:NestedLegacyOutputList"));
    }

    #[test]
    fn legacy_builtin_projector_preserves_an_empty_comma_separated_output_list() {
        let sequence = ValueSequence::comma_separated(Vec::new()).expect("empty output sequence");
        let projected = super::project_legacy_builtin_value_abi(sequence);
        assert!(matches!(projected, Value::OutputList(values) if values.is_empty()));
    }

    #[test]
    fn rooted_legacy_projector_preserves_zero_single_and_multiple_managed_outputs() {
        runmat_gc::gc_test_context(|| {
            for count in 0..=2 {
                let mut initial_roots = Vec::new();
                let mut handles = Vec::new();
                let mut values = Vec::new();
                for index in 0..count {
                    let initial = runmat_gc::gc_allocate_rooted(Value::String(
                        format!("projected output {index}").into(),
                    ))
                    .expect("allocate managed output");
                    let handle = initial.handle();
                    values.push(Value::HandleObject(HandleRef {
                        class_name: "ProjectedOutput".into(),
                        target: handle,
                        valid: true,
                    }));
                    handles.push(handle);
                    initial_roots.push(initial);
                }
                let sequence = if count == 1 {
                    ValueSequence::single(values.remove(0)).expect("single output")
                } else {
                    ValueSequence::comma_separated(values).expect("comma-separated outputs")
                };
                let source =
                    crate::execution::RootedValueSequence::new(sequence).expect("source roots");
                for initial in initial_roots {
                    initial.unroot().expect("transfer source roots");
                }
                let projected = super::project_rooted_legacy_builtin_value_abi(source)
                    .expect("project under the original roots");
                runmat_gc::gc_collect_major().expect("collect with projected owner");
                for handle in &handles {
                    assert!(runmat_gc::gc_clone_value(handle).is_ok());
                }
                match count {
                    1 => assert!(matches!(projected.value(), Value::HandleObject(_))),
                    0 | 2 => assert!(matches!(
                        projected.value(),
                        Value::OutputList(outputs) if outputs.len() == count
                    )),
                    _ => unreachable!(),
                }
                drop(projected);
                runmat_gc::gc_collect_major().expect("collect after projected owner");
                for handle in &handles {
                    assert!(runmat_gc::gc_clone_value(handle).is_err());
                }
            }
        });
    }

    #[test]
    fn invalid_expansion_retains_stable_identifier() {
        let error = block_on(expand_arguments(
            &runtime(),
            vec![MaterializedArgument::Expansion(
                MaterializedExpansionSource::CellContents {
                    base: Value::Num(1.0),
                    indices: OutputListStorage::empty(),
                    expand_all: true,
                },
            )],
        ))
        .expect_err("numeric expansion must fail");
        assert_eq!(error.identifier(), Some("RunMat:InvalidExpandAllTarget"));
    }
}
