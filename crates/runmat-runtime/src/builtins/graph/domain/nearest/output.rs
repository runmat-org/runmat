//! Construct only the requested graph query outputs, under the selected owner.
use super::{graph_error, internal_error, BuiltinResult, PathWorkspace, Value, NAME};
use crate::builtins::graph::domain::admission::count_as_double;
use crate::builtins::graph::domain::paths::input::{GraphName, GraphPathInputs};
use crate::context::{
    host_allocation::{
        HostAllocationError, HostAllocationPlan, HostAllocationPolicy, HostAllocationReceipt,
    },
    RuntimeContext,
};
use crate::execution::RootedValueSequence;
use runmat_value::{
    CellArray, CharArray, ExactArrayInitializationError, ExactArrayStorage,
    ExactHostAllocationPermit, NumericDType, NumericScalar, OutputListStorage, SharedShape, Tensor,
    Utf16CodeUnit, ValueSequence,
};

type Neighbor = (usize, f64);

pub(super) fn project(
    runtime: Option<&RuntimeContext>,
    workspace: &PathWorkspace<'_>,
    graph: &GraphPathInputs<'_>,
    nodes: &[Neighbor],
    named: bool,
    pair: bool,
) -> BuiltinResult<RootedValueSequence> {
    workspace.check()?;
    let policy =
        HostAllocationReceipt::policy(runtime).map_err(|cause| workspace.allocation(cause))?;
    let result = if policy == HostAllocationPolicy::Managed {
        let runtime = runtime
            .ok_or_else(|| workspace.allocation(HostAllocationError::MissingManagedOwner))?;
        let count = nodes.len();
        let columns = u64::from(!named) + u64::from(pair);
        let mut bytes = if count == 1 || columns == 0 {
            0
        } else {
            HostAllocationPlan::retained_tensor_bytes(NumericDType::F64, &[count, 1])
                .map_err(|cause| workspace.allocation(cause))?
                .checked_mul(columns)
                .ok_or_else(|| workspace.allocation(HostAllocationError::Overflow))?
        };
        if named {
            quote(
                &mut bytes,
                OutputListStorage::requested_bytes(count)
                    .map_err(|cause| workspace.allocation(cause.into()))?,
                usize::from(count != 0),
                workspace,
            )?;
            let shape_bytes = SharedShape::requested_bytes_for_rank(2)
                .map_err(|cause| workspace.allocation(cause.into()))?;
            quote(&mut bytes, shape_bytes, 1, workspace)?;
            for (index, &(node, _)) in nodes.iter().enumerate() {
                workspace.check_at(index)?;
                let len = unit_len(label(graph, node)?);
                let char_bytes = ExactArrayStorage::<Utf16CodeUnit>::requested_bytes(len)
                    .map_err(|cause| workspace.allocation(cause.into()))?;
                quote(&mut bytes, char_bytes, usize::from(len != 0), workspace)?;
                quote(&mut bytes, shape_bytes, 1, workspace)?;
            }
        }
        if pair {
            quote(
                &mut bytes,
                OutputListStorage::requested_bytes(2)
                    .map_err(|cause| workspace.allocation(cause.into()))?,
                1,
                workspace,
            )?;
        }
        let receipt = HostAllocationReceipt::admit(
            Some(runtime),
            HostAllocationPlan::new(0, bytes).map_err(|cause| workspace.allocation(cause))?,
        )
        .map_err(|cause| workspace.allocation(cause))?
        .ok_or_else(|| workspace.allocation(HostAllocationError::MissingManagedOwner))?;
        let permit = receipt
            .output_permit(runtime)
            .map_err(|cause| workspace.allocation(cause))?;
        let first = if named {
            named_output(workspace, graph, nodes, Some(&permit))?
        } else {
            numeric_output(workspace, nodes, false, Some((runtime, &receipt)))?
        };
        let result = if pair {
            let second = numeric_output(workspace, nodes, true, Some((runtime, &receipt)))?;
            let mut values = OutputListStorage::try_begin(2, &permit)
                .map_err(|cause| workspace.allocation(cause.into()))?;
            values
                .try_push(first)
                .map_err(|_| internal_error(NAME, "result list capacity changed"))?;
            values
                .try_push(second)
                .map_err(|_| internal_error(NAME, "result list capacity changed"))?;
            let values = values
                .try_finish()
                .map_err(|_| internal_error(NAME, "incomplete nearest results"))?;
            ValueSequence::from_output_storage(values)
        } else {
            ValueSequence::single(first)
        };
        receipt
            .checkpoint(runtime)
            .map_err(|cause| workspace.allocation(cause))?;
        result
    } else {
        let first = if named {
            named_output(workspace, graph, nodes, None)?
        } else {
            numeric_output(workspace, nodes, false, None)?
        };
        if pair {
            ValueSequence::comma_separated(vec![
                first,
                numeric_output(workspace, nodes, true, None)?,
            ])
        } else {
            ValueSequence::single(first)
        }
    }
    .map_err(crate::sequence::sequence_error_to_runtime)?;
    workspace.check()?;
    let result = match runtime {
        Some(runtime) => RootedValueSequence::in_context(result, runtime),
        None => RootedValueSequence::new(result).map_err(|err| err.into_runtime_error()),
    }?;
    workspace.check()?;
    Ok(result)
}

fn quote(
    bytes: &mut u64,
    physical: usize,
    claims: usize,
    workspace: &PathWorkspace<'_>,
) -> BuiltinResult<()> {
    let physical =
        u64::try_from(physical).map_err(|_| workspace.allocation(HostAllocationError::Overflow))?;
    let retained = HostAllocationPlan::retained_exact_output_bytes(physical, claims)
        .map_err(|cause| workspace.allocation(cause))?;
    *bytes = bytes
        .checked_add(retained)
        .ok_or_else(|| workspace.allocation(HostAllocationError::Overflow))?;
    Ok(())
}

fn label<'a>(graph: &GraphPathInputs<'a>, node: usize) -> BuiltinResult<GraphName<'a>> {
    graph
        .name(node)
        .ok_or_else(|| graph_error(NAME, "nearest: graph has no name for a returned node"))
}

fn unit_len(name: GraphName<'_>) -> usize {
    match name {
        GraphName::Utf8(text) => text.encode_utf16().count(),
        GraphName::Utf16(units) => units.len(),
    }
}

fn named_output(
    workspace: &PathWorkspace<'_>,
    graph: &GraphPathInputs<'_>,
    nodes: &[Neighbor],
    permit: Option<&dyn ExactHostAllocationPermit>,
) -> BuiltinResult<Value> {
    let count = nodes.len();
    if let Some(permit) = permit {
        let shape = SharedShape::new_admitted_from_slice(&[count, 1], permit)
            .map_err(|cause| workspace.allocation(cause.into()))?;
        let names = OutputListStorage::try_initialize(count, permit, |index| {
            workspace.check_at(index)?;
            let name = label(graph, nodes[index].0)?;
            let len = unit_len(name);
            let shape = SharedShape::new_admitted_from_slice(&[1, len], permit)
                .map_err(|cause| workspace.allocation(cause.into()))?;
            let mut data = ExactArrayStorage::try_begin(len, permit)
                .map_err(|cause| workspace.allocation(cause.into()))?;
            let mut append = |unit| {
                data.try_push(unit).map_err(|_| {
                    internal_error(NAME, "character output exceeds its admitted length")
                })
            };
            match name {
                GraphName::Utf8(text) => {
                    for unit in text.encode_utf16() {
                        append(Utf16CodeUnit::from_raw(unit))?;
                    }
                }
                GraphName::Utf16(units) => {
                    for &unit in units {
                        append(unit)?;
                    }
                }
            }
            let data = data
                .try_finish()
                .map_err(|_| internal_error(NAME, "incomplete character output"))?;
            CharArray::from_admitted(data, shape)
                .map(Value::CharArray)
                .map_err(|err| internal_error(NAME, err))
        })
        .map_err(|cause| match cause {
            ExactArrayInitializationError::Allocation(cause) => workspace.allocation(cause.into()),
            ExactArrayInitializationError::Element(cause) => cause,
        })?;
        return CellArray::from_admitted(names, shape)
            .map(Value::Cell)
            .map_err(|err| internal_error(NAME, err));
    }
    let mut values = runmat_value::exact_capacity_vec(count)
        .map_err(|cause| workspace.allocation(cause.into()))?;
    for (index, &(node, _)) in nodes.iter().enumerate() {
        workspace.check_at(index)?;
        let name = label(graph, node)?;
        let value = match name {
            GraphName::Utf8(text) => CharArray::new_row(text),
            GraphName::Utf16(units) => CharArray::from_code_units(units.to_vec(), 1, units.len())
                .map_err(|err| internal_error(NAME, err))?,
        };
        values.push(Value::CharArray(value));
    }
    CellArray::new(values, count, 1)
        .map(Value::Cell)
        .map_err(|err| internal_error(NAME, err))
}

fn numeric_output(
    workspace: &PathWorkspace<'_>,
    nodes: &[Neighbor],
    distances: bool,
    managed: Option<(&RuntimeContext, &HostAllocationReceipt)>,
) -> BuiltinResult<Value> {
    let project = |(node, distance): Neighbor| {
        if distances {
            Ok(distance)
        } else {
            count_as_double(node + 1, NAME)
        }
    };
    if let &[single] = nodes {
        return project(single).map(Value::Num);
    }
    let shape = [nodes.len(), 1];
    let mut values = if let Some((runtime, receipt)) = managed {
        let mut array = receipt
            .exact_output_tensor(runtime, NumericDType::F64, &shape)
            .map_err(|cause| workspace.allocation(cause))?;
        for (index, &node) in nodes.iter().enumerate() {
            workspace.check_at(index)?;
            array
                .set_value(index, NumericScalar::F64(project(node)?))
                .map_err(|err| internal_error(NAME, err))?;
        }
        return array
            .into_tensor()
            .map(Value::Tensor)
            .map_err(|cause| workspace.allocation(cause.into()));
    } else {
        runmat_value::exact_capacity_vec(nodes.len())
            .map_err(|cause| workspace.allocation(cause.into()))?
    };
    for (index, &node) in nodes.iter().enumerate() {
        workspace.check_at(index)?;
        values.push(project(node)?);
    }
    Tensor::new(values, shape.to_vec())
        .map(Value::Tensor)
        .map_err(|err| internal_error(NAME, err))
}
