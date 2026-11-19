//! Documented relation fields derived from the selected frozen row indices.
use super::*;
use crate::{
    context::host_allocation::CapturedHostAllocation, execution::RootedValue, BuiltinResult,
};
use runmat_value::Value;

/// Recorded relations only. A missing field does not assert that no relation
/// exists, and these fields do not qualify a complete MATLAB FunctionTable.
pub struct ProfilerObservedFunctionRelations {
    children: Option<RootedValue>,
    parents: Option<RootedValue>,
    /// Number of distinct observed child rows, even if timing is unavailable.
    pub observed_children: usize,
    /// Number of distinct observed parent rows.
    pub observed_parents: usize,
    pub complete_call_coverage: bool,
    pub collection_fault: Option<ProfilerFault>,
}

impl ProfilerObservedFunctionRelations {
    pub fn children(&self) -> Option<&RootedValue> {
        self.children.as_ref()
    }

    pub fn parents(&self) -> Option<&RootedValue> {
        self.parents.as_ref()
    }
}

impl ProfilerInfoProjection {
    /// Select the same row index as the known FunctionTable (zero-based Rust).
    pub async fn project_observed_function_relations(
        &self,
        runtime: &RuntimeContext,
        index: usize,
    ) -> BuiltinResult<ProfilerObservedFunctionRelations> {
        self.snapshot()
            .project_observed_function_relations(runtime, index)
            .await
    }
}

impl ProfilerSnapshot {
    pub async fn project_observed_function_relations(
        &self,
        runtime: &RuntimeContext,
        index: usize,
    ) -> BuiltinResult<ProfilerObservedFunctionRelations> {
        if self.context != runtime.local_identity() {
            return Err(crate::execution::ExecutionServiceError::ForeignScope
                .into_runtime_error_in_context(Some(runtime)));
        }
        let Some(function) = self.functions().get(index) else {
            return Err(language::invalid(
                "function row exceeds the retained snapshot",
            ));
        };
        let captured = CapturedHostAllocation::capture(runtime)
            .map_err(|cause| language::allocation(runtime, cause))?;
        let owner = captured.control_owner();
        let mut cooperation = runtime.cpu_cooperation();
        let mut parents = 0;
        let mut children = 0;
        let mut children_timed = !function.observed_recursion;
        for edge in self.edges() {
            checkpoint(runtime, &captured, &mut cooperation).await?;
            parents += usize::from(edge.child == index);
            if edge.parent == index {
                children += 1;
                // A stopped/abandoned call has no normal exit interval. A
                // recursive child's retained inclusive times may overlap.
                children_timed &= edge.completed == edge.calls
                    && self
                        .functions()
                        .get(edge.child)
                        .is_some_and(|child| !child.observed_recursion);
            }
        }

        let mut parent_rows = HostControlVec::with_capacity(parents, owner.as_ref())
            .map_err(|cause| language::allocation(runtime, cause))?;
        let mut child_rows = HostControlVec::with_capacity(
            if children_timed { children } else { 0 },
            owner.as_ref(),
        )
        .map_err(|cause| language::allocation(runtime, cause))?;
        if parents != 0 || (children_timed && children != 0) {
            for edge in self.edges() {
                checkpoint(runtime, &captured, &mut cooperation).await?;
                if edge.child == index {
                    parent_rows
                        .try_push(relation_row(self, edge.parent, edge.calls, None)?)
                        .map_err(|_| {
                            language::invalid("parent relation backing exceeded its admission")
                        })?;
                }
                if edge.parent == index && children_timed {
                    child_rows
                        .try_push(relation_row(
                            self,
                            edge.child,
                            edge.calls,
                            Some(edge.elapsed),
                        )?)
                        .map_err(|_| {
                            language::invalid("child relation backing exceeded its admission")
                        })?;
                }
            }
        }
        let parents_output = project_rows(runtime, &captured, &parent_rows, false)?;
        let children_output = project_rows(runtime, &captured, &child_rows, true)?;
        captured
            .check(runtime)
            .map_err(|cause| language::allocation(runtime, cause))?;
        Ok(ProfilerObservedFunctionRelations {
            parents: parents_output,
            children: children_output,
            observed_parents: parents,
            observed_children: children,
            complete_call_coverage: self.complete_call_coverage(),
            collection_fault: self.status.fault,
        })
    }
}

async fn checkpoint(
    runtime: &RuntimeContext,
    captured: &CapturedHostAllocation,
    cooperation: &mut crate::execution::CpuCooperationBudget,
) -> BuiltinResult<()> {
    let turn = cooperation.checkpoint(1).await;
    captured
        .check(runtime)
        .map_err(|cause| language::allocation(runtime, cause))?;
    turn.map_err(|cause| cause.into_runtime_error_in_context(Some(runtime)))
}

struct RelationRow {
    index: Value,
    calls: Value,
    elapsed: Option<Value>,
}

fn relation_row(
    snapshot: &ProfilerSnapshot,
    index: usize,
    calls: usize,
    elapsed: Option<Duration>,
) -> BuiltinResult<RelationRow> {
    let one_based = index
        .checked_add(1)
        .filter(|&one_based| {
            index < snapshot.functions().len() && (one_based as u128) <= (1u128 << 53)
        })
        .ok_or_else(|| language::invalid("relation has no exact FunctionTable index"))?;
    if calls == 0 || (calls as u128) > (1u128 << 53) {
        return Err(language::invalid("relation has no exact positive NumCalls"));
    }
    Ok(RelationRow {
        index: Value::Num(one_based as f64),
        calls: Value::Num(calls as f64),
        elapsed: elapsed.map(|duration| Value::Num(duration.as_secs_f64())),
    })
}

fn project_rows(
    runtime: &RuntimeContext,
    captured: &CapturedHostAllocation,
    rows: &[RelationRow],
    timed: bool,
) -> BuiltinResult<Option<RootedValue>> {
    if rows.is_empty() {
        return Ok(None);
    }
    let fields: &[&str] = if timed {
        &["Index", "NumCalls", "TotalTime"]
    } else {
        &["Index", "NumCalls"]
    };
    // Internal nonempty column geometry. The MATLAB oracle still needs to
    // establish orientation for multiple relations and arrays with no rows.
    crate::execution::structure::construct_generated_structure_captured(
        runtime,
        captured,
        fields.iter().copied(),
        &[rows.len(), 1],
        |name, index| {
            let row = &rows[index];
            match name {
                "Index" => Some(&row.index),
                "NumCalls" => Some(&row.calls),
                "TotalTime" => row.elapsed.as_ref(),
                _ => None,
            }
            .ok_or_else(|| language::invalid("relation field differs from its observed values"))
        },
    )
    .map(Some)
}
