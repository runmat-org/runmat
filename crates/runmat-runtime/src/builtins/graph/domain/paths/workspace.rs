use super::super::{internal_error, BuiltinResult, RuntimeError};
use crate::context::{
    host_allocation::{
        host_allocation_runtime_error, HostAllocationError, HostControlAllocationOwner,
        HostControlVec,
    },
    RuntimeContext,
};
use runmat_value::{exact_capacity_vec, ExactHostAllocationClaim};
use std::{alloc::Layout, collections::BinaryHeap};

/// The exact scratch owner for one graph query. Every physical backing stays
/// charged until the graph algorithm and its result projection finish using it.
#[derive(Clone)]
pub(in crate::builtins::graph::domain) struct PathWorkspace<'a> {
    pub(in crate::builtins::graph::domain) name: &'static str,
    runtime: Option<&'a RuntimeContext>,
    owner: Option<HostControlAllocationOwner>,
}

impl<'a> PathWorkspace<'a> {
    pub(in crate::builtins::graph::domain) fn capture(
        runtime: Option<&'a RuntimeContext>,
        name: &'static str,
    ) -> BuiltinResult<Self> {
        let owner = runtime
            .map(HostControlAllocationOwner::capture)
            .transpose()
            .map_err(|error| allocation(runtime, name, error))?
            .flatten();
        let workspace = Self {
            name,
            runtime,
            owner,
        };
        workspace.check()?;
        Ok(workspace)
    }

    pub(in crate::builtins::graph::domain) fn check(&self) -> BuiltinResult<()> {
        if let (Some(runtime), Some(owner)) = (self.runtime, &self.owner) {
            owner
                .checkpoint(runtime)
                .map_err(|error| self.allocation(error))?;
        } else if self
            .runtime
            .is_some_and(|runtime| runtime.cancellation().is_cancelled())
        {
            return Err(crate::execution::ExecutionServiceError::Cancelled
                .into_runtime_error_in_context(self.runtime));
        }
        Ok(())
    }

    pub(in crate::builtins::graph::domain) fn check_at(&self, index: usize) -> BuiltinResult<()> {
        if index.is_multiple_of(1024) {
            self.check()?;
        }
        Ok(())
    }

    pub(in crate::builtins::graph::domain) fn add(
        &self,
        a: usize,
        b: usize,
    ) -> BuiltinResult<usize> {
        a.checked_add(b)
            .ok_or_else(|| self.allocation(HostAllocationError::Overflow))
    }

    pub(in crate::builtins::graph::domain) fn vec<T>(
        &self,
        len: usize,
    ) -> BuiltinResult<HostControlVec<T>> {
        self.check()?;
        HostControlVec::with_capacity(len, self.owner.as_ref())
            .map_err(|error| self.allocation(error))
    }

    pub(in crate::builtins::graph::domain) fn filled<T: Copy>(
        &self,
        len: usize,
        value: T,
    ) -> BuiltinResult<HostControlVec<T>> {
        let mut data = self.vec(len)?;
        for index in 0..len {
            self.check_at(index)?;
            self.push(&mut data, value)?;
        }
        Ok(data)
    }

    pub(in crate::builtins::graph::domain) fn push<T>(
        &self,
        data: &mut HostControlVec<T>,
        value: T,
    ) -> BuiltinResult<()> {
        data.try_push(value)
            .map_err(|_| internal_error(self.name, "graph scratch exceeds the admitted capacity"))
    }

    pub(in crate::builtins::graph::domain) fn allocation(
        &self,
        cause: HostAllocationError,
    ) -> RuntimeError {
        allocation(self.runtime, self.name, cause)
    }
}

fn allocation(
    runtime: Option<&RuntimeContext>,
    name: &'static str,
    cause: HostAllocationError,
) -> RuntimeError {
    host_allocation_runtime_error(
        runtime,
        "RunMat:graph:PathWorkspace",
        format!("{name}: graph path allocation failed"),
        cause,
    )
}

/// Grow the standard binary heap with exact capacity. Both old and new
/// allocations are charged while the entries move to the new backing.
pub(super) struct PathHeap<T> {
    entries: BinaryHeap<T>,
    _claim: Option<ExactHostAllocationClaim>,
}

impl<T: Ord> PathHeap<T> {
    pub(super) fn new() -> Self {
        Self {
            entries: BinaryHeap::new(),
            _claim: None,
        }
    }

    pub(super) fn pop(&mut self) -> Option<T> {
        self.entries.pop()
    }

    pub(super) fn push(
        &mut self,
        workspace: &PathWorkspace<'_>,
        max: usize,
        value: T,
    ) -> BuiltinResult<()> {
        if self.entries.len() == self.entries.capacity() {
            workspace.check()?;
            let old = self.entries.capacity();
            let capacity = old.saturating_mul(2).max(1).min(max);
            if capacity <= old {
                return Err(internal_error(
                    workspace.name,
                    "graph frontier exceeds the edge count",
                ));
            }
            let bytes = Layout::array::<T>(capacity)
                .map_err(|_| workspace.allocation(HostAllocationError::Overflow))?
                .size();
            let claim = workspace
                .owner
                .as_ref()
                .map(|owner| owner.claim(bytes))
                .transpose()
                .map_err(|error| workspace.allocation(error))?;
            let backing = exact_capacity_vec(capacity)
                .map_err(|error| workspace.allocation(HostAllocationError::Numeric(error)))?;
            let mut replacement = Self {
                entries: BinaryHeap::from(backing),
                _claim: claim,
            };
            for entry in self.entries.drain() {
                replacement.entries.push(entry);
            }
            *self = replacement;
        }
        self.entries.push(value);
        Ok(())
    }
}
