//! Inspect MAT inputs under the original invocation's host-allocation policy.

mod targets;
#[cfg(test)]
mod tests;

use std::ops::AsyncFnMut;

use crate::context::{
    host_allocation::{host_allocation_runtime_error, CapturedHostAllocation, HostAllocationError},
    RuntimeContext,
};
use crate::execution::{
    RootedValue, RootedValueAdmissionError, RootedValueChildren, RootedValueLease,
};
use crate::{BuiltinResult, RuntimeError};
use runmat_gc_api::{GcHandle, Tracer};
use runmat_value::{Value, ValueTraceProgress, ValueTraceVisit, ValueTraceWorkspace};
use targets::Targets;

const SCAN_QUANTUM: usize = 256;

/// Calling with no Runtime is the existing ordinary codec entry point. The
/// selected invocation and its allocation/cancellation fence stay fixed
/// across this check and any yielded chunks.
pub(crate) struct MatDeferredPreflight {
    runtime: Option<RuntimeContext>,
    captured: Option<CapturedHostAllocation>,
}

impl MatDeferredPreflight {
    pub(crate) fn capture(runtime: Option<&RuntimeContext>) -> BuiltinResult<Self> {
        let runtime = runtime.cloned().or_else(crate::context::legacy::active);
        let captured = runtime
            .as_ref()
            .map(CapturedHostAllocation::capture)
            .transpose()
            .map_err(|source| allocation_error(runtime.as_ref(), source))?;
        Ok(Self { runtime, captured })
    }

    pub(crate) fn check_current(&self) -> BuiltinResult<()> {
        if let Some((runtime, capture)) = self.runtime.as_ref().zip(self.captured.as_ref()) {
            capture
                .check(runtime)
                .map_err(|source| allocation_error(Some(runtime), source))?;
        } else if crate::context::legacy::active().is_some() {
            // A context-free embedding request cannot acquire the policy of
            // a later invocation merely because it polls there.
            return Err(allocation_error(None, HostAllocationError::StaleAuthority));
        }
        Ok(())
    }

    pub(crate) fn runtime(&self) -> Option<&RuntimeContext> {
        self.runtime.as_ref()
    }

    pub(super) fn captured_host_allocation(&self) -> Option<&CapturedHostAllocation> {
        self.captured.as_ref()
    }

    pub(crate) fn root_group(&self) -> BuiltinResult<RootedValueChildren<'_>> {
        self.check_current()?;
        let roots = match self.runtime() {
            Some(runtime) => RootedValueChildren::in_context(runtime)
                .map_err(|source| allocation_error(Some(runtime), source))?,
            None => RootedValueChildren::new(),
        };
        self.check_current()?;
        Ok(roots)
    }

    pub(crate) fn keep_lease(
        &self,
        roots: &mut RootedValueChildren<'_>,
        lease: RootedValueLease,
    ) -> BuiltinResult<()> {
        self.check_current()?;
        roots
            .try_retain_handles(lease.shared_handles())
            .map_err(|source| allocation_error(self.runtime(), source))?;
        self.check_current()
    }

    pub(crate) fn retain_batch<'a>(
        &self,
        values: impl Iterator<Item = &'a Value> + Clone,
    ) -> BuiltinResult<RootedValueLease> {
        self.check_current()?;
        match self.runtime.as_ref().zip(self.captured.as_ref()) {
            Some((runtime, captured)) => RootedValueLease::for_values_iterator_captured(
                values, runtime, captured,
            )
            .map_err(|source| match source {
                RootedValueAdmissionError::Host(source) => allocation_error(Some(runtime), source),
                RootedValueAdmissionError::Gc(source) => {
                    crate::runtime_error::semantic_error_with_source(
                        "RunMat:tall:PersistenceInspection",
                        "could not retain MAT input roots",
                        source,
                    )
                }
            }),
            None => {
                RootedValueLease::for_values(values).map_err(|source| source.into_runtime_error())
            }
        }
    }

    /// A callback may supply identities that did not belong to the input.
    /// Admit them under the original invocation before examining its output.
    pub(crate) fn admit_callback_value(&self, output: RootedValue) -> BuiltinResult<RootedValue> {
        output.with_owned(|value| self.admit_new_value(value))
    }

    pub(super) fn admit_new_value(&self, value: Value) -> BuiltinResult<RootedValue> {
        let roots = self.retain_batch(std::iter::once(&value))?;
        Ok(RootedValue::from_source_lease(value, &roots))
    }

    pub(crate) async fn inspect_with(
        &self,
        value: &Value,
        mut cooperate: impl AsyncFnMut(usize) -> BuiltinResult<()>,
    ) -> BuiltinResult<()> {
        cooperate(0).await?;
        self.check_current()?;
        let owner = self
            .captured
            .as_ref()
            .and_then(CapturedHostAllocation::control_owner);
        let mut targets = Targets::new(owner.as_ref())
            .map_err(|source| allocation_error(self.runtime.as_ref(), source))?;
        self.inspect_one(value, &mut targets, &mut cooperate)
            .await?;
        while let Some(handle) = targets.next() {
            // Do not hold a GC borrow over a cooperation point. An authentic
            // object target has a shared immutable backing; clone its header.
            let value = runmat_gc::gc_with_value(&handle, |target| match target {
                Value::Object(object) => Some(Value::Object(object.clone())),
                _ => None,
            })
            .map_err(|source| {
                crate::runtime_error::semantic_error_with_source(
                    "RunMat:tall:PersistenceInspection",
                    "could not inspect a handle for MAT serialization",
                    source,
                )
            })?;
            if let Some(value) = value {
                self.inspect_one(&value, &mut targets, &mut cooperate)
                    .await?;
            }
        }
        self.check_current()
    }

    pub(crate) async fn inspect(&self, value: &Value) -> BuiltinResult<()> {
        let mut budget = self.runtime.as_ref().map(RuntimeContext::cpu_cooperation);
        self.inspect_with(value, async |work| {
            if let Some(budget) = &mut budget {
                budget.checkpoint(work as u64).await.map_err(|source| {
                    source.into_runtime_error_in_context(self.runtime.as_ref())
                })?;
            }
            Ok(())
        })
        .await
    }

    async fn inspect_one(
        &self,
        source: &Value,
        targets: &mut Targets,
        cooperate: &mut impl AsyncFnMut(usize) -> BuiltinResult<()>,
    ) -> BuiltinResult<()> {
        let scratch = self
            .captured
            .as_ref()
            .and_then(CapturedHostAllocation::trace_scratch);
        let mut workspace = match &scratch {
            Some(permit) => ValueTraceWorkspace::admitted(permit),
            None => ValueTraceWorkspace::unbounded(),
        }
        .value_nodes_only();
        workspace.start(source);
        loop {
            // The bounded cursor can see at most one handle per step. Its
            // fixed-size batch keeps allocator growth and rehash work outside
            // the synchronous Value visitor.
            let mut handles = [None; SCAN_QUANTUM];
            let mut len = 0;
            let mut unavailable_object = None;
            let progress = workspace
                .try_trace_chunk(SCAN_QUANTUM, &mut IgnoreOtherRoots, |value| match value {
                    Value::Object(object) if object.loaded_build_plan_lease().is_some() => {
                        unavailable_object =
                            Some("a loaded Plan retains nonportable BuildFile authority");
                        ValueTraceVisit::Match
                    }
                    Value::Object(object)
                        if runmat_types::standard::is_runner_issued_build_result(
                            object.class_name(),
                        ) =>
                    {
                        unavailable_object =
                            Some("runner-issued build results require a typed MAT codec");
                        ValueTraceVisit::Match
                    }
                    Value::ObjectArray(array)
                        if runmat_types::standard::is_runner_issued_build_result(
                            array.class_name(),
                        ) =>
                    {
                        unavailable_object =
                            Some("runner-issued build results require a typed MAT codec");
                        ValueTraceVisit::Match
                    }
                    Value::Object(object) if object.deferred_tall().is_some() => {
                        ValueTraceVisit::Match
                    }
                    Value::HandleObject(handle) => {
                        handles[len] = Some(handle.target);
                        len += 1;
                        ValueTraceVisit::SkipChildren
                    }
                    Value::Closure(_) | Value::Listener(_) => ValueTraceVisit::SkipChildren,
                    _ => ValueTraceVisit::Descend,
                })
                .map_err(|source| {
                    allocation_error(
                        self.runtime.as_ref(),
                        scratch
                            .as_ref()
                            .map_or(HostAllocationError::Numeric(source), |permit| {
                                permit.source_failure(source)
                            }),
                    )
                })?;
            let work = match progress {
                ValueTraceProgress::Pending(work)
                | ValueTraceProgress::Complete(work)
                | ValueTraceProgress::Matched(work) => work,
            };
            cooperate(work).await?;
            self.check_current()?;
            if matches!(progress, ValueTraceProgress::Matched(_)) {
                if let Some(message) = unavailable_object {
                    return Err(super::serialization_error(
                        "saveobj",
                        &super::SERIALIZATION_ERROR_ARGUMENT,
                        message,
                    ));
                }
                return Err(refuse());
            }
            for handle in handles.into_iter().take(len).flatten() {
                targets
                    .insert(
                        handle,
                        async |work| {
                            cooperate(work).await?;
                            self.check_current()
                        },
                        |source| allocation_error(self.runtime.as_ref(), source),
                    )
                    .await?;
            }
            if matches!(progress, ValueTraceProgress::Complete(_)) {
                return Ok(());
            }
        }
    }
}

// MAT does not serialize closure environments, metadata handles, or listener
// internals. Follow actual HandleObject children, not the other GC edges.
struct IgnoreOtherRoots;

impl Tracer for IgnoreOtherRoots {
    fn mark(&mut self, _: GcHandle) {}
}

pub(super) fn refuse() -> RuntimeError {
    crate::runtime_error::semantic_error(
        "RunMat:tall:PersistenceUnsupported",
        "gather a tall value before saving it to a MAT file",
    )
}

fn allocation_error(runtime: Option<&RuntimeContext>, source: HostAllocationError) -> RuntimeError {
    host_allocation_runtime_error(
        runtime,
        "RunMat:tall:PersistenceInspection",
        "could not inspect source data for MAT serialization",
        source,
    )
}
