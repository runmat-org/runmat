//! Publication of a prepared successor to one exact managed handle.

use crate::context::RuntimeContext;
use crate::execution::{ExecutionServiceError, RootedValue};
use crate::{RuntimeError, Value, HANDLE_VALID_FLAG_PROPERTY};
use runmat_execution::cancellation::CancellationToken;
use runmat_value::{HandleRef, ObjectInstance};
use std::rc::Rc;

#[derive(Debug)]
pub(crate) enum HandleMutationError {
    Invalid,
    Changed,
    Gc(runmat_gc::GcError),
    Runtime(RuntimeError),
}

/// Pins the allocation and its exact original Object generation. The
/// original fields remain rooted even if another invocation replaces the
/// selected handle while this mutation prepares its private successor.
pub(crate) struct SelectedHandleMutation<'a> {
    runtime: Option<&'a RuntimeContext>,
    generation: Option<CancellationToken>,
    handle: &'a HandleRef,
    _receiver: RootedValue,
    original: RootedValue,
}

impl<'a> SelectedHandleMutation<'a> {
    pub(crate) fn capture(
        runtime: Option<&'a RuntimeContext>,
        handle: &'a HandleRef,
    ) -> Result<Self, HandleMutationError> {
        if !crate::is_handle_valid(handle) {
            return Err(HandleMutationError::Invalid);
        }
        let generation = runtime.map(RuntimeContext::cancellation);
        let receiver =
            RootedValue::in_optional_context(Value::HandleObject(handle.clone()), runtime)
                .map_err(HandleMutationError::Runtime)?;
        let before = runmat_gc::gc_with_value(&handle.target, |target| {
            live_target(handle, target).cloned()
        })
        .map_err(HandleMutationError::Gc)?
        .ok_or(HandleMutationError::Invalid)?;
        let original = RootedValue::in_optional_context(Value::Object(before), runtime)
            .map_err(HandleMutationError::Runtime)?;
        Ok(Self {
            runtime,
            generation,
            handle,
            _receiver: receiver,
            original,
        })
    }

    pub(crate) fn original(&self) -> &ObjectInstance {
        let Value::Object(object) = self.original.value() else {
            unreachable!("captured object generation")
        };
        object
    }

    /// Check a read-only consumer of the same rooted generation. Release the
    /// value guard before the caller performs any console or host effect.
    #[cfg(test)]
    pub(crate) fn check_current(&self) -> Result<(), HandleMutationError> {
        self.check_invocation()?;
        let target =
            runmat_gc::gc_read_value(&self.handle.target).map_err(HandleMutationError::Gc)?;
        if target.is_retired() {
            return Err(HandleMutationError::Invalid);
        }
        let current = live_target(self.handle, &target).ok_or(HandleMutationError::Invalid)?;
        if !current.shares_generation_with(self.original()) {
            return Err(HandleMutationError::Changed);
        }
        Ok(())
    }

    fn check_invocation(&self) -> Result<(), HandleMutationError> {
        if let Some((runtime, generation)) = self.runtime.zip(self.generation.as_ref()) {
            if generation.is_cancelled() {
                return Err(HandleMutationError::Runtime(
                    ExecutionServiceError::Cancelled.into_runtime_error_in_context(Some(runtime)),
                ));
            }
            if !generation.same_generation(&runtime.cancellation()) {
                return Err(HandleMutationError::Changed);
            }
        }
        Ok(())
    }

    pub(crate) fn publish_object(
        self,
        successor: ObjectInstance,
        admit: impl FnOnce(&ObjectInstance) -> Result<(), RuntimeError>,
    ) -> Result<(), HandleMutationError> {
        let successor = RootedValue::in_optional_context(Value::Object(successor), self.runtime)
            .map_err(HandleMutationError::Runtime)?;
        self.publish(successor, admit)
    }

    /// The domain's metadata admission runs synchronously under the GC guard.
    /// It cannot call user code or acquire/drop GC roots. A future commit
    /// observer must inspect these same before/after objects before releasing
    /// the guard, then wake after releasing it.
    pub(crate) fn publish(
        self,
        successor: RootedValue,
        admit: impl FnOnce(&ObjectInstance) -> Result<(), RuntimeError>,
    ) -> Result<(), HandleMutationError> {
        self.check_invocation()?;
        let before = self.original();
        let after = live_target(self.handle, successor.value())
            .filter(|object| same_object_kind(before, object))
            .ok_or(HandleMutationError::Invalid)?;
        let mut target =
            runmat_gc::gc_write_value(&self.handle.target).map_err(HandleMutationError::Gc)?;
        if target.is_retired() {
            return Err(HandleMutationError::Invalid);
        }
        let current = live_target(self.handle, &target).ok_or(HandleMutationError::Invalid)?;
        if !current.shares_generation_with(before) {
            return Err(HandleMutationError::Changed);
        }
        admit(current).map_err(HandleMutationError::Runtime)?;

        let retired = std::mem::replace(&mut *target, Value::Object(after.clone()));
        // The managed write guard records the successor's write barrier before
        // releasing the borrow. Resource retirement stays outside that guard.
        drop(target);
        drop(retired);
        Ok(())
    }
}

fn live_target<'a>(handle: &HandleRef, value: &'a Value) -> Option<&'a ObjectInstance> {
    match value {
        Value::Object(object)
            if handle.valid
                && object.class_name() == handle.class_name.as_identity()
                && crate::object_handle_flag_valid(object) =>
        {
            Some(object)
        }
        _ => None,
    }
}

fn same_object_kind(before: &ObjectInstance, after: &ObjectInstance) -> bool {
    before.property(HANDLE_VALID_FLAG_PROPERTY) == after.property(HANDLE_VALID_FLAG_PROPERTY)
        && before.has_native_payload() == after.has_native_payload()
        && match (before.selected_class(), after.selected_class()) {
            (Some(before), Some(after)) => Rc::ptr_eq(before, after),
            (None, None) => true,
            _ => false,
        }
}
