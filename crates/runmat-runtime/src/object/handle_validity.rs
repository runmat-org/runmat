//! Atomic publication and observation of ordinary handle retirement.
use crate::call::BuiltinArguments;
use crate::context::RuntimeContext;
use crate::execution::{await_cancellable_with_token, RootedValue};
use crate::{RuntimeError, Value, HANDLE_VALID_FLAG_PROPERTY};
use futures::future::{select, Either};
use runmat_execution::cancellation::CancellationToken;
use runmat_types::standard::{HTML_VIEWER, MATLAB_PROJECT};
use runmat_value::HandleRef;

use super::stored_property_wait::{ObjectCommits, PropertyCondition, PropertyWait};

/// Read an issued graphics handle's identity without granting property access.
pub(crate) fn graphics_handle_lease(
    handle: &HandleRef,
) -> Option<runmat_value::GraphicsReceiverRef> {
    runmat_gc::gc_with_value(&handle.target, |target| match target {
        Value::Object(object) => object.graphics_receiver().cloned(),
        _ => None,
    })
    .ok()
    .flatten()
}

pub(crate) fn set(
    runtime: Option<&RuntimeContext>,
    handle: &HandleRef,
    valid: bool,
) -> Result<bool, RuntimeError> {
    if handle.class_name == HTML_VIEWER || handle.class_name == MATLAB_PROJECT {
        // These receivers retire through their selected host owner. The
        // ordinary object flag cannot close or revive that authority.
        return Ok(false);
    }
    let _receiver = RootedValue::in_optional_context(Value::HandleObject(handle.clone()), runtime)?;
    let snapshot = runmat_gc::gc_with_value(&handle.target, |value| match value {
        Value::Object(object) if object.class_name() == handle.class_name.as_identity() => {
            // Native app components retire through their exact scene owners.
            (!object.graphics_receiver().is_some_and(|receiver| {
                matches!(
                    receiver.kind(),
                    runmat_value::GraphicsReceiverKind::UiTable { .. }
                        | runmat_value::GraphicsReceiverKind::AppControl { .. }
                        | runmat_value::GraphicsReceiverKind::Menu
                        | runmat_value::GraphicsReceiverKind::GridLayoutOptions { .. }
                )
            }))
            .then(|| object.clone())
        }
        _ => None,
    })
    .map_err(|source| {
        crate::runtime_error::semantic_error_with_source(
            "HandleValidity",
            "cannot inspect the handle target",
            source,
        )
    })?;
    let Some(snapshot) = snapshot else {
        return Ok(false);
    };
    let mut replacement = snapshot.clone();
    crate::execution::object::replacement::replace_handle_validity(
        runtime,
        &mut replacement,
        valid,
        |message, source| {
            crate::context::host_allocation::host_allocation_runtime_error(
                runtime,
                "RunMat:HandleValidityAllocation",
                message,
                source,
            )
        },
        |message| crate::runtime_error::semantic_error("HandleValidity", message),
    )?;
    let replacement = RootedValue::in_optional_context(Value::Object(replacement), runtime)?;
    // Allocation/root admission can reenter the host. Only the exact inspected
    // generation may be replaced, and no allocation runs under the GC borrow.
    let mut target = runmat_gc::gc_write_value(&handle.target).map_err(|source| {
        crate::runtime_error::semantic_error_with_source(
            "HandleValidity",
            "cannot publish the handle validity flag",
            source,
        )
    })?;
    let Value::Object(current) = &*target else {
        return Ok(false);
    };
    if !current.shares_generation_with(&snapshot) || valid && target.is_retired() {
        return Ok(false);
    }
    runmat_gc::gc_record_handle_write(&handle.target, replacement.value());
    let retired = std::mem::replace(&mut *target, replacement.value().clone());
    if valid {
        drop(target);
    } else {
        target.publish_retirement();
    }
    drop(retired);
    Ok(true)
}

const WAITFOR: &str = "waitfor";

pub(crate) fn require_language_property(name: &str) -> Result<(), RuntimeError> {
    if name == HANDLE_VALID_FLAG_PROPERTY {
        return Err(reserved_property_error());
    }
    Ok(())
}

fn reserved_property_error() -> RuntimeError {
    crate::build_runtime_error("handle validity is reserved for Runtime lifecycle operations")
        .with_identifier("RunMat:ReservedHandleProperty")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}

fn ordinary_wait_error(detail: &'static str) -> RuntimeError {
    crate::build_runtime_error(detail)
        .with_builtin(WAITFOR)
        .with_identifier("RunMat:waitfor:OrdinaryHandleRequired")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}

struct PendingObservation {
    retirement: runmat_gc::GcValueRetirement,
    property: Option<(PropertyCondition, PropertyWait)>,
}

fn observe(
    handle: &HandleRef,
    condition: Option<&PropertyCondition>,
) -> Result<Option<PendingObservation>, RuntimeError> {
    let target = runmat_gc::gc_read_value(&handle.target).map_err(|_| {
        ordinary_wait_error("waitfor: the original handle allocation is no longer available")
    })?;
    let Value::Object(object) = &*target else {
        return Err(ordinary_wait_error("waitfor: expected an ordinary handle"));
    };
    if object.class_name() != handle.class_name.as_identity()
        || object.has_native_payload()
        || handle.class_name == HTML_VIEWER
    {
        return Err(ordinary_wait_error(
            "waitfor: expected an exact ordinary handle",
        ));
    }
    // User classes must still belong to the session that issued their
    // selected constructor. An ordinary builtin base handle has no separate
    // host service or selected class product.
    if !object.class_name().is(runmat_types::standard::HANDLE)
        && !object
            .selected_class()
            .is_some_and(|facts| facts.is_handle_class())
    {
        return Err(ordinary_wait_error(
            "waitfor: expected a selected handle class",
        ));
    }
    let selected = crate::class_registry::checked_receiver_projection(object)?;
    if selected.as_ref().is_some_and(|selected| {
        selected
            .receiver_property(object.class_name(), &HANDLE_VALID_FLAG_PROPERTY.into())
            .is_some()
    }) || object.has_dynamic_property(HANDLE_VALID_FLAG_PROPERTY)
    {
        return Err(reserved_property_error());
    }
    let live = crate::object_handle_flag_valid(object);
    if live && !handle.valid {
        return Err(ordinary_wait_error(
            "waitfor: handle validity differs from its target",
        ));
    }
    let observation = target.observe_retirement().map_err(|_| {
        ordinary_wait_error("waitfor: the original handle allocation is no longer available")
    })?;
    if live != observation.is_some() {
        return Err(ordinary_wait_error(
            "waitfor: the stored flag does not prove exact handle retirement",
        ));
    }
    let Some(retirement) = observation else {
        return Ok(None);
    };
    let property = if let Some(condition) = condition {
        let Some(property) = condition.register(&target, object, selected.as_ref())? else {
            return Ok(None);
        };
        Some((condition.clone(), property))
    } else {
        None
    };
    Ok(Some(PendingObservation {
        retirement,
        property,
    }))
}

/// The original rooted handle, exact observation, and invocation. Obtaining
/// this request does not confer any authority over a graphics callback.
#[doc(hidden)]
pub struct OrdinaryHandleWaitRequest {
    arguments: BuiltinArguments,
    observation: PendingObservation,
    runtime: crate::context::RuntimeContextLocalId,
    generation: CancellationToken,
}

impl OrdinaryHandleWaitRequest {
    #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
    pub(crate) fn generation(&self) -> &CancellationToken {
        &self.generation
    }

    pub(crate) async fn wait(self, runtime: &RuntimeContext) -> Result<(), RuntimeError> {
        if self.runtime != runtime.local_identity()
            || !self.generation.same_generation(&runtime.cancellation())
        {
            return Err(ordinary_wait_error(
                "waitfor: the selected ordinary handle invocation changed",
            ));
        }
        let receiver = self.arguments[0].clone();
        let pending = async {
            let retirement = self.observation.retirement.retired();
            let property = async {
                match &self.observation.property {
                    // A property match before retirement stays visible even if
                    // both events occurred before this invocation next polled.
                    Some((_, PropertyWait::Stored(watch))) => watch.result().await,
                    Some((condition, PropertyWait::Dependent(commits))) => {
                        dependent_property(runtime, receiver, condition, commits).await
                    }
                    Some((_, PropertyWait::Blocked)) | None => std::future::pending().await,
                }
            };
            let property = std::pin::pin!(property);
            let retirement = std::pin::pin!(retirement);
            match select(property, retirement).await {
                Either::Left((result, _)) => result,
                Either::Right(((), _)) => Ok(()),
            }
        };
        let result = await_cancellable_with_token(&self.generation, pending)
            .await
            .map_err(|error| error.into_runtime_error_in_context(Some(runtime)))?;
        drop(self.arguments);
        result
    }
}

/// Re-run a dependent property's getter after each commit to the original
/// object. A getter that stores into its own object does not schedule
/// another evaluation: the commit count is read after each getter returns.
async fn dependent_property(
    runtime: &RuntimeContext,
    receiver: Value,
    condition: &PropertyCondition,
    commits: &ObjectCommits,
) -> Result<(), RuntimeError> {
    let read = |receiver: Value| {
        crate::builtins::structs::core::getfield::get_member_value_in_context(
            Some(runtime),
            receiver,
            condition.name(),
        )
    };
    let initial = read(receiver.clone()).await?;
    if condition.expected_matches(initial.value()) {
        return Ok(());
    }
    let mut seen = commits.count();
    loop {
        commits.after(seen).await;
        let current = match read(receiver.clone()).await {
            Ok(current) => current,
            // Deletion ends the wait; a getter on the deleted object fails.
            Err(_)
                if matches!(&receiver, Value::HandleObject(handle)
                if !crate::is_handle_valid(handle)) =>
            {
                return Ok(());
            }
            Err(error) => return Err(error),
        };
        seen = commits.count();
        let matched = if condition.has_expected() {
            condition.expected_matches(current.value())
        } else {
            !crate::builtins::logical::rel::isequal::values_equal(
                initial.value(),
                current.value(),
                true,
            )
        };
        if matched {
            return Ok(());
        }
    }
}

impl RuntimeContext {
    /// Observe semantic deletion or a selected stored-property commit on the
    /// existing Runtime lane. This does not register a builtin or acquire
    /// native callback dispatch authority from the handle. A nested call
    /// borrows only its already-selected callback's native authority.
    #[doc(hidden)]
    pub async fn wait_for_selected_ordinary_handle(
        &self,
        arguments: BuiltinArguments,
    ) -> Result<(), RuntimeError> {
        crate::context::host_allocation::require_unbounded_workspace(
            Some(self),
            WAITFOR,
            "waiting for an ordinary handle needs an unbounded workspace",
        )?;
        if self.execution_assignment().is_some() {
            return Err(ordinary_wait_error(
                "waitfor: ordinary handle has no remote wait owner",
            ));
        }
        let cancellation = self.cancellation();
        self.scope(async move {
            if cancellation.is_cancelled() {
                return Err(crate::execution::ExecutionServiceError::Cancelled
                    .into_runtime_error_in_context(Some(self)));
            }
            let (1..=3, Some(Value::HandleObject(handle))) = (arguments.len(), arguments.first())
            else {
                return Err(ordinary_wait_error(
                    "waitfor: expected an ordinary handle and optional property and value",
                ));
            };
            let condition = PropertyCondition::prepare(&arguments)?;
            let Some(observation) = observe(handle, condition.as_ref())? else {
                return Ok(());
            };
            let request = OrdinaryHandleWaitRequest {
                arguments,
                observation,
                runtime: self.local_identity(),
                generation: cancellation,
            };
            #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
            {
                let selected_callback = self.graphics_callback_mutation().is_some();
                #[cfg(feature = "app-ui")]
                let selected_callback =
                    selected_callback || self.foreground_graphics_lifecycle().is_some();
                if selected_callback {
                    let host = self
                        .service_ports()
                        .require_graphics_presentation(WAITFOR)
                        .map_err(crate::context::RuntimeCapabilityError::into_runtime_error)?;
                    return host.prepare_native_nested_handle_wait(self, request)?.await;
                }
            }
            // In the Browser, a wait inside a callback blocks on that
            // callback's stack and runs the callbacks of later page input.
            #[cfg(runmat_surface_host)]
            if let Some(queue) = self
                .service_ports()
                .graphics_callback_queue()
                .and_then(|queue| queue.upgrade())
                .filter(|queue| queue.has_active_callback())
            {
                return queue
                    .drive_selected_graphics_wait(self, request.wait(self))
                    .await;
            }
            if self
                .service_ports()
                .graphics_callback_queue()
                .and_then(|queue| queue.upgrade())
                .is_some_and(|queue| queue.has_active_callback())
            {
                return Err(ordinary_wait_error(
                    "waitfor: this callback does not have a selected native wait owner",
                ));
            }
            request.wait(self).await
        })
        .await
    }
}

#[cfg(test)]
mod tests;
