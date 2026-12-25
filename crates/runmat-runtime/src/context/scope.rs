use super::RuntimeContext;
use crate::context::host_allocation::{
    host_allocation_runtime_error, HostAllocationError, HostAllocationPlan, HostAllocationPolicy,
    HostAllocationReceipt,
};
use crate::RuntimeError;
use runmat_thread_local::runmat_thread_local;
use std::cell::RefCell;
use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll};

#[path = "scope/deferred_future.rs"]
mod deferred_future;
#[path = "scope/future_owner.rs"]
mod future_owner;
pub use deferred_future::DeferredRuntimeFuture;
mod unselected;
pub(crate) use unselected::PreparedUnselectedScope;
mod inline;
mod lazy;
pub(crate) use inline::{with_original_scope, RuntimeScopeFactory};
pub(crate) use lazy::LazyRuntimeScope;

runmat_thread_local! {
    static ACTIVE_CONTEXTS: RefCell<Vec<Option<RuntimeContext>>> = const { RefCell::new(Vec::new()) };
}

pub(super) fn active_runtime_context() -> Option<RuntimeContext> {
    ACTIVE_CONTEXTS.with(|contexts| contexts.borrow().last().cloned().flatten())
}

/// Read poll-local owners without cloning the complete invocation context.
/// The reader must not enter another runtime scope while the stack is borrowed.
pub(super) fn with_active_runtime_context<T>(read: impl FnOnce(Option<&RuntimeContext>) -> T) -> T {
    ACTIVE_CONTEXTS.with(|contexts| read(contexts.borrow().last().and_then(Option::as_ref)))
}

#[cfg(runmat_surface_host)]
struct SelectedWebRender {
    context: super::RuntimeContextLocalId,
    device: runmat_accelerate_api::WgpuWebSurfaceDeviceIdentity,
    used: bool,
}

#[cfg(runmat_surface_host)]
runmat_thread_local! {
    static SELECTED_WEB_RENDER: RefCell<Option<SelectedWebRender>> = const { RefCell::new(None) };
}

/// The exact surface owner calls this only after checking its attachment and
/// retained scene. Never retain the presentation admission across a poll.
#[cfg(runmat_surface_host)]
pub(crate) fn with_selected_web_render<T>(
    runtime: &RuntimeContext,
    device: runmat_accelerate_api::WgpuWebSurfaceDeviceIdentity,
    render: impl FnOnce() -> T,
) -> Result<T, RuntimeError> {
    let identity = runtime.local_identity();
    // An explicit unselected scope is a fence, not a direct host poll.
    let active = ACTIVE_CONTEXTS.with(|contexts| {
        contexts
            .borrow()
            .last()
            .map(|context| context.as_ref().map(RuntimeContext::local_identity))
    });
    if active.is_some_and(|active| active != Some(identity)) {
        return Err(crate::build_runtime_error(
            "selected web presentation cannot run in a foreign Runtime scope",
        )
        .with_identifier("RunMat:graphics:WebSurfaceScope")
        .build());
    }
    // A trusted host may poll a prepared frame directly with no ambient
    // context. Use its original scope, never an unrestricted device scope.
    let _context = active.is_none().then(|| runtime.enter());
    let installed = SELECTED_WEB_RENDER.with(|selected| {
        let mut selected = selected.borrow_mut();
        if selected.is_some() {
            return false;
        }
        *selected = Some(SelectedWebRender {
            context: identity,
            device,
            used: false,
        });
        true
    });
    if !installed {
        return Err(
            crate::build_runtime_error("selected web presentation is already active")
                .with_identifier("RunMat:graphics:WebSurfaceScope")
                .build(),
        );
    }
    struct Retire;
    impl Drop for Retire {
        fn drop(&mut self) {
            drop(SELECTED_WEB_RENDER.with(|selected| selected.borrow_mut().take()));
        }
    }
    let _retire = Retire;
    Ok(render())
}

#[cfg(runmat_surface_host)]
fn take_selected_web_render_admission(
    runtime: Option<&RuntimeContext>,
    access: &runmat_accelerate_api::WgpuDeviceAccess,
) -> bool {
    runtime.is_some_and(|runtime| {
        !runtime.is_cancelled()
            && runtime.execution_assignment().is_none()
            && !matches!(
                runtime.gpu_device_selection(),
                super::gpu_device::GpuDeviceSelection::Resetting(_)
                    | super::gpu_device::GpuDeviceSelection::ResetFailed(_)
            )
            && SELECTED_WEB_RENDER.with(|selected| {
                selected.borrow_mut().as_mut().is_some_and(|selected| {
                    if selected.used
                        || selected.context != runtime.local_identity()
                        || !selected.device.matches(access)
                    {
                        return false;
                    }
                    selected.used = true;
                    true
                })
            })
    })
}

pub(super) fn execution_provider_authorization(
    admission: runmat_accelerate_api::ExecutionProviderAdmission<'_>,
) -> runmat_accelerate_api::ExecutionProviderAuthorization {
    use runmat_accelerate_api::ExecutionProviderAuthorization as Authorization;
    use runmat_accelerate_api::{ExecutionDeviceEffect, ExecutionProviderAdmission};

    let selected = runmat_execution::profiling::current_command_profiling();
    let context = active_runtime_context();
    if let Some(selected) = &selected {
        let matching = context
            .as_ref()
            .and_then(RuntimeContext::command_profiling)
            .is_some_and(|owner| selected.same_command(owner));
        if !matching {
            selected.mark_unproven_device_route();
        }
    }
    if let Some(context) = &context {
        if let Some(context_owner) = context.command_profiling() {
            if !selected
                .as_ref()
                .is_some_and(|owner| owner.same_command(context_owner))
            {
                context_owner.mark_unproven_device_route();
            }
        }
    }

    let control = matches!(&admission, ExecutionProviderAdmission::DeviceControl(_));
    if let Some(policy) = context
        .as_ref()
        .and_then(RuntimeContext::acceleration_policy)
    {
        let permitted = match &admission {
            ExecutionProviderAdmission::Provider(provider)
            | ExecutionProviderAdmission::DeviceControl(provider) => {
                policy.permits_provider(*provider)
            }
            ExecutionProviderAdmission::NumericReadback { provider, handle } => {
                provider.device_id() == handle.device_id()
                    && handle.allocation_lease().validate_live().is_ok()
            }
            ExecutionProviderAdmission::DeviceAccess(_)
            | ExecutionProviderAdmission::CanonicalWgpuSubmit(_) => {
                policy.enabled && policy.provider != super::RuntimeProviderPreference::InProcess
            }
            ExecutionProviderAdmission::SelectedWebSurfaceRender(_) => true,
            ExecutionProviderAdmission::DeviceEffect(_) => true,
        };
        if !permitted {
            return Authorization::Denied;
        }
    }
    match admission {
        ExecutionProviderAdmission::SelectedWebSurfaceRender(access) => {
            #[cfg(runmat_surface_host)]
            if take_selected_web_render_admission(context.as_ref(), access) {
                return Authorization::Allowed;
            }
            #[cfg(not(runmat_surface_host))]
            let _ = access;
            Authorization::Denied
        }
        ExecutionProviderAdmission::DeviceAccess(access) => {
            let Some(context) = context else {
                return Authorization::Unrestricted;
            };
            use super::gpu_device::GpuDeviceSelection;
            let selected = match context.gpu_device_selection() {
                GpuDeviceSelection::Inherit => {
                    context.execution_assignment().is_none()
                        || context.command_device_provider().is_some_and(|provider| {
                            runmat_accelerate_api::device_control_provider_is_authorized(provider)
                                && provider
                                    .wgpu_device_access()
                                    .is_some_and(|expected| expected.same_device(access))
                        })
                }
                GpuDeviceSelection::Selected(provider) => {
                    runmat_accelerate_api::device_control_provider_is_authorized(provider)
                        && provider
                            .wgpu_device_access()
                            .is_some_and(|expected| expected.same_device(access))
                }
                GpuDeviceSelection::Deselected
                | GpuDeviceSelection::Resetting(_)
                | GpuDeviceSelection::ResetFailed(_) => false,
            };
            if selected {
                Authorization::Allowed
            } else {
                Authorization::Denied
            }
        }
        ExecutionProviderAdmission::CanonicalWgpuSubmit(access) => {
            let matching = context
                .as_ref()
                .and_then(RuntimeContext::command_device_access)
                .is_some_and(|expected| expected.same_device(access) && !access.has_raw_export());
            if !matching {
                if let Some(owner) = selected.or_else(|| {
                    context
                        .as_ref()
                        .and_then(RuntimeContext::command_profiling)
                        .cloned()
                }) {
                    owner.mark_unproven_device_route();
                }
            }
            Authorization::Unrestricted
        }
        ExecutionProviderAdmission::DeviceEffect(effect) => {
            if let Some(owner) = selected
                .or_else(|| context.and_then(|context| context.command_profiling().cloned()))
            {
                match effect {
                    ExecutionDeviceEffect::ImplicitQueueTransfer => {
                        owner.mark_unproven_device_time()
                    }
                    ExecutionDeviceEffect::RawWgpuExport
                    | ExecutionDeviceEffect::RawNativeExport
                    | ExecutionDeviceEffect::PlotDeviceEmission
                    | ExecutionDeviceEffect::ForeignExecution => owner.mark_unproven_device_route(),
                }
            }
            Authorization::Unrestricted
        }
        ExecutionProviderAdmission::Provider(provider)
        | ExecutionProviderAdmission::DeviceControl(provider)
        | ExecutionProviderAdmission::NumericReadback { provider, .. } => {
            let mut authorization = context
                .as_ref()
                .and_then(RuntimeContext::execution_assignment)
                .map_or(Authorization::Unrestricted, |assignment| {
                    if assignment.resources.accelerator_leases.iter().any(|lease| {
                        runmat_accelerate_api::provider_matches_execution_lease(provider, lease)
                    }) {
                        Authorization::Allowed
                    } else {
                        Authorization::Denied
                    }
                });
            if !control && authorization != Authorization::Denied {
                if let Some(context) = &context {
                    use super::gpu_device::GpuDeviceSelection;
                    authorization = match context.gpu_device_selection() {
                        GpuDeviceSelection::Inherit => authorization,
                        GpuDeviceSelection::Selected(selected)
                            if runmat_accelerate_api::same_provider_instance(
                                selected, provider,
                            ) =>
                        {
                            Authorization::Allowed
                        }
                        _ => Authorization::Denied,
                    };
                }
            }
            if authorization != Authorization::Denied {
                if let Some(owner) = selected {
                    let canonical = context
                        .as_ref()
                        .and_then(RuntimeContext::command_device_provider)
                        .is_some_and(|expected| {
                            runmat_accelerate_api::same_provider_instance(provider, expected)
                        });
                    if !canonical {
                        owner.mark_unproven_device_route();
                    }
                }
            }
            authorization
        }
    }
}

#[must_use]
pub struct RuntimeContextGuard {
    state_identity: Option<*const super::RuntimeContextState>,
    _display_format: runmat_value::DisplayFormatSelectionGuard,
    _command_profiling: runmat_execution::profiling::CommandProfilingSelectionGuard,
    _tape: crate::builtins::deep_learning::autodiff::TapePollGuard,
}

impl RuntimeContextGuard {
    fn enter_unselected() -> Self {
        let display = runmat_value::select_optional_display_format_owner(None);
        let profiling = runmat_execution::profiling::select_command_profiling(None);
        let tape = crate::builtins::deep_learning::autodiff::TapePollGuard::select(None);
        ACTIVE_CONTEXTS.with(|contexts| contexts.borrow_mut().push(None));
        Self {
            state_identity: None,
            _display_format: display,
            _command_profiling: profiling,
            _tape: tape,
        }
    }
    pub(crate) fn enter(context: RuntimeContext) -> Self {
        let context = context.with_effective_value_tracing();
        let state_identity = Some(context.state_identity());
        let display_format =
            runmat_value::select_display_format_owner(context.display_format_owner());
        let command_profiling = runmat_execution::profiling::select_command_profiling(
            context.command_profiling().cloned(),
        );
        let tape = crate::builtins::deep_learning::autodiff::TapePollGuard::select(
            context.tape_poll_authority(),
        );
        ACTIVE_CONTEXTS.with(|contexts| contexts.borrow_mut().push(Some(context)));
        Self {
            state_identity,
            _display_format: display_format,
            _command_profiling: command_profiling,
            _tape: tape,
        }
    }
}

impl Drop for RuntimeContextGuard {
    fn drop(&mut self) {
        ACTIVE_CONTEXTS.with(|contexts| {
            let popped = contexts.borrow_mut().pop();
            debug_assert!(
                popped.is_some(),
                "runtime context guard must own a stack entry"
            );
            debug_assert_eq!(
                popped
                    .as_ref()
                    .and_then(Option::as_ref)
                    .map(RuntimeContext::state_identity),
                self.state_identity,
                "runtime contexts must unwind in stack order"
            );
        });
    }
}

/// Future adapter that activates the same context for every poll and while the
/// inner future is destroyed. It never keeps ambient state installed across a
/// yield, so independently polled sessions cannot observe one another.
pub struct ContextFuture<F> {
    scope: Option<PollFutureScope>,
    future: Option<Pin<Box<F>>>,
}

/// One captured poll authority and its admitted scratch lifetime, shared by
/// ordinary and deferred future owners without duplicating the context.
struct PollFutureScope {
    context: RuntimeContext,
    _future_scratch: Option<std::sync::Arc<super::host_effect::ManagedHostEffectStageReservation>>,
}

impl<F> ContextFuture<F> {
    pub(super) fn new(context: RuntimeContext, future: Pin<Box<F>>) -> Self {
        let mut context = context.with_effective_value_tracing();
        context.capture_poll_projections();
        Self {
            scope: Some(PollFutureScope {
                context,
                _future_scratch: None,
            }),
            future: Some(future),
        }
    }
}

/// A complete poll-local context snapshot prepared before a queued future is
/// constructed. Managed snapshots retain their exact projection owners and
/// admit the concrete future owner before its factory is invoked.
pub struct PreparedRuntimeScope {
    context: RuntimeContext,
}

impl PreparedRuntimeScope {
    /// Construct an unboxed result child under this already captured poll
    /// authority. Its caller admits the complete child at the existing
    /// continuation owner before invoking this factory; no second Box is made.
    /// The explicit child context and every poll/drop share this snapshot.
    pub fn construct_result_unboxed<F, O>(
        self,
        make_future: impl FnOnce(RuntimeContext) -> F,
    ) -> impl Future<Output = Result<O, RuntimeError>>
    where
        F: Future<Output = Result<O, RuntimeError>>,
    {
        let cancellation = self.context.cancellation();
        let future = {
            let _guard = self.enter();
            make_future(self.context.clone())
        };
        inline::ScopedFuture::from_prepared(self, cancellation, future)
    }

    pub(crate) fn enter(&self) -> RuntimeContextGuard {
        RuntimeContextGuard::enter(self.context.clone())
    }

    pub(super) fn selected_context_mut(&mut self) -> &mut RuntimeContext {
        &mut self.context
    }
    /// Admit the concrete future owner before its factory is invoked.
    pub fn prepare_future<F: Future>(self) -> Result<PreparedRuntimeFutureScope<F>, RuntimeError> {
        let bytes = u64::try_from(std::mem::size_of::<F>()).map_err(|_| {
            scope_allocation_error(
                &self.context,
                "poll future allocation geometry overflowed",
                HostAllocationError::Overflow,
            )
        })?;
        let receipt = HostAllocationReceipt::admit(
            Some(&self.context),
            HostAllocationPlan::new(bytes, 0).map_err(|source| {
                scope_allocation_error(
                    &self.context,
                    "poll future allocation geometry overflowed",
                    source,
                )
            })?,
        )
        .map_err(|source| {
            scope_allocation_error(&self.context, "poll future admission failed", source)
        })?;
        let scratch = receipt
            .as_ref()
            .map(HostAllocationReceipt::retain_scratch_for_cpu_work);
        if let Some(receipt) = &receipt {
            receipt.checkpoint(&self.context).map_err(|source| {
                scope_allocation_error(&self.context, "poll future authority changed", source)
            })?;
        }
        let cancellation = self.context.cancellation();
        Ok(PreparedRuntimeFutureScope {
            scope: PollFutureScope {
                context: self.context,
                _future_scratch: scratch,
            },
            preparation: FuturePreparation {
                cancellation,
                receipt,
            },
            _future: std::marker::PhantomData,
        })
    }
}

/// Exact preparation for one concrete scoped future allocation.
pub struct PreparedRuntimeFutureScope<F> {
    scope: PollFutureScope,
    preparation: FuturePreparation,
    _future: std::marker::PhantomData<fn() -> F>,
}

/// Admission state is consumed once before the factory runs; the common poll
/// scope remains with the running future and its exact scratch owner.
struct FuturePreparation {
    cancellation: runmat_execution::cancellation::CancellationToken,
    receipt: Option<HostAllocationReceipt>,
}

impl<F: Future> PreparedRuntimeFutureScope<F> {
    /// Defer construction until the queue has unwound its caller's poll.
    pub fn defer_result<M, T>(self, make_future: M) -> DeferredRuntimeFuture<F, M, T>
    where
        F: Future<Output = Result<T, RuntimeError>>,
        M: FnOnce() -> F,
    {
        DeferredRuntimeFuture::new(self, make_future)
    }

    pub fn try_scope_with(
        self,
        make_future: impl FnOnce() -> F,
    ) -> Result<ContextFuture<F>, RuntimeError> {
        let Self {
            scope,
            preparation,
            _future: _,
        } = self;
        let future = preparation.try_construct(&scope, make_future)?;
        Ok(ContextFuture {
            scope: Some(scope),
            future: Some(future),
        })
    }
}

impl FuturePreparation {
    fn try_construct<F: Future>(
        self,
        scope: &PollFutureScope,
        make_future: impl FnOnce() -> F,
    ) -> Result<Pin<Box<F>>, RuntimeError> {
        let Self {
            cancellation,
            receipt,
        } = self;
        let mut make_future = Some(make_future);
        if let Err(source) =
            checkpoint_unbounded_factory(&scope.context, &cancellation, receipt.is_none())
        {
            inline::with_captured_scope(Some(&scope.context), Some(&cancellation), || {
                future_owner::drop_value_in_context(
                    &scope.context,
                    make_future.take().expect("poll future factory"),
                )
            });
            return Err(source);
        }
        let future = if let Some(receipt) = &receipt {
            if let Err(source) = receipt.checkpoint(&scope.context) {
                inline::with_captured_scope(Some(&scope.context), Some(&cancellation), || {
                    future_owner::drop_value_in_context(
                        &scope.context,
                        make_future.take().expect("poll future factory"),
                    )
                });
                return Err(scope_allocation_error(
                    &scope.context,
                    "poll future authority changed",
                    source,
                ));
            }
            if let Err(error) = inline::check_captured(&scope.context, Some(&cancellation)) {
                inline::with_captured_scope(Some(&scope.context), Some(&cancellation), || {
                    future_owner::drop_value_in_context(
                        &scope.context,
                        make_future.take().expect("poll future factory"),
                    )
                });
                return Err(error);
            }
            let allocated =
                inline::with_captured_scope(Some(&scope.context), Some(&cancellation), || {
                    future_owner::try_pin_in_context(
                        &scope.context,
                        make_future.take().expect("poll future factory"),
                    )
                });
            if let Err(source) = receipt.checkpoint(&scope.context) {
                if let Ok(future) = allocated {
                    inline::with_captured_scope(Some(&scope.context), Some(&cancellation), || {
                        future_owner::drop_in_context(&scope.context, future)
                    });
                }
                return Err(scope_allocation_error(
                    &scope.context,
                    "poll future authority changed",
                    source,
                ));
            }
            allocated.map_err(|source| {
                scope_allocation_error(
                    &scope.context,
                    "poll future allocation failed",
                    HostAllocationError::Numeric(source),
                )
            })?
        } else {
            let future =
                inline::with_captured_scope(Some(&scope.context), Some(&cancellation), || {
                    future_owner::pin_in_context(
                        &scope.context,
                        make_future.take().expect("poll future factory"),
                    )
                });
            if let Err(source) = checkpoint_unbounded_factory(&scope.context, &cancellation, true) {
                inline::with_captured_scope(Some(&scope.context), Some(&cancellation), || {
                    future_owner::drop_in_context(&scope.context, future)
                });
                return Err(source);
            }
            future
        };
        if let Err(error) = inline::check_captured(&scope.context, Some(&cancellation)) {
            inline::with_captured_scope(Some(&scope.context), Some(&cancellation), || {
                future_owner::drop_in_context(&scope.context, future)
            });
            return Err(error);
        }
        Ok(future)
    }

    fn drop_unconstructed<M>(self, scope: &mut PollFutureScope, make_future: M) {
        // Retire factory captures and admission state under the same selected
        // authority as construction, including cancellation-before-first-poll.
        let cancellation = self.cancellation.clone();
        let scratch = scope._future_scratch.take();
        inline::with_captured_scope(Some(&scope.context), Some(&cancellation), || {
            future_owner::drop_value_in_context(&scope.context, (make_future, self, scratch))
        });
    }
}

fn checkpoint_unbounded_factory(
    context: &RuntimeContext,
    cancellation: &runmat_execution::cancellation::CancellationToken,
    unbounded: bool,
) -> Result<(), RuntimeError> {
    if !unbounded {
        return Ok(());
    }
    if !cancellation.same_generation(&context.cancellation()) {
        return Err(scope_allocation_error(
            context,
            "poll future authority changed",
            HostAllocationError::StaleAuthority,
        ));
    }
    if cancellation.is_cancelled() {
        return Err(scope_allocation_error(
            context,
            "poll future construction was cancelled",
            HostAllocationError::Cancelled,
        ));
    }
    Ok(())
}

#[derive(Clone, Copy)]
pub(super) enum PollConsoleScope {
    Inherit,
    Isolated,
}

impl RuntimeContext {
    /// Prepare every mutable poll-local projection before a child future can
    /// be published. Unbounded execution preserves the legacy snapshot path;
    /// managed execution owns exact projection claims and scratch headroom.
    pub fn prepare_poll_scope(&self) -> Result<PreparedRuntimeScope, RuntimeError> {
        self.prepare_poll_scope_with_console(PollConsoleScope::Inherit, None)
    }

    pub(super) fn prepare_poll_scope_with_console(
        &self,
        console: PollConsoleScope,
        authority: Option<&super::host_allocation::CapturedHostAllocation>,
    ) -> Result<PreparedRuntimeScope, RuntimeError> {
        let managed = if let Some(authority) = authority {
            authority.check(self).map_err(|source| {
                scope_allocation_error(self, "poll scope lost its original workspace", source)
            })?;
            authority.is_managed()
        } else {
            HostAllocationReceipt::policy(Some(self)).map_err(|source| {
                scope_allocation_error(self, "poll scope authority is unavailable", source)
            })? == HostAllocationPolicy::Managed
        };
        if !managed {
            return Ok(prepare_unbounded_poll_scope(self, console));
        }

        prepare_managed_poll_scope(self, console, authority)
    }
}

/// Keep the ordinary projection snapshot independent of the substantially
/// larger managed admission state. This function still runs synchronously at
/// the caller's queue boundary, before the child future is constructed.
fn prepare_unbounded_poll_scope(
    context: &RuntimeContext,
    console: PollConsoleScope,
) -> PreparedRuntimeScope {
    let mut context = context.clone().with_effective_value_tracing();
    context.capture_poll_projections_with_console(console);
    PreparedRuntimeScope { context }
}

/// Managed preparation retains its complete exact quote/fence behavior while
/// no longer inflating every ordinary caller's active frame.
fn prepare_managed_poll_scope(
    context: &RuntimeContext,
    console: PollConsoleScope,
    authority: Option<&super::host_allocation::CapturedHostAllocation>,
) -> Result<PreparedRuntimeScope, RuntimeError> {
    let quote = context
        .poll_source_debug_quote()
        .and_then(|source| {
            context
                .poll_local_projection_quote(console)
                .and_then(|local| source.checked_add(local))
        })
        .ok_or_else(|| {
            scope_allocation_error(
                context,
                "poll scope allocation geometry overflowed",
                HostAllocationError::Overflow,
            )
        })?;
    let retained = HostAllocationPlan::retained_exact_output_bytes(
        quote.retained_bytes,
        quote.retained_claims,
    )
    .map_err(|source| {
        scope_allocation_error(context, "poll scope allocation geometry overflowed", source)
    })?;
    let plan = HostAllocationPlan::new(quote.scratch_bytes, retained).map_err(|source| {
        scope_allocation_error(context, "poll scope allocation geometry overflowed", source)
    })?;
    let receipt = match authority {
        Some(authority) => authority.admit(context, plan),
        None => HostAllocationReceipt::admit(Some(context), plan),
    }
    .map_err(|source| scope_allocation_error(context, "poll scope admission failed", source))?
    .ok_or_else(|| {
        scope_allocation_error(
            context,
            "managed poll scope lost its allocation authority",
            HostAllocationError::MissingManagedOwner,
        )
    })?;
    let permit = receipt.output_permit(context).map_err(|source| {
        scope_allocation_error(context, "poll scope output authority changed", source)
    })?;
    let scratch = receipt.retain_scratch_for_cpu_work();
    let prepared = context
        .clone()
        .with_effective_value_tracing()
        .with_admitted_poll_source_catalog(&permit, scratch.clone())
        .and_then(|context| context.with_admitted_poll_debug_frames(&permit, scratch.clone()))
        .map_err(HostAllocationError::Numeric)
        .and_then(|context| {
            context.with_admitted_poll_local_projections(&permit, scratch, console)
        });
    receipt.checkpoint(context).map_err(|source| {
        scope_allocation_error(context, "poll scope authority changed", source)
    })?;
    let context = prepared.map_err(|source| {
        scope_allocation_error(context, "poll scope projection allocation failed", source)
    })?;
    Ok(PreparedRuntimeScope { context })
}

fn scope_allocation_error(
    context: &RuntimeContext,
    message: &'static str,
    source: HostAllocationError,
) -> RuntimeError {
    host_allocation_runtime_error(
        Some(context),
        "RunMat:Runtime:PollScopeAllocation",
        message,
        source,
    )
}

impl PollFutureScope {
    fn poll<F: Future>(
        &self,
        future: &mut Option<Pin<Box<F>>>,
        cx: &mut Context<'_>,
    ) -> Poll<F::Output> {
        let _guard = RuntimeContextGuard::enter(self.context.clone());
        let result = future
            .as_mut()
            .expect("context future polled after completion")
            .as_mut()
            .poll(cx);
        if result.is_ready() {
            // Completion destructors run under the issuing invocation before
            // observing receipts they may complete or invalidate.
            drop(future.take());
            if let Some(placement) = self.context.service_ports().placement() {
                placement.drain_feedback();
            }
        }
        result
    }

    fn drop_future<F>(&self, future: &mut Option<Pin<Box<F>>>) {
        if let Some(future) = future.take() {
            let _guard = RuntimeContextGuard::enter(self.context.clone());
            drop(future);
            if let Some(placement) = self.context.service_ports().placement() {
                placement.drain_feedback();
            }
        }
    }
}

impl<F: Future> Future for ContextFuture<F> {
    type Output = F::Output;
    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.as_mut().get_mut();
        match &this.scope {
            Some(scope) => scope.poll(&mut this.future, cx),
            None => unselected::poll(&mut this.future, cx),
        }
    }
}

impl<F> Drop for ContextFuture<F> {
    fn drop(&mut self) {
        match &self.scope {
            Some(scope) => scope.drop_future(&mut self.future),
            None => unselected::drop_future(&mut self.future),
        }
    }
}
impl<F> Unpin for ContextFuture<F> {}

#[cfg(test)]
mod tests;
