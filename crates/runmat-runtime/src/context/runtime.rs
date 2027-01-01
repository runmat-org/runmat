use super::{
    ContextFuture, PreparedRuntimeScope, RuntimeContextGuard, RuntimeContextState,
    RuntimeInvocationArity, RuntimeServicePorts,
};
use crate::execution::RuntimeExecutionServices;
use runmat_execution::cancellation::{CancellationSource, CancellationToken};
use runmat_execution::profiling::CommandProfilingReceipt;
use runmat_execution::value::GraphStaticReferenceSite;
use runmat_execution::FunctionBindingOrigin;
use std::cell::{Cell, RefCell};
use std::future::Future;
use std::rc::Rc;
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc,
};

mod background_callback;
#[path = "runtime/source_selection.rs"]
mod source_selection;
#[cfg(feature = "plot-core")]
pub(crate) use background_callback::BackgroundCallbackAuthority;
use source_selection::InvocationSourceSelection;
pub use source_selection::ProgramSourceSelectionError;

static NEXT_RUNTIME_CONTEXT_ID: AtomicU64 = AtomicU64::new(1);

mod selected_method;
use selected_method::AdmittedSelectedMethodFrame;
pub use selected_method::{SelectedMethodBodyOwner, SelectedMethodDispatch};

pub type SelectedStaticSiteResolver =
    dyn Fn(
        Option<FunctionBindingOrigin>,
        GraphStaticReferenceSite,
    ) -> Result<Option<runmat_value::BoundFunctionBinding>, &'static str>;

#[derive(Clone)]
struct FormattedDisplayScope {
    owner: runmat_value::DisplayFormatOwner,
    depth: u8,
}

mod selected_function;
pub use selected_function::{SelectedGraphFunction, SelectedGraphFunctionResolver};

/// Process-local identity for one runtime context state allocation.
///
/// This identity lets compatibility adapters partition ambient state while
/// independently polled async sessions share an OS thread. It is not a
/// durable, serialized, or cross-process execution identity.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct RuntimeContextLocalId(u64);

impl RuntimeContextLocalId {
    fn next() -> Self {
        let id = NEXT_RUNTIME_CONTEXT_ID
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
            .expect("runtime context identity space exhausted");
        Self(id)
    }
}

/// Read-only handle discovery from a synchronous graphics lifecycle body.
/// A retained invocation context has only a weak reference to this permit.
#[cfg(all(feature = "plot-core", any(test, feature = "app-ui")))]
pub(crate) struct GraphicsLifecycleDiscovery {
    owner: RuntimeContextLocalId,
    cancellation: CancellationToken,
    figure: runmat_value::GraphicsReceiverRef,
    source: runmat_value::GraphicsReceiverRef,
    polling: Cell<bool>,
}

#[cfg(all(feature = "plot-core", any(test, feature = "app-ui")))]
impl GraphicsLifecycleDiscovery {
    pub(crate) fn new(
        runtime: &RuntimeContext,
        figure: runmat_value::GraphicsReceiverRef,
        source: runmat_value::GraphicsReceiverRef,
    ) -> Rc<Self> {
        Rc::new(Self {
            owner: runtime.local_identity(),
            cancellation: runtime.cancellation(),
            figure,
            source,
            polling: Cell::new(false),
        })
    }

    pub(crate) fn during_poll<T>(&self, poll: impl FnOnce() -> T) -> T {
        struct RestorePolling<'a>(&'a Cell<bool>, bool);
        impl Drop for RestorePolling<'_> {
            fn drop(&mut self) {
                self.0.set(self.1);
            }
        }
        let _restore = RestorePolling(&self.polling, self.polling.replace(true));
        poll()
    }

    fn source_for(
        &self,
        runtime: &RuntimeContext,
        figure: &runmat_value::GraphicsReceiverRef,
    ) -> Option<runmat_value::GraphicsReceiverRef> {
        (self.polling.get()
            && self.owner == runtime.local_identity()
            && !self.cancellation.is_cancelled()
            && self.cancellation.same_generation(&runtime.cancellation())
            && self.figure.shares_lease(figure))
        .then(|| self.source.clone())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RuntimeLanguageMode {
    Matlab,
    RunMat,
    Strict,
}

/// Startup provenance supplied by the host when it creates a session.
/// It is independent of the execution target and the availability of a terminal.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum RuntimeStartupMode {
    #[default]
    Standard,
    Batch,
}

/// Language and dynamic-source policy bound to one invocation.
///
/// Session defaults live in [`RuntimeContextState`]. An invocation projection
/// lets independently pending work retain the policy captured at admission
/// without mutating those shared defaults.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RuntimeLanguagePolicy {
    pub language_mode: RuntimeLanguageMode,
    pub extensions_enabled: bool,
    pub top_level_await_enabled: bool,
    pub dynamic_eval_enabled: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RuntimeExecutionStack {
    Process,
    Segmented,
}

#[must_use]
pub struct RuntimeExecutionStackGuard {
    state: Rc<RuntimeContextState>,
    previous: RuntimeExecutionStack,
}

/// Restores the invocation assignment that was active before a nested program
/// execution entered this runtime context.
#[must_use]
pub struct ProgramExecutionAssignmentGuard {
    state: Rc<RuntimeContextState>,
    previous: Option<runmat_execution::ProgramExecutionAssignment>,
}

#[must_use]
pub struct ProgramExecutionJobGuard {
    state: Rc<RuntimeContextState>,
    previous: Option<runmat_execution::JobId>,
    #[cfg(not(target_arch = "wasm32"))]
    selected: Option<runmat_execution::JobId>,
}

#[cfg(not(target_arch = "wasm32"))]
impl ProgramExecutionJobGuard {
    pub(super) fn owns(&self, runtime: &RuntimeContext, job: runmat_execution::JobId) -> bool {
        Rc::ptr_eq(&self.state, runtime.state()) && self.selected == Some(job)
    }
}

impl Drop for ProgramExecutionJobGuard {
    fn drop(&mut self) {
        *self.state.execution_job.borrow_mut() = self.previous.take();
    }
}

impl Drop for ProgramExecutionAssignmentGuard {
    fn drop(&mut self) {
        *self.state.execution_assignment.borrow_mut() = self.previous.take();
    }
}

impl Drop for RuntimeExecutionStackGuard {
    fn drop(&mut self) {
        self.state.execution_stack.set(self.previous);
    }
}

pub const DEFAULT_CALLSTACK_LIMIT: usize = 200;
pub const DEFAULT_ERROR_NAMESPACE: &str = "RunMat";

/// Complete explicit runtime authority for one session/invocation tree.
///
/// Clones share one allocation of the fields, so cloning or dropping a context
/// changes one reference count. A mutation through [`RuntimeContext::fields_mut`]
/// copies the fields first when another clone still shares them, so every
/// clone keeps value semantics.
#[derive(Clone)]
pub struct RuntimeContext {
    fields: Rc<RuntimeContextFields>,
}

impl std::ops::Deref for RuntimeContext {
    type Target = RuntimeContextFields;

    #[inline]
    fn deref(&self) -> &RuntimeContextFields {
        &self.fields
    }
}

impl RuntimeContext {
    pub(crate) fn documentation_root(&self) -> Option<String> {
        self.state.documentation_root.borrow().clone()
    }
    pub(crate) fn set_documentation_root(&self, root: String) {
        self.state.documentation_root.replace(Some(root));
    }

    /// Copy-on-write access to this context's own fields.
    #[inline]
    pub(super) fn fields_mut(&mut self) -> &mut RuntimeContextFields {
        Rc::make_mut(&mut self.fields)
    }

    fn from_fields(fields: RuntimeContextFields) -> Self {
        Self {
            fields: Rc::new(fields),
        }
    }
}

/// The fields one [`RuntimeContext`] value owns. Only the runtime context
/// module names this type; callers use the context's methods.
#[derive(Clone)]
pub struct RuntimeContextFields {
    pub(super) profiler_parent: Option<super::profiler::ProfilerInvocationId>,
    interrupted_cleanup: bool,
    cleanup_completion: Option<
        crate::builtins::introspection::on_cleanup::lifecycle::registry::CleanupCompletionId,
    >,
    acceleration_policy: Option<super::RuntimeAccelerationPolicy>,
    dense_evd_thread_limit: Option<super::NumericalThreadLimit>,
    /// Set only on a selected Script worker fork: the local identity of the
    /// session whose runtime created it. The session may compile retained
    /// worker sources (task hooks) for that fork and nothing else.
    selected_script_parent: Option<RuntimeContextLocalId>,
    graphics_callback_mutation: Option<super::GraphicsCallbackMutationScope>,
    #[cfg(all(feature = "plot-core", any(test, feature = "app-ui")))]
    graphics_lifecycle_discovery: Option<std::rc::Weak<GraphicsLifecycleDiscovery>>,
    #[cfg(all(
        feature = "app-ui",
        any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host,)
    ))]
    foreground_graphics_lifecycle:
        Option<std::rc::Weak<super::graphics_callbacks::ForegroundLifecycle>>,
    execution: Rc<dyn RuntimeExecutionServices>,
    /// Call-local selected V3 graph authority. This carrier retains no
    /// execution port and snapshots Values only when a task is spawned.
    selected_graph_program: Option<crate::execution::DeferredGraphProgram>,
    /// Call-local target admission for native MIR futures. The selected Core
    /// registry is captured without a RuntimeContext or execution service.
    selected_graph_function_resolver: Option<Rc<SelectedGraphFunctionResolver>>,
    /// Selected graph admission supplies one unit-local site map. The caller
    /// origin changes with the VM frame; no numeric ID or display name selects
    /// a cross-unit target.
    selected_static_site_resolver: Option<Rc<SelectedStaticSiteResolver>>,
    selected_static_caller: Option<FunctionBindingOrigin>,
    native_resolution_scope: crate::user_functions::NativeResolutionScope,
    // Ordinary source files share explicit path edits, never loaders or handles.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) java_dynamic_paths: Arc<std::sync::Mutex<Vec<std::path::PathBuf>>>,
    session_source_lookup: bool,
    pub(super) environment: Rc<std::cell::RefCell<super::environment::EnvironmentState>>,
    // Immutable program selection is retained across invocation projections;
    // cloning a context must not copy its domain-contribution vector.
    program_revision: Option<Arc<runmat_execution::ProgramRevision>>,
    program_sources: Option<Rc<crate::source_context::ProgramSourceBinding>>,
    source_current: Option<
        super::poll_projection::PollProjection<crate::source_context::SourceCurrentProjection>,
    >,
    source_selection: InvocationSourceSelection,
    source_catalog_view: Option<
        super::poll_projection::PollProjection<crate::source_context::SourceCatalogProjection>,
    >,
    debug_projection:
        super::poll_projection::PollProjection<crate::debug_context::DebugFrameProjection>,
    suppress_value_tracing: bool,
    debugger_observation: bool,
    debugger_parent_can_catch: bool,
    debugger_warning_capture: Option<crate::debug_context::DebuggerWarningCapture>,
    output_projection: super::poll_projection::PollProjection<
        super::output_projection::InvocationOutputProjection,
    >,
    call_projection: super::poll_projection::PollProjection<super::call_projection::CallProjection>,
    call_projection_lineage: Rc<()>,
    formatted_display_scope: Option<FormattedDisplayScope>,
    console_capture_projection:
        super::poll_projection::PollProjection<crate::console::ConsoleCaptureProjection>,
    #[cfg(feature = "plot-core")]
    plot_receipts: crate::builtins::plotting::state::FigureReceiptOwner,
    // Clones admitted for one command share this exact origin. The next
    // command installs a new owner; deferred Send feedback retains only its
    // linear contribution, not this Rc-backed RuntimeContext.
    command_profiling: Option<CommandProfilingReceipt>,
    /// Core's exact, already-registered WGPU façade at command admission.
    /// This is a negative comparison fact, not public completeness authority.
    command_device_provider: Option<&'static dyn runmat_accelerate_api::AccelProvider>,
    command_device_access: Option<runmat_accelerate_api::WgpuDeviceAccess>,
    /// Poll-local differentiation authority for this exact invocation tree.
    /// An unrelated context selects no tape even when entered beneath one.
    tape_poll_authority: Option<crate::builtins::deep_learning::autodiff::TapePollAuthority>,
    search_path: Option<Arc<crate::builtins::common::path_state::SearchPath>>,
    services: RuntimeServicePorts,
    state: Rc<RuntimeContextState>,
    /// Deterministic parfor task RNG only; all other mutable language state
    /// remains on the original session owner.
    parallel_random_scope: Option<Rc<crate::builtins::common::random::ParallelRandomScope>>,
    invocation_language_policy: Option<Rc<Cell<RuntimeLanguagePolicy>>>,
    invocation_arity: Option<RuntimeInvocationArity>,
    pub(super) semantic_depth: usize,
    // Captured at semantic-call admission before a child executor can be
    // polled outside the caller's constructor-receiver selection.
    constructor_receiver: Option<crate::execution::RootedValue>,
    selected_classes: Option<Rc<crate::class_registry::SelectedClassProjection>>,
    selected_object_class: Option<Rc<runmat_value::SelectedObjectClassFacts>>,
    selected_method_body: Option<SelectedMethodBodyOwner>,
    selected_method_frame: Option<AdmittedSelectedMethodFrame>,
    protected_run_test_hook: Option<Rc<crate::testing::ProtectedRunTestHook>>,
    retained_super_constructors: Option<Rc<[super::RetainedSuperConstructorBinding]>>,
    retained_super_caller_origin: Option<runmat_execution::FunctionBindingOrigin>,
    // One exact superclass-body dispatch, never an ambient constructor mode.
    retained_super_body: Option<(
        runmat_types::ClassMethodOwner,
        runmat_value::BoundFunctionBinding,
    )>,
    // A typed invocation-lineage fact, propagated by context clones. It is
    // never inferred from a class name, TLS depth, or a session-global flag.
    pub(super) native_invocation_lineage: Option<Rc<()>>,
    /// Invocation-local logical MEX callback ancestry, never a count of
    /// suspended sibling callbacks or a session-global reentry flag.
    #[cfg(not(target_arch = "wasm32"))]
    mex_callback_ancestry: crate::foreign::MexCallbackAncestry,
    // Only a MEX callback dispatcher may extend this lineage.
    #[cfg(not(target_arch = "wasm32"))]
    mex_driver_lineage: Option<Rc<MexDriverLineage>>,
    #[cfg(not(target_arch = "wasm32"))]
    python_reentry: Option<
        Rc<super::foreign_callback_lineage::CallbackLineage<runmat_python::PythonReentryAuthority>>,
    >,
    #[cfg(not(target_arch = "wasm32"))]
    java_reentry: Option<
        Rc<super::foreign_callback_lineage::CallbackLineage<runmat_java::JavaReentryAuthority>>,
    >,
    // VM-owned, poll-local execution evidence. Clones may carry it only within
    // the selected instruction; nested invocations explicitly clear it.
    vm_fusion_host_route: Option<super::VmFusionHostRoute>,
    native_region_host_route: Option<super::NativeRegionHostRoute>,
    prepared_host_execution: Option<super::preparation::PreparedHostExecution>,
    vm_fusion_selected_binding: Option<runmat_builtins::BuiltinBindingIdentity>,
    // Invocation-scoped, unlike shared session language state. Scoped guards
    // affect this invocation's clones, never an earlier/later generation.
    cancellation: Rc<RefCell<CancellationToken>>,
}

impl std::fmt::Debug for RuntimeContext {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("RuntimeContext")
            .field("scope_id", &self.execution.scope_id())
            .field("program_revision", &self.program_revision)
            .field("services", &self.services)
            .finish_non_exhaustive()
    }
}

impl RuntimeContext {
    pub fn with_acceleration_policy(mut self, policy: super::RuntimeAccelerationPolicy) -> Self {
        self.fields_mut().acceleration_policy = Some(policy);
        self
    }

    pub fn acceleration_policy(&self) -> Option<super::RuntimeAccelerationPolicy> {
        self.acceleration_policy
    }
    pub(crate) fn with_graphics_callback_mutation(
        mut self,
        scope: Option<super::GraphicsCallbackMutationScope>,
    ) -> Self {
        self.fields_mut().graphics_callback_mutation = scope;
        self
    }

    #[cfg(feature = "plot-core")]
    pub(crate) fn graphics_callback_mutation(
        &self,
    ) -> Option<super::GraphicsCallbackMutationScope> {
        self.graphics_callback_mutation.clone()
    }

    #[cfg(all(feature = "plot-core", any(test, feature = "app-ui")))]
    pub(crate) fn with_graphics_lifecycle_discovery(
        mut self,
        discovery: &Rc<GraphicsLifecycleDiscovery>,
    ) -> Self {
        self.fields_mut().graphics_lifecycle_discovery = Some(Rc::downgrade(discovery));
        self
    }

    #[cfg(all(feature = "plot-core", any(test, feature = "app-ui")))]
    pub(crate) fn graphics_lifecycle_discovery_source(
        &self,
        figure: &runmat_value::GraphicsReceiverRef,
    ) -> Option<runmat_value::GraphicsReceiverRef> {
        self.graphics_lifecycle_discovery
            .as_ref()?
            .upgrade()?
            .source_for(self, figure)
    }

    #[cfg(all(
        feature = "app-ui",
        any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host,)
    ))]
    pub(crate) fn with_foreground_graphics_lifecycle(
        mut self,
        permit: std::rc::Weak<super::graphics_callbacks::ForegroundLifecycle>,
    ) -> Self {
        self.fields_mut().foreground_graphics_lifecycle = Some(permit);
        self
    }

    #[cfg(all(
        feature = "app-ui",
        any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host,)
    ))]
    pub(crate) fn foreground_graphics_lifecycle(
        &self,
    ) -> Option<&std::rc::Weak<super::graphics_callbacks::ForegroundLifecycle>> {
        self.foreground_graphics_lifecycle.as_ref()
    }
    pub fn new(execution: Rc<dyn RuntimeExecutionServices>) -> Self {
        Self::with_cancellation(execution, CancellationSource::new().token())
    }

    pub fn with_cancellation(
        execution: Rc<dyn RuntimeExecutionServices>,
        cancellation: CancellationToken,
    ) -> Self {
        Self::with_startup_mode(execution, cancellation, RuntimeStartupMode::Standard)
    }

    pub fn with_startup_mode(
        execution: Rc<dyn RuntimeExecutionServices>,
        cancellation: CancellationToken,
        startup_mode: RuntimeStartupMode,
    ) -> Self {
        Self::with_environment_and_services(
            execution,
            cancellation,
            super::environment::EnvironmentState::from_host(),
            RuntimeServicePorts::default(),
            startup_mode,
        )
    }

    /// A standalone command can elect to handle exit after session cleanup.
    /// Embedded sessions never terminate the host process.
    pub fn enable_command_exit(&self) {
        self.state.allow_exit.set(true);
    }

    pub fn request_command_exit(&self, status: u8) -> bool {
        if !self.state.allow_exit.get() {
            return false;
        }
        self.state.exit_status.set(Some(status));
        true
    }

    pub fn command_exit_pending(&self) -> bool {
        self.state.exit_status.get().is_some()
    }

    pub fn take_command_exit(&self) -> Option<u8> {
        self.state.exit_status.take()
    }

    pub fn startup_mode(&self) -> RuntimeStartupMode {
        self.state.startup_mode
    }

    pub(crate) fn require_interactive_startup(&self) -> crate::BuiltinResult<()> {
        match self.startup_mode() {
            RuntimeStartupMode::Standard => Ok(()),
            RuntimeStartupMode::Batch => Err(crate::runtime_error::semantic_error(
                "RunMat:startup:InteractiveInputInBatch",
                "Input is unavailable in a session started with -batch",
            )),
        }
    }

    pub(super) fn with_environment_state(
        execution: Rc<dyn RuntimeExecutionServices>,
        cancellation: CancellationToken,
        environment: super::environment::EnvironmentState,
    ) -> Self {
        Self::with_environment_and_services(
            execution,
            cancellation,
            environment,
            RuntimeServicePorts::default(),
            RuntimeStartupMode::Standard,
        )
    }

    pub(super) fn with_environment_and_services(
        execution: Rc<dyn RuntimeExecutionServices>,
        cancellation: CancellationToken,
        environment: super::environment::EnvironmentState,
        services: RuntimeServicePorts,
        startup_mode: RuntimeStartupMode,
    ) -> Self {
        runmat_accelerate_api::register_execution_provider_authorizer(
            super::scope::execution_provider_authorization,
        );
        crate::builtins::common::env::install_remote_setting_source();
        runmat_accelerate_api::register_device_allocation_scope_resolver(
            super::gpu_device::current_device_allocation_scope,
        );
        runmat_filesystem::register_invocation_filesystem_resolver(selected_invocation_filesystem)
            .expect("Runtime filesystem selection callback must be unique");
        let state = Rc::new(RuntimeContextState::new(
            RuntimeContextLocalId::next(),
            startup_mode,
        ));
        crate::class_registry::register_context_state(&state);
        let context = Self::from_fields(RuntimeContextFields {
            profiler_parent: None,
            interrupted_cleanup: false,
            cleanup_completion: None,
            graphics_callback_mutation: None,
            #[cfg(all(feature = "plot-core", any(test, feature = "app-ui")))]
            graphics_lifecycle_discovery: None,
            #[cfg(all(
                feature = "app-ui",
                any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host,)
            ))]
            foreground_graphics_lifecycle: None,
            execution,
            environment: Rc::new(std::cell::RefCell::new(environment)),
            selected_graph_program: None,
            selected_graph_function_resolver: None,
            selected_static_site_resolver: None,
            selected_static_caller: None,
            native_resolution_scope: crate::user_functions::NativeResolutionScope::Session,
            #[cfg(not(target_arch = "wasm32"))]
            java_dynamic_paths: Default::default(),
            session_source_lookup: true,
            program_revision: None,
            program_sources: None,
            source_current: None,
            source_selection: InvocationSourceSelection::Inherited,
            source_catalog_view: None,
            debug_projection: super::poll_projection::PollProjection::legacy(Default::default()),
            suppress_value_tracing: false,
            debugger_observation: true,
            debugger_parent_can_catch: false,
            debugger_warning_capture: None,
            output_projection: super::poll_projection::PollProjection::legacy(Default::default()),
            call_projection: super::poll_projection::PollProjection::legacy(Default::default()),
            call_projection_lineage: Rc::new(()),
            formatted_display_scope: None,
            console_capture_projection: super::poll_projection::PollProjection::legacy(
                Default::default(),
            ),
            #[cfg(feature = "plot-core")]
            plot_receipts: Default::default(),
            command_profiling: None,
            command_device_provider: None,
            command_device_access: None,
            tape_poll_authority: None,
            search_path: None,
            services,
            state,
            parallel_random_scope: None,
            invocation_language_policy: None,
            acceleration_policy: None,
            dense_evd_thread_limit: None,
            selected_script_parent: None,
            invocation_arity: None,
            semantic_depth: 0,
            constructor_receiver: None,
            selected_classes: None,
            selected_object_class: None,
            selected_method_body: None,
            selected_method_frame: None,
            protected_run_test_hook: None,
            retained_super_constructors: None,
            retained_super_caller_origin: None,
            retained_super_body: None,
            native_invocation_lineage: None,
            #[cfg(not(target_arch = "wasm32"))]
            mex_callback_ancestry: crate::foreign::MexCallbackAncestry::ROOT,
            #[cfg(not(target_arch = "wasm32"))]
            mex_driver_lineage: None,
            #[cfg(not(target_arch = "wasm32"))]
            python_reentry: None,
            #[cfg(not(target_arch = "wasm32"))]
            java_reentry: None,
            vm_fusion_host_route: None,
            native_region_host_route: None,
            prepared_host_execution: None,
            vm_fusion_selected_binding: None,
            cancellation: Rc::new(RefCell::new(cancellation)),
        });
        {
            let _guard = context.enter();
            crate::builtins::deep_learning::model::ensure_network_classes_registered();
        }
        context
    }

    pub fn execution(&self) -> &Rc<dyn RuntimeExecutionServices> {
        &self.execution
    }

    pub fn with_parallel_random_scope(mut self) -> crate::BuiltinResult<Self> {
        self.fields_mut().parallel_random_scope = Some(
            crate::builtins::common::random::ParallelRandomScope::new(&self)?,
        );
        Ok(self)
    }

    pub(crate) fn parallel_random_scope(
        &self,
    ) -> Option<&Rc<crate::builtins::common::random::ParallelRandomScope>> {
        self.parallel_random_scope.as_ref()
    }

    pub fn with_selected_graph_program(
        mut self,
        program: crate::execution::DeferredGraphProgram,
    ) -> Self {
        self.fields_mut().selected_graph_program = Some(program);
        self.fields_mut().selected_graph_function_resolver = None;
        self.fields_mut().selected_static_site_resolver = None;
        self.fields_mut().selected_static_caller = None;
        self
    }

    /// Install the selected graph program of an admitted worker graph on a
    /// unit runtime whose static sites and function resolver were bound from
    /// that same admission, keeping them.
    pub fn with_admitted_graph_program(
        mut self,
        program: crate::execution::DeferredGraphProgram,
    ) -> Self {
        self.fields_mut().selected_graph_program = Some(program);
        self
    }

    /// An admitted nested product must not inherit its caller's selected V3
    /// graph authority while its own exact product is being bound.
    pub fn without_selected_graph_program(mut self) -> Self {
        self.fields_mut().selected_graph_program = None;
        self.fields_mut().selected_graph_function_resolver = None;
        self.fields_mut().selected_static_site_resolver = None;
        self.fields_mut().selected_static_caller = None;
        self
    }

    pub fn with_selected_native_route(
        mut self,
        route: Option<Rc<crate::user_functions::SelectedNativeRoute>>,
    ) -> Self {
        self.fields_mut().native_resolution_scope = match route {
            Some(route) => crate::user_functions::NativeResolutionScope::Selected(route),
            None => crate::user_functions::NativeResolutionScope::SelectedClosed,
        };
        self
    }

    pub fn native_resolution_scope(&self) -> &crate::user_functions::NativeResolutionScope {
        &self.native_resolution_scope
    }

    /// Keep compiled and invocation-local resolution, but decline source
    /// discovery in the session loader for this private child.
    #[doc(hidden)]
    pub fn without_session_source_lookup(mut self) -> Self {
        self.fields_mut().session_source_lookup = false;
        self
    }

    pub(crate) fn session_source_lookup_allowed(&self) -> bool {
        self.session_source_lookup
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn with_ordinary_selected_native_route(
        mut self,
        route: Rc<crate::user_functions::SelectedNativeRoute>,
        mex: Rc<crate::foreign::MexRuntimeSession>,
        source_owner: crate::source_context::SelectedProgramSourceOwner,
    ) -> Self {
        self.fields_mut().native_resolution_scope =
            crate::user_functions::NativeResolutionScope::SelectedOrdinary {
                route,
                mex,
                source_owner,
            };
        self
    }

    /// Install a short-lived, already-admitted site resolver for one selected
    /// V3 unit. It is carried by this invocation context, never by bytecode or
    /// a durable definition product.
    pub fn with_selected_static_site_resolver(
        mut self,
        resolver: Rc<SelectedStaticSiteResolver>,
    ) -> Self {
        self.fields_mut().selected_static_site_resolver = Some(resolver);
        self.fields_mut().selected_static_caller = None;
        self
    }

    /// The VM sets this from the exact body it entered; None denotes the
    /// selected script stream, not an arbitrary unnamed function.
    pub fn with_selected_static_caller(mut self, caller: Option<FunctionBindingOrigin>) -> Self {
        self.fields_mut().selected_static_caller = caller;
        self
    }

    pub fn selected_static_caller(&self) -> Option<FunctionBindingOrigin> {
        self.selected_static_caller
    }

    pub fn selected_static_binding(
        &self,
        site: GraphStaticReferenceSite,
    ) -> Result<Option<runmat_value::BoundFunctionBinding>, &'static str> {
        let Some(resolve) = self.selected_static_site_resolver.as_ref() else {
            return Ok(None);
        };
        resolve(self.selected_static_caller, site)
    }

    pub fn has_selected_static_site_resolver(&self) -> bool {
        self.selected_static_site_resolver.is_some()
    }

    pub fn selected_graph_program(&self) -> Option<&crate::execution::DeferredGraphProgram> {
        self.selected_graph_program.as_ref()
    }

    /// Bind Native MIR function IDs through the exact selected registry for
    /// this invocation. Installing a different selected program clears this
    /// resolver, preventing a nested unit from inheriting caller authority.
    pub fn with_selected_graph_function_resolver(
        mut self,
        resolver: Rc<SelectedGraphFunctionResolver>,
    ) -> Self {
        if self.selected_graph_program.is_some() {
            self.fields_mut().selected_graph_function_resolver = Some(resolver);
        }
        self
    }

    pub fn selected_graph_function_binding(
        &self,
        caller: runmat_types::FunctionId,
        identity: &runmat_types::CallableIdentity,
    ) -> Option<SelectedGraphFunction> {
        self.selected_graph_program.as_ref()?;
        self.selected_graph_function_resolver.as_ref()?(caller, identity)
    }

    pub fn has_selected_graph_function_resolver(&self) -> bool {
        self.selected_graph_function_resolver.is_some()
    }

    pub fn service_ports(&self) -> &RuntimeServicePorts {
        &self.services
    }

    /// Publish application-pipe text using this caller's console and allocation
    /// authority. Process owners pass bytes to the caller; they must not retain
    /// a context in an execution service or publish from its worker thread.
    pub fn record_process_console(
        &self,
        stream: crate::console::ConsoleStream,
        text: &str,
    ) -> Result<(), crate::RuntimeError> {
        super::with_original_scope(Some(self), || {
            crate::console::record_console_output(stream, text)
        })?;
        if let Some(host) = self.service_ports().host() {
            host.check_execution()?;
        }
        Ok(())
    }

    /// This restricted view can publish console text, not dispatch source or
    /// foreign calls. Removing its foreign edge must not invalidate the actual
    /// command's device-route evidence as a service reconfiguration would.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn console_scope(&self) -> super::RuntimeConsoleScope {
        let mut context = self.clone();
        let fields = context.fields_mut();
        fields.services = fields.services.clone().without_foreign();
        super::RuntimeConsoleScope::new(context)
    }

    /// Capture the typed constructor instance at call admission. The active
    /// receiver stack is poll-local, while a semantic child may be scheduled
    /// for a later poll. Ordinary methods explicitly clear any inherited seed.
    pub fn with_constructor_receiver_for_method(
        mut self,
        owner: Option<&runmat_types::ClassMethodOwner>,
    ) -> Result<Self, crate::RuntimeError> {
        let Some(owner) = owner else {
            self.fields_mut().constructor_receiver = None;
            return Ok(self);
        };
        if owner.role != runmat_types::ClassMethodRole::Constructor {
            self.fields_mut().constructor_receiver = None;
            return Ok(self);
        }
        self.fields_mut().constructor_receiver = self.capture_constructor_receiver(owner)?;
        Ok(self)
    }

    fn capture_constructor_receiver(
        &self,
        owner: &runmat_types::ClassMethodOwner,
    ) -> Result<Option<crate::execution::RootedValue>, crate::RuntimeError> {
        if owner.is_static {
            return Err(crate::build_runtime_error(
                "a static method cannot own the constructor instance",
            )
            .with_identifier("RunMat:ConstructorOwnerInvalid")
            .build());
        }
        if let Some(receiver) = crate::constructor_receiver_in_context(self, &owner.declaring_class)
        {
            Ok(Some(
                crate::execution::RootedValue::new(receiver)
                    .map_err(|error| error.into_runtime_error())?,
            ))
        } else {
            Ok(self
                .constructor_receiver
                .as_ref()
                .filter(|rooted| {
                    crate::constructor_receiver_matches_class(
                        rooted.value(),
                        &owner.declaring_class,
                    )
                })
                .cloned())
        }
    }

    /// The call-local constructor instance remains rooted by this context.
    pub fn captured_constructor_receiver(&self) -> Option<&runmat_value::Value> {
        self.constructor_receiver
            .as_ref()
            .map(|owner| owner.value())
    }

    /// Select one already-admitted class product for this invocation only.
    /// Sibling futures may retain different revisions without changing the
    /// session's ordinary name-resolved class registry.
    pub fn with_selected_class_projection(
        mut self,
        projection: Rc<crate::class_registry::SelectedClassProjection>,
    ) -> Self {
        self.fields_mut().selected_classes = Some(projection);
        self
    }

    pub fn with_selected_object_class(
        mut self,
        selected: Rc<runmat_value::SelectedObjectClassFacts>,
    ) -> Self {
        self.fields_mut().selected_object_class = Some(selected);
        self
    }

    pub fn selected_object_class(&self) -> Option<&Rc<runmat_value::SelectedObjectClassFacts>> {
        self.selected_object_class.as_ref()
    }

    /// A nested ordinary invocation does not inherit its caller's receiver
    /// facts or one-shot method intent. Selected invocations install their own
    /// checked product before entering the body.
    pub fn without_selected_object_class(mut self) -> Self {
        self.fields_mut().selected_classes = None;
        self.fields_mut().selected_object_class = None;
        self.fields_mut().selected_method_body = None;
        self.fields_mut().selected_method_frame = None;
        self.fields_mut().protected_run_test_hook = None;
        self
    }

    pub(crate) fn selected_class_projection(
        &self,
    ) -> Option<&Rc<crate::class_registry::SelectedClassProjection>> {
        self.selected_classes.as_ref()
    }

    pub fn with_retained_super_constructors(
        mut self,
        bindings: Vec<super::RetainedSuperConstructorBinding>,
        caller_origin: runmat_execution::FunctionBindingOrigin,
    ) -> Result<Self, crate::RuntimeError> {
        for (index, binding) in bindings.iter().enumerate() {
            let valid_target = binding.target.is_admitted_in(&self);
            if !valid_target
                || binding.target.parent() == &binding.requesting_class
                || binding.caller_origin != caller_origin
                || bindings[..index].iter().any(|previous| {
                    previous.requesting_class == binding.requesting_class
                        && previous.target.parent() == binding.target.parent()
                        && previous.caller_origin == binding.caller_origin
                })
            {
                return Err(crate::build_runtime_error(
                    "retained super constructor has invalid or ambiguous authority",
                )
                .with_identifier("RunMat:ConstructorOwnerInvalid")
                .build());
            }
        }
        self.fields_mut().retained_super_constructors = Some(Rc::from(bindings));
        self.fields_mut().retained_super_caller_origin = Some(caller_origin);
        Ok(self)
    }

    /// Select the calling definition, not a same-named later class product.
    pub fn with_retained_super_caller_origin(
        mut self,
        origin: runmat_execution::FunctionBindingOrigin,
    ) -> Self {
        self.fields_mut().retained_super_caller_origin = Some(origin);
        self
    }

    pub(crate) fn with_retained_super_body(
        mut self,
        owner: runmat_types::ClassMethodOwner,
        binding: runmat_value::BoundFunctionBinding,
    ) -> Self {
        self.fields_mut().retained_super_body = Some((owner, binding));
        self
    }

    /// Consume the exact superclass-body intent before entering a child
    /// executor. A sibling or nested ordinary constructor cannot inherit it.
    pub fn take_retained_super_body_for(
        mut self,
        binding: &runmat_value::BoundFunctionBinding,
    ) -> Result<(Self, Option<runmat_types::ClassMethodOwner>), crate::RuntimeError> {
        match self.fields_mut().retained_super_body.take() {
            None => Ok((self, None)),
            Some((owner, expected)) if &expected == binding => Ok((self, Some(owner))),
            Some(_) => Err(crate::build_runtime_error(
                "superclass-body dispatch selected a different definition",
            )
            .with_identifier("RunMat:ConstructorOwnerInvalid")
            .build()),
        }
    }

    pub(crate) fn retained_super_constructor(
        &self,
        requesting_class: &runmat_types::ClassIdentity,
        super_class: &runmat_types::ClassIdentity,
    ) -> Result<Option<&super::RetainedSuperConstructorBinding>, crate::RuntimeError> {
        let Some(bindings) = &self.retained_super_constructors else {
            return Ok(None);
        };
        let selected = self.retained_super_caller_origin.and_then(|caller_origin| {
            bindings
                .iter()
                .find(|binding| binding.matches(caller_origin, requesting_class, super_class))
        });
        if selected.is_none() {
            return Err(crate::build_runtime_error(
                "retained superclass call has no exact admitted target for its caller",
            )
            .with_identifier("RunMat:ConstructorOwnerInvalid")
            .build());
        }
        Ok(selected)
    }

    /// Numeric presentation policy for this invocation. Ordinary frames use
    /// the session owner; an authored display capture has its own format.
    pub fn display_format_owner(&self) -> &runmat_value::DisplayFormatOwner {
        self.formatted_display_scope
            .as_ref()
            .map_or(&self.state.display_format, |scope| &scope.owner)
    }

    /// A continuation-local display and console selection for an authored
    /// method. Retain the exact call owners, but do not put this capture on
    /// a parent or sibling invocation's console projection.
    pub(crate) fn with_formatted_display_capture(
        &self,
        presentation: runmat_value::DisplayPresentation,
        authority: &super::host_allocation::CapturedHostAllocation,
    ) -> Result<(PreparedRuntimeScope, crate::console::CaptureLease), crate::RuntimeError> {
        use super::host_allocation::{HostAllocationError, HostAllocationPlan};
        use runmat_value::DisplayFormatOwner;

        const NAME: &str = "formattedDisplayText";
        // This bounds chains of authored dispatch interleaved with capture;
        // it does not change recursion for ordinary user function calls.
        const MAX_CAPTURE_DEPTH: u8 = 32;
        let depth = self
            .formatted_display_scope
            .as_ref()
            .map_or(0, |scope| scope.depth);
        if depth >= MAX_CAPTURE_DEPTH {
            return Err(crate::build_runtime_error(
                "formattedDisplayText: authored display capture nesting limit exceeded",
            )
            .with_builtin(NAME)
            .with_identifier("RunMat:formattedDisplayText:RecursionLimit")
            .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
            .build());
        }
        let admission = |cause| crate::console::console_admission(Some(self), cause);
        authority.check(self).map_err(admission)?;
        let owner = if authority.is_managed() {
            let bytes = u64::try_from(DisplayFormatOwner::admitted_requested_bytes())
                .map_err(|_| admission(HostAllocationError::Overflow))?;
            let retained =
                HostAllocationPlan::retained_exact_output_bytes(bytes, 1).map_err(admission)?;
            let receipt = authority
                .admit(
                    self,
                    HostAllocationPlan::new(0, retained).map_err(admission)?,
                )
                .map_err(admission)?
                .ok_or_else(|| admission(HostAllocationError::MissingManagedOwner))?;
            let permit = receipt.output_permit(self).map_err(admission)?;
            let owner = DisplayFormatOwner::try_admit_presentation(presentation, &permit)
                .map_err(|cause| admission(cause.into()))?;
            receipt.checkpoint(self).map_err(admission)?;
            owner
        } else {
            DisplayFormatOwner::with_presentation(presentation)
        };
        let parent = self.clone().with_selected_builtin_output_projection();
        let mut scope = parent.prepare_poll_scope_with_console(
            super::scope::PollConsoleScope::Isolated,
            Some(authority),
        )?;
        let child = scope.selected_context_mut();
        child.fields_mut().formatted_display_scope = Some(FormattedDisplayScope {
            owner,
            depth: depth + 1,
        });
        let capture = crate::console::ConsoleCaptureProjection::begin(
            &child.console_capture_projection,
            child,
        )
        .map_err(|error| crate::console::console_admission(Some(self), error))?;
        authority.check(self).map_err(admission)?;
        Ok((scope, capture))
    }

    /// Start a command with its own figure-change receipt. Clones made by
    /// nested calls share it; previously selected callbacks retain theirs.
    pub fn with_fresh_plot_receipts(self) -> Self {
        #[cfg(feature = "plot-core")]
        {
            let mut context = self;
            context.fields_mut().plot_receipts = Default::default();
            context
        }
        #[cfg(not(feature = "plot-core"))]
        {
            self
        }
    }

    pub fn with_command_profiling(mut self, receipt: CommandProfilingReceipt) -> Self {
        self.fields_mut().command_profiling = Some(receipt);
        self
    }

    pub fn with_command_device_provider(
        mut self,
        provider: Option<&'static dyn runmat_accelerate_api::AccelProvider>,
    ) -> Self {
        self.fields_mut().command_device_provider = provider;
        self.fields_mut().command_device_access = provider
            .and_then(|provider| provider.wgpu_device_access())
            .cloned();
        self
    }

    pub fn command_device_provider(
        &self,
    ) -> Option<&'static dyn runmat_accelerate_api::AccelProvider> {
        self.command_device_provider
    }

    pub fn command_device_access(&self) -> Option<&runmat_accelerate_api::WgpuDeviceAccess> {
        self.command_device_access.as_ref()
    }

    /// Select an exact queue-admission origin, including an explicit unknown
    /// origin that must mask any later drainer's command.
    pub(crate) fn with_cleanup_command_origin(
        mut self,
        origin: Option<CommandProfilingReceipt>,
    ) -> Self {
        self.fields_mut().command_profiling = origin;
        self
    }

    pub(crate) fn for_interrupted_cleanup(self) -> Self {
        let token = self.cancellation().for_interrupted_cleanup();
        let mut callback = self.with_cancellation_token(token);
        // The interrupted frame closes before the host drains its callback.
        // Keep the session base workspace and the closure's lexical captures.
        let fields = callback.fields_mut();
        fields.services = fields.services.clone().without_workspace();
        fields.interrupted_cleanup = true;
        callback
    }

    /// The callback can run after its original VM driver retired.
    pub fn is_interrupted_cleanup(&self) -> bool {
        self.interrupted_cleanup
    }

    pub(crate) fn with_cleanup_completion(
        mut self,
        completion: Option<
            crate::builtins::introspection::on_cleanup::lifecycle::registry::CleanupCompletionId,
        >,
    ) -> Self {
        self.fields_mut().cleanup_completion = completion;
        self
    }

    pub(crate) fn cleanup_completion(
        &self,
    ) -> Option<crate::builtins::introspection::on_cleanup::lifecycle::registry::CleanupCompletionId>
    {
        self.cleanup_completion
    }

    pub fn command_profiling(&self) -> Option<&CommandProfilingReceipt> {
        self.command_profiling.as_ref()
    }

    #[cfg(feature = "plot-core")]
    pub(crate) fn plot_receipts(&self) -> &crate::builtins::plotting::state::FigureReceiptOwner {
        &self.plot_receipts
    }

    pub(crate) fn state(&self) -> &Rc<RuntimeContextState> {
        &self.state
    }

    pub(crate) fn cleanup_registry(
        &self,
    ) -> Option<Rc<crate::builtins::introspection::on_cleanup::lifecycle::registry::CleanupRegistry>>
    {
        self.state
            .cleanup_registry
            .try_borrow()
            .ok()?
            .as_ref()?
            .upgrade()
    }

    /// Read one value from this exact session's global namespace without
    /// relying on ambient runtime activation.
    pub fn session_global_value(
        &self,
        name: &str,
    ) -> Result<Option<runmat_value::Value>, crate::RuntimeError> {
        self.state
            .session_variables
            .try_borrow()
            .map(|variables| variables.global_value(name))
            .map_err(|error| {
                crate::runtime_error::semantic_error(
                    "RunMat:Workspace:GlobalBorrow",
                    format!("session-global workspace read is reentrant: {error}"),
                )
            })
    }

    /// Read a legacy slot from this selected session, not from ambient state
    /// or a coincidentally named `var_N` global.
    pub fn session_global_slot_value(
        &self,
        slot: usize,
    ) -> Result<Option<runmat_value::Value>, crate::RuntimeError> {
        self.session_variable_authority().global_slot(slot)
    }

    /// Enumerate this exact session's global namespace without relying on
    /// ambient runtime activation.
    pub fn session_global_names(&self) -> Result<Vec<String>, crate::RuntimeError> {
        self.state
            .session_variables
            .try_borrow()
            .map(|variables| variables.global_names())
            .map_err(|error| {
                crate::runtime_error::semantic_error(
                    "RunMat:Workspace:GlobalBorrow",
                    format!("session-global workspace read is reentrant: {error}"),
                )
            })
    }

    pub fn session_variable_authority(
        &self,
    ) -> crate::workspace::session::SessionVariableAuthority {
        crate::workspace::session::SessionVariableAuthority::new(&self.state)
    }

    pub(super) fn state_identity(&self) -> *const RuntimeContextState {
        Rc::as_ptr(&self.state)
    }

    pub fn local_identity(&self) -> RuntimeContextLocalId {
        self.state.local_identity
    }

    /// Restrict the selected dense-EVD owner in an immutable invocation clone.
    /// Current controlled kernels run sequentially within this upper bound.
    /// This narrow host prerequisite is not a session-wide thread setting and
    /// does not control other numerical domains, workers, providers or BLAS APIs.
    pub fn with_dense_evd_thread_limit(mut self, limit: super::NumericalThreadLimit) -> Self {
        self.fields_mut().dense_evd_thread_limit = Some(
            self.dense_evd_thread_limit
                .map_or(limit, |prior| prior.restrict(limit)),
        );
        self
    }

    pub fn dense_evd_thread_limit(&self) -> Option<super::NumericalThreadLimit> {
        match (
            self.dense_evd_thread_limit,
            self.state.computational_threads.get().requested(),
        ) {
            (Some(host), Some(session)) => Some(host.restrict(session)),
            (host, session) => host.or(session),
        }
    }

    /// Install the current build's supported session numerical policy once.
    /// Selected OpenBLAS exposes its configured maximum on sequential and
    /// pthreads builds. Accelerate exposes a known maximum when initialized
    /// in its single-thread model.
    /// This never changes the unconfigured numerical backend or grants.
    pub fn initialize_computational_thread_policy(&self) {
        let mut policy = self.state.computational_threads.get();
        policy.initialize();
        self.state.computational_threads.set(policy);
    }

    /// Start a job worker's session with `limit` computational threads
    /// (MATLAB cluster `NumThreads`), as `maxNumCompThreads(limit)` would.
    pub fn start_with_computational_threads(&self, limit: super::NumericalThreadLimit) {
        let mut policy = self.state.computational_threads.get();
        policy.start_with(limit);
        self.state.computational_threads.set(policy);
    }

    pub fn computational_thread_maximum(&self) -> Option<u32> {
        self.state
            .computational_threads
            .get()
            .current_for_host(self.dense_evd_thread_limit)
            .map(super::NumericalThreadLimit::maximum)
    }

    #[cfg(all(
        feature = "blas-lapack",
        not(target_arch = "wasm32"),
        target_os = "macos"
    ))]
    pub(crate) fn captured_single_threaded_blas_default(&self) -> bool {
        self.state
            .computational_threads
            .get()
            .captured_single_threaded_default()
    }

    /// `None` restores the supported automatic selection. A missing current
    /// value refuses the entire update; no previous count is manufactured.
    pub fn select_computational_threads(
        &self,
        request: Option<super::NumericalThreadLimit>,
    ) -> Option<u32> {
        if self.dense_evd_thread_limit.is_some_and(|host| {
            request.is_some_and(|requested| requested.maximum() > host.maximum())
        }) {
            return None;
        }
        let mut policy = self.state.computational_threads.get();
        let previous = policy.select(request, self.dense_evd_thread_limit)?;
        self.state.computational_threads.set(policy);
        Some(previous.maximum())
    }
    pub(crate) fn gpu_device_session_key(&self) -> u64 {
        self.state.local_identity.0
    }

    pub(in crate::context) fn capture_host_allocation_context(
        &self,
    ) -> Option<super::host_allocation::HostAllocationContext> {
        Some(super::host_allocation::HostAllocationContext::new(
            Rc::clone(&self.state),
            Rc::clone(&self.cancellation),
            Rc::clone(self.services.parallel()?),
        ))
    }

    pub(in crate::context) fn capture_host_effect_stage_authority(
        &self,
    ) -> super::host_effect::HostEffectStageAuthority {
        super::host_effect::HostEffectStageAuthority::new(
            Rc::clone(&self.state),
            Rc::clone(&self.cancellation),
            Rc::clone(&self.execution),
            self.program_revision.clone(),
            self.services.placement().cloned(),
            self.services.host_effect_resources().cloned(),
            self.services.parallel().cloned(),
        )
    }

    /// Process-local, non-serialized authority for this session's lifetime.
    /// Values and foreign registries must retain only a weak copy.
    pub(crate) fn session_lease(&self) -> std::sync::Weak<()> {
        Arc::downgrade(&self.state.session_lease)
    }

    /// Carries the session check across the executor boundary without
    /// exposing the session's lease. The executor still validates the body.
    pub fn admits_local_bound_function(
        &self,
        binding: &runmat_value::BoundFunctionBinding,
    ) -> bool {
        binding.authority.admits_local(&self.session_lease())
    }

    #[cfg(feature = "plot-core")]
    #[cfg_attr(not(feature = "app-ui"), allow(dead_code))] // used by the app-ui constructors
    pub(crate) fn app_control_receivers(&self) -> &runmat_value::GraphicsReceiverIssuer {
        &self.state.app_control_receivers
    }

    #[cfg(feature = "plot-core")]
    pub(crate) fn figure_inspector_panel(&self) -> std::rc::Weak<()> {
        self.state.figure_inspector_panel.borrow().clone()
    }

    #[cfg(feature = "plot-core")]
    pub(crate) fn replace_figure_inspector_panel(
        &self,
        expected: &std::rc::Weak<()>,
        panel: &Rc<()>,
    ) -> bool {
        let mut current = self.state.figure_inspector_panel.borrow_mut();
        if !current.ptr_eq(expected) {
            return false;
        }
        *current = Rc::downgrade(panel);
        true
    }

    #[cfg(feature = "plot-core")]
    pub(crate) fn prune_revoked_graphics_values(&self) {
        let managed_backing = {
            let values = self.state.graphics_values.borrow();
            if values.is_empty() {
                return;
            }
            values.is_managed()
        };
        if !managed_backing
            && matches!(
                super::host_allocation::HostAllocationReceipt::policy(Some(self)),
                Ok(super::host_allocation::HostAllocationPolicy::Unbounded)
            )
        {
            let retired = {
                let mut values = self.state.graphics_values.borrow_mut();
                values.take_revoked_ordinary()
            };
            drop(retired);
            return;
        }
        self.prune_graphics_values_without_admission();
    }

    #[cfg(feature = "plot-core")]
    fn prune_graphics_values_without_admission(&self) {
        // Detach one root at a time without a temporary allocation. A foreign
        // finalizer may reenter this owner or plotting, so no value is dropped
        // while the root-map borrow is held. New slots issued by a reentrant
        // finalizer belong to that later mutation, not this retirement pass.
        // This fallback preserves physical retirement after cancellation or
        // under finite authority without inventing permission for a Vec. It
        // remains O(capacity * (revoked roots + 1)); a pre-admitted retired carrier
        // is required before claiming a linear finite cleanup route.
        let last_slot = self.state.graphics_values.borrow().keys().max().copied();
        let Some(last_slot) = last_slot else {
            return;
        };
        loop {
            let retired = {
                let mut values = self.state.graphics_values.borrow_mut();
                let slot = values.iter().find_map(|(&slot, root)| {
                    (slot <= last_slot && !root.live.load(std::sync::atomic::Ordering::Acquire))
                        .then_some(slot)
                });
                slot.and_then(|slot| values.remove(&slot))
            };
            match retired {
                Some(root) => drop(root),
                None => break,
            }
        }
    }

    /// Retire only this session's application data after its active work
    /// has stopped, leaving any surviving graphics and other sessions alone.
    #[cfg(feature = "plot-core")]
    #[doc(hidden)]
    pub fn retire_graphics_app_data(&self) {
        use super::GraphicsAppDataState;
        if self
            .state
            .graphics_app_data
            .replace(GraphicsAppDataState::Retired)
            == GraphicsAppDataState::Populated
        {
            crate::builtins::plotting::state::app_data::retire_session(self.local_identity());
            self.prune_graphics_values_without_admission();
        }
    }

    #[cfg(feature = "plot-core")]
    pub(crate) fn retain_graphics_value(
        &self,
        slot: u64,
        root: crate::builtins::plotting::state::callbacks::GraphicsValueRoot,
    ) {
        let (retired, replaced) = {
            let mut values = self.state.graphics_values.borrow_mut();
            let retired = values.take_revoked_ordinary();
            let replaced = values.insert_ordinary(slot, root);
            (retired, replaced)
        };
        drop(replaced);
        drop(retired);
    }

    #[cfg(feature = "plot-core")]
    pub(crate) fn graphics_value(&self, slot: u64) -> Option<runmat_value::Value> {
        let value = self
            .state
            .graphics_values
            .borrow()
            .get(&slot)
            .map(|root| root.value.clone());
        self.prune_revoked_graphics_values();
        value
    }

    #[cfg(all(test, feature = "plot-core"))]
    pub(crate) fn plot_callback_root_count(&self) -> usize {
        let (retired, count) = {
            let mut values = self.state.graphics_values.borrow_mut();
            let retired = values.take_revoked_ordinary();
            (retired, values.len())
        };
        drop(retired);
        count
    }

    #[cfg(feature = "plot-core")]
    pub(crate) fn prepare_plot_behavior(&self, slot: u64) -> crate::BuiltinResult<Option<Self>> {
        let authority = {
            let values = self.state.graphics_values.borrow();
            let root = values
                .get(&slot)
                .filter(|root| root.live.load(std::sync::atomic::Ordering::Acquire))
                .ok_or_else(|| {
                    crate::build_runtime_error("graphics callback root has retired")
                        .with_identifier("RunMat:graphics:CallbackSourceRetired")
                        .build()
                })?;
            root.behavior_authority.clone()
        };
        authority
            .map(|authority| (authority.get().authority)(self))
            .transpose()
    }

    #[cfg(feature = "plot-core")]
    pub(crate) fn plot_behavior_source(&self, slot: u64) -> Option<String> {
        let values = self.state.graphics_values.borrow();
        let root = values.get(&slot)?;
        match &root.value {
            runmat_value::Value::String(text) => text.as_str().map(str::to_owned),
            // Optional diagnostic source is not executable authority.
            runmat_value::Value::CharArray(chars) => chars.try_row_string().unwrap_or_default(),
            _ => None,
        }
    }

    #[cfg(all(feature = "plot-core", any(test, feature = "app-ui")))]
    pub(crate) fn retain_prepared_plot_behavior_source(
        &self,
        slot: u64,
        source: super::SessionSourceEvaluation,
    ) -> crate::BuiltinResult<()> {
        let mut values = self.state.graphics_values.borrow_mut();
        let root = values
            .get_mut(&slot)
            .filter(|root| {
                root.live.load(std::sync::atomic::Ordering::Acquire)
                    && root.behavior_authority.is_some()
                    && root.behavior_source.is_none()
                    && source.session() == self.local_identity()
            })
            .ok_or_else(|| {
                crate::build_runtime_error("graphics callback cannot retain this source authority")
                    .with_identifier("RunMat:graphics:CallbackSource")
                    .build()
            })?;
        root.behavior_source = Some(Box::new(source));
        Ok(())
    }

    #[cfg(all(feature = "plot-core", any(test, feature = "app-ui")))]
    pub(crate) fn prepared_plot_behavior_source(
        &self,
        slot: u64,
    ) -> crate::BuiltinResult<Option<super::SessionSourceEvaluation>> {
        let values = self.state.graphics_values.borrow();
        let root = values
            .get(&slot)
            .filter(|root| root.live.load(std::sync::atomic::Ordering::Acquire))
            .ok_or_else(|| {
                crate::build_runtime_error("graphics callback root has retired")
                    .with_identifier("RunMat:graphics:CallbackSourceRetired")
                    .build()
            })?;
        Ok(root.behavior_source.as_deref().cloned())
    }

    /// Invalidate only this session's staged host-effect invocations when its
    /// installed resource authority changes. Shared ledger owners remain
    /// usable by other sessions and retain prior physical output charges.
    pub fn invalidate_host_effect_session_authority(&self) {
        self.state
            .host_effect_generation
            .fetch_add(1, Ordering::AcqRel);
    }

    pub(crate) fn host_effect_session_generation(&self) -> (Arc<AtomicU64>, u64) {
        let owner = self.state.host_effect_generation.clone();
        let generation = owner.load(Ordering::Acquire);
        (owner, generation)
    }

    pub(crate) fn register_session_resource_cleanup(&self, cleanup: impl FnOnce() + 'static) {
        self.state
            .resource_cleanup
            .0
            .borrow_mut()
            .push(Box::new(cleanup));
    }

    /// A standalone worker invocation owns newly created, untransferred
    /// resources. Ordinary interactive sessions do not select this policy.
    #[cfg(target_arch = "wasm32")]
    pub fn enable_worker_invocation_resources(&self) {
        self.state.worker_invocation_resources.set(true);
    }

    /// Non-owning proof check for the fresh invocation's context and execution
    /// roots. Evaluate after dropping every invocation-owned strong handle.
    #[cfg(target_arch = "wasm32")]
    pub fn worker_invocation_retirement_check(&self) -> impl Fn() -> bool {
        let state = Rc::downgrade(&self.state);
        let execution = Rc::downgrade(&self.execution);
        move || state.strong_count() == 0 && execution.strong_count() == 0
    }

    #[cfg(target_arch = "wasm32")]
    pub fn collect_retired_worker_values() -> Result<(), crate::RuntimeError> {
        runmat_gc::gc_collect_major().map(|_| ()).map_err(|error| {
            crate::build_runtime_error("worker GC retirement failed")
                .with_identifier("RunMat:RuntimeContext:WorkerGcRetirement")
                .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
                .with_source(error)
                .build()
        })
    }

    /// Call only after foreground execution, cleanup callbacks and local child
    /// frames have retired. The same registered owners also run on state drop.
    #[cfg(target_arch = "wasm32")]
    pub fn retire_worker_invocation_resources(&self) {
        if !self.state.worker_invocation_resources.get() {
            return;
        }
        loop {
            let cleanups = std::mem::take(&mut *self.state.resource_cleanup.0.borrow_mut());
            if cleanups.is_empty() {
                break;
            }
            for cleanup in cleanups {
                cleanup();
            }
        }
    }

    pub fn cancellation(&self) -> CancellationToken {
        self.cancellation.borrow().clone()
    }

    /// Bind lifecycle cancellation until the returned scope retires. This
    /// shares only the token slot, not workspace values or context projections.
    pub fn scoped_cancellation_token(
        &self,
        token: CancellationToken,
    ) -> super::RuntimeCancellationScope {
        super::RuntimeCancellationScope::new(Rc::clone(&self.cancellation), token)
    }

    pub(crate) fn cancellation_context(&self) -> super::RuntimeCancellationContext {
        super::RuntimeCancellationContext::new(self.cancellation(), self.state.clone())
    }

    /// Bound live function frames independently of the diagnostic stack limit.
    /// The caller keeps its own depth when the child returns or is cancelled.
    pub fn enter_semantic_function(mut self) -> Result<Self, crate::RuntimeError> {
        const MAX_DEPTH: usize = 1024;
        if self.semantic_depth >= MAX_DEPTH {
            return Err(crate::build_runtime_error(format!(
                "Maximum recursion limit of {MAX_DEPTH} reached."
            ))
            .with_identifier("MATLAB:recursionLimit")
            .build());
        }
        self.fields_mut().semantic_depth += 1;
        Ok(self)
    }

    /// Project the selected call's arity without changing sibling futures or
    /// the parent invocation. The VM/native caller owns the actual counts.
    pub fn with_invocation_arity(mut self, arity: RuntimeInvocationArity) -> Self {
        self.fields_mut().invocation_arity = Some(arity);
        self
    }

    pub fn invocation_arity(&self) -> Option<RuntimeInvocationArity> {
        self.invocation_arity
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn mex_callback_ancestry(&self) -> crate::foreign::MexCallbackAncestry {
        self.mex_callback_ancestry
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn with_mex_callback_ancestry(
        mut self,
        ancestry: crate::foreign::MexCallbackAncestry,
    ) -> Self {
        self.fields_mut().mex_callback_ancestry = ancestry;
        self
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn python_reentry_for(
        &self,
        session: &runmat_python::PythonSession,
    ) -> Option<&runmat_python::PythonReentryAuthority> {
        self.python_reentry.as_deref().and_then(|lineage| {
            lineage.newest_for(|authority| session.owns_reentry_authority(authority))
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn with_python_reentry(
        mut self,
        authority: runmat_python::PythonReentryAuthority,
    ) -> Self {
        self.fields_mut().python_reentry =
            Some(super::foreign_callback_lineage::CallbackLineage::push(
                self.fields_mut().python_reentry.take(),
                authority,
            ));
        self
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn java_reentry_for(
        &self,
        lane: &runmat_java::JavaLane,
    ) -> Option<&runmat_java::JavaReentryAuthority> {
        self.java_reentry.as_deref().and_then(|lineage| {
            lineage.newest_for(|authority| lane.owns_reentry_authority(authority))
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn with_java_reentry(
        mut self,
        authority: runmat_java::JavaReentryAuthority,
    ) -> Self {
        self.fields_mut().java_reentry =
            Some(super::foreign_callback_lineage::CallbackLineage::push(
                self.fields_mut().java_reentry.take(),
                authority,
            ));
        self
    }

    /// Carry only callback ancestry into a newly allocated child session.
    /// The child keeps its own execution and cancellation owners; this is not
    /// the same-owner invocation projection used for captured callback targets.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn try_inherit_foreign_callback_lineage_for_child(
        mut self,
        parent: &RuntimeContext,
    ) -> Option<Self> {
        if self.local_identity() == parent.local_identity()
            || Rc::ptr_eq(&self.execution, &parent.execution)
            || Rc::ptr_eq(&self.cancellation, &parent.cancellation)
        {
            return None;
        }
        self.fields_mut().mex_callback_ancestry = parent.mex_callback_ancestry;
        self.fields_mut().python_reentry = parent.python_reentry.clone();
        self.fields_mut().java_reentry = parent.java_reentry.clone();
        Some(self)
    }

    /// Project the current command's revocable callback and execution facts
    /// onto a captured target. The target retains its code, source, policy,
    /// foreign and base-workspace ports, and language owner. The workspace
    /// frame belongs to the physical caller invocation, not the registration:
    /// a callback registered in an earlier frame must not reenter that frame
    /// after it closes. An older registration must not reuse stale
    /// cancellation, profiling, device or native-placement authority.
    pub fn try_with_inherited_callback_invocation_authority_from(
        mut self,
        parent: &RuntimeContext,
    ) -> Option<Self> {
        if self.local_identity() != parent.local_identity() {
            return None;
        }
        let fields = self.fields_mut();
        let services = fields.services.clone();
        fields.services = match parent.services.workspace() {
            Some(workspace) => services.with_workspace(Rc::clone(workspace)),
            None => services.without_workspace(),
        };
        self.fields_mut().execution = Rc::clone(&parent.execution);
        self.fields_mut().cancellation = Rc::clone(&parent.cancellation);
        self.fields_mut().interrupted_cleanup = parent.interrupted_cleanup;
        self.fields_mut().suppress_value_tracing |= !parent.allows_value_tracing();
        // Code and binding owners belong to the retained target; the live
        // environment and debug ancestry belong to its physical caller.
        self.fields_mut().environment = Rc::clone(&parent.environment);
        self.fields_mut().debug_projection = parent.debug_projection.clone();
        self.fields_mut().debugger_observation = parent.debugger_observation;
        self.fields_mut().debugger_parent_can_catch = parent.debugger_parent_can_catch;
        self.fields_mut().command_profiling = parent.command_profiling.clone();
        // Differentiation belongs to the physical callback invocation. A
        // retained target must neither reuse a completed tape nor lose the
        // current one when the VM polls it as a separate continuation.
        self.fields_mut().tape_poll_authority = parent.tape_poll_authority.clone();
        if self.services.same_device_route_owners(&parent.services) {
            self.fields_mut().command_device_provider = parent.command_device_provider;
            self.fields_mut().command_device_access = parent.command_device_access.clone();
        } else {
            if let Some(owner) = &self.command_profiling {
                owner.mark_unproven_device_route();
            }
            self.fields_mut().command_device_provider = None;
            self.fields_mut().command_device_access = None;
        }
        self.fields_mut().native_invocation_lineage = parent.native_invocation_lineage.clone();
        self.fields_mut().invocation_arity = None;
        self.fields_mut().prepared_host_execution = None;
        self.fields_mut().vm_fusion_host_route = None;
        self.fields_mut().native_region_host_route = None;
        self.fields_mut().vm_fusion_selected_binding = None;
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.fields_mut().mex_callback_ancestry = parent.mex_callback_ancestry;
            self.fields_mut().mex_driver_lineage = parent.mex_driver_lineage.clone();
            self.fields_mut().python_reentry = parent.python_reentry.clone();
            self.fields_mut().java_reentry = parent.java_reentry.clone();
        }
        Some(self)
    }

    /// Seed a checked logical MEX ancestry in host integration tests. The
    /// ordinary invocation and wire paths cannot construct an unchecked fact.
    #[cfg(all(feature = "interaction-test-hooks", not(target_arch = "wasm32")))]
    #[doc(hidden)]
    pub fn with_test_mex_callback_ancestry_depth(mut self, depth: u16) -> Option<Self> {
        self.fields_mut().mex_callback_ancestry =
            crate::foreign::MexCallbackAncestry::from_wire(depth)?;
        Some(self)
    }

    /// Create work accounting for this invocation generation. The adapter
    /// owns the quantum and the actual scheduling primitive.
    pub fn cpu_cooperation(&self) -> crate::execution::CpuCooperationBudget {
        crate::execution::CpuCooperationBudget::new(self.execution.clone(), self.cancellation())
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancellation.borrow().is_cancelled()
    }

    /// Why this invocation must stop, read without copying its token.
    pub fn stop_reason(&self) -> Option<runmat_execution::CancellationReason> {
        self.cancellation.borrow().stop_reason()
    }

    /// Retain this exact invocation generation for ongoing work. Unlike a
    /// fresh invocation, all selected host/VM/native projections stay intact.
    /// The independent slot cannot observe a caller's later lifecycle rebind.
    pub(crate) fn with_pinned_cancellation(mut self) -> Self {
        let cancellation = self.cancellation();
        self.fields_mut().cancellation = Rc::new(RefCell::new(cancellation));
        self
    }

    /// Bind a fresh invocation generation while retaining the session's
    /// language state and services. Previously cloned contexts stay bound to
    /// their own invocation generation.
    pub fn with_cancellation_token(mut self, cancellation: CancellationToken) -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.fields_mut().mex_driver_lineage = None;
        }
        self.fields_mut().profiler_parent = None;
        self.fields_mut().cancellation = Rc::new(RefCell::new(cancellation));
        self.fields_mut().prepared_host_execution = None;
        self.fields_mut().vm_fusion_host_route = None;
        self.fields_mut().native_region_host_route = None;
        self.fields_mut().vm_fusion_selected_binding = None;
        self
    }

    /// Install an exact VM-selected host route on one instruction's context.
    /// It never changes provider availability or a separate invocation.
    pub fn with_vm_fusion_host_route(mut self, route: Option<super::VmFusionHostRoute>) -> Self {
        self.fields_mut().prepared_host_execution = None;
        self.fields_mut().vm_fusion_host_route = route;
        self.fields_mut().native_region_host_route = None;
        self.fields_mut().vm_fusion_selected_binding = None;
        self
    }

    pub fn without_vm_fusion_host_route(mut self) -> Self {
        if self.prepared_host_execution.is_none()
            && self.vm_fusion_host_route.is_none()
            && self.native_region_host_route.is_none()
            && self.vm_fusion_selected_binding.is_none()
        {
            return self;
        }
        self.fields_mut().prepared_host_execution = None;
        self.fields_mut().vm_fusion_host_route = None;
        self.fields_mut().native_region_host_route = None;
        self.fields_mut().vm_fusion_selected_binding = None;
        self
    }

    pub fn vm_fusion_host_route(&self) -> Option<&super::VmFusionHostRoute> {
        self.vm_fusion_host_route.as_ref()
    }

    /// Scope one selected native occurrence, never an ambient host policy.
    pub fn with_native_region_host_route(mut self, route: super::NativeRegionHostRoute) -> Self {
        self.fields_mut().prepared_host_execution = None;
        self.fields_mut().vm_fusion_host_route = None;
        self.fields_mut().vm_fusion_selected_binding = None;
        self.fields_mut().native_region_host_route = Some(route);
        self
    }

    pub fn native_region_host_route(&self) -> Option<&super::NativeRegionHostRoute> {
        self.native_region_host_route.as_ref()
    }

    pub(crate) fn with_prepared_host_execution(
        mut self,
        proof: Option<super::preparation::PreparedHostExecution>,
    ) -> Self {
        self.fields_mut().prepared_host_execution = proof;
        self
    }

    pub(crate) fn prepared_host_execution(
        &self,
    ) -> Option<&super::preparation::PreparedHostExecution> {
        self.prepared_host_execution.as_ref()
    }

    /// The dispatcher projects its actual selected canonical binding into
    /// the call context. Legacy invocations never inherit a sibling identity.
    pub(crate) fn with_vm_fusion_selected_binding(
        mut self,
        binding: Option<runmat_builtins::BuiltinBindingIdentity>,
    ) -> Self {
        self.fields_mut().prepared_host_execution = None;
        if self.vm_fusion_selected_binding.is_some() {
            // An inner canonical invocation may select the same binding, but
            // it cannot certify the enclosing VM instruction's host branch.
            self.fields_mut().vm_fusion_host_route = None;
            self.fields_mut().native_region_host_route = None;
        }
        self.fields_mut().vm_fusion_selected_binding = binding;
        self
    }

    pub(crate) fn vm_fusion_selected_binding(
        &self,
    ) -> Option<runmat_builtins::BuiltinBindingIdentity> {
        self.vm_fusion_selected_binding
    }

    pub(crate) fn replace_cancellation_token(
        &self,
        cancellation: CancellationToken,
    ) -> CancellationToken {
        self.cancellation.replace(cancellation)
    }

    pub fn program_revision(&self) -> Option<&runmat_execution::ProgramRevision> {
        self.program_revision.as_deref()
    }

    pub(in crate::context) fn program_revision_owner(
        &self,
    ) -> Option<&Arc<runmat_execution::ProgramRevision>> {
        self.program_revision.as_ref()
    }

    /// Issue session-local source leases for a complete immutable program.
    /// No caller-provided numeric source identity is imported into the issuer.
    pub fn with_program_sources(
        self,
        records: impl IntoIterator<Item = crate::source_context::ProgramSourceRecord>,
    ) -> Result<Self, crate::source_context::ProgramSourceBindingError> {
        let binding = crate::source_context::bind_program_sources(&self, records)?;
        Ok(self.with_bound_program_sources(binding))
    }

    /// Project one already-issued source into a new selected invocation
    /// without allocating a second session source identity.
    pub fn with_existing_program_source(
        self,
        ordinal: runmat_types::ProgramSourceId,
        lease: crate::source_context::RuntimeSourceLease,
    ) -> Result<Self, crate::source_context::ProgramSourceBindingError> {
        let binding = crate::source_context::bind_existing_program_source(&self, ordinal, lease)?;
        Ok(self.with_bound_program_sources(binding))
    }

    fn with_bound_program_sources(
        self,
        binding: crate::source_context::ProgramSourceBinding,
    ) -> Self {
        self.with_selected_program_source_binding(Rc::new(binding))
    }

    /// Reuse an already-issued, admitted source table for an exact selected
    /// invocation or its orderly cleanup. This never allocates source IDs.
    pub(crate) fn with_selected_program_source_binding(
        mut self,
        binding: Rc<crate::source_context::ProgramSourceBinding>,
    ) -> Self {
        self.fields_mut().program_sources = Some(binding);
        self.fields_mut().source_current = Some(super::poll_projection::PollProjection::legacy(
            crate::source_context::SourceCurrentProjection::new(None),
        ));
        self.fields_mut().source_selection = InvocationSourceSelection::Inherited;
        let catalog = self.state.source.borrow().catalog.clone();
        self.fields_mut().source_catalog_view =
            Some(super::poll_projection::PollProjection::legacy(
                crate::source_context::SourceCatalogProjection::new(catalog),
            ));
        self
    }

    pub fn portable_program_source_map(&self) -> Option<&runmat_execution::ExecutableSourceMapV2> {
        self.program_sources
            .as_ref()
            .and_then(|binding| binding.portable_map())
            .map(|map| map.as_ref())
    }

    pub(crate) fn selected_program_source_binding(
        &self,
    ) -> Option<Rc<crate::source_context::ProgramSourceBinding>> {
        self.program_sources.as_ref().map(Rc::clone)
    }

    pub fn portable_ordinal_for_source(
        &self,
        source: crate::source_context::RuntimeSourceRef,
    ) -> Option<runmat_types::ProgramSourceId> {
        source.resolve_in(self)?;
        self.program_sources.as_ref()?.source_ordinal(source)
    }

    pub(crate) fn retain_portable_program_source_map(
        &mut self,
        admitted: &crate::source_context::ValidatedPortableSourceMap,
    ) -> Result<(), crate::source_context::PortableSourceIdentityError> {
        let binding = self
            .fields_mut()
            .program_sources
            .as_mut()
            .and_then(Rc::get_mut)
            .expect("newly issued program binding is not shared before portable map attachment");
        binding.retain_portable_map(admitted)
    }

    pub(crate) fn source_catalog_view(
        &self,
    ) -> Option<
        &super::poll_projection::PollProjection<crate::source_context::SourceCatalogProjection>,
    > {
        self.source_catalog_view.as_ref()
    }

    pub(crate) fn same_source_projection_owner(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.state, &other.state)
            && self.source_selection.same_lineage(&other.source_selection)
            && match (&self.program_sources, &other.program_sources) {
                (Some(left), Some(right)) => Rc::ptr_eq(left, right),
                (None, None) => true,
                _ => false,
            }
    }

    pub(super) fn capture_poll_projections(&mut self) {
        self.capture_poll_projections_with_console(super::scope::PollConsoleScope::Inherit);
    }

    pub(super) fn capture_poll_projections_with_console(
        &mut self,
        console: super::scope::PollConsoleScope,
    ) {
        self.capture_poll_source_catalog();
        self.capture_poll_debug_frames();
        self.capture_poll_call_projection();
        match console {
            super::scope::PollConsoleScope::Inherit => {
                self.capture_poll_console_capture_projection()
            }
            super::scope::PollConsoleScope::Isolated => {
                self.fields_mut().console_capture_projection =
                    super::poll_projection::PollProjection::legacy(Default::default());
            }
        }
        self.capture_poll_output_projection();
    }

    fn capture_poll_debug_frames(&mut self) {
        let snapshot = self.debug_projection.borrow().snapshot();
        self.fields_mut().debug_projection =
            super::poll_projection::PollProjection::legacy(snapshot);
    }

    pub(in crate::context) fn poll_source_debug_quote(
        &self,
    ) -> Option<super::poll_projection::PollProjectionQuote> {
        use super::poll_projection::{PollProjection, PollProjectionQuote};
        let frames = self.debug_projection.borrow();
        let node_bytes = u64::try_from(frames.snapshot_requested_bytes()?).ok()?;
        let node_claims = frames.snapshot_retained_claims()?;
        let source =
            PollProjection::<crate::source_context::SourceCurrentProjection>::quote(0).ok()?;
        let catalog =
            PollProjection::<crate::source_context::SourceCatalogProjection>::quote(0).ok()?;
        let debug = PollProjection::<crate::debug_context::DebugFrameProjection>::quote(0).ok()?;
        source
            .checked_add(catalog)?
            .checked_add(debug)?
            .checked_add(PollProjectionQuote {
                scratch_bytes: 0,
                retained_bytes: node_bytes,
                retained_claims: node_claims,
            })
    }

    pub(in crate::context) fn with_admitted_poll_debug_frames(
        mut self,
        permit: &super::host_allocation::HostOutputPermit,
        scratch: Arc<super::host_effect::ManagedHostEffectStageReservation>,
    ) -> Result<Self, runmat_value::ExactHostNumericAllocationError> {
        let snapshot = self
            .debug_projection
            .borrow()
            .snapshot_with_permit(permit)?;
        self.fields_mut().debug_projection =
            super::poll_projection::PollProjection::prepare(snapshot, permit, scratch)?;
        Ok(self)
    }

    fn capture_poll_output_projection(&mut self) {
        let owner = self.selected_output_projection();
        let snapshot = owner.borrow().snapshot();
        self.fields_mut().output_projection =
            super::poll_projection::PollProjection::legacy(snapshot);
    }

    pub(crate) fn selected_output_projection(
        &self,
    ) -> super::poll_projection::PollProjection<super::output_projection::InvocationOutputProjection>
    {
        super::scope::with_active_runtime_context(|active| {
            active
                .filter(|active| Rc::ptr_eq(active.state(), self.state()))
                .map(|active| active.output_projection().clone())
                .unwrap_or_else(|| self.output_projection.clone())
        })
    }

    pub(super) fn poll_local_projection_quote(
        &self,
        console: super::scope::PollConsoleScope,
    ) -> Option<super::poll_projection::PollProjectionQuote> {
        let call_owner = self.selected_call_projection();
        let call_state = self.state.call.borrow();
        let (call_retained, call_claims) = call_owner
            .borrow()
            .poll_snapshot_retained_quote(&call_state)?;
        drop(call_state);
        let console_scratch = match console {
            super::scope::PollConsoleScope::Inherit => self
                .selected_console_capture_projection()
                .borrow()
                .poll_snapshot_scratch_bytes()?,
            super::scope::PollConsoleScope::Isolated => 0,
        };
        let output = super::poll_projection::PollProjection::<
            super::output_projection::InvocationOutputProjection,
        >::quote(0)
        .ok()?;
        let call = super::poll_projection::PollProjection::<
            super::call_projection::CallProjection,
        >::quote(0)
        .ok()?;
        let console = super::poll_projection::PollProjection::<
            crate::console::ConsoleCaptureProjection,
        >::quote(0)
        .ok()?;
        output.checked_add(call)?.checked_add(console)?.checked_add(
            super::poll_projection::PollProjectionQuote {
                scratch_bytes: console_scratch,
                retained_bytes: call_retained,
                retained_claims: call_claims,
            },
        )
    }

    pub(super) fn with_admitted_poll_local_projections(
        mut self,
        permit: &super::host_allocation::HostOutputPermit,
        scratch: std::sync::Arc<super::host_effect::ManagedHostEffectStageReservation>,
        console: super::scope::PollConsoleScope,
    ) -> Result<Self, super::host_allocation::HostAllocationError> {
        let output = self
            .output_projection
            .borrow()
            .admitted_poll_snapshot(&self, permit.clone())?;
        let call_owner = self.selected_call_projection();
        let call = {
            let call_state = self.state.call.borrow();
            let snapshot = call_owner
                .borrow()
                .poll_snapshot(&call_state, &self, permit.clone());
            snapshot?
        };
        let console = match console {
            super::scope::PollConsoleScope::Inherit => self
                .selected_console_capture_projection()
                .borrow()
                .poll_snapshot(&self, permit.clone())?,
            super::scope::PollConsoleScope::Isolated => {
                crate::console::ConsoleCaptureProjection::default()
                    .poll_snapshot(&self, permit.clone())?
            }
        };
        self.fields_mut().output_projection =
            super::poll_projection::PollProjection::prepare(output, permit, scratch.clone())
                .map_err(super::host_allocation::HostAllocationError::Numeric)?;
        self.fields_mut().call_projection =
            super::poll_projection::PollProjection::prepare(call, permit, scratch.clone())
                .map_err(super::host_allocation::HostAllocationError::Numeric)?;
        self.fields_mut().console_capture_projection =
            super::poll_projection::PollProjection::prepare(console, permit, scratch)
                .map_err(super::host_allocation::HostAllocationError::Numeric)?;
        Ok(self)
    }

    pub(crate) fn output_projection(
        &self,
    ) -> &super::poll_projection::PollProjection<super::output_projection::InvocationOutputProjection>
    {
        &self.output_projection
    }

    /// Retain the selected builtin's original output-count owner at dispatch.
    /// Sharing this admitted projection adds no allocation and keeps later
    /// sibling poll scopes from substituting their invocation controls.
    pub(crate) fn with_selected_builtin_output_projection(mut self) -> Self {
        self.fields_mut().output_projection = self.selected_output_projection();
        self
    }

    pub(crate) fn call_projection(
        &self,
    ) -> &super::poll_projection::PollProjection<super::call_projection::CallProjection> {
        &self.call_projection
    }

    pub(crate) fn console_capture_projection(
        &self,
    ) -> &super::poll_projection::PollProjection<crate::console::ConsoleCaptureProjection> {
        &self.console_capture_projection
    }

    fn capture_poll_console_capture_projection(&mut self) {
        let snapshot = self
            .selected_console_capture_projection()
            .borrow()
            .snapshot();
        self.fields_mut().console_capture_projection =
            super::poll_projection::PollProjection::legacy(snapshot);
    }

    pub(crate) fn selected_console_capture_projection(
        &self,
    ) -> super::poll_projection::PollProjection<crate::console::ConsoleCaptureProjection> {
        super::scope::with_active_runtime_context(|active| {
            active
                .filter(|active| {
                    Rc::ptr_eq(active.state(), &self.state)
                        && active.same_call_projection_lineage(self)
                })
                .map(|active| active.console_capture_projection().clone())
                .unwrap_or_else(|| self.console_capture_projection.clone())
        })
    }

    fn capture_poll_call_projection(&mut self) {
        let snapshot = self.selected_call_projection().borrow().snapshot();
        self.fields_mut().call_projection =
            super::poll_projection::PollProjection::legacy(snapshot);
    }

    pub(crate) fn selected_call_projection(
        &self,
    ) -> super::poll_projection::PollProjection<super::call_projection::CallProjection> {
        super::scope::with_active_runtime_context(|active| {
            active
                .filter(|active| {
                    Rc::ptr_eq(active.state(), &self.state)
                        && active.same_call_projection_lineage(self)
                })
                .map(|active| active.call_projection().clone())
                .unwrap_or_else(|| self.call_projection.clone())
        })
    }

    fn same_call_projection_lineage(&self, other: &Self) -> bool {
        match (
            &self.formatted_display_scope,
            &other.formatted_display_scope,
        ) {
            (Some(left), Some(right)) => left.owner.same_owner(&right.owner),
            (None, None) => Rc::ptr_eq(
                &self.call_projection_lineage,
                &other.call_projection_lineage,
            ),
            _ => false,
        }
    }

    pub(crate) fn debug_projection(
        &self,
    ) -> &super::poll_projection::PollProjection<crate::debug_context::DebugFrameProjection> {
        &self.debug_projection
    }

    /// Add an immutable VM frame to this invocation only. Independently
    /// pending siblings keep their own linked frame heads.
    pub fn with_debug_frame(mut self, frame: crate::debug_context::DebugFrame) -> Self {
        let projection = self.debug_projection.borrow().with_frame(frame);
        self.fields_mut().debug_projection =
            super::poll_projection::PollProjection::legacy(projection);
        self
    }

    pub(crate) fn source_current(
        &self,
    ) -> Option<
        &super::poll_projection::PollProjection<crate::source_context::SourceCurrentProjection>,
    > {
        self.source_current.as_ref()
    }

    pub fn program_source_id(
        &self,
        ordinal: runmat_types::ProgramSourceId,
    ) -> Option<runmat_types::SourceId> {
        self.program_sources.as_ref()?.get(ordinal)
    }

    pub fn program_source_ref(
        &self,
        ordinal: runmat_types::ProgramSourceId,
    ) -> Option<crate::source_context::RuntimeSourceRef> {
        self.program_sources.as_ref()?.source_ref(ordinal)
    }

    /// The local error-frame basis of this exact admitted source table. A
    /// selected worker response must still validate its portable ordinal
    /// against the admitted product before reattaching this token.
    pub fn call_frame_source_owner_for_program_source(
        &self,
        ordinal: runmat_types::ProgramSourceId,
    ) -> Option<crate::CallFrameSourceOwner> {
        self.program_sources.as_ref()?.frame_owner_for(ordinal)
    }

    pub fn with_program_revision(
        mut self,
        revision: Option<runmat_execution::ProgramRevision>,
    ) -> Self {
        if self.program_revision() == revision.as_ref() {
            return self;
        }
        let previous = self.fields_mut().program_revision.take();
        if let (Some(service), Some(previous)) = (self.services.placement(), previous) {
            service.invalidate(runmat_execution::PlacementInvalidation::Program {
                revision: Arc::unwrap_or_clone(previous),
            });
        }
        self.fields_mut().program_revision = revision.map(Arc::new);
        self
    }

    /// Bind a privately prepared child executable's revision without
    /// invalidating the caller's program placement or changing its owner.
    pub fn with_child_program_revision(
        mut self,
        revision: runmat_execution::ProgramRevision,
    ) -> Self {
        self.fields_mut().program_revision = Some(Arc::new(revision));
        self
    }

    pub fn with_execution(mut self, execution: Rc<dyn RuntimeExecutionServices>) -> Self {
        self.fields_mut().execution = execution;
        self
    }

    pub fn with_search_path(
        mut self,
        search_path: Arc<crate::builtins::common::path_state::SearchPath>,
    ) -> Self {
        self.fields_mut().search_path = Some(search_path);
        self
    }

    pub fn search_path(&self) -> Option<&Arc<crate::builtins::common::path_state::SearchPath>> {
        self.search_path.as_ref()
    }

    pub fn set_dynamic_function_loader(
        &self,
        loader: Option<Rc<crate::user_functions::DynamicFunctionLoader>>,
    ) {
        self.state.call.borrow_mut().dynamic_loader = loader;
    }

    // Capture suppression from an active projection when borrowing an older
    // handle on the same owner. Independent Runtime owners stay isolated.
    pub(super) fn with_effective_value_tracing(mut self) -> Self {
        let suppress = !self.allows_value_tracing();
        // Copy the shared fields only when the flag changes.
        if self.suppress_value_tracing != suppress {
            self.fields_mut().suppress_value_tracing = suppress;
        }
        self
    }

    pub fn allows_value_tracing(&self) -> bool {
        !self.suppress_value_tracing
            && !super::scope::with_active_runtime_context(|active| {
                active.is_some_and(|active| {
                    active.suppress_value_tracing
                        && active.local_identity() == self.local_identity()
                })
            })
    }

    pub(crate) fn observes_debugger_breakpoints(&self) -> bool {
        self.debugger_observation && self.allows_value_tracing()
    }

    /// A conditional-breakpoint expression may call a function. Its child
    /// evaluation must not recursively enter a second debugger prompt.
    pub fn without_debugger_observation(mut self) -> Self {
        self.fields_mut().debugger_observation = false;
        self
    }

    /// True for a live child of a caller that can catch its error.
    pub fn debugger_parent_can_catch(&self) -> bool {
        self.debugger_parent_can_catch
    }

    pub fn with_debugger_catching_parent(mut self) -> Self {
        self.fields_mut().debugger_parent_can_catch = true;
        self
    }

    pub fn fresh_debugger_warning_capture(
        &self,
    ) -> Result<Option<crate::debug_context::DebuggerWarningCapture>, crate::RuntimeError> {
        if !self.observes_debugger_breakpoints() || !self.state().debugger_warnings_enabled.get() {
            return Ok(None);
        }
        crate::context::host_allocation::require_unbounded_workspace(
            Some(self),
            "debugger warning",
            "warning breakpoint monitoring requires an unrestricted workspace",
        )?;
        Ok(Some(crate::debug_context::DebuggerWarningCapture::new()))
    }

    pub fn with_debugger_warning_capture(
        mut self,
        capture: crate::debug_context::DebuggerWarningCapture,
    ) -> Self {
        self.fields_mut().debugger_warning_capture = Some(capture);
        self
    }

    fn without_debugger_warning_capture(mut self) -> Self {
        self.fields_mut().debugger_warning_capture = None;
        self
    }

    /// Make a warning issued by a test running in this session a
    /// verification failure (`runtests(Strict=true)`).
    pub fn set_strict_tests(&self, strict: bool) {
        self.state().strict_tests.set(strict);
    }

    pub(crate) fn strict_tests(&self) -> bool {
        self.state().strict_tests.get()
    }

    pub(crate) fn observe_debugger_warning(&self, identifier: &str) {
        if let Some(capture) = &self.debugger_warning_capture {
            use crate::debug_context::breakpoints::DebuggerMessageEvent;
            if self.stops_on_debugger_message(DebuggerMessageEvent::Warning, Some(identifier)) {
                capture.record();
            }
        }
    }

    /// Install the native loader's read-only selection view for introspection.
    pub fn set_native_name_observer(
        &self,
        observer: Option<Rc<crate::user_functions::NativeNameObserver>>,
    ) {
        self.state.call.borrow_mut().native_name_observer = observer;
    }

    /// Install the selected session's exact-definition invocation route.
    /// This does not affect the ordinary name or numeric-function resolver.
    pub fn set_bound_function_invoker(
        &self,
        invoker: Option<Rc<crate::user_functions::BoundFunctionInvoker>>,
    ) {
        self.state.call.borrow_mut().bound_invoker = invoker;
    }

    pub fn set_dynamic_function_clearer(
        &self,
        clearer: Option<Rc<crate::user_functions::DynamicFunctionClearer>>,
    ) {
        self.state.call.borrow_mut().dynamic_clearer = clearer;
    }

    pub fn set_dynamic_function_refresher(
        &self,
        refresher: Option<Rc<crate::user_functions::DynamicFunctionRefresher>>,
    ) {
        self.state.call.borrow_mut().dynamic_refresher = refresher;
    }

    pub fn runmat_extensions_enabled(&self) -> bool {
        self.invocation_language_policy
            .as_ref()
            .map(|policy| policy.get().extensions_enabled)
            .unwrap_or_else(|| self.state.runmat_extensions_enabled.get())
    }

    pub fn set_runmat_extensions_enabled(&self, enabled: bool) {
        if let Some(policy) = &self.invocation_language_policy {
            let mut updated = policy.get();
            updated.extensions_enabled = enabled;
            policy.set(updated);
        } else {
            self.state.runmat_extensions_enabled.set(enabled);
        }
    }

    pub fn language_mode(&self) -> RuntimeLanguageMode {
        self.invocation_language_policy
            .as_ref()
            .map(|policy| policy.get().language_mode)
            .unwrap_or_else(|| self.state.language_mode.get())
    }

    pub fn set_language_mode(&self, mode: RuntimeLanguageMode) {
        if let Some(policy) = &self.invocation_language_policy {
            let mut updated = policy.get();
            updated.language_mode = mode;
            policy.set(updated);
        } else {
            self.state.language_mode.set(mode);
        }
    }

    pub fn top_level_await_enabled(&self) -> bool {
        self.invocation_language_policy
            .as_ref()
            .map(|policy| policy.get().top_level_await_enabled)
            .unwrap_or_else(|| self.state.top_level_await_enabled.get())
    }

    pub fn set_top_level_await_enabled(&self, enabled: bool) {
        if let Some(policy) = &self.invocation_language_policy {
            let mut updated = policy.get();
            updated.top_level_await_enabled = enabled;
            policy.set(updated);
        } else {
            self.state.top_level_await_enabled.set(enabled);
        }
    }

    pub fn dynamic_eval_enabled(&self) -> bool {
        self.invocation_language_policy
            .as_ref()
            .map(|policy| policy.get().dynamic_eval_enabled)
            .unwrap_or_else(|| self.state.dynamic_eval_enabled.get())
    }

    pub fn execution_stack(&self) -> RuntimeExecutionStack {
        self.state.execution_stack.get()
    }

    pub fn enter_execution_stack(
        &self,
        stack: RuntimeExecutionStack,
    ) -> RuntimeExecutionStackGuard {
        let previous = self.state.execution_stack.replace(stack);
        RuntimeExecutionStackGuard {
            state: Rc::clone(&self.state),
            previous,
        }
    }

    pub fn execution_assignment(&self) -> Option<runmat_execution::ProgramExecutionAssignment> {
        self.state.execution_assignment.borrow().clone()
    }

    #[cfg(all(
        feature = "app-ui",
        any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host,)
    ))]
    pub(crate) fn has_execution_assignment(&self) -> bool {
        self.state.execution_assignment.borrow().is_some()
    }

    /// Check scheduler authority without cloning the assigned resource lists.
    pub(crate) fn worker_has_accelerator_leases(&self) -> Option<bool> {
        self.state
            .execution_assignment
            .borrow()
            .as_ref()
            .map(|assignment| !assignment.resources.accelerator_leases.is_empty())
    }

    /// Installs scheduler-owned invocation identity for one execution extent.
    /// Dropping the returned guard restores the previous identity, which keeps
    /// nested and cancelled executions from leaking worker state into their
    /// caller's runtime context.
    pub fn enter_execution_assignment(
        &self,
        assignment: Option<runmat_execution::ProgramExecutionAssignment>,
    ) -> ProgramExecutionAssignmentGuard {
        let previous = self.state.execution_assignment.replace(assignment);
        ProgramExecutionAssignmentGuard {
            state: Rc::clone(&self.state),
            previous,
        }
    }

    pub fn execution_job(&self) -> Option<runmat_execution::JobId> {
        *self.state.execution_job.borrow()
    }

    pub fn enter_execution_job(
        &self,
        job_id: Option<runmat_execution::JobId>,
    ) -> ProgramExecutionJobGuard {
        let previous = self.state.execution_job.replace(job_id);
        ProgramExecutionJobGuard {
            state: Rc::clone(&self.state),
            previous,
            #[cfg(not(target_arch = "wasm32"))]
            selected: job_id,
        }
    }

    pub fn set_dynamic_eval_enabled(&self, enabled: bool) {
        if let Some(policy) = &self.invocation_language_policy {
            let mut updated = policy.get();
            updated.dynamic_eval_enabled = enabled;
            policy.set(updated);
        } else {
            self.state.dynamic_eval_enabled.set(enabled);
        }
    }

    pub fn callstack_limit(&self) -> usize {
        self.state.callstack_limit.get()
    }

    pub fn set_callstack_limit(&self, limit: usize) {
        self.state.callstack_limit.set(limit);
    }

    pub fn error_namespace(&self) -> String {
        self.state.error_namespace.borrow().clone()
    }

    pub fn set_error_namespace(&self, namespace: impl Into<String>) {
        let namespace = namespace.into();
        let namespace = if namespace.trim().is_empty() {
            DEFAULT_ERROR_NAMESPACE.to_string()
        } else {
            namespace
        };
        *self.state.error_namespace.borrow_mut() = namespace;
    }

    pub fn with_service_ports(mut self, services: RuntimeServicePorts) -> Self {
        if !self.services.same_device_route_owners(&services) {
            if let Some(owner) = &self.command_profiling {
                owner.mark_unproven_device_route();
            }
        }
        self.fields_mut().services = services;
        self
    }

    /// Bind language policy to this invocation and its clones. This does not
    /// change the session defaults observed by sibling or later invocations.
    pub fn with_language_policy(mut self, policy: RuntimeLanguagePolicy) -> Self {
        self.fields_mut().invocation_language_policy = Some(Rc::new(Cell::new(policy)));
        self
    }

    /// Create an isolated worker runtime that retains immutable resolution and
    /// host capabilities while owning independent mutable language state.
    pub fn fork_parallel_lab(
        &self,
        services: RuntimeServicePorts,
    ) -> Result<Self, crate::RuntimeError> {
        self.fork_worker_state(services, true)
    }

    /// Internal selected worker host prerequisite. The caller installs a new
    /// canonical Base and lifecycle before executing its admitted Script.
    /// Mutable caller state is not inherited; compute restrictions are.
    pub fn fork_selected_script_worker(&self) -> Result<Self, crate::RuntimeError> {
        super::host_allocation::require_unbounded_workspace(
            Some(self),
            "batch",
            "isolated script worker state requires admitted control storage",
        )?;
        let mut child =
            self.fork_worker_state(self.services.clone().for_isolated_script_worker(), false)?;
        child.fields_mut().selected_script_parent = Some(self.local_identity());
        Ok(child)
    }

    /// The session whose runtime forked this selected Script worker, if any.
    pub fn selected_script_parent(&self) -> Option<RuntimeContextLocalId> {
        self.selected_script_parent
    }

    fn fork_worker_state(
        &self,
        services: RuntimeServicePorts,
        inherit_language_state: bool,
    ) -> Result<Self, crate::RuntimeError> {
        // A prepared session-global commit relies on its root remaining
        // unique. Refuse a fork before it clones that root; the reservation
        // is released by its transaction token on commit or cancellation.
        self.state.session_global_mutation.ensure_idle()?;
        // A lab is an isolated mutable-language-state owner. Caller-provided
        // ports cannot confer either its current frame or session base
        // workspace; a lab workspace must be installed explicitly afterward.
        let services = services
            .without_workspace()
            .without_base_workspace()
            .without_graphics_presentation()
            .without_external_web()
            .without_clipboard()
            .without_web_viewer()
            .without_callable_artifacts();
        let mut child = if inherit_language_state {
            Self::with_startup_mode(
                self.execution.clone(),
                self.cancellation(),
                self.startup_mode(),
            )
            .with_service_ports(services)
        } else {
            Self::with_environment_and_services(
                self.execution.clone(),
                self.cancellation(),
                super::environment::EnvironmentState::from_snapshot(Vec::new()).map_err(
                    |error| {
                        crate::build_runtime_error(error.to_string())
                            .with_source(error)
                            .build()
                    },
                )?,
                services,
                self.startup_mode(),
            )
        };
        child.fields_mut().suppress_value_tracing = !self.allows_value_tracing();
        child.fields_mut().acceleration_policy = self.acceleration_policy;
        if !inherit_language_state {
            // Selected units may later install their own exact native route.
            // A fresh worker never reopens the host's Session name fallback.
            child.fields_mut().native_resolution_scope =
                crate::user_functions::NativeResolutionScope::SelectedClosed;
            child.fields_mut().search_path = Some(Arc::new(
                crate::builtins::common::path_state::SearchPath::new(String::new()),
            ));
            child.fields_mut().dense_evd_thread_limit = self.dense_evd_thread_limit;
            child
                .state
                .computational_threads
                .set(self.state.computational_threads.get());
        }
        if inherit_language_state {
            child.fields_mut().program_revision = self.program_revision.clone();
            if let Some(search_path) = &self.search_path {
                child = child.with_search_path(Arc::clone(search_path));
            }
            child
                .display_format_owner()
                .set(self.state.display_format.get());
            *child.state.source.borrow_mut() = self.state.source.borrow().fork_snapshot();
            child.fields_mut().command_profiling = self.command_profiling.clone();
            child.fields_mut().invocation_arity = self.invocation_arity;
            #[cfg(not(target_arch = "wasm32"))]
            {
                child.fields_mut().mex_callback_ancestry = self.mex_callback_ancestry;
                child.fields_mut().python_reentry = self.python_reentry.clone();
                child.fields_mut().java_reentry = self.java_reentry.clone();
            }
            if let Some(sources) = &self.program_sources {
                child.fields_mut().program_sources = Some(Rc::new(sources.fork_snapshot()));
            }
            if let Some(current) = &self.source_current {
                child.fields_mut().source_current =
                    Some(super::poll_projection::PollProjection::legacy(
                        crate::source_context::SourceCurrentProjection::new(
                            current.borrow().snapshot(),
                        ),
                    ));
            }
            if let Some(view) = &self.source_catalog_view {
                let forked = view
                    .borrow()
                    .fork_with_inherited_sources(&child.state.source.borrow());
                child.fields_mut().source_catalog_view =
                    Some(super::poll_projection::PollProjection::legacy(forked));
            }
            *child.state.call.borrow_mut() = self.state.call.borrow().clone();
            child.fields_mut().call_projection = super::poll_projection::PollProjection::legacy(
                self.selected_call_projection().borrow().snapshot(),
            );
            child.fields_mut().console_capture_projection =
                super::poll_projection::PollProjection::legacy(
                    self.selected_console_capture_projection()
                        .borrow()
                        .snapshot(),
                );
            *child.state.classes.borrow_mut() = self.state.classes.borrow().clone();
            self.state.session_global_mutation.ensure_idle()?;
            *child.state.session_variables.borrow_mut() =
                self.state.session_variables.borrow().fork_snapshot();
        }
        child
            .state
            .runmat_extensions_enabled
            .set(self.runmat_extensions_enabled());
        child.state.language_mode.set(self.language_mode());
        child
            .state
            .top_level_await_enabled
            .set(self.top_level_await_enabled());
        child
            .state
            .dynamic_eval_enabled
            .set(self.dynamic_eval_enabled());
        child
            .state
            .execution_stack
            .set(self.state.execution_stack.get());
        child
            .state
            .callstack_limit
            .set(self.state.callstack_limit.get());
        *child.state.error_namespace.borrow_mut() = self.state.error_namespace.borrow().clone();
        Ok(child)
    }

    /// Scope every poll of `future` to this context. This is the supported
    /// bridge for async code that still reaches ambient compatibility APIs.
    pub fn scope<F: Future>(&self, future: F) -> ContextFuture<F> {
        self.scope_pinned(Box::pin(future))
    }

    /// Adopt an already-pinned execution owner without moving its state
    /// through another by-value scope constructor or allocating a second box.
    pub fn scope_pinned<F: Future>(&self, future: std::pin::Pin<Box<F>>) -> ContextFuture<F> {
        ContextFuture::new(self.clone(), future)
    }

    /// Select the exact differentiation tape for polls of this invocation.
    /// The tape remains private to autodiff; sibling continuations inherit it
    /// through their captured context, not through a suspended thread-local.
    pub(crate) fn with_tape_poll_authority(
        mut self,
        authority: crate::builtins::deep_learning::autodiff::TapePollAuthority,
    ) -> Self {
        self.fields_mut().tape_poll_authority = Some(authority);
        self
    }

    pub(super) fn tape_poll_authority(
        &self,
    ) -> Option<&crate::builtins::deep_learning::autodiff::TapePollAuthority> {
        self.tape_poll_authority.as_ref()
    }

    /// Carry this frame's lexical catch exception through every poll, never
    /// across a yield. `None` explicitly masks an enclosing frame's catch.
    pub fn scope_active_catch<F: Future>(
        &self,
        exception: Option<runmat_value::MException>,
        future: F,
    ) -> super::ActiveCatchFuture<F> {
        super::ActiveCatchFuture::new(self, exception, future)
    }

    pub fn scope_active_catch_shared<F: Future>(
        &self,
        exception: Option<Rc<runmat_value::MException>>,
        future: F,
    ) -> super::ActiveCatchFuture<F> {
        super::ActiveCatchFuture::new_shared(self, exception, future)
    }

    /// Scope a pinned execution child without allocating another future box.
    /// The child is also dropped under the catch authority on abandonment.
    pub fn scope_active_catch_unboxed_shared<F: Future>(
        &self,
        exception: Option<Rc<runmat_value::MException>>,
        future: F,
    ) -> super::UnboxedActiveCatchFuture<F> {
        super::UnboxedActiveCatchFuture::new(self, exception, future)
    }

    pub fn enter_active_catch(
        &self,
        exception: Option<runmat_value::MException>,
    ) -> super::ActiveCatchGuard {
        super::ActiveCatchGuard::enter(self.local_identity(), exception.map(Rc::new))
    }

    /// Enter one synchronous poll with an already-owned exception. This is
    /// used by execution engines to avoid cloning exception payloads per poll.
    pub fn enter_active_catch_shared(
        &self,
        exception: Option<Rc<runmat_value::MException>>,
    ) -> super::ActiveCatchGuard {
        super::ActiveCatchGuard::enter(self.local_identity(), exception)
    }

    pub fn active_catch_exception(&self) -> Option<runmat_value::MException> {
        super::catch::active_for(self)
    }

    /// Snapshot a caller's active catch for a nested invocation without
    /// copying its payload. The callee's own lexical catch may override it.
    pub fn active_catch_exception_shared(&self) -> Option<Rc<runmat_value::MException>> {
        super::catch::active_shared_for(self)
    }

    /// Activate this context for one synchronous executor or foreign-host
    /// extent. Async code should use [`Self::scope`] so the context is removed
    /// across yields.
    pub fn enter(&self) -> RuntimeContextGuard {
        let mut context = self.clone();
        // A synchronous host reentering an original handle during a scoped
        // poll must see that invocation's overlays, not the original handle's
        // pre-poll projection. Other sessions and isolated lineages keep their
        // own selection. This shares the active owner; it does not snapshot it.
        context.fields_mut().call_projection = self.selected_call_projection();
        context.fields_mut().console_capture_projection =
            self.selected_console_capture_projection();
        context.fields_mut().output_projection = self.selected_output_projection();
        // A cleanup completion can re-enter through a handle that predates
        // the callee's source overlay. Keep the live file and catalog paired
        // for this poll, without borrowing a sibling program's source ids.
        super::scope::with_active_runtime_context(|active| {
            if let Some(active) = active.filter(|active| active.same_source_projection_owner(self))
            {
                let fields = context.fields_mut();
                fields.source_current = active.source_current.clone();
                fields.source_catalog_view = active.source_catalog_view.clone();
            }
        });
        RuntimeContextGuard::enter(context)
    }
}

fn selected_invocation_filesystem() -> Option<runmat_filesystem::InvocationFilesystemSelection> {
    let active = super::scope::active_runtime_context()?;
    if let Some(filesystem) = active.selected_script_attachment_filesystem() {
        return Some(runmat_filesystem::InvocationFilesystemSelection::Selected(
            filesystem,
        ));
    }
    active
        .service_ports()
        .selected_filesystem_for_active_context()
}

#[cfg(not(target_arch = "wasm32"))]
struct MexDriverLineage {
    origin: CancellationToken,
    selected: CancellationToken,
    previous: Option<Rc<MexDriverLineage>>,
}

impl RuntimeContext {
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn for_mex_callback(self, local: CancellationToken) -> Self {
        let origin = self.cancellation();
        let selected = origin.or(&local);
        let previous = self.mex_driver_lineage.clone();
        let mut callback = self.with_cancellation_token(selected.clone());
        callback.fields_mut().mex_driver_lineage = Some(Rc::new(MexDriverLineage {
            origin,
            selected,
            previous,
        }));
        callback
    }

    /// A MEX callback adds its own cancellation source while the original
    /// invocation is suspended. Match only exact dispatcher-created edges.
    /// Rebinding a token or composing arbitrary tokens grants no reentry.
    pub fn accepts_driver_origin(&self, driver: &Self) -> bool {
        if self.local_identity() != driver.local_identity() {
            return false;
        }
        let expected = driver.cancellation();
        let current = self.cancellation();
        if expected.same_generation(&current) {
            return true;
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let mut child = &current;
            let mut cursor = self.mex_driver_lineage.as_deref();
            while let Some(edge) = cursor {
                if !edge.selected.same_generation(child) {
                    return false;
                }
                if expected.same_generation(&edge.origin) {
                    return true;
                }
                child = &edge.origin;
                cursor = edge.previous.as_deref();
            }
        }
        false
    }
}
