//! Explicit, session-owned runtime capabilities and invocation state.
//!
//! [`RuntimeContext`] is the one context propagated by Core, the VM, nested
//! calls, and future native/foreign/parallel adapters. Legacy ambient APIs are
//! migrated through [`legacy`] and must not become new semantic dependencies.

mod build_task_context;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use build_task_context::parse_builtin_task_constructor;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use build_task_context::run_worker_task_action;
#[cfg(not(target_arch = "wasm32"))]
pub use build_task_context::StandaloneBuildPlanLocation;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use build_task_context::{
    add_test_task_code_coverage, builtin_build_plan_definition, construct_task_group,
    construct_task_group_members, decode_show_all_tasks, decode_task_names,
    normalize_plan_default_tasks, normalize_task_edit, plan_dependency_graph, plan_named_task,
    propose_named_task, replace_task_action_at, replace_task_actions, task_action_count,
    task_action_inputs, validate_detached_build_plan_edit, validate_plan_index_receiver,
    validate_task_index_receiver, PlanGraphTask,
};
pub use build_task_context::{
    build_task_callback_key, prepare_build_task_invocation_arguments, AuthoredBuildPlan,
    AuthoredBuildTask, AuthoredTaskGroup, BuildPlanProjectProjection, BuildPlanSnapshot,
    BuildTaskResultState, BuildTaskResultView, BuildTaskSnapshot, RuntimeBuildTaskArgumentGroup,
    RuntimeBuildTaskArguments,
};
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use build_task_context::{
    complete_mex_settings, decode_disable_incremental, decode_file_patterns, file_collection_parts,
    new_file_collection, plan_file_collection, planned_pcode_files,
};
pub use build_task_context::{
    expand_file_patterns, failed_test_results, run_code_issues_task, write_test_task_reports,
    BuildTaskIncremental, BuiltInBuildTask, CodeIssuesTaskSettings, MexTaskSettings,
    PcodeTaskSettings, TestTaskSettings,
};
pub(crate) use build_task_context::{
    is_installed_build_task_snapshot_class, missing_build_plan_project,
};
pub use build_task_context::{run_mex_task, run_pcode_task};
mod cancellation_context;
mod capability;
pub(crate) mod gpu_device;
pub(crate) use cancellation_context::RuntimeCancellationContext;
pub use cancellation_context::RuntimeCancellationScope;
mod callable_artifacts;
mod cleanup_completion;
mod cleanup_lifecycle;
pub use cleanup_completion::RuntimeFunctionCleanup;
mod current_class_product;
mod graphics_presentation;
#[cfg(feature = "plot-core")]
#[doc(hidden)]
pub use crate::builtins::plotting::state::app_control::{
    AppControlFocusReceipt, AppControlFocusRequest,
};
#[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
#[doc(hidden)]
pub use crate::object::handle_validity::OrdinaryHandleWaitRequest;
#[cfg(feature = "plot-core")]
#[doc(hidden)]
pub use graphics_presentation::AppControlFocusCompletion;
#[cfg(feature = "plot-core")]
#[doc(hidden)]
pub use graphics_presentation::RuntimeContextPopupCompletion;
#[cfg(all(
    feature = "app-ui",
    any(
        all(feature = "gui", not(target_arch = "wasm32")),
        all(feature = "plot-web", target_arch = "wasm32")
    )
))]
#[doc(hidden)]
pub use graphics_presentation::RuntimeGridScrollCompletion;
#[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
#[doc(hidden)]
pub use graphics_presentation::{NativeFigureWaitCompletion, NativeOrdinaryHandleWaitCompletion};
#[cfg(all(target_arch = "wasm32", feature = "plot-web"))]
mod web_graphics;
#[cfg(any(
    all(test, feature = "plot-core"),
    all(target_arch = "wasm32", feature = "plot-web")
))]
#[path = "web_graphics/routes.rs"]
pub(crate) mod web_surface_routes;
#[cfg(any(
    all(feature = "gui", not(target_arch = "wasm32")),
    all(feature = "plot-web", target_arch = "wasm32")
))]
#[doc(hidden)]
pub use crate::builtins::plotting::state::ChildWaitRequest;
#[cfg(all(feature = "plot-web", target_arch = "wasm32"))]
#[doc(hidden)]
pub use crate::builtins::plotting::state::{app_control::AppControlWaitRequest, AxesWaitRequest};
#[cfg(all(feature = "plot-web", target_arch = "wasm32"))]
#[doc(hidden)]
pub use graphics_presentation::WebGraphicsWait;
#[cfg(feature = "plot-core")]
pub use runmat_plot::core::PlotEvent as WebGraphicsPointerEvent;
#[cfg(all(feature = "plot-web", target_arch = "wasm32"))]
pub use runmat_plot::web::SelectedAppInput as WebGraphicsInputEvent;
#[cfg(all(feature = "plot-web", target_arch = "wasm32"))]
pub use web_graphics::{WebAppEditorCommit, WebAppEditorFocus, WebAppEditorInput};
#[cfg(all(target_arch = "wasm32", feature = "plot-web"))]
pub use web_graphics::{
    WebAppSurfaceMode, WebAppSurfaceOpener, WebGraphicsAttachment, WebMountedAppSurface,
};
#[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
mod native_graphics;
#[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
#[doc(hidden)]
pub use crate::builtins::plotting::state::app_control::NativeAppControlWaitRequest;
#[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
#[doc(hidden)]
pub use crate::builtins::plotting::state::NativeAxesWaitRequest;
#[cfg(any(
    all(feature = "gui", not(target_arch = "wasm32")),
    all(feature = "plot-web", target_arch = "wasm32")
))]
#[doc(hidden)]
pub use crate::builtins::plotting::state::PreparedAxesTickLabelProjection;
#[cfg(any(
    all(feature = "gui", not(target_arch = "wasm32")),
    all(feature = "plot-web", target_arch = "wasm32")
))]
#[doc(hidden)]
pub use crate::builtins::plotting::state::{FigureWaitCondition, FigureWaitOutcome};
#[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
pub use native_graphics::window_placement::{
    NativeFigurePlacementCompletion, NativeFigurePlacementRequest,
};
#[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
pub use native_graphics::NativeGraphicsAttachment;
#[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
pub use runmat_plot::gui::host_loop::{
    NativePlacementReceipt as NativeFigurePlacementReceipt, WindowOpenPort as NativeWindowOpenPort,
};
#[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
pub use runmat_plot::gui::WindowConfig as NativeWindowConfig;
mod graphics_callbacks;
#[cfg(feature = "plot-core")]
pub use graphics_callbacks::GraphicsAppEditorIngressError;
pub(crate) use graphics_callbacks::GraphicsCallbackMutationScope;
#[cfg(all(feature = "plot-web", target_arch = "wasm32"))]
pub use graphics_presentation::{
    WebContextLinePickingResult, WebContextPopupPresentation, WebGraphicsInputRequest,
};
mod arity;
pub(crate) mod call_projection;
mod catch;
#[cfg(test)]
pub(crate) mod document_test_support;
mod environment;
pub(crate) mod settings;
pub use settings::factory::{apply_session_start, format_changed, FormatChange};
/// The language error for a settings host failure.
pub fn settings_service_error(error: PreferenceServiceError) -> crate::RuntimeError {
    settings::language::service_error(error)
}
pub use settings::{SettingsReceiver, SettingsReceiverKind};
#[cfg(not(target_arch = "wasm32"))]
mod foreign_callback_lineage;
pub mod host_allocation;
mod host_clipboard;
mod host_dialog;
mod host_inspector;
mod host_document;
pub mod host_effect;
mod host_secret_vault;
mod host_web;
pub(crate) mod profiler;
pub use profiler::{
    PreparedProfilerCollector, ProfilerAction, ProfilerCallEdge, ProfilerCapacities,
    ProfilerCollectorError, ProfilerCollectorStatus, ProfilerControlBudget,
    ProfilerControlParseError, ProfilerControlRequest, ProfilerControlResult,
    ProfilerControlStatus, ProfilerDefinitionSource, ProfilerDefinitionTarget, ProfilerFault,
    ProfilerFunctionLineCoverage, ProfilerFunctionMetadataRecipe, ProfilerFunctionTotals,
    ProfilerHistoryMode, ProfilerHistoryObservation, ProfilerInfoProjection,
    ProfilerInvocationObservation, ProfilerKnownFieldAvailability, ProfilerKnownFunctionProjection,
    ProfilerKnownFunctionTableEvidence, ProfilerKnownFunctionTableProjection,
    ProfilerKnownReportProjection, ProfilerLanguageProjection, ProfilerLineInstructionSite,
    ProfilerLineKind, ProfilerLineObservation, ProfilerLiveStopReceipt, ProfilerNameOwnerRecipe,
    ProfilerObservedFunctionRelations, ProfilerOptions, ProfilerReportPrerequisites,
    ProfilerScriptDefinition, ProfilerScriptSource, ProfilerScriptSourceEvidence, ProfilerSnapshot,
    ProfilerSnapshotHistoryObservation, ProfilerStatementLineEvidence, ProfilerTruncatedBy,
    RuntimeProfilerFrame,
};
pub(crate) mod host_presentation;
mod local_task_admission;
mod local_tasks;
mod managed_observations;
mod matlab_project;
pub use matlab_project::{
    CapturedMatlabProject, MatlabProjectDescriptor, MatlabProjectLayout,
    MatlabProjectLifecycleOwner, MatlabProjectLoadState, MatlabProjectNameEvidence,
    MatlabProjectProperties, MatlabProjectReadback, MatlabProjectStartupInput, MatlabProjectState,
    SelectedMatlabProject,
};
#[cfg(not(target_arch = "wasm32"))]
pub use matlab_project::{MatlabProjectInspectionLease, MatlabProjectOpenLease};
mod native_continuation;
pub(crate) mod output_projection;
pub(crate) mod overlay_storage;
#[cfg(test)]
pub(crate) mod physical_test_support;
pub(crate) mod poll_projection;
mod portable_host;
mod retained_console;
pub use retained_console::{
    RuntimeConsoleAdmission, RuntimeConsoleScopeIdentity, RuntimeConsoleScopeRef,
    RuntimeRetainedConsoleSource,
};
#[cfg(not(target_arch = "wasm32"))]
mod console_scope;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use console_scope::RuntimeConsoleScope;
#[cfg(not(target_arch = "wasm32"))]
mod process_console;
#[cfg(not(target_arch = "wasm32"))]
pub use process_console::ProcessConsoleDecoder;
mod acceleration_policy;
mod numerical_threads;
pub use numerical_threads::NumericalThreadLimit;
mod preferences;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) mod process_invocation;
pub(crate) mod provider_operation;
pub use acceleration_policy::{
    current_acceleration_policy, RuntimeAccelerationPolicy, RuntimeProviderPreference,
};
mod selected_random;
pub(crate) mod selected_file_input;
mod user_path;
pub(crate) use portable_host::{accepts_queued_interaction, check_active_host};
pub use portable_host::{
    NonCapturingPortableHost, PortableConsoleHost, PortableConsoleSink,
    PortableForwardingConsoleHost,
};
pub(crate) mod listener_settings;
mod runtime;
#[cfg(all(feature = "plot-core", any(test, feature = "app-ui")))]
pub(crate) use runtime::GraphicsLifecycleDiscovery;
pub(crate) mod scheduler_messages;
#[cfg(feature = "plot-core")]
pub(crate) use runtime::BackgroundCallbackAuthority;
mod native_region_host_route;
mod scope;
mod services;
mod source_analyzer;
mod source_evaluation;
mod state;
mod worker_attachments;
#[cfg(not(target_arch = "wasm32"))]
mod worker_shared_roots;
pub use worker_attachments::{
    CapturedTaskHookSource, CapturedWorkerAttachments, RuntimeWorkerAttachmentRoot,
    SelectedAttachedTaskHook, WorkerAttachedFile, WorkerAttachmentInvocation,
    WorkerAttachmentsGuard, WorkerTaskHook, MAX_WORKER_ATTACHMENT_ENTRIES,
    MAX_WORKER_ATTACHMENT_METADATA_BYTES, MAX_WORKER_ATTACHMENT_PATH_BYTES,
};
#[cfg(not(target_arch = "wasm32"))]
#[doc(hidden)]
pub use worker_shared_roots::{
    SelectedSharedWorkerTaskHook, SelectedWorkerSharedInput, SelectedWorkerSharedRoots,
    WorkerSharedReadGrant, WorkerSharedReadRoot, MAX_WORKER_SHARED_ROOTS,
};
mod super_constructor;
mod tcp;
mod timer;
mod timing;
mod vm_fusion_completion;
mod vm_fusion_host_outputs;
mod vm_fusion_host_resources;
mod vm_fusion_host_route;
pub use vm_fusion_host_resources::checked_single_add_min_host_scratch;
#[cfg(test)]
mod cancellation_tests;

pub mod legacy;
pub mod preparation;

pub use source_analyzer::{
    AnalyzedSource, AnalyzerBody, AnalyzerComplexity, AnalyzerConfiguration, AnalyzerDiagnostic,
    AnalyzerLineExtent, AnalyzerLocation, AnalyzerPathMode, AnalyzerReplacement, AnalyzerSeverity,
    AnalyzerSourceEdits, AnalyzerSuppression, AnalyzerSuppressionScope, ParseTreeNode,
    RuntimeSourceAnalyzer,
};

#[cfg(feature = "plot-core")]
pub use crate::builtins::plotting::properties::{
    FigureInspectorEdit, FigureInspectorSnapshot, GraphicsInspectorValue, SelectedFigureInspection,
    SelectedFigureInspector, SelectedGraphicsInspection, SelectedGraphicsInspector,
};
pub use arity::RuntimeInvocationArity;
pub use callable_artifacts::{
    RuntimeCallableArtifactBundle, RuntimeCallableArtifactCommit, RuntimeCallableArtifactError,
    RuntimeCallableArtifactLimits, RuntimeCallableArtifactRetirement,
    RuntimeCallableArtifactService, RuntimePreparedCallableAdmission,
};
pub use capability::{RuntimeCapability, RuntimeCapabilityError};
pub use catch::{ActiveCatchFuture, ActiveCatchGuard, UnboxedActiveCatchFuture};
pub use cleanup_lifecycle::RuntimeLifecycleHost;
pub use current_class_product::{
    admit_current_class_product_with, CurrentClassProductFuture, CurrentClassProductResolution,
    CurrentClassProductResolver,
};
#[doc(hidden)]
pub use graphics_callbacks::GraphicsCallbackWorkspaceHandoff;
pub use graphics_callbacks::{
    GraphicsBoundCallbackResponder, GraphicsCallbackDisposition, GraphicsCallbackDriveError,
    GraphicsCallbackExecutionIngress, GraphicsCallbackHandler, GraphicsCallbackHostEvent,
    GraphicsCallbackHostFailure, GraphicsCallbackHostTicket, GraphicsCallbackIngress,
    GraphicsCallbackIngressError, GraphicsCallbackIngressFailure, GraphicsCallbackKind,
    GraphicsCallbackRegistration, GraphicsCallbackResponder, GraphicsCallbackResult,
    GraphicsCallbackRolePayload, GraphicsSelectedBoundCallbackResponder,
    RuntimeGraphicsCallbackQueue, WeakRuntimeGraphicsCallbackQueue,
};
#[cfg(feature = "plot-core")]
pub(crate) use graphics_presentation::complete_fresh_selected as complete_fresh_graphics;
#[cfg(feature = "plot-core")]
pub(crate) use graphics_presentation::complete_selected as complete_selected_graphics;
#[cfg(feature = "plot-core")]
pub(crate) use graphics_presentation::native_placement_unavailable;
#[cfg(any(
    all(feature = "gui", not(target_arch = "wasm32")),
    all(feature = "plot-web", target_arch = "wasm32")
))]
pub(crate) use graphics_presentation::retire_selected_scene;
#[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
pub(crate) use graphics_presentation::stage_selected_scene;
#[cfg(all(test, feature = "plot-core"))]
pub(crate) use graphics_presentation::GraphicsFlushEffectSource;
#[cfg(feature = "plot-core")]
pub(crate) use graphics_presentation::{
    attach_disposition as attach_graphics_disposition,
    await_completion as await_graphics_completion,
};
pub use graphics_presentation::{
    GraphicsCallbackPolicy, GraphicsCallbackReceipt, GraphicsFlushDisposition, GraphicsFlushRate,
    GraphicsFlushReceipt, GraphicsFlushRequest, GraphicsPresentation, GraphicsSceneStaging,
    RuntimeGraphicsFlushOperation, RuntimeGraphicsPresentationService,
};
#[cfg(feature = "plot-core")]
pub use graphics_presentation::{
    RuntimeFreshAppFigurePreparation, RuntimeFreshAppFigureReservation, RuntimeGraphicsScene,
    RuntimeGraphicsSceneProposal,
};
pub(crate) use host_clipboard::{
    request as request_clipboard, unavailable as clipboard_unavailable,
};
pub use host_clipboard::{ClipboardRequest, ClipboardResponse, RuntimeClipboardService};
pub(crate) use host_dialog::{
    ask_question, input_unavailable, question_unavailable, request_input, select_directory,
    select_file_open, select_file_save,
};
pub use host_dialog::{
    InputDialogField, InputDialogRequest, InputDialogResponse, InputDialogWindowStyle,
    QuestionDialogInterpreter, QuestionDialogRequest, QuestionDialogResponse,
};
pub(crate) use host_document::request as request_document;
pub use host_document::{HostDocumentRequest, HostTextLocation, HostTextSelection};
#[cfg(feature = "plot-core")]
pub(crate) use host_inspector::{
    request as request_property_inspector, unavailable as property_inspector_unavailable,
};
pub use host_inspector::{
    PropertyInspectorRequest, PropertyInspectorResponse, PropertyInspectorRow,
    PropertyInspectorValue,
};
pub use host_secret_vault::wire as secret_vault_wire;
#[cfg(not(target_arch = "wasm32"))]
pub use host_secret_vault::NativeSecretVault;
pub use host_secret_vault::SecretVaultRelay;
pub use host_secret_vault::{
    MemorySecretVault, RuntimeSecretVault, SecretListing, SecretMetadata, SecretName, SecretValue,
    SecretVaultError, SecretVaultReply, SecretVaultRequest,
};
#[cfg(not(target_arch = "wasm32"))]
pub use host_secret_vault::{ServerAccountSecretVault, ServerSecretVaultAuthority};
#[cfg(not(target_arch = "wasm32"))]
pub use host_web::ExternalWebFile;
pub(crate) use host_web::{
    invalid_viewer_close_handle, SelectedWebViewer, MAX_VIEWER_DOCUMENT_BYTES,
};
pub use host_web::{
    ExternalWebLaunch, ExternalWebTarget, GeneratedWebViewerReport, PreparedWebViewerPresentation,
    RuntimeExternalWebService, RuntimePreparedWebViewer, RuntimeWebViewerService,
    RuntimeWebViewerTab, SelectedWebDocument, WebFileLocation, WebNavigation,
    WebViewerCommitOutcome, WebViewerContent, WebViewerOptions, WebViewerRequest, WebViewerTab,
};
#[cfg(target_os = "linux")]
pub use host_web::{SelectedWebDocumentLease, WebDocumentResourcePath};
pub(crate) use local_task_admission::LocalTaskCommandOrigin;
#[cfg(target_arch = "wasm32")]
pub use local_tasks::BrowserLocalTaskSupervisor;
pub use local_tasks::{
    CanonicalLocalTaskAdmission, LocalTaskOwnerToken, RuntimeLocalTaskFuture,
    RuntimeLocalTaskLease, RuntimeLocalTaskOutcome, RuntimeLocalTaskService,
};
#[cfg(not(target_arch = "wasm32"))]
pub use local_tasks::{RuntimeLocalTaskChildFactory, RuntimeLocalTaskSupervisor};
pub use managed_observations::{ManagedObservationLease, ManagedObservationPool};
pub(crate) use native_continuation::run_selected_callback_continuation_with;
pub use native_continuation::{
    run_native_continuation, run_native_continuation_with, run_owned_request_continuation,
    run_rooted_function_native_continuation, run_selected_callback_continuation,
    NativeContinuationPlacement,
};
pub use native_region_host_route::{NativeRegionHostOperation, NativeRegionHostRoute};
#[cfg(target_arch = "wasm32")]
pub use preferences::BrowserPreferenceService;
#[cfg(not(target_arch = "wasm32"))]
pub use preferences::NativePreferenceService;
pub use preferences::{
    CustomSetting, CustomSettingsGroup, CustomSettingsMutation, CustomSettingsSnapshot,
    IsolatedMemoryPreferenceService, PreferenceGroups, PreferenceServiceError, PreferenceValues,
    PreparedSettingsMutation, RuntimePreferenceService, SettingsMutationReceipt,
    SettingsReceiverIdentity,
};
pub use runtime::{
    ProgramExecutionAssignmentGuard, ProgramExecutionJobGuard, ProgramSourceSelectionError,
    RuntimeContext, RuntimeContextLocalId, RuntimeExecutionStack, RuntimeExecutionStackGuard,
    RuntimeLanguageMode, RuntimeLanguagePolicy, RuntimeStartupMode, SelectedGraphFunction,
    SelectedGraphFunctionResolver, SelectedMethodBodyOwner, SelectedMethodDispatch,
    DEFAULT_CALLSTACK_LIMIT, DEFAULT_ERROR_NAMESPACE,
};
#[cfg(all(target_arch = "wasm32", feature = "plot-web"))]
pub(crate) use scope::with_selected_web_render;
pub(crate) use scope::{
    with_original_scope, LazyRuntimeScope, PreparedUnselectedScope, RuntimeScopeFactory,
};
pub use scope::{
    ContextFuture, DeferredRuntimeFuture, PreparedRuntimeFutureScope, PreparedRuntimeScope,
    RuntimeContextGuard,
};
pub(crate) use services::complete_process_output_requires_evidence;
#[cfg(test)]
pub(crate) use services::test_managed_selection;
#[cfg(not(target_arch = "wasm32"))]
pub use services::RuntimeProcessService;
pub use services::{
    ForeignCall, ForeignCallCompletion, HostInteraction, NativeCapability,
    NativeLinkedCallbackPort, NativeLinkedDynamicPort, NativeLinkedHostPorts, ParallelCapability,
    RuntimeAccelerationService, RuntimeAnalysisService, RuntimeBaseWorkspaceService,
    RuntimeBuiltinService, RuntimeCallRequest, RuntimeCallRouter, RuntimeCallService,
    RuntimeCollectiveService, RuntimeDistributedCallRequest, RuntimeDistributedInvocation,
    RuntimeDistributedRetirement, RuntimeDistributedService, RuntimeDistributedSnapshot,
    RuntimeErrorService, RuntimeForeignService, RuntimeGraphObservationPermit,
    RuntimeGraphPlacementSelection, RuntimeHostEffectResourceService, RuntimeHostService,
    RuntimeHttpService, RuntimeManagedWholeWorkSelection, RuntimeNativeService,
    RuntimeObjectService, RuntimeParallelResources, RuntimeParallelService,
    RuntimePlacementFeedbackDelivery, RuntimePlacementFeedbackSource, RuntimePlacementService,
    RuntimeProgramCallable, RuntimeProgramService, RuntimeSelectedLocalServices,
    RuntimeServiceFuture, RuntimeServicePorts, RuntimeSignalMaterializationRequest,
    RuntimeSpmdAdmission, RuntimeSpmdGangLease, RuntimeSpmdOutput, RuntimeSpmdRetainedOutput,
    RuntimeSpmdService, RuntimeWholeWorkObservationAuthority, RuntimeWholeWorkObservationPermit,
    RuntimeWholeWorkProbeLease, RuntimeWholeWorkSelection, RuntimeWorkspaceService,
};
#[cfg(not(target_arch = "wasm32"))]
pub use services::{
    RuntimeAuthoredBuildPlan, RuntimeBuildPlanRunOptions, RuntimeBuildToolIntent,
    RuntimeBuildToolSource, RuntimeBuildToolTask, RuntimeCompiledBuildFile,
};
pub use source_evaluation::{
    execute_assignin_effect, execute_assignin_effect_view, execute_selected_dynamic_workspace,
    execute_selected_dynamic_workspace_retained, DynamicWorkspaceInvocation, NumericTextEvaluation,
    RuntimeSourceEvaluationAuthority, RuntimeSourceEvaluationService, SessionSourceEvaluation,
    SessionSourcePurpose, SourceEvaluationPolicy, SourceEvaluationProvenance,
};
#[cfg(feature = "plot-core")]
pub(crate) use state::GraphicsAppDataState;
pub(crate) use state::{RuntimeContextState, SourceState};
pub(crate) use super_constructor::RetainedSuperConstructorTarget;
pub use super_constructor::{
    RetainedClassDeclaration, RetainedConstructorDeclaration, RetainedSuperConstructorBinding,
};
pub use tcp::{
    RuntimeTcpBind, RuntimeTcpByteOrder, RuntimeTcpClient, RuntimeTcpClientStatus,
    RuntimeTcpCloseScope, RuntimeTcpConnect, RuntimeTcpInvocation, RuntimeTcpIssuer,
    RuntimeTcpReadMode, RuntimeTcpReadPublication, RuntimeTcpReadResult, RuntimeTcpServer,
    RuntimeTcpService,
};
pub(crate) use timer::{TimerAdmissionError, TimerFailureReceipt, TimerPhase};
pub use timing::{
    measure_selected_benchmark, measure_selected_numerical_benchmark,
    measure_selected_workload_column, BenchmarkTask, DeterministicTimingService,
    NumericalBenchmarkTask, RuntimeCalendarInstant, RuntimeObservationClockDomain,
    RuntimeObservationClockMode, RuntimeObservationComparisonError,
    RuntimePhysicalClockObservation, RuntimePhysicalObservationClock, RuntimeTimingService,
};
pub(crate) use timing::{StopwatchToken, ZonedCivilCalendar};
pub use user_path::{
    RuntimeUserPathService, UserPathMutation, UserPathServiceError, UserPathSetting,
    UserPathSnapshot,
};
pub use vm_fusion_completion::{
    RuntimeVmFusionGenerationPermit, VmFusionCompletionRight, VmFusionDeclineRight,
    VmFusionFeedbackLease, VmFusionInstalledRegion, VmFusionRegionRegistration,
    VmFusionSemanticIdentity, VmFusionSessionRegistration,
};
pub use vm_fusion_host_outputs::{
    VmFusionHostOutputEntry, VmFusionHostOutputs, VmFusionHostRealSlotSpec, VmFusionHostRetirement,
};
pub use vm_fusion_host_route::{VmFusionHostInstruction, VmFusionHostOperation, VmFusionHostRoute};

#[cfg(test)]
mod display_tests;
