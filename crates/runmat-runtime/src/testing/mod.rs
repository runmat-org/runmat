mod artifacts;
mod class_instance;
mod class_registry;
mod constraint_equality;
mod context;
mod failure_callbacks;
mod figure_diagnostic;
mod objects;
mod portable_exception;
mod records;
mod run_test_hook;
mod runner_text;
pub mod selectors;
mod services;
mod suite_plugin_data;

pub(crate) use crate::builtins::testing::fixtures::{
    empty_test_fixture_array, prebuilt_fixture_members,
};
#[doc(hidden)]
pub use crate::builtins::testing::fixtures::{ActivePathFixture, RetainedPathFixture};
pub use artifacts::{
    CapturedTestArtifact, CapturedTestArtifactDirectory, LocalTestArtifactReceipt,
    LocalTestArtifacts, ReservedTestArtifactDirectory, WorkerTestArtifactBoundary,
};
#[doc(hidden)]
pub use class_instance::SelectedTestClassInstance;
pub(crate) use class_registry::ensure_testing_class_family;
pub use class_registry::ensure_testing_classes;
pub(crate) use class_registry::selected_test_case_class;
pub(crate) use constraint_equality::{constraint_values_equal, tolerance_mismatch};
pub(crate) use context::current_diagnostic_source;
pub(crate) use context::evaluate_selected_figure_diagnostic;
pub(crate) use context::record_runtime_path_restore;
pub(crate) use context::record_strict_warning_failure;
pub(crate) use context::selected_shared_fixture_receivers;
pub(crate) use context::try_register_failure_figure;
pub(crate) use context::ContextState;
pub use context::TestDiagnosticInstructionScope;
pub use context::{
    active_test_context, ensure_runtime_teardown_available, ensure_runtime_teardown_available_in,
    install_test_context, install_test_context_in, record_runtime_teardown, record_test_command,
    ActiveTestContext, RuntimeTeardownAction, RuntimeTeardownInvocation, TestContextGuard,
    TestContextHandle,
};
pub(crate) use context::{
    evaluate_active_failure_callbacks, record_passing_diagnostic, register_failure_callback,
    register_failure_text, wants_passing_diagnostics,
};
pub use failure_callbacks::{
    finish_capture as finish_failure_diagnostic_capture, FailureCallbackRegistry,
    FailureDiagnosticAction, SelectedFailureCallbacks,
};
pub(crate) use figure_diagnostic::construct as construct_figure_diagnostic;
pub(crate) use figure_diagnostic::diagnose as diagnose_figure;
#[doc(hidden)]
pub use figure_diagnostic::{FigureDiagnostic, LocalDiagnostic};
pub use objects::{
    admits_test_suite, diagnostic_object, fixture_object, object_array_or_scalar,
    object_array_or_scalar_in_context, object_from_fields_in_context, plugin_object,
    replace_object_properties_in_context, test_case_object, test_case_object_in_context,
    test_result_object, test_result_object_in_context, test_suite_object,
    test_suite_object_in_context, TEST_CASE_CLASS, TEST_RESULT_CLASS, TEST_SUITE_CLASS,
};
#[doc(hidden)]
pub use portable_exception::{decode_observed_test_exception, encode_observed_test_exception};
#[doc(hidden)]
pub use records::recorded_test_details_from_events;
pub use records::recorded_test_details_in_context;
pub(crate) use records::{
    admits_diagnostic_record_array, select as select_diagnostic_records, RecordSelection,
};
#[doc(hidden)]
pub use run_test_hook::{
    prepare_selected_run_test_hook, prepare_selected_worker_suite_hook,
    report_selected_plugin_group, selected_plugin_supports_parallel,
    selected_worker_plugin_receiver, SelectedRunTestHook, SelectedWorkerSuiteHook,
};
pub(crate) use run_test_hook::{resume_selected_run_test_hook, ProtectedRunTestHook};
pub(crate) use run_test_hook::{retrieve_group_value, store_group_value};
pub(crate) use runner_text::{ensure_scope_class, ensure_verbosity_class};
pub use runner_text::{
    DiagnosticRecordingSettings, RunnerTextOutput, TestRunnerExecution, TestRunnerOutput,
    TestVerbosity,
};
pub(crate) use services::run_test_suite_in_context;
pub use services::{
    discover_tests, discover_tests_in_context, install_test_services, install_test_services_in,
    run_tests, run_tests_in_context, RunSuiteFuture, RuntimeTestServices, TestServicesGuard,
};
#[doc(hidden)]
pub use suite_plugin_data::SelectedSuitePluginData;
