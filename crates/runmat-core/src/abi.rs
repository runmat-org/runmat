use runmat_gc::{Trace, Tracer};
use runmat_hir::{BindingName, DefPath, Span};
use runmat_parser::CompatMode;
use runmat_value::Value;
use uuid::Uuid;

use crate::execution::{ExecutionProfiling, StdinEvent};
use crate::fusion::FusionPlanSnapshot;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum SourceInput {
    Path(String),
    Text {
        name: String,
        text: String,
    },
    /// Exact bytes read once through the canonical path-source reader. Unlike
    /// Text's display name, this carries an issued source access path.
    CapturedPath(CapturedPathSource),
}

impl SourceInput {
    /// Exact captured bytes only; never reread a path for identity reporting.
    pub fn captured_text(&self) -> Option<&str> {
        match self {
            Self::CapturedPath(source) => Some(source.text()),
            Self::Text { text, .. } => Some(text),
            Self::Path(_) => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CapturedPathSource {
    display_name: String,
    access_path: String,
    text: std::sync::Arc<str>,
}

impl CapturedPathSource {
    pub(crate) fn new(display_name: String, access_path: String, text: String) -> Self {
        Self {
            display_name,
            access_path,
            text: text.into(),
        }
    }

    pub(crate) fn into_parts(self) -> (String, String, String) {
        (self.display_name, self.access_path, self.text.to_string())
    }

    pub(crate) fn access_path(&self) -> &str {
        &self.access_path
    }

    pub(crate) fn display_name(&self) -> &str {
        &self.display_name
    }

    pub(crate) fn text(&self) -> &str {
        &self.text
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostExecutionPolicy {
    pub top_level_await: bool,
    pub dynamic_eval: bool,
}

impl Default for HostExecutionPolicy {
    fn default() -> Self {
        Self {
            top_level_await: true,
            dynamic_eval: true,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WorkspaceHandle(pub Uuid);

#[derive(Debug, Clone)]
pub struct ExecutionRequest {
    pub source: SourceInput,
    pub compatibility: CompatMode,
    pub host_policy: HostExecutionPolicy,
    pub requested_outputs: runmat_hir::RequestedOutputCount,
    pub workspace: WorkspaceHandle,
}

impl ExecutionRequest {
    pub fn for_source(
        source: SourceInput,
        compatibility: CompatMode,
        host_policy: HostExecutionPolicy,
        workspace: WorkspaceHandle,
    ) -> Self {
        Self {
            source,
            compatibility,
            host_policy,
            requested_outputs: runmat_hir::RequestedOutputCount::One,
            workspace,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ExecutionSourceContext {
    pub name: String,
    pub text: Option<String>,
    pub identity: Option<SourceIdentity>,
}

impl ExecutionSourceContext {
    pub fn source_name(&self) -> &str {
        &self.name
    }

    pub fn source_text(&self) -> Option<&str> {
        self.text.as_deref()
    }
}

#[derive(Debug)]
pub struct ExecutionResponse {
    /// Canonical lock for the dependency graph actually used by captured execution.
    pub dependency_lock: Option<String>,
    pub source_context: ExecutionSourceContext,
    pub result: std::result::Result<
        runmat_runtime::execution::RootedResult<ExecutionOutcome>,
        crate::RunError,
    >,
}

impl Trace for ExecutionOutcome {
    fn trace(&self, tracer: &mut dyn Tracer) {
        match &self.flow {
            RuntimeFlow::Single(value) => value.trace(tracer),
            RuntimeFlow::OutputList(values) => {
                for value in values {
                    value.trace(tracer);
                }
            }
            RuntimeFlow::NoValue | RuntimeFlow::DynamicList(_) => {}
        }
        for update in &self.workspace_delta.upserts {
            update.value.trace(tracer);
        }
        for event in &self.display_events {
            event.value.trace(tracer);
        }
    }
}

#[derive(Debug)]
pub struct ExecutionOutcome {
    pub flow: RuntimeFlow,
    pub workspace_delta: WorkspaceDelta,
    pub display_events: Vec<DisplayEvent>,
    pub streams: runmat_runtime::console::CapturedConsoleEntries,
    pub diagnostics: Vec<RuntimeDiagnostic>,
    pub effects: Vec<ObservedEffect>,
    pub suspension: Option<Suspension>,
    pub profiling: Option<ExecutionProfiling>,
    pub execution_time_ms: u64,
    pub used_jit: bool,
    pub type_info: Option<String>,
    pub figures_touched: Vec<u32>,
    pub stdin_events: Vec<StdinEvent>,
    pub fusion_plan: Option<FusionPlanSnapshot>,
}

impl ExecutionOutcome {
    /// Language failures can be reported with committed workspace effects in
    /// an otherwise successfully delivered response.
    pub fn has_errors(&self) -> bool {
        self.diagnostics
            .iter()
            .any(|diagnostic| diagnostic.severity == DiagnosticSeverity::Error)
    }

    /// Recover the delivered language error for callers that cannot continue
    /// after a failed script. A delivered outcome can still retain effects.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn language_error(&self) -> Option<runmat_runtime::RuntimeError> {
        let diagnostic = self
            .diagnostics
            .iter()
            .find(|item| item.severity == DiagnosticSeverity::Error)?;
        let mut error = runmat_runtime::build_runtime_error(diagnostic.message.clone())
            .with_identifier(diagnostic.code.clone())
            .with_call_stack(diagnostic.callstack.clone())
            .with_call_frames_elided(diagnostic.callstack_elided);
        if let Some(span) = diagnostic.span {
            let width = span.end.saturating_sub(span.start).max(1);
            error = error.with_span((span.start, width).into());
        }
        Some(error.build())
    }
}

impl Default for ExecutionOutcome {
    fn default() -> Self {
        Self {
            flow: RuntimeFlow::NoValue,
            workspace_delta: WorkspaceDelta::default(),
            display_events: Vec::new(),
            streams: Default::default(),
            diagnostics: Vec::new(),
            effects: Vec::new(),
            suspension: None,
            profiling: None,
            execution_time_ms: 0,
            used_jit: false,
            type_info: None,
            figures_touched: Vec::new(),
            stdin_events: Vec::new(),
            fusion_plan: None,
        }
    }
}

#[derive(Debug, Clone)]
pub enum RuntimeFlow {
    NoValue,
    Single(Value),
    OutputList(runmat_value::OutputListStorage),
    DynamicList(DynamicListHandle),
}

impl RuntimeFlow {
    pub fn output_list(values: Vec<Value>) -> Self {
        Self::OutputList(runmat_value::OutputListStorage::unbounded(values))
    }

    pub fn is_no_value(&self) -> bool {
        matches!(self, Self::NoValue)
    }

    pub fn durable_workspace_value(&self) -> Option<&Value> {
        match self {
            Self::Single(value) => Some(value),
            Self::NoValue | Self::OutputList(_) | Self::DynamicList(_) => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DynamicListHandle(pub Uuid);

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum SourceIdentity {
    Interactive { session: Uuid },
    PathAndContentHash { path: String, hash: String },
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum WorkspaceBindingKey {
    Interactive {
        session: Uuid,
        name: BindingName,
    },
    SourceBinding {
        source: SourceIdentity,
        def_path: DefPath,
        binding: BindingName,
    },
    Global {
        scope: GlobalScopeKey,
        name: BindingName,
    },
    GlobalSlot {
        scope: GlobalScopeKey,
        slot: usize,
    },
    Persistent {
        function: DefPath,
        name: BindingName,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum GlobalScopeKey {
    Session(Uuid),
    Package(String),
}

impl WorkspaceBindingKey {
    pub(crate) fn is_global(&self) -> bool {
        matches!(self, Self::Global { .. } | Self::GlobalSlot { .. })
    }
}

#[derive(Debug, Clone)]
pub struct WorkspaceBindingValue {
    /// Storage identity, which may differ from the workspace spelling.
    pub key: WorkspaceBindingKey,
    pub name: BindingName,
    pub value: Value,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkspaceBindingRemoval {
    /// The retired identity; `name` identifies the visible workspace entry.
    pub key: WorkspaceBindingKey,
    pub name: BindingName,
}

#[derive(Debug, Clone, Default)]
pub struct WorkspaceDelta {
    pub version: u64,
    pub upserts: Vec<WorkspaceBindingValue>,
    pub removals: Vec<WorkspaceBindingRemoval>,
    pub full_snapshot_required: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InitFact {
    Unassigned,
    MaybeAssigned,
    DefinitelyAssigned,
}

#[derive(Debug, Clone)]
pub struct DisplayEvent {
    pub label: DisplayLabel,
    pub value: Value,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DisplayLabel {
    Binding(BindingName),
    Literal(String),
    Anonymous,
}

/// Presentation source retained by the innermost failing frame. Keep the
/// shared text out of Debug output and never reopen a path to render it.
#[derive(Clone, PartialEq, Eq)]
pub struct DiagnosticSource(pub runmat_runtime::CallFrameDiagnosticSource);

impl std::fmt::Debug for DiagnosticSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("DiagnosticSource")
            .field(&self.0.display_name())
            .finish()
    }
}

impl DiagnosticSource {
    pub fn text(&self) -> Option<&str> {
        match &self.0 {
            runmat_runtime::CallFrameDiagnosticSource::Local { text, .. } => Some(text),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuntimeDiagnostic {
    pub source: Option<DiagnosticSource>,
    pub code: String,
    pub severity: DiagnosticSeverity,
    pub message: String,
    pub span: Option<Span>,
    pub callstack: Vec<String>,
    pub callstack_elided: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiagnosticSeverity {
    Error,
    Warning,
    Info,
    Hint,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ObservedEffect {
    Workspace(WorkspaceEffectKind),
    Environment(EnvironmentEffectKind),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WorkspaceEffectKind {
    Load,
    Clear,
    AssignIn,
    EvalIn,
    DeclareGlobal,
    DeclarePersistent,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EnvironmentEffectKind {
    ChangeDirectory,
    MutatePath,
    ClearFunctionCache,
    ClearClassCache,
    InvalidateDynamicLookup,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Suspension {
    pub task: Uuid,
    pub frame: Uuid,
    pub resume_point: ResumePoint,
    pub pending: PendingOperation,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResumePoint {
    BytecodePc(usize),
    Host(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PendingOperation {
    HostInteraction,
    Provider,
    Filesystem,
    Timer,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runtime_flow_distinguishes_durable_values_from_lists() {
        let value = Value::Num(1.0);
        assert!(RuntimeFlow::NoValue.is_no_value());
        assert!(RuntimeFlow::Single(value)
            .durable_workspace_value()
            .is_some());
        assert!(RuntimeFlow::output_list(vec![Value::Num(1.0)])
            .durable_workspace_value()
            .is_none());
    }

    #[test]
    fn execution_outcome_defaults_to_empty_no_value_contract() {
        let outcome = ExecutionOutcome::default();
        assert!(outcome.flow.is_no_value());
        assert!(outcome.workspace_delta.upserts.is_empty());
        assert!(outcome.workspace_delta.removals.is_empty());
        assert!(!outcome.workspace_delta.full_snapshot_required);
        assert!(outcome.display_events.is_empty());
        assert!(outcome.streams.is_empty());
        assert!(outcome.diagnostics.is_empty());
        assert!(outcome.effects.is_empty());
        assert!(outcome.suspension.is_none());
        assert_eq!(outcome.execution_time_ms, 0);
        assert!(!outcome.used_jit);
        assert!(outcome.type_info.is_none());
        assert!(outcome.figures_touched.is_empty());
        assert!(outcome.stdin_events.is_empty());
        assert!(outcome.fusion_plan.is_none());
    }

    #[test]
    fn workspace_keys_are_stable_boundary_identities() {
        let session = Uuid::from_u128(1);
        let key = WorkspaceBindingKey::Interactive {
            session,
            name: BindingName("adjusted".to_string()),
        };
        assert_eq!(
            key,
            WorkspaceBindingKey::Interactive {
                session,
                name: BindingName("adjusted".to_string())
            }
        );
    }
}
