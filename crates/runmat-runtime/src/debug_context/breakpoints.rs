//! Breakpoint selectors retained by exactly one runtime session.

use crate::context::{
    host_allocation::require_unbounded_workspace, RuntimeContext, RuntimeContextLocalId,
};
use crate::source_context::{RuntimeSourceRef, SelectedProgramSourceOwner};
use crate::{build_runtime_error, RuntimeError};
use runmat_execution::Digest;
use runmat_types::Span;
use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

#[derive(Clone, Debug, Eq, Hash, Ord, PartialOrd, PartialEq)]
pub enum EventBreakpoint {
    UnsuppressedOutput,
    Nonfinite,
    Message {
        kind: DebuggerMessageEvent,
        identifier: Option<Arc<str>>,
    },
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialOrd, PartialEq)]
pub enum DebuggerMessageEvent {
    Error,
    CaughtError,
    Warning,
}

impl DebuggerMessageEvent {
    pub fn label(self) -> &'static str {
        match self {
            Self::Error => "error",
            Self::CaughtError => "caught error",
            Self::Warning => "warning",
        }
    }

    pub fn from_label(label: &str) -> Option<Self> {
        match label {
            "error" => Some(Self::Error),
            "caught error" => Some(Self::CaughtError),
            "warning" => Some(Self::Warning),
            _ => None,
        }
    }
}

impl EventBreakpoint {
    pub fn label(&self) -> &'static str {
        match self {
            Self::UnsuppressedOutput => "unsuppressed output",
            Self::Nonfinite => "naninf",
            Self::Message { kind, .. } => kind.label(),
        }
    }

    pub fn identifier(&self) -> Option<&str> {
        match self {
            Self::Message { identifier, .. } => identifier.as_deref(),
            Self::UnsuppressedOutput | Self::Nonfinite => None,
        }
    }
}

/// Exact authored location selected from an issued program source. It can be
/// matched after recompilation, without trusting a reusable runtime source ID
/// or a function's ordinal in a different compiler product.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct SourceBreakpointKey {
    session: RuntimeContextLocalId,
    path: Arc<str>,
    revision: Digest,
    span: Span,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SourceBreakpointSite {
    key: SourceBreakpointKey,
    line: u64,
    function_path: Option<Arc<str>>,
    anonymous: Option<std::num::NonZeroUsize>,
}

impl SourceBreakpointSite {
    pub fn path(&self) -> &str {
        &self.key.path
    }

    pub fn revision(&self) -> Digest {
        self.key.revision
    }

    pub fn span(&self) -> Span {
        self.key.span
    }

    pub fn line(&self) -> u64 {
        self.line
    }

    pub fn function_path(&self) -> Option<&str> {
        self.function_path.as_deref()
    }

    pub fn anonymous(&self) -> Option<std::num::NonZeroUsize> {
        self.anonymous
    }

    /// Add presentation data from the same compiled unit. Revision and span
    /// remain the authority used for runtime matching.
    pub fn with_presentation(
        mut self,
        function_path: Option<String>,
        anonymous: Option<(std::num::NonZeroUsize, std::num::NonZeroUsize)>,
    ) -> Self {
        self.function_path = function_path.map(Arc::from);
        if let Some((defining_line, ordinal)) = anonymous {
            self.line = defining_line.get() as u64;
            self.anonymous = Some(ordinal);
        }
        self
    }
}

/// The selected authored condition, if present. The original frame must
/// evaluate it before the execution's debugger can suspend.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SourceBreakpoint {
    site: SourceBreakpointSite,
    condition: Option<Arc<str>>,
}

impl SourceBreakpoint {
    pub fn site(&self) -> &SourceBreakpointSite {
        &self.site
    }

    pub fn condition(&self) -> Option<&str> {
        self.condition.as_deref()
    }
}

#[derive(Debug, Default)]
pub(crate) struct BreakpointState {
    sources: HashMap<SourceBreakpointKey, SourceBreakpoint>,
    events: HashSet<EventBreakpoint>,
}

impl RuntimeContext {
    pub fn has_source_breakpoints(&self) -> bool {
        self.observes_debugger_breakpoints()
            && !self
                .state()
                .debugger_breakpoints
                .borrow()
                .sources
                .is_empty()
    }

    /// Preflight for an already resolved file. Execution still has to bind
    /// its issued source and select the precise authored statement.
    pub fn has_source_breakpoints_for_file(&self, path: &str, revision: Digest) -> bool {
        self.observes_debugger_breakpoints()
            && self
                .state()
                .debugger_breakpoints
                .borrow()
                .sources
                .keys()
                .any(|site| site.path.as_ref() == path && site.revision == revision)
    }

    /// An unrelated file or an edited version cannot select the debug route.
    pub fn has_source_breakpoints_in(&self, owner: &SelectedProgramSourceOwner) -> bool {
        let state = self.state().debugger_breakpoints.borrow();
        if !self.observes_debugger_breakpoints()
            || state.sources.is_empty()
            || !owner.is_issued_in(self)
        {
            return false;
        }
        owner.selected_sources().any(|(_, source, info)| {
            let (Some(path), Some(identity)) =
                (info.fullpath_name.as_ref(), info.portable_identity())
            else {
                return false;
            };
            state
                .sources
                .keys()
                .any(|site| site.path == *path && site.revision == identity.content_revision)
                && source.resolve_in(self).is_some()
        })
    }

    /// Create a site only from a live, admitted source with a physical file
    /// path and an exact content revision. Inline source and synthetic spans
    /// cannot address a file breakpoint.
    pub fn debugger_source_site(
        &self,
        owner: &SelectedProgramSourceOwner,
        source: RuntimeSourceRef,
        span: Span,
    ) -> Option<SourceBreakpointSite> {
        let (key, text) = self.debugger_source_key(owner, source, span)?;
        let (line, _) = crate::CallFrameDiagnosticSource::line_column_from_text(
            text,
            Some((span.start, span.end)),
        )?;
        Some(SourceBreakpointSite {
            key,
            line,
            function_path: None,
            anonymous: None,
        })
    }

    fn debugger_source_key<'a>(
        &self,
        owner: &'a SelectedProgramSourceOwner,
        source: RuntimeSourceRef,
        span: Span,
    ) -> Option<(SourceBreakpointKey, &'a str)> {
        if !owner.is_issued_in(self) {
            return None;
        }
        source.resolve_in(self)?;
        let info = owner.issued_source_info_for(owner.source_ordinal_for(source)?)?;
        if info.text.get(span.start..span.end)?.is_empty() {
            return None;
        }
        Some((
            SourceBreakpointKey {
                session: self.local_identity(),
                path: Arc::clone(
                    info.fullpath_name
                        .as_ref()
                        .filter(|path| !path.is_empty())?,
                ),
                revision: info.portable_identity()?.content_revision,
                span,
            },
            &info.text,
        ))
    }

    /// Retain a source selector in the originating session. Replacing one
    /// selector updates its condition; it does not create a second stop.
    /// This does not suspend any invocation.
    pub fn record_source_breakpoint(
        &self,
        site: SourceBreakpointSite,
        condition: Option<&str>,
    ) -> Result<(), RuntimeError> {
        self.record_source_breakpoints([(site, condition)])
    }

    /// Validate a complete restore before changing the session registry.
    pub fn record_source_breakpoints<'a>(
        &self,
        sites: impl IntoIterator<Item = (SourceBreakpointSite, Option<&'a str>)>,
    ) -> Result<(), RuntimeError> {
        require_unbounded_workspace(
            Some(self),
            "debugger breakpoint storage",
            "retained breakpoint metadata requires an unrestricted workspace",
        )?;
        let sites = sites
            .into_iter()
            .map(|(site, condition)| {
                if site.key.session != self.local_identity() {
                    return Err(build_runtime_error(
                        "breakpoint belongs to a different runtime session",
                    )
                    .with_identifier("RunMat:Debug:ForeignBreakpoint")
                    .build());
                }
                if condition.is_some_and(|condition| condition.trim().is_empty()) {
                    return Err(build_runtime_error(
                        "breakpoint condition must be a nonempty expression",
                    )
                    .with_identifier("RunMat:Debug:InvalidCondition")
                    .build());
                }
                Ok((
                    site.key.clone(),
                    SourceBreakpoint {
                        site,
                        condition: condition.map(Arc::from),
                    },
                ))
            })
            .collect::<Result<Vec<_>, _>>()?;
        self.state()
            .debugger_breakpoints
            .borrow_mut()
            .sources
            .extend(sites);
        Ok(())
    }

    /// Query one exact statement of the current executable. With no
    /// configured breakpoint this does not inspect the source catalog.
    pub fn source_breakpoint_at(
        &self,
        owner: &SelectedProgramSourceOwner,
        source: RuntimeSourceRef,
        span: Span,
    ) -> Option<SourceBreakpoint> {
        let state = self.state().debugger_breakpoints.borrow();
        if !self.observes_debugger_breakpoints() || state.sources.is_empty() {
            return None;
        }
        let (key, _) = self.debugger_source_key(owner, source, span)?;
        state.sources.get(&key).cloned()
    }

    /// Remove just the specified site. Another runtime cannot remove it.
    pub fn remove_source_breakpoint(&self, site: &SourceBreakpointSite) -> bool {
        site.key.session == self.local_identity()
            && self
                .state()
                .debugger_breakpoints
                .borrow_mut()
                .sources
                .remove(&site.key)
                .is_some()
    }

    pub fn source_breakpoints(&self) -> Vec<SourceBreakpoint> {
        self.state()
            .debugger_breakpoints
            .borrow()
            .sources
            .values()
            .cloned()
            .collect()
    }

    pub fn clear_source_breakpoints(&self, path: Option<&str>, function_path: Option<&str>) {
        self.state()
            .debugger_breakpoints
            .borrow_mut()
            .sources
            .retain(|_, breakpoint| {
                let site = breakpoint.site();
                let matches = path.is_none_or(|path| site.path() == path)
                    && function_path.is_none_or(|name| site.function_path() == Some(name));
                !matches
            });
    }

    pub fn has_debugger_breakpoints(&self) -> bool {
        if !self.observes_debugger_breakpoints() {
            return false;
        }
        let state = self.state().debugger_breakpoints.borrow();
        !state.sources.is_empty() || !state.events.is_empty()
    }

    pub fn stops_on_debugger_event(&self, event: &EventBreakpoint) -> bool {
        self.observes_debugger_breakpoints()
            && self
                .state()
                .debugger_breakpoints
                .borrow()
                .events
                .contains(event)
    }

    pub fn stops_on_debugger_message(
        &self,
        kind: DebuggerMessageEvent,
        identifier: Option<&str>,
    ) -> bool {
        self.observes_debugger_breakpoints()
            && self.state().debugger_breakpoints.borrow().events.iter().any(|event| {
                matches!(event, EventBreakpoint::Message { kind: selected, identifier: filter }
                    if *selected == kind && filter.as_deref().is_none_or(|filter| Some(filter) == identifier))
            })
    }

    pub fn has_debugger_error_breakpoints(&self) -> bool {
        self.state().debugger_errors_enabled.get() && self.observes_debugger_breakpoints()
    }

    pub fn has_debugger_nonfinite_breakpoint(&self) -> bool {
        self.state().debugger_nonfinite_enabled.get() && self.observes_debugger_breakpoints()
    }

    pub fn set_event_breakpoint(
        &self,
        event: EventBreakpoint,
        enabled: bool,
    ) -> Result<(), RuntimeError> {
        if enabled {
            require_unbounded_workspace(
                Some(self),
                "debugger event",
                "retained event breakpoints require an unrestricted workspace",
            )?;
        }
        let mut state = self.state().debugger_breakpoints.borrow_mut();
        if enabled {
            state.events.insert(event);
        } else if let EventBreakpoint::Message {
            kind,
            identifier: None,
        } = &event
        {
            state.events.retain(|event| {
                !matches!(event, EventBreakpoint::Message { kind: selected, .. } if selected == kind)
            });
        } else {
            state.events.remove(&event);
        }
        let has_message_kind = |wanted| {
            state.events.iter().any(
                |event| matches!(event, EventBreakpoint::Message { kind, .. } if *kind == wanted),
            )
        };
        self.state()
            .debugger_warnings_enabled
            .set(has_message_kind(DebuggerMessageEvent::Warning));
        self.state().debugger_errors_enabled.set(
            has_message_kind(DebuggerMessageEvent::Error)
                || has_message_kind(DebuggerMessageEvent::CaughtError),
        );
        self.state()
            .debugger_nonfinite_enabled
            .set(state.events.contains(&EventBreakpoint::Nonfinite));
        Ok(())
    }

    pub fn event_breakpoints(&self) -> Vec<EventBreakpoint> {
        let mut events = self
            .state()
            .debugger_breakpoints
            .borrow()
            .events
            .iter()
            .cloned()
            .collect::<Vec<_>>();
        events.sort_unstable();
        events
    }

    pub fn clear_debugger_breakpoints(&self) {
        let mut state = self.state().debugger_breakpoints.borrow_mut();
        state.sources.clear();
        state.events.clear();
        self.state().debugger_warnings_enabled.set(false);
        self.state().debugger_errors_enabled.set(false);
        self.state().debugger_nonfinite_enabled.set(false);
    }
}
