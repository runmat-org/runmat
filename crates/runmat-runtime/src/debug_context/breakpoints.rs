//! Breakpoint selectors retained by exactly one runtime session.

use crate::context::{
    host_allocation::require_unbounded_workspace, RuntimeContext, RuntimeContextLocalId,
};
use crate::source_context::{RuntimeSourceRef, SelectedProgramSourceOwner};
use crate::{build_runtime_error, RuntimeError};
use runmat_execution::Digest;
use runmat_types::Span;
use std::{collections::HashMap, sync::Arc};

/// Exact authored location selected from an issued program source. It can be
/// matched after recompilation, without trusting a reusable runtime source ID
/// or a function's ordinal in a different compiler product.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct SourceBreakpointSite {
    session: RuntimeContextLocalId,
    path: Arc<str>,
    revision: Digest,
    span: Span,
}

impl SourceBreakpointSite {
    pub fn path(&self) -> &str {
        &self.path
    }

    pub fn revision(&self) -> Digest {
        self.revision
    }

    pub fn span(&self) -> Span {
        self.span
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
    sources: HashMap<SourceBreakpointSite, Option<Arc<str>>>,
}

impl RuntimeContext {
    pub fn has_source_breakpoints(&self) -> bool {
        !self
            .state()
            .debugger_breakpoints
            .borrow()
            .sources
            .is_empty()
    }

    /// An unrelated file or an edited version cannot select the debug route.
    pub fn has_source_breakpoints_in(&self, owner: &SelectedProgramSourceOwner) -> bool {
        let state = self.state().debugger_breakpoints.borrow();
        if state.sources.is_empty() || !owner.is_issued_in(self) {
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
        if !owner.is_issued_in(self) {
            return None;
        }
        source.resolve_in(self)?;
        let info = owner.issued_source_info_for(owner.source_ordinal_for(source)?)?;
        if info.text.get(span.start..span.end)?.is_empty() {
            return None;
        }
        Some(SourceBreakpointSite {
            session: self.local_identity(),
            path: Arc::clone(
                info.fullpath_name
                    .as_ref()
                    .filter(|path| !path.is_empty())?,
            ),
            revision: info.portable_identity()?.content_revision,
            span,
        })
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
                if site.session != self.local_identity() {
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
                Ok((site, condition.map(Arc::from)))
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
        if state.sources.is_empty() {
            return None;
        }
        let site = self.debugger_source_site(owner, source, span)?;
        let condition = state.sources.get(&site)?.clone();
        Some(SourceBreakpoint { site, condition })
    }

    /// Remove just the specified site. Another runtime cannot remove it.
    pub fn remove_source_breakpoint(&self, site: &SourceBreakpointSite) -> bool {
        site.session == self.local_identity()
            && self
                .state()
                .debugger_breakpoints
                .borrow_mut()
                .sources
                .remove(site)
                .is_some()
    }
}
