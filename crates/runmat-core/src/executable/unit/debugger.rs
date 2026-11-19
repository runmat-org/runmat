//! Source-local function selection for debugger locations.

use super::ExecutableUnit;
use runmat_execution::{Digest, ExecutableEntrypointKind, FunctionBindingOrigin};
use runmat_parser::debugger::DebugStopLocation;
use runmat_runtime::context::RuntimeContext;
use runmat_runtime::debug_context::breakpoints::SourceBreakpointSite;
use runmat_static_analysis::project::composition::function_leaf_name;
use runmat_types::{FunctionId, FunctionKind, FunctionSourceRole, ProgramSourceId, Span};
use runmat_vm::{locate_projected_debugger_statement, ProjectedDebuggerLocation};
use std::num::NonZeroUsize;

/// Exact statement address in a compiled source revision. A lookup does not
/// install a breakpoint or authorize resuming any execution.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DebuggerStatementLocation {
    pub origin: FunctionBindingOrigin,
    pub source_revision: Digest,
    pub span: Span,
    pub line: u64,
    source_site: Option<SourceBreakpointSite>,
}

impl DebuggerStatementLocation {
    /// File-backed sites can be retained by the originating runtime. Inline
    /// executable locations have no stable file address.
    pub fn source_site(&self) -> Option<&SourceBreakpointSite> {
        self.source_site.as_ref()
    }
}

impl ExecutableUnit {
    pub(crate) fn register_debugger_breakpoint(
        &self,
        runtime: &RuntimeContext,
        marker: Option<&str>,
        location: DebugStopLocation<'_>,
        condition: Option<&str>,
    ) -> Result<DebuggerStatementLocation, runmat_runtime::RuntimeError> {
        let (statement, site) = self.prepare_debugger_breakpoint(runtime, marker, location)?;
        runtime.record_source_breakpoint(site, condition)?;
        Ok(statement)
    }

    pub(crate) fn prepare_debugger_breakpoint(
        &self,
        runtime: &RuntimeContext,
        marker: Option<&str>,
        location: DebugStopLocation<'_>,
    ) -> Result<(DebuggerStatementLocation, SourceBreakpointSite), runmat_runtime::RuntimeError>
    {
        let unavailable = |message: String| {
            runmat_runtime::build_runtime_error(message)
                .with_identifier("RunMat:Debug:StatementStopUnavailable")
                .build()
        };
        let statement = self
            .locate_debugger_statement(runtime, marker, location)
            .map_err(unavailable)?
            .ok_or_else(|| {
                unavailable(
                    "the selected source has no executable statement at that location".into(),
                )
            })?;
        let site = statement
            .source_site()
            .ok_or_else(|| unavailable("the selected statement has no issued file address".into()))?
            .clone();
        Ok((statement, site))
    }

    /// Resolve parsed debugger operands against this unit's immutable local
    /// code and source binding. No transport envelope is required.
    pub fn locate_debugger_statement(
        &self,
        runtime: &RuntimeContext,
        marker: Option<&str>,
        location: DebugStopLocation<'_>,
    ) -> Result<Option<DebuggerStatementLocation>, String> {
        runmat_runtime::context::host_allocation::require_unbounded_workspace(
            Some(runtime),
            "debugger source lookup",
            "projecting the selected compiler source requires an unrestricted workspace",
        )
        .map_err(|error| error.to_string())?;
        let revision = &self.revision().program_revision;
        let selector = if let Some(origin) = self.debugger_function_origin(marker, location)? {
            ProjectedDebuggerLocation::FunctionFirst(origin)
        } else {
            let (kind, function) = self.entrypoint_identity(None)?;
            let entry = function
                .map(|id| FunctionBindingOrigin::from_revision(revision, id))
                .transpose()
                .map_err(|error| error.to_string())?;
            match (location, kind, entry) {
                (DebugStopLocation::First, ExecutableEntrypointKind::Script, Some(origin)) => {
                    ProjectedDebuggerLocation::ScriptFirst(origin)
                }
                (DebugStopLocation::First, ExecutableEntrypointKind::Function, Some(origin)) => {
                    ProjectedDebuggerLocation::FunctionFirst(origin)
                }
                (DebugStopLocation::First, ExecutableEntrypointKind::DeclarationOnly, _) => {
                    ProjectedDebuggerLocation::FileLine {
                        line: NonZeroUsize::MIN,
                        script: None,
                    }
                }
                (DebugStopLocation::Line(line), kind, _) => ProjectedDebuggerLocation::FileLine {
                    line,
                    script: entry.filter(|_| kind == ExecutableEntrypointKind::Script),
                },
                _ => return Err("debugger location has no selected executable body".into()),
            }
        };
        let runtime = self
            .bind_runtime_sources(runtime.clone())?
            .with_program_revision(Some(revision.clone()));
        let owner = self.selected_source_owner(&runtime)?;
        let bytecode = self.runtime_bytecode(&runtime)?;
        let site = locate_projected_debugger_statement(&runtime, &owner, &bytecode, selector)
            .map_err(|error| error.to_string())?;
        let Some(site) = site else { return Ok(None) };
        let function_path = self.debugger_presentation_path(site.origin())?;
        let anonymous = match location {
            DebugStopLocation::Anonymous { line, ordinal } => Some((line, ordinal)),
            _ => None,
        };
        Ok(Some(DebuggerStatementLocation {
            origin: site.origin(),
            source_revision: Digest::sha256(self.source().text.as_bytes()),
            span: site.span(),
            line: site.line(),
            source_site: runtime
                .debugger_source_site(&owner, site.source(), site.span())
                .map(|site| site.with_presentation(function_path, anonymous)),
        }))
    }

    fn debugger_presentation_path(
        &self,
        origin: FunctionBindingOrigin,
    ) -> Result<Option<String>, String> {
        // The synthetic script body lives in the unit's entry bytecode,
        // outside its callable registry. It has no function path.
        let (kind, entry) = self.entrypoint_identity(None)?;
        if let (ExecutableEntrypointKind::Script, Some(entry)) = (kind, entry) {
            let script =
                FunctionBindingOrigin::from_revision(&self.revision().program_revision, entry)
                    .map_err(|error| error.to_string())?;
            if origin == script {
                return Ok(None);
            }
        }
        let mut function = self.local_function_for_origin(origin)?;
        let mut names = Vec::new();
        while let Some(body) = function.and_then(|id| self.mir().functions.get(&id)) {
            if body.kind == FunctionKind::Named {
                names.push(function_leaf_name(&body.name.0));
            }
            function = body.parent;
        }
        names.reverse();
        Ok((!names.is_empty()).then(|| names.join(">")))
    }

    /// Select the exact compiled function for an explicit debugger location.
    /// A file-wide line or default request returns `None`; selecting its
    /// executable statement is a separate operation. This does not set a stop.
    pub fn debugger_function_origin(
        &self,
        marker: Option<&str>,
        location: DebugStopLocation<'_>,
    ) -> Result<Option<FunctionBindingOrigin>, String> {
        let function = match (marker, location) {
            (Some(path), DebugStopLocation::First) => self.debugger_named_path(path)?,
            (Some(_), _) => {
                return Err("a function marker and explicit location cannot be combined".into())
            }
            (None, DebugStopLocation::LocalFunction(name)) => {
                let source = self.primary_source_id()?;
                self.unique_debugger_name(source, name, |metadata| {
                    metadata.parent.is_none() && metadata.source_role == FunctionSourceRole::Local
                })?
            }
            (None, DebugStopLocation::Anonymous { line, ordinal }) => {
                self.debugger_anonymous_on_line(line, ordinal)?
            }
            (None, DebugStopLocation::First | DebugStopLocation::Line(_)) => return Ok(None),
        };
        let origin = self
            .functions()
            .get_current(function)
            .and_then(|body| body.binding_origin)
            .ok_or("the selected function has no executable debugger identity")?;
        if self.local_function_for_origin(origin)? != Some(function) {
            return Err("the selected function belongs to a different executable revision".into());
        }
        Ok(Some(origin))
    }

    fn debugger_named_path(&self, path: &str) -> Result<FunctionId, String> {
        let source = self.primary_source_id()?;
        let mut names = path.split('>');
        let first = names
            .next()
            .expect("split always supplies at least one name");
        let mut parent = self.unique_debugger_name(source, first, |metadata| {
            match (metadata.source_role, metadata.parent) {
                (FunctionSourceRole::Local | FunctionSourceRole::Primary, None) => true,
                (FunctionSourceRole::Nested, Some(parent)) => {
                    self.mir().functions.get(&parent).is_some_and(|ancestor| {
                        ancestor.source == source
                            && ancestor.source_role == FunctionSourceRole::Primary
                    })
                }
                _ => false,
            }
        })?;
        for name in names {
            parent = self.unique_debugger_name(source, name, |metadata| {
                metadata.source_role == FunctionSourceRole::Nested
                    && metadata.parent == Some(parent)
            })?;
        }
        Ok(parent)
    }

    fn unique_debugger_name(
        &self,
        source: ProgramSourceId,
        name: &str,
        matches_parent: impl Fn(&runmat_mir::MirFunctionMetadata) -> bool,
    ) -> Result<FunctionId, String> {
        let mut definitions = self.mir().functions.iter().filter(|(_, metadata)| {
            metadata.source == source
                && metadata.kind == FunctionKind::Named
                && function_leaf_name(&metadata.name.0) == name
                && matches_parent(metadata)
        });
        let (function, _) = definitions.next().ok_or_else(|| {
            format!("function '{name}' does not occur at the requested location in this source")
        })?;
        if definitions.next().is_some() {
            return Err(format!(
                "function '{name}' is ambiguous at the requested location in this source"
            ));
        }
        Ok(*function)
    }

    fn debugger_anonymous_on_line(
        &self,
        line: NonZeroUsize,
        ordinal: NonZeroUsize,
    ) -> Result<FunctionId, String> {
        let missing = || format!("anonymous function {ordinal} is absent on line {line}");
        let source = self.primary_source_id()?;
        let text = &self.source().text;
        let start = std::iter::once(0)
            .chain(text.match_indices('\n').map(|(offset, _)| offset + 1))
            .nth(line.get() - 1)
            .ok_or_else(missing)?;
        let end = text[start..]
            .find('\n')
            .map_or(text.len(), |size| start + size);
        let mut definitions: Vec<_> = self
            .mir()
            .functions
            .iter()
            .filter_map(|(function, body)| {
                let offset = body.span.start;
                (body.source == source
                    && body.kind == FunctionKind::Anonymous
                    && body.source_role == FunctionSourceRole::Anonymous
                    && (start..end).contains(&offset))
                .then_some((offset, *function))
            })
            .collect();
        definitions.sort_unstable_by_key(|(offset, _)| *offset);
        if definitions.windows(2).any(|pair| pair[0].0 == pair[1].0) {
            return Err(format!(
                "line {line} contains ambiguous anonymous function locations"
            ));
        }
        definitions
            .get(ordinal.get() - 1)
            .map(|(_, function)| *function)
            .ok_or_else(missing)
    }
}
