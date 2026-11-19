//! Source-local function selection for debugger locations.

use super::ExecutableUnit;
use runmat_execution::FunctionBindingOrigin;
use runmat_parser::debugger::DebugStopLocation;
use runmat_static_analysis::project::composition::function_leaf_name;
use runmat_types::{FunctionId, FunctionKind, FunctionSourceRole, ProgramSourceId};
use std::num::NonZeroUsize;

impl ExecutableUnit {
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
