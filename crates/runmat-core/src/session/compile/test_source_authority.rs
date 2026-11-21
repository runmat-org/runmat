//! The frozen test run may select source files outside package source roots.
//! This issued overlay binds their exact bytes to the installed project graph
//! without pretending that they are package-owned sources.

use super::{
    is_class_source_body, is_function_source_body, qualify_companion_classdefs,
    qualify_companion_functions, CompanionSourceDiscovery, SourceContextData,
};
use crate::ExecutableSource;
use runmat_test::descriptor::{SourceDescriptor, SourceSpan};
use runmat_test::discovery::{
    FrozenTestRunSnapshot, MaterializationKind, MaterializationRequest, RunSourceOrigin,
};
use runmat_types::{ClassIdentity, ClassMethodRole, ProgramSourceId};
use std::cell::Cell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;

pub(in crate::session) struct CapturedTestSourceAuthority<'a> {
    snapshot: &'a FrozenTestRunSnapshot,
    primary_owner: &'a str,
    primary_relative: &'a str,
    primary_access: Option<String>,
    project_paths: HashSet<String>,
    owner_roots: BTreeMap<String, PathBuf>,
    captured_access: HashMap<String, usize>,
    selection: TestSourceSelection<'a>,
    generated_class_default: Cell<bool>,
}

#[derive(Clone, Copy)]
pub(super) enum TestSourceSelection<'a> {
    Whole,
    Class {
        class: &'a ClassIdentity,
        span: SourceSpan,
    },
    Section(SourceSpan),
    SharedFixture(&'a MaterializationRequest),
}

impl TestSourceSelection<'_> {
    fn span(self) -> Option<SourceSpan> {
        match self {
            Self::Whole => None,
            Self::Section(span) | Self::Class { span, .. } => Some(span),
            Self::SharedFixture(request) => Some(request.source.span),
        }
    }
}

impl<'a> CapturedTestSourceAuthority<'a> {
    pub(super) fn new(
        snapshot: &'a FrozenTestRunSnapshot,
        descriptor: &'a SourceDescriptor,
        selected: &ExecutableSource,
        selection: TestSourceSelection<'a>,
        handoff: Option<&runmat_package::FrozenProjectHandoff>,
    ) -> Result<Self, String> {
        snapshot.validate().map_err(|error| error.to_string())?;
        if let Some(handoff) = handoff {
            let installed = handoff.revision();
            if snapshot.program_revision.graph_digest().bytes() != installed.graph_digest.bytes()
                || snapshot.base_source_digest != installed.source_revision.to_string()
            {
                return Err("test source snapshot differs from installed project revision".into());
            }
        }
        if descriptor.owner_identity != selected.owner_identity
            || descriptor.relative_path != selected.relative_path
        {
            return Err("selected test source differs from its frozen descriptor".into());
        }
        let source = snapshot
            .sources
            .iter()
            .find(|source| {
                source.owner_identity == descriptor.owner_identity
                    && source.relative_path == descriptor.relative_path
            })
            .ok_or("selected test source is absent from its frozen run")?;
        if source.content != selected.text {
            return Err("selected test bytes differ from their frozen source".into());
        }
        if selection.span().is_some_and(|span| {
            source
                .content
                .get(span.start_byte as usize..span.end_byte as usize)
                .is_none()
        }) {
            return Err("selected test span is not a frozen UTF-8 source range".into());
        }
        if let TestSourceSelection::SharedFixture(request) = selection {
            if request.kind != MaterializationKind::FixtureExpression
                || request.program_revision != snapshot.program_revision
                || &request.source != descriptor
                || request.semantic_path != descriptor.semantic_path
            {
                return Err("shared fixture request differs from its frozen declaration".into());
            }
        }
        let workspace_root = handoff
            .map(|handoff| handoff.project.workspace_root.clone())
            .unwrap_or_else(|| PathBuf::from("__runmat_frozen_test_source__"));
        let owner_roots = {
            let root = &workspace_root;
            let mut owners = BTreeMap::new();
            for source in &snapshot.sources {
                if !owners.contains_key(&source.owner_identity) {
                    let owner_root = if source.owner_identity == "path:workspace" {
                        root.clone()
                    } else {
                        root.join(".runmat-captured-tests")
                            .join(owners.len().to_string())
                    };
                    owners.insert(source.owner_identity.clone(), owner_root);
                }
            }
            owners
        };
        let primary_access = owner_roots
            .get(&source.owner_identity)
            .map(|root| access_path(root, &source.relative_path));
        let mut project_sources = HashMap::new();
        for (descriptor, path) in handoff
            .into_iter()
            .flat_map(|handoff| handoff.project.all_sources())
        {
            if project_sources
                .insert(
                    path.to_string_lossy().replace('\\', "/"),
                    *descriptor.id.content_digest.bytes(),
                )
                .is_some()
            {
                return Err("captured project has ambiguous source access paths".into());
            }
        }
        let project_paths = project_sources.keys().cloned().collect::<HashSet<_>>();
        let mut captured_access = HashMap::with_capacity(snapshot.sources.len());
        for (index, source) in snapshot.sources.iter().enumerate() {
            let root = owner_roots
                .get(&source.owner_identity)
                .ok_or("frozen test source has no issued access root")?;
            if captured_access
                .insert(access_path(root, &source.relative_path), index)
                .is_some()
            {
                return Err("distinct frozen test sources share one issued access path".into());
            }
        }
        for source in &snapshot.sources {
            if source.origin != RunSourceOrigin::Saved {
                continue;
            }
            let Some(root) = owner_roots.get(&source.owner_identity) else {
                continue;
            };
            let full = access_path(root, &source.relative_path);
            if let Some(expected) = project_sources.get(&full) {
                if expected != runmat_execution::Digest::sha256(source.content.as_bytes()).bytes() {
                    return Err(
                        "frozen saved test companion differs from captured project source".into(),
                    );
                }
            }
        }
        if snapshot.sources.iter().any(|source| {
            source.owner_identity != "path:workspace"
                && owner_roots.get(&source.owner_identity).is_some_and(|root| {
                    project_paths.contains(&access_path(root, &source.relative_path))
                })
        }) {
            return Err("issued test access path collides with captured project source".into());
        }
        Ok(Self {
            snapshot,
            primary_owner: &source.owner_identity,
            primary_relative: &source.relative_path,
            primary_access,
            project_paths,
            owner_roots,
            captured_access,
            selection,
            generated_class_default: Cell::new(false),
        })
    }

    /// Keep the original primary file and its local definitions in the source
    /// table; select executable section statements from the parsed program.
    pub(super) fn select_program(
        &self,
        program: &mut runmat_parser::Program,
        source: &str,
        compatibility: runmat_parser::CompatMode,
    ) -> Result<(), String> {
        let selected = match self.selection {
            TestSourceSelection::Whole => return Ok(()),
            TestSourceSelection::Class { class, span } => {
                let generated = super::super::dynamic::lower_frozen_test_default_constructor(
                    class,
                    runmat_types::Span {
                        start: span.start_byte as usize,
                        end: span.end_byte as usize,
                    },
                    &mut program.body,
                )
                .map_err(|error| error.to_string())?;
                self.generated_class_default.set(generated);
                return Ok(());
            }
            TestSourceSelection::Section(span) => span,
            TestSourceSelection::SharedFixture(request) => {
                return select_shared_fixture(program, source, request, compatibility);
            }
        };
        let start = selected.start_byte as usize;
        let end = selected.end_byte as usize;
        let authentic = if program.sections.is_empty() {
            start == 0 && end == source.len()
        } else {
            program
                .sections
                .iter()
                .any(|section| section.body_span.start == start && section.body_span.end == end)
        };
        if !authentic {
            return Err("selected test section differs from parsed frozen source".into());
        }
        program.body.retain(|statement| {
            let span = statement.span();
            matches!(statement, runmat_parser::Stmt::Function { .. })
                || (span.start >= start && span.end <= end)
        });
        program
            .sections
            .retain(|section| section.body_span.start == start && section.body_span.end == end);
        Ok(())
    }

    pub(super) fn primary_access_path(&self) -> Option<&str> {
        self.primary_access.as_deref()
    }

    /// A generated empty body initializes inherited defaults using the normal
    /// selected class projection. It can represent only an ancestry with no
    /// authored parent constructor effects to execute.
    pub(super) fn check_generated_class_default(
        &self,
        mir: &runmat_mir::MirAssembly,
        primary_source: Option<ProgramSourceId>,
    ) -> Result<bool, String> {
        let TestSourceSelection::Class { class, .. } = self.selection else {
            return Ok(false);
        };
        if !self.generated_class_default.get() {
            return Ok(false);
        }
        let mut current = class.clone();
        let mut visited = HashSet::new();
        loop {
            let is_primary = &current == class;
            if !visited.insert(current.clone()) {
                return Err("frozen TestCase default construction has cyclic ancestry".into());
            }
            let mut matching = mir
                .classes
                .iter()
                .filter(|declaration| current.matches_qualified_name(&declaration.name));
            let declaration = matching
                .next()
                .ok_or("frozen TestCase default constructor lacks a retained class declaration")?;
            if matching.next().is_some()
                || (is_primary && Some(declaration.source) != primary_source)
            {
                return Err(
                    "frozen TestCase default constructor has ambiguous class authority".into(),
                );
            }
            if !is_primary
                && declaration
                    .methods
                    .iter()
                    .any(|method| method.role == ClassMethodRole::Constructor && !method.is_static)
            {
                return Err(
                    "frozen TestCase default construction does not yet invoke an authored superclass constructor"
                        .into(),
                );
            }
            let inheritance = &declaration.inheritance;
            let parent =
                match &inheritance.direct_superclasses {
                    Some(parents) => match parents.names.as_slice() {
                        [parent] => parent.clone(),
                        _ => return Err(
                            "frozen TestCase default construction requires one selected superclass"
                                .into(),
                        ),
                    },
                    None => inheritance
                        .declared_super_class
                        .as_ref()
                        .ok_or("frozen TestCase class has no selected framework ancestry")
                        .and_then(|name| {
                            ClassIdentity::new(name)
                                .map_err(|_| "frozen TestCase superclass identity is invalid")
                        })?,
                };
            if parent.is(runmat_types::standard::UNIT_TEST_CASE) {
                if mir
                    .classes
                    .iter()
                    .any(|declaration| parent.matches_qualified_name(&declaration.name))
                {
                    return Err("frozen TestCase ancestry shadows its framework base".into());
                }
                return Ok(true);
            }
            current = parent;
        }
    }

    pub(super) fn executable_selection(
        &self,
    ) -> Option<crate::executable::ExecutableSourceSelection> {
        use crate::executable::ExecutableSourceSelection;
        match self.selection {
            TestSourceSelection::Whole | TestSourceSelection::Class { .. } => None,
            TestSourceSelection::Section(span) => Some(ExecutableSourceSelection::ScriptSection {
                start_byte: span.start_byte,
                end_byte: span.end_byte,
            }),
            TestSourceSelection::SharedFixture(request) => {
                Some(ExecutableSourceSelection::TestFixtureDeclaration {
                    start_byte: request.source.span.start_byte,
                    end_byte: request.source.span.end_byte,
                })
            }
        }
    }

    pub(super) fn selects_shared_fixture(&self) -> bool {
        matches!(self.selection, TestSourceSelection::SharedFixture(_))
    }

    pub(super) fn captured_text_for(&self, path: &std::path::Path) -> Option<&str> {
        let access = path.to_string_lossy().replace('\\', "/");
        self.captured_access
            .get(&access)
            .and_then(|index| self.snapshot.sources.get(*index))
            .map(|source| source.content.as_str())
    }

    pub(super) fn source_identity(
        &self,
        full_path: &str,
        text: &str,
    ) -> Result<Option<(String, String)>, String> {
        if self.project_paths.contains(full_path) {
            // The installed graph owns this location. Captured test bytes may
            // overlay its body, but cannot mint a second package identity.
            return Ok(None);
        }
        let matching = self
            .captured_access
            .get(full_path)
            .and_then(|index| self.snapshot.sources.get(*index));
        let Some(source) = matching else {
            return Ok(None);
        };
        if source.content != text {
            return Err("test companion bytes differ from their frozen source".into());
        }
        Ok(Some((
            source.owner_identity.clone(),
            source.relative_path.clone(),
        )))
    }

    pub(super) fn add_companions(
        &self,
        discovered: &mut CompanionSourceDiscovery,
        compat: runmat_parser::CompatMode,
    ) -> Result<(), String> {
        for source in &self.snapshot.sources {
            if source.owner_identity == self.primary_owner
                && source.relative_path == self.primary_relative
            {
                continue;
            }
            let root = self
                .owner_roots
                .get(&source.owner_identity)
                .ok_or("frozen test companion has no issued source root")?;
            let full_path = access_path(root, &source.relative_path);
            if self.project_paths.contains(&full_path) {
                // Frozen graph composition read these bytes from the captured
                // snapshot through captured_text_for, retaining package scope.
                continue;
            }
            discovered.statements.retain(|statement| {
                statement
                    .source
                    .as_ref()
                    .and_then(|context| context.fullpath_name.as_deref())
                    != Some(full_path.as_str())
            });
            discovered.observed_sources.retain(|observed| {
                observed.access_path.to_string_lossy().replace('\\', "/") != full_path
            });
            if !source.content.contains("function") && !source.content.contains("classdef") {
                continue;
            }
            let program = runmat_parser::parse_with_options(
                &source.content,
                runmat_parser::ParserOptions::new(compat),
            )
            .map_err(|error| format!("frozen test companion {}: {error}", source.relative_path))?;
            let is_class_source = is_class_source_body(&program.body);
            if !is_function_source_body(&program.body) && !is_class_source {
                continue;
            }
            let mut body = program.body;
            if let Some(qualified) = captured_qualified_name(&source.relative_path) {
                if is_class_source {
                    qualify_companion_classdefs(&mut body, &qualified);
                } else {
                    qualify_companion_functions(&mut body, &qualified);
                }
            }
            discovered.extend_body(
                body,
                None,
                Default::default(),
                Some(SourceContextData {
                    display_name: source.relative_path.clone(),
                    fullpath_name: Some(full_path),
                    text: source.content.clone(),
                }),
            );
        }
        Ok(())
    }
}

fn select_shared_fixture(
    program: &mut runmat_parser::Program,
    source: &str,
    request: &MaterializationRequest,
    compatibility: runmat_parser::CompatMode,
) -> Result<(), String> {
    use runmat_parser::{ParserOptions, Stmt};
    let span = request.source.span;
    let start = span.start_byte as usize;
    let end = span.end_byte as usize;
    let owner = request
        .semantic_path
        .strip_suffix("/shared-fixtures")
        .ok_or("selected request is not a class-declared shared fixture")?;
    let owner = owner.rsplit('.').next().unwrap_or(owner);
    let mut selected = program
        .body
        .iter()
        .filter_map(|statement| match statement {
            Stmt::ClassDef {
                name, attributes, ..
            } if name == owner => Some(attributes),
            _ => None,
        })
        .flatten()
        .filter(|attribute| {
            attribute.name.eq_ignore_ascii_case("SharedTestFixtures")
                && attribute.span.start == start
                && attribute.span.end == end
                && attribute.value.as_deref() == Some(request.expression.as_str())
        });
    if selected.next().is_none() || selected.next().is_some() {
        return Err(
            "shared fixture request does not uniquely identify its parsed declaration".into(),
        );
    }
    let declaration = source
        .get(start..end)
        .ok_or("invalid shared fixture source span")?;
    let prefix = declaration
        .strip_suffix(&request.expression)
        .ok_or("shared fixture expression differs from its authored source bytes")?;
    let expression_start = start + prefix.len();
    // Reparse only the admitted expression with its original byte offsets.
    // The full original class source remains the executable source record.
    let mut expression_source = source.as_bytes()[..expression_start]
        .iter()
        .map(|&byte| match byte {
            b'\n' | b'\r' => char::from(byte),
            _ => ' ',
        })
        .collect::<String>();
    expression_source.push_str(&request.expression);
    let mut initializer =
        runmat_parser::parse_with_options(&expression_source, ParserOptions::new(compatibility))
            .map_err(|error| format!("invalid shared fixture expression: {error}"))?;
    let [Stmt::ExprStmt(_, _, _)] = initializer.body.as_slice() else {
        return Err("a shared fixture initializer must be one expression".into());
    };
    let Some(Stmt::ExprStmt(expression, _, span)) = initializer.body.pop() else {
        unreachable!("one fixture expression checked above")
    };
    // The entrypoint return is explicit; it cannot depend on an ambient ans
    // or echo the retained object into the test console.
    program.body.retain(|statement| {
        matches!(
            statement,
            Stmt::ClassDef { .. } | Stmt::Import { .. } | Stmt::Function { .. }
        )
    });
    program
        .body
        .insert(0, Stmt::Assign("ans".into(), expression, true, span));
    program.sections.clear();
    Ok(())
}

/// A frozen buffer can be outside the installed source graph, but its
/// `+package`/`@class` directory suffix still supplies language scope. Plain
/// containing directories such as `tests/` are not package components.
fn captured_qualified_name(relative: &str) -> Option<String> {
    let path = std::path::Path::new(relative);
    let mut scope = Vec::new();
    let mut started = false;
    for component in path.parent()?.components() {
        let segment = component.as_os_str().to_str()?;
        if let Some(name) = segment
            .strip_prefix('+')
            .or_else(|| segment.strip_prefix('@'))
        {
            if name.is_empty() {
                return None;
            }
            scope.push(name.to_owned());
            started = true;
        } else if started {
            return None;
        }
    }
    if scope.is_empty() {
        return None;
    }
    scope.push(path.file_stem()?.to_str()?.to_owned());
    Some(scope.join("."))
}

fn access_path(root: &std::path::Path, relative: &str) -> String {
    root.join(relative).to_string_lossy().replace('\\', "/")
}

#[cfg(test)]
mod tests {
    use super::captured_qualified_name;

    #[test]
    fn frozen_companion_scope_ignores_plain_containing_directories() {
        assert_eq!(
            captured_qualified_name("tests/+signals/@Filter/step.m"),
            Some("signals.Filter.step".into())
        );
        assert_eq!(captured_qualified_name("tests/helper.m"), None);
    }
}
