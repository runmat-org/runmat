//! Source-local analyzer directives and metrics from the canonical parser.
use crate::source_metrics::{
    measure, BodyKind, ControlNesting, DecisionCounts, DeclaredArity, UnsuppressedAssignment,
};
use runmat_parser::{ParserOptions, Program, Span, SyntaxError};

pub use crate::loop_growth::LoopGrowth;
pub use crate::source_metrics::WorkspaceDeclaration;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AnalyzedBody {
    Script,
    Function(String),
    Anonymous,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComplexityEntry {
    pub body: AnalyzedBody,
    pub span: Span,
    pub counts: DecisionCounts,
    pub declared_arity: Option<DeclaredArity>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SuppressionScope {
    Line,
    File,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SuppressionDirective {
    pub comment: Span,
    pub line: usize,
    checks: Vec<(SuppressionScope, String)>,
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct SourceAnnotations {
    pub complexity: Vec<ComplexityEntry>,
    pub control_nesting: Vec<ControlNesting>,
    pub unsuppressed_assignments: Vec<UnsuppressedAssignment>,
    pub workspace_declarations: Vec<(WorkspaceDeclaration, Span)>,
    /// Assignments that grow a variable inside a loop (`AGROW`).
    pub loop_growth: Vec<LoopGrowth>,
    suppressions: Vec<SuppressionDirective>,
}

impl SourceAnnotations {
    /// Match a diagnostic already proven to belong to this source. The caller
    /// retains the unsuppressed diagnostic and must keep compiler failures
    /// visible; a directive cannot make invalid source executable.
    pub fn suppression(
        &self,
        check: &str,
        one_based_line: usize,
    ) -> Option<(&SuppressionDirective, SuppressionScope)> {
        self.suppressions.iter().find_map(|directive| {
            if directive.checks.is_empty() {
                return (directive.line == one_based_line)
                    .then_some((directive, SuppressionScope::Line));
            }
            directive.checks.iter().find_map(|(scope, candidate)| {
                ((*scope == SuppressionScope::File || directive.line == one_based_line)
                    && candidate.eq_ignore_ascii_case(check))
                .then_some((directive, *scope))
            })
        })
    }
}

/// Parse once, retaining lexical directives and metrics on the original body.
/// The project planner can still append companion programs afterward.
pub(crate) fn parse_annotated(
    text: &str,
    options: ParserOptions,
    annotations: &mut SourceAnnotations,
) -> Result<Program, SyntaxError> {
    let mut suppressions = Vec::new();
    let mut offset = 0;
    let mut line = 1;
    let parsed = runmat_parser::parse_with_options_observing_line_comments(
        text,
        options,
        |span, comment| {
            if let Some(checks) = parse_suppression(comment) {
                line += text.as_bytes()[offset..span.start]
                    .iter()
                    .filter(|&&byte| byte == b'\n')
                    .count();
                offset = span.start;
                suppressions.push(SuppressionDirective {
                    comment: span,
                    line,
                    checks,
                });
            }
        },
    );
    // A failed parse has no executable body geometry. Comments are still
    // useful to source tooling, independently of the syntax diagnostic.
    annotations.suppressions = suppressions;
    let measured = parsed.as_ref().map(measure).unwrap_or_default();
    annotations.control_nesting = measured.controls;
    annotations.unsuppressed_assignments = measured.unsuppressed_assignments;
    annotations.workspace_declarations = measured.workspace_declarations;
    annotations.loop_growth = parsed
        .as_ref()
        .map(crate::loop_growth::growing_assignments)
        .unwrap_or_default();
    annotations.complexity = measured
        .bodies
        .into_iter()
        .map(|entry| ComplexityEntry {
            body: match entry.kind {
                BodyKind::Script => AnalyzedBody::Script,
                BodyKind::Function(name) => AnalyzedBody::Function(name.into()),
                BodyKind::Anonymous => AnalyzedBody::Anonymous,
            },
            span: entry.span,
            counts: entry.counts,
            declared_arity: entry.declared_arity,
        })
        .collect();
    parsed
}

fn parse_suppression(comment: &str) -> Option<Vec<(SuppressionScope, String)>> {
    let rest = comment.strip_prefix("%#ok")?;
    let rest = match rest.as_bytes().first() {
        None => return Some(Vec::new()),
        Some(byte) if byte.is_ascii_whitespace() => rest.trim_start(),
        Some(b'<') => rest,
        _ => return None,
    };
    let Some(members) = rest.strip_prefix('<') else {
        // Text after the bare directive is an explanatory comment.
        return Some(Vec::new());
    };
    let (list, _) = members.split_once('>')?;
    list.split(',')
        .map(|entry| {
            let entry = entry.trim();
            let (coverage, check) = match entry.strip_prefix('*') {
                Some(check) => (SuppressionScope::File, check),
                None => (SuppressionScope::Line, entry),
            };
            let mut bytes = check.bytes();
            if !bytes
                .next()
                .is_some_and(|byte| byte.is_ascii_alphanumeric())
                || !bytes.all(|byte| byte.is_ascii_alphanumeric() || b"_.:-".contains(&byte))
            {
                return None;
            }
            Some((coverage, check.into()))
        })
        .collect()
}
