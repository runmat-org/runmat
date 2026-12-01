//! Read-only source analysis from the execution host. This port does not
//! make static analysis a dependency of the runtime or evaluate source code.
use super::{RuntimeContext, RuntimeServiceFuture};
use crate::RuntimeError;
use std::path::PathBuf;

mod resolve;
mod targets;
mod issue_tables;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AnalyzerPathMode {
    #[default]
    Search,
    Absolute,
}

#[derive(Clone, Debug, Default)]
pub enum AnalyzerConfiguration {
    #[default]
    Active,
    Factory,
    File(PathBuf),
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum AnalyzerSeverity {
    Error,
    Warning,
    Information,
    Help,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub struct AnalyzerLocation {
    pub start_line: usize,
    pub start_column: usize,
    pub end_line: usize,
    pub end_column: usize,
}

impl AnalyzerLocation {
    pub(crate) fn inclusive_end_column(self) -> usize {
        self.end_column
            .saturating_sub(1)
            .max(if self.start_line == self.end_line {
                self.start_column
            } else {
                1
            })
    }
}

/// One inclusive editor-column extent in a diagnostic spanning several lines.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AnalyzerLineExtent {
    pub line: usize,
    pub first_column: usize,
    pub last_column: usize,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum AnalyzerSuppressionScope {
    Line,
    File,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub struct AnalyzerSuppression {
    pub directive_line: usize,
    pub scope: AnalyzerSuppressionScope,
}

#[derive(Debug)]
pub struct AnalyzerDiagnostic {
    pub code: String,
    pub message: String,
    pub severity: AnalyzerSeverity,
    pub source: Option<PathBuf>,
    pub location: Option<AnalyzerLocation>,
    /// Calculated from the issuing source snapshot, never from a later reread.
    /// Single-line diagnostics use `location` directly.
    pub multiline: Vec<AnalyzerLineExtent>,
    /// A reviewed edit in the primary file, using byte offsets in its
    /// exact analyzed revision. Advisory suggestions do not authorize edits.
    pub replacement: Option<AnalyzerReplacement>,
    pub suppression: Option<AnalyzerSuppression>,
}

#[derive(Clone, Debug)]
pub struct AnalyzerReplacement {
    pub range: std::ops::Range<usize>,
    pub text: String,
}

/// A batch of reviewed edits to the same version of one analyzed source.
#[derive(Debug)]
pub struct AnalyzerSourceEdits {
    pub path: PathBuf,
    pub source_revision: runmat_execution::Digest,
    pub edits: Vec<AnalyzerReplacement>,
}

#[derive(Debug)]
pub enum AnalyzerBody {
    Script,
    Function(String),
    Anonymous,
}

#[derive(Debug)]
pub struct AnalyzerComplexity {
    pub body: AnalyzerBody,
    pub line: usize,
    pub column: usize,
    pub mccabe: usize,
    pub modified: usize,
}

#[derive(Debug)]
pub struct AnalyzedSource {
    /// Absolute path in the original provider's namespace.
    pub path: PathBuf,
    pub source_revision: runmat_execution::Digest,
    /// Comparison-only identity of the original selected source provider.
    /// Overlay-only or synthetic reports do not have a writable origin.
    pub provider_identity: Option<std::sync::Weak<dyn Send + Sync>>,
    pub diagnostics: Vec<AnalyzerDiagnostic>,
    pub complexity: Vec<AnalyzerComplexity>,
}

/// One node of a parse tree in preorder (source order). Offsets and lines
/// are 1-based and count characters, so they index the original text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParseTreeNode {
    /// Node kind name, such as `FUNCTION`, `ID` or `ANONID`.
    pub kind: String,
    /// Token text for leaf nodes (names and literals); empty otherwise.
    pub text: String,
    /// 1-based character offset of the node's first character.
    pub position: usize,
    /// 1-based line of the node's first character.
    pub line: usize,
    /// 1-based line of the node's last character.
    pub last_line: usize,
    /// 0-based index of the enclosing node; `None` for top-level nodes.
    pub parent: Option<usize>,
}

pub trait RuntimeSourceAnalyzer {
    /// Parse MATLAB source text into a flat preorder node table. A syntax
    /// error yields a single `ERR` node whose text is the parser message.
    fn parse_tree(
        &self,
        runtime: RuntimeContext,
        source: String,
    ) -> RuntimeServiceFuture<Result<Vec<ParseTreeNode>, RuntimeError>> {
        let _ = (runtime, source);
        Box::pin(async {
            Err(
                crate::build_runtime_error("mtree: this host does not provide a source parser")
                    .with_identifier("RunMat:mtree:ParserUnavailable")
                    .build(),
            )
        })
    }

    /// Paths come from the invocation's admitted filesystem and search
    /// resolution. Return one report per requested file, in request order.
    fn analyze(
        &self,
        runtime: RuntimeContext,
        paths: Vec<PathBuf>,
        search_paths: Vec<PathBuf>,
        configuration: AnalyzerConfiguration,
        provider_identity: Option<std::sync::Weak<dyn Send + Sync>>,
    ) -> RuntimeServiceFuture<Result<Vec<AnalyzedSource>, RuntimeError>>;

    /// Apply all edits to a single file or leave it unchanged. Offsets remain
    /// relative to the original source, including when the edits are reordered.
    fn apply_source_edits(
        &self,
        runtime: RuntimeContext,
        original_provider: std::sync::Weak<dyn Send + Sync>,
        request: AnalyzerSourceEdits,
    ) -> RuntimeServiceFuture<Result<(), RuntimeError>>;
}
