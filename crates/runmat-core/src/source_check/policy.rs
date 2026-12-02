//! Read configuration through the selected provider and apply source-only checks.
mod custom;
mod statement_output;
mod string_literal;

use runmat_hir::{HirDiagnostic, HirDiagnosticSeverity, LoweringResult, Span};
use runmat_runtime::context::AnalyzerConfiguration;
use runmat_static_analysis::source_annotations::{
    AnalyzedBody, SourceAnnotations, WorkspaceDeclaration,
};
use serde::Deserialize;
use std::{
    collections::{BTreeMap, HashMap},
    io,
    path::{Path, PathBuf},
    sync::Arc,
};

const DIRECTORY: &str = "resources";
const FILENAME: &str = "codeAnalyzerConfiguration.json";
const MAX_CONFIG_BYTES: u64 = 1024 * 1024;
const LINE_LENGTH_CHECK: &str = "LLMNC";
const INPUT_COUNT_CHECK: &str = "FCNIL";
const OUTPUT_COUNT_CHECK: &str = "FCNOL";
const FUNCTION_LENGTH_CHECK: &str = "FCNLL";
const NESTING_CHECK: &str = "MNCSN";

const POLICY_DIAGNOSTIC_CATEGORY: &str = "analyzer-policy";

pub(super) fn is_policy_diagnostic(diagnostic: &HirDiagnostic) -> bool {
    !diagnostic.blocks_execution()
        && diagnostic.category.as_deref() == Some(POLICY_DIAGNOSTIC_CATEGORY)
}

pub(super) fn permits_automatic_replacement(category: Option<&str>, id: &str) -> bool {
    category == Some(POLICY_DIAGNOSTIC_CATEGORY)
        && (statement_output::is_check(id) || id == string_literal::CHECK)
}

#[derive(Clone, Copy, Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
enum Base {
    #[default]
    ClosestParentFolder,
    Factory,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Document {
    #[serde(rename = "name")]
    _name: Option<String>,
    #[serde(rename = "description")]
    _description: Option<String>,
    #[serde(rename = "author")]
    _author: Option<String>,
    #[serde(rename = "schemaVersion")]
    _schema_version: Option<String>,
    #[serde(rename = "guidelineVersion")]
    _guideline_version: Option<String>,
    #[serde(default)]
    base_configuration: Base,
    #[serde(default)]
    checks: Checks,
}

#[derive(Clone, Debug, Default, Deserialize)]
struct Checks {
    #[serde(rename = "LLMNC", default)]
    line_length: LimitSettings,
    #[serde(rename = "FCNIL", default)]
    input_count: LimitSettings,
    #[serde(rename = "FCNOL", default)]
    output_count: LimitSettings,
    #[serde(rename = "FCNLL", default)]
    function_length: LimitSettings,
    #[serde(rename = "MNCSN", default)]
    nesting: LimitSettings,
    #[serde(rename = "NOPTS", default)]
    script_output: ToggleSettings,
    #[serde(rename = "NOPRT", default)]
    function_output: ToggleSettings,
    #[serde(rename = "STRQUOT", default)]
    string_literal: ToggleSettings,
    #[serde(rename = "GVMIS", default)]
    global_declaration: ToggleSettings,
    #[serde(rename = "DAFPV", default)]
    persistent_declaration: ToggleSettings,
    #[serde(rename = "AGROW", default)]
    loop_growth: ToggleSettings,
    #[serde(flatten)]
    custom: BTreeMap<String, custom::Settings>,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ToggleSettings {
    enabled: Option<bool>,
    severity: Option<Severity>,
    message_text: Option<String>,
}

impl ToggleSettings {
    fn overlay(self, inherited: Self) -> Self {
        Self {
            enabled: self.enabled.or(inherited.enabled),
            severity: self.severity.or(inherited.severity),
            message_text: self.message_text.or(inherited.message_text),
        }
    }
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct LimitSettings {
    enabled: Option<bool>,
    severity: Option<Severity>,
    limit: Option<usize>,
    message_text: Option<String>,
}

impl LimitSettings {
    fn overlay(self, inherited: Self) -> Self {
        Self {
            enabled: self.enabled.or(inherited.enabled),
            severity: self.severity.or(inherited.severity),
            limit: self.limit.or(inherited.limit),
            message_text: self.message_text.or(inherited.message_text),
        }
    }

    fn effective(self, id: &str) -> Result<Option<LimitRule>, String> {
        if !self.enabled.unwrap_or(false) {
            return Ok(None);
        }
        let limit = self
            .limit
            .ok_or_else(|| format!("an enabled {id} check requires a limit"))?;
        if id == LINE_LENGTH_CHECK && limit == 0 {
            return Err(format!("an enabled {id} check requires a positive limit"));
        }
        Ok(Some(LimitRule {
            limit,
            severity: self.severity.unwrap_or_default(),
            message: self.message_text,
        }))
    }
}

#[derive(Clone, Copy, Debug, Default, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Severity {
    #[default]
    Warning,
    Error,
    Info,
}
impl From<Severity> for HirDiagnosticSeverity {
    fn from(value: Severity) -> Self {
        match value {
            Severity::Warning => Self::Warning,
            Severity::Error => Self::Error,
            Severity::Info => Self::Information,
        }
    }
}

#[derive(Clone, Default)]
pub(super) struct AnalyzerPolicy {
    line_length: Option<LimitRule>,
    input_count: Option<LimitRule>,
    output_count: Option<LimitRule>,
    function_length: Option<LimitRule>,
    nesting: Option<LimitRule>,
    script_output: ToggleSettings,
    function_output: ToggleSettings,
    string_literal: ToggleSettings,
    global_declaration: ToggleSettings,
    persistent_declaration: ToggleSettings,
    loop_growth: ToggleSettings,
    custom: Arc<custom::CustomChecks>,
}

#[derive(Clone)]
struct LimitRule {
    limit: usize,
    severity: Severity,
    message: Option<String>,
}

impl LimitRule {
    fn diagnostic(
        &self,
        id: &'static str,
        span: Span,
        default: impl FnOnce() -> String,
    ) -> HirDiagnostic {
        diagnostic(id, self.severity, &self.message, span, default)
    }
}

fn diagnostic(
    id: &str,
    severity: Severity,
    message: &Option<String>,
    span: Span,
    default: impl FnOnce() -> String,
) -> HirDiagnostic {
    HirDiagnostic::new(
        id,
        HirDiagnosticSeverity::from(severity),
        message.clone().unwrap_or_else(default),
        span,
    )
    .with_category(POLICY_DIAGNOSTIC_CATEGORY)
    .with_runtime_check()
}

impl AnalyzerPolicy {
    fn from_layers(layers: Vec<Checks>) -> Result<Self, String> {
        let merged = layers
            .into_iter()
            .rev()
            .fold(Checks::default(), |mut inherited, child| {
                for (id, settings) in child.custom {
                    let parent = inherited.custom.remove(&id).unwrap_or_default();
                    inherited.custom.insert(id, settings.overlay(parent));
                }
                Checks {
                    line_length: child.line_length.overlay(inherited.line_length),
                    input_count: child.input_count.overlay(inherited.input_count),
                    output_count: child.output_count.overlay(inherited.output_count),
                    function_length: child.function_length.overlay(inherited.function_length),
                    nesting: child.nesting.overlay(inherited.nesting),
                    script_output: child.script_output.overlay(inherited.script_output),
                    function_output: child.function_output.overlay(inherited.function_output),
                    string_literal: child.string_literal.overlay(inherited.string_literal),
                    global_declaration: child
                        .global_declaration
                        .overlay(inherited.global_declaration),
                    persistent_declaration: child
                        .persistent_declaration
                        .overlay(inherited.persistent_declaration),
                    loop_growth: child.loop_growth.overlay(inherited.loop_growth),
                    custom: inherited.custom,
                }
            });
        Ok(Self {
            line_length: merged.line_length.effective(LINE_LENGTH_CHECK)?,
            input_count: merged.input_count.effective(INPUT_COUNT_CHECK)?,
            output_count: merged.output_count.effective(OUTPUT_COUNT_CHECK)?,
            function_length: merged.function_length.effective(FUNCTION_LENGTH_CHECK)?,
            nesting: merged.nesting.effective(NESTING_CHECK)?,
            script_output: merged.script_output,
            function_output: merged.function_output,
            string_literal: merged.string_literal,
            global_declaration: merged.global_declaration,
            persistent_declaration: merged.persistent_declaration,
            loop_growth: merged.loop_growth,
            custom: Arc::new(custom::CustomChecks::compile(merged.custom)?),
        })
    }

    pub(super) fn diagnostics(
        &self,
        text: &str,
        annotations: Option<&SourceAnnotations>,
        lowering: Option<&LoweringResult>,
    ) -> Vec<HirDiagnostic> {
        let mut diagnostics = Vec::new();
        if let Some(rule) = &self.line_length {
            let mut offset = 0;
            for line in text.split_inclusive('\n') {
                let body = line.strip_suffix('\n').unwrap_or(line);
                let body = body.strip_suffix('\r').unwrap_or(body);
                if let Some((column, _)) = body.char_indices().nth(rule.limit) {
                    let span = Span {
                        start: offset + column,
                        end: offset + body.len(),
                    };
                    diagnostics.push(rule.diagnostic(LINE_LENGTH_CHECK, span, || {
                        format!("Line exceeds {} characters.", rule.limit)
                    }));
                }
                offset += line.len();
            }
        }
        for body in annotations
            .into_iter()
            .flat_map(|observations| &observations.complexity)
        {
            let (AnalyzedBody::Function(name), Some(arity)) = (&body.body, body.declared_arity)
            else {
                continue;
            };
            let Some(source) = text.get(body.span.start..body.span.end) else {
                continue;
            };
            let span = first_line(source, body.span.start);
            for (rule, code, side, count) in [
                (&self.input_count, INPUT_COUNT_CHECK, "input", arity.inputs),
                (
                    &self.output_count,
                    OUTPUT_COUNT_CHECK,
                    "output",
                    arity.outputs,
                ),
            ] {
                if let Some(rule) = rule.as_ref().filter(|rule| count > rule.limit) {
                    diagnostics.push(rule.diagnostic(code, span, || format!("Function '{name}' declares {count} {side} arguments; the configured limit is {}.", rule.limit)));
                }
            }
            if let Some(rule) = &self.function_length {
                let lines = source.lines().count();
                if lines > rule.limit {
                    diagnostics.push(rule.diagnostic(FUNCTION_LENGTH_CHECK, span, || {
                        format!(
                            "Function '{name}' spans {lines} lines; the configured limit is {}.",
                            rule.limit
                        )
                    }));
                }
            }
        }
        if let Some(rule) = &self.nesting {
            for site in annotations
                .into_iter()
                .flat_map(|observations| &observations.control_nesting)
                .filter(|site| site.depth > rule.limit)
            {
                if let Some(source) = text.get(site.span.start..site.span.end) {
                    let span = first_line(source, site.span.start);
                    diagnostics.push(rule.diagnostic(NESTING_CHECK, span, || {
                        format!(
                            "Control statement is at nesting level {}; the configured limit is {}.",
                            site.depth, rule.limit
                        )
                    }));
                }
            }
        }
        if let Some(annotations) = annotations {
            statement_output::append(
                text,
                &annotations.unsuppressed_assignments,
                &self.script_output,
                &self.function_output,
                &mut diagnostics,
            );
            for &(declaration, span) in &annotations.workspace_declarations {
                let (id, settings, enabled_by_default, message) = match declaration {
                    WorkspaceDeclaration::Global => (
                        "GVMIS",
                        &self.global_declaration,
                        true,
                        "Prefer passing values as function inputs instead of declaring globals.",
                    ),
                    WorkspaceDeclaration::Persistent => (
                        "DAFPV",
                        &self.persistent_declaration,
                        false,
                        "This analyzer configuration disallows persistent variables.",
                    ),
                };
                if settings.enabled.unwrap_or(enabled_by_default) {
                    diagnostics.push(diagnostic(
                        id,
                        settings.severity.unwrap_or_default(),
                        &settings.message_text,
                        span,
                        || message.to_owned(),
                    ));
                }
            }
            if self.loop_growth.enabled.unwrap_or(true) {
                for growth in &annotations.loop_growth {
                    diagnostics.push(diagnostic(
                        "AGROW",
                        self.loop_growth.severity.unwrap_or_default(),
                        &self.loop_growth.message_text,
                        growth.span,
                        || {
                            format!(
                                "The variable '{}' appears to change size on every loop iteration. Consider preallocating for speed.",
                                growth.name
                            )
                        },
                    ));
                }
            }
        }
        string_literal::append(text, lowering, &self.string_literal, &mut diagnostics);
        self.custom.append(text, lowering, &mut diagnostics);
        diagnostics
    }
}

fn first_line(source: &str, start: usize) -> Span {
    Span {
        start,
        end: start + source.lines().next().map_or(0, str::len),
    }
}

pub(super) struct AnalyzerPolicyLoader {
    active: bool,
    explicit: AnalyzerPolicy,
    snapshots: HashMap<PathBuf, Option<Document>>,
}

impl AnalyzerPolicyLoader {
    pub(super) async fn new(configuration: AnalyzerConfiguration) -> Result<Self, String> {
        let mut loader = Self {
            active: matches!(&configuration, AnalyzerConfiguration::Active),
            explicit: AnalyzerPolicy::default(),
            snapshots: HashMap::new(),
        };
        if let AnalyzerConfiguration::File(path) = configuration {
            let (_, path) = runmat_filesystem::capture_provider_path(&path)
                .map_err(|error| display(&path, error))?;
            let document = loader
                .load(&path)
                .await?
                .ok_or_else(|| display(&path, "file not found"))?;
            let folder = path
                .parent()
                .ok_or_else(|| display(&path, "file has no containing folder"))?;
            let parent = if folder.file_name().is_some_and(|name| name == DIRECTORY) {
                folder.parent().and_then(Path::parent)
            } else {
                Some(folder)
            };
            loader.explicit = loader.resolve(parent, Some(document)).await?;
        }
        Ok(loader)
    }

    pub(super) async fn for_source(&mut self, source: &Path) -> Result<AnalyzerPolicy, String> {
        if self.active {
            self.resolve(source.parent(), None).await
        } else {
            Ok(self.explicit.clone())
        }
    }

    async fn resolve(
        &mut self,
        parent: Option<&Path>,
        selected: Option<Document>,
    ) -> Result<AnalyzerPolicy, String> {
        let mut layers = Vec::new();
        if let Some(document) = selected {
            layers.push(document.checks);
            if matches!(document.base_configuration, Base::Factory) {
                return AnalyzerPolicy::from_layers(layers);
            }
        }
        if let Some(parent) = parent {
            for folder in parent.ancestors() {
                if let Some(document) = self.load(&folder.join(DIRECTORY).join(FILENAME)).await? {
                    layers.push(document.checks);
                    if matches!(document.base_configuration, Base::Factory) {
                        break;
                    }
                }
            }
        }
        AnalyzerPolicy::from_layers(layers)
    }

    async fn load(&mut self, path: &Path) -> Result<Option<Document>, String> {
        if let Some(prior) = self.snapshots.get(path) {
            return Ok(prior.clone());
        }
        let document = load(path).await?;
        self.snapshots.insert(path.to_path_buf(), document.clone());
        Ok(document)
    }
}

fn display(path: &Path, error: impl std::fmt::Display) -> String {
    format!("analyzer configuration {}: {error}", path.display())
}

async fn load(path: &Path) -> Result<Option<Document>, String> {
    let metadata = match runmat_filesystem::metadata_async(path).await {
        Ok(metadata) => metadata,
        Err(error)
            if matches!(
                error.kind(),
                io::ErrorKind::NotFound | io::ErrorKind::NotADirectory
            ) =>
        {
            return Ok(None)
        }
        Err(error) => return Err(display(path, error)),
    };
    if !metadata.is_file() || metadata.len() > MAX_CONFIG_BYTES {
        return Err(display(
            path,
            "expected a regular configuration file of at most 1 MiB",
        ));
    }
    let text = runmat_filesystem::read_to_string_async(path)
        .await
        .map_err(|error| display(path, error))?;
    if text.len() as u64 > MAX_CONFIG_BYTES {
        return Err(display(path, "configuration exceeds 1 MiB"));
    }
    if path
        .extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("txt"))
    {
        return legacy_settings(&text)
            .map(Some)
            .map_err(|error| display(path, error));
    }
    serde_json::from_slice(&strip_comments(&text))
        .map(Some)
        .map_err(|error| display(path, error))
}

/// Read a RunMat legacy settings file (`-config=settings.txt`). MATLAB does
/// not publish the line format of its saved `.txt` settings, so RunMat
/// defines one: each line is `CHECKID = on`, `CHECKID = off` or, for a check
/// with a limit, `CHECKID = <positive integer>`, which enables the check with
/// that limit. `%` starts a comment; blank lines are ignored. Check IDs that
/// RunMat does not implement are ignored, so a file can list more checks
/// than RunMat runs. The file is a complete snapshot: checks it does not name
/// keep their factory settings, and no folder configuration applies.
fn legacy_settings(text: &str) -> Result<Document, String> {
    let mut checks = Checks::default();
    for (index, raw) in text.lines().enumerate() {
        let line = raw.split('%').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let number = index + 1;
        let (id, value) = line
            .split_once('=')
            .map(|(id, value)| (id.trim(), value.trim()))
            .ok_or_else(|| format!("line {number}: expected CHECKID = on, off or a limit"))?;
        if id.is_empty() || !id.chars().all(|c| c.is_ascii_alphanumeric()) {
            return Err(format!("line {number}: '{id}' is not a check ID"));
        }
        let setting = match value.to_ascii_lowercase().as_str() {
            "on" => LegacySetting::Enabled(true),
            "off" => LegacySetting::Enabled(false),
            other => match other.parse::<usize>() {
                Ok(limit) if limit > 0 => LegacySetting::Limit(limit),
                _ => {
                    return Err(format!(
                        "line {number}: {id} must be on, off or a positive integer limit"
                    ))
                }
            },
        };
        let limit = match id {
            LINE_LENGTH_CHECK => Some(&mut checks.line_length),
            INPUT_COUNT_CHECK => Some(&mut checks.input_count),
            OUTPUT_COUNT_CHECK => Some(&mut checks.output_count),
            FUNCTION_LENGTH_CHECK => Some(&mut checks.function_length),
            NESTING_CHECK => Some(&mut checks.nesting),
            _ => None,
        };
        if let Some(limit) = limit {
            match setting {
                LegacySetting::Enabled(enabled) => limit.enabled = Some(enabled),
                LegacySetting::Limit(value) => {
                    limit.enabled = Some(true);
                    limit.limit = Some(value);
                }
            }
            continue;
        }
        let toggle = match id {
            "NOPTS" => &mut checks.script_output,
            "NOPRT" => &mut checks.function_output,
            "STRQUOT" => &mut checks.string_literal,
            "GVMIS" => &mut checks.global_declaration,
            "DAFPV" => &mut checks.persistent_declaration,
            "AGROW" => &mut checks.loop_growth,
            _ => continue,
        };
        match setting {
            LegacySetting::Enabled(enabled) => toggle.enabled = Some(enabled),
            LegacySetting::Limit(_) => {
                return Err(format!("line {number}: {id} takes on or off, not a limit"))
            }
        }
    }
    Ok(Document {
        base_configuration: Base::Factory,
        checks,
        ..Document::default()
    })
}

enum LegacySetting {
    Enabled(bool),
    Limit(usize),
}

fn strip_comments(text: &str) -> Vec<u8> {
    let mut bytes = text.as_bytes().to_vec();
    let mut quoted = false;
    let mut cursor = 0;
    while cursor < bytes.len() {
        match bytes[cursor] {
            b'\\' if quoted => cursor += 2,
            b'"' => {
                quoted = !quoted;
                cursor += 1;
            }
            b'/' if !quoted && bytes.get(cursor + 1) == Some(&b'/') => {
                while cursor < bytes.len() && !matches!(bytes[cursor], b'\r' | b'\n') {
                    bytes[cursor] = b' ';
                    cursor += 1;
                }
            }
            _ => cursor += 1,
        }
    }
    bytes
}

#[cfg(test)]
mod legacy_settings_tests {
    use super::*;

    #[test]
    fn legacy_settings_read_toggles_and_limits_and_name_the_bad_line() {
        let document = legacy_settings(
            "% saved settings\n\nLLMNC = 80 % width\nNOPTS = off\nFCNIL = on\nOTHER = on\n",
        )
        .unwrap();
        assert!(matches!(document.base_configuration, Base::Factory));
        assert_eq!(document.checks.line_length.enabled, Some(true));
        assert_eq!(document.checks.line_length.limit, Some(80));
        assert_eq!(document.checks.script_output.enabled, Some(false));
        assert_eq!(document.checks.input_count.enabled, Some(true));
        assert_eq!(document.checks.input_count.limit, None);
        let error = legacy_settings("NOPTS = on\nLLMNC: twenty\n").unwrap_err();
        assert!(error.starts_with("line 2:"), "{error}");
        let error = legacy_settings("NOPTS = 4\n").unwrap_err();
        assert!(error.contains("on or off"), "{error}");
        assert!(legacy_settings("LLMNC = 0\n").is_err());
    }
}
