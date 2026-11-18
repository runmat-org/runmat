//! Read configuration through the selected provider and apply source-only checks.
use runmat_hir::{HirDiagnostic, HirDiagnosticSeverity, Span};
use runmat_runtime::context::AnalyzerConfiguration;
use serde::Deserialize;
use std::{
    collections::HashMap,
    io,
    path::{Path, PathBuf},
};

const DIRECTORY: &str = "resources";
const FILENAME: &str = "codeAnalyzerConfiguration.json";
const MAX_CONFIG_BYTES: u64 = 1024 * 1024;
pub(super) const LINE_LENGTH_CHECK: &str = "LLMNC";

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
#[serde(deny_unknown_fields)]
struct Checks {
    #[serde(rename = "LLMNC", default)]
    line_length: LineLength,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct LineLength {
    enabled: Option<bool>,
    severity: Option<Severity>,
    limit: Option<std::num::NonZeroUsize>,
    message_text: Option<String>,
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
    line_length: Option<LengthRule>,
}

#[derive(Clone)]
struct LengthRule {
    limit: usize,
    severity: HirDiagnosticSeverity,
    message: Option<String>,
}

impl AnalyzerPolicy {
    fn from_layers(layers: Vec<Checks>) -> Result<Self, String> {
        let mut rule = LineLength::default();
        for Checks { line_length } in layers.into_iter().rev() {
            rule.enabled = line_length.enabled.or(rule.enabled);
            rule.severity = line_length.severity.or(rule.severity);
            rule.limit = line_length.limit.or(rule.limit);
            rule.message_text = line_length.message_text.or(rule.message_text);
        }
        if !rule.enabled.unwrap_or(false) {
            return Ok(Self::default());
        }
        let limit = rule
            .limit
            .ok_or("an enabled LLMNC check requires a positive limit")?;
        Ok(Self {
            line_length: Some(LengthRule {
                limit: limit.get(),
                severity: rule.severity.unwrap_or_default().into(),
                message: rule.message_text,
            }),
        })
    }

    pub(super) fn diagnostics(&self, text: &str) -> Vec<HirDiagnostic> {
        let Some(rule) = &self.line_length else {
            return Vec::new();
        };
        let mut offset = 0;
        let mut diagnostics = Vec::new();
        for line in text.split_inclusive('\n') {
            let body = line.strip_suffix('\n').unwrap_or(line);
            let body = body.strip_suffix('\r').unwrap_or(body);
            if let Some((column, _)) = body.char_indices().nth(rule.limit) {
                diagnostics.push(
                    HirDiagnostic::new(
                        LINE_LENGTH_CHECK,
                        rule.severity.clone(),
                        rule.message
                            .clone()
                            .unwrap_or_else(|| format!("Line exceeds {} characters.", rule.limit)),
                        Span {
                            start: offset + column,
                            end: offset + body.len(),
                        },
                    )
                    .with_category("style")
                    .with_runtime_check(),
                );
            }
            offset += line.len();
        }
        diagnostics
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
    serde_json::from_slice(&strip_comments(&text))
        .map(Some)
        .map_err(|error| display(path, error))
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
