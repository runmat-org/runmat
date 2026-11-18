//! Project-configured rules use resolved primary-source calls and declarations.
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

use runmat_hir::{BindingOwner, BindingRole, CallKind, HirDiagnostic, LoweringResult};
use runmat_runtime::builtins::common::validation::isvarname_value;
use runmat_value::Value;
use serde::Deserialize;

use super::{diagnostic, first_line, Severity};

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct Settings {
    enabled: Option<bool>,
    severity: Option<Severity>,
    message_text: Option<String>,
    rule: Option<Rule>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "template", rename_all = "camelCase", deny_unknown_fields)]
enum Rule {
    FunctionCall {
        #[serde(rename = "functionNames")]
        names: Names,
    },
    VariableName {
        #[serde(rename = "variableNames")]
        names: Names,
    },
}

#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
enum Names {
    One(String),
    Many(Vec<String>),
}

impl Names {
    fn into_set(self) -> BTreeSet<String> {
        match self {
            Self::One(name) => BTreeSet::from([name]),
            Self::Many(names) => names.into_iter().collect(),
        }
    }
}

fn identifier(name: &str) -> bool {
    isvarname_value(&Value::string(name))
}

impl Settings {
    pub(super) fn overlay(self, parent: Self) -> Self {
        Self {
            enabled: self.enabled.or(parent.enabled),
            severity: self.severity.or(parent.severity),
            message_text: self.message_text.or(parent.message_text),
            rule: self.rule.or(parent.rule),
        }
    }
}

struct Finding {
    id: String,
    severity: Severity,
    message: Option<String>,
}

#[derive(Default)]
pub(super) struct CustomChecks {
    functions: BTreeMap<String, Vec<Arc<Finding>>>,
    variables: BTreeMap<String, Vec<Arc<Finding>>>,
}

impl CustomChecks {
    pub(super) fn compile(entries: BTreeMap<String, Settings>) -> Result<Self, String> {
        let mut checks = Self::default();
        for (id, settings) in entries {
            if !identifier(&id) {
                return Err(format!("'{id}' is not a valid custom check identifier"));
            }
            let rule = settings
                .rule
                .ok_or_else(|| format!("unsupported check '{id}': a custom rule is required"))?;
            let (target, names, qualified) = match rule {
                Rule::FunctionCall { names } => (&mut checks.functions, names, true),
                Rule::VariableName { names } => (&mut checks.variables, names, false),
            };
            let names = names.into_set();
            if names.is_empty()
                || names.iter().any(|name| {
                    if qualified {
                        !name.split('.').all(identifier)
                    } else {
                        !identifier(name)
                    }
                })
            {
                return Err(format!(
                    "custom check '{id}' requires valid, nonempty names"
                ));
            }
            if settings.enabled.unwrap_or(false) {
                let finding = Arc::new(Finding {
                    id,
                    severity: settings.severity.unwrap_or_default(),
                    message: settings.message_text,
                });
                for name in names {
                    target.entry(name).or_default().push(finding.clone());
                }
            }
        }
        Ok(checks)
    }

    pub(super) fn append(
        &self,
        text: &str,
        lowering: Option<&LoweringResult>,
        diagnostics: &mut Vec<HirDiagnostic>,
    ) {
        let Some(lowering) = lowering else { return };
        let assembly = &lowering.assembly;
        let Some(primary) = assembly.primary_source else {
            return;
        };
        if !self.functions.is_empty() {
            for call in &lowering.hir_index.calls {
                if call.source != Some(primary)
                    || !matches!(
                        call.kind,
                        CallKind::Builtin(_)
                            | CallKind::DirectFunction(_)
                            | CallKind::PackageFunction(_)
                            | CallKind::Constructor(_)
                            | CallKind::StaticMethod { .. }
                    )
                {
                    continue;
                }
                let Some(name) = call.name.display_name() else {
                    continue;
                };
                for finding in self.functions.get(&name).into_iter().flatten() {
                    diagnostics.push(diagnostic(
                        &finding.id,
                        finding.severity,
                        &finding.message,
                        call.span,
                        || format!("Call to '{name}' matches this analyzer rule."),
                    ));
                }
            }
        }
        if !self.variables.is_empty() {
            for binding in &assembly.bindings {
                let Some(findings) = self.variables.get(&binding.name.0) else {
                    continue;
                };
                if matches!(
                    binding.role,
                    BindingRole::IncomingWorkspace
                        | BindingRole::ExternalWorkspace
                        | BindingRole::ImplicitAns
                ) {
                    continue;
                }
                let module = match binding.owner {
                    BindingOwner::Function(id) => {
                        assembly.functions.get(id.0).and_then(|function| {
                            let id = Some(binding.id);
                            (function.abi.implicit_nargin != id
                                && function.abi.implicit_nargout != id)
                                .then_some(function.module)
                        })
                    }
                    BindingOwner::Module(id) => Some(id),
                };
                if module
                    .and_then(|id| assembly.modules.get(id.0))
                    .map(|m| m.source_id)
                    != Some(primary)
                {
                    continue;
                }
                let start = binding.declared_span.start;
                let Some(source) = text.get(start..binding.declared_span.end) else {
                    continue;
                };
                if source.is_empty() {
                    continue;
                }
                for finding in findings {
                    diagnostics.push(diagnostic(
                        &finding.id,
                        finding.severity,
                        &finding.message,
                        first_line(source, start),
                        || format!("Variable '{}' matches this analyzer rule.", binding.name.0),
                    ));
                }
            }
        }
    }
}
