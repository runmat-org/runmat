//! Local batch job settings (MATLAB `batch` name-value options that shape the
//! worker's folder, environment and path). The client resolves them once at
//! submission; the worker applies the captured result through its selected
//! local services and search path.
use super::{CapturedScriptInvocation, SelectedScriptSubmission};
use crate::builtins::common::path_state::PATH_LIST_SEPARATOR;
use crate::context::RuntimeContext;
use crate::RuntimeError;
use runmat_value::Value;
use std::path::{Path, PathBuf};

const MAX_SETTING_ENTRIES: usize = 4096;
const MAX_SETTING_TEXT_BYTES: usize = 32 * 1024;

/// Options as written by the caller, validated for type but not yet resolved.
#[derive(Clone, Debug)]
pub struct BatchJobSettings {
    current_folder: Option<String>,
    environment_variables: Vec<String>,
    additional_paths: Vec<String>,
    auto_add_client_path: bool,
}

impl Default for BatchJobSettings {
    fn default() -> Self {
        Self {
            current_folder: None,
            environment_variables: Vec::new(),
            additional_paths: Vec::new(),
            auto_add_client_path: true,
        }
    }
}

impl BatchJobSettings {
    pub fn set_current_folder(&mut self, value: &Value) -> Result<(), RuntimeError> {
        self.current_folder = Some(scalar_text(value).ok_or_else(|| {
            invalid(
                "RunMat:batch:InvalidCurrentFolder",
                "batch CurrentFolder must be a nonempty text scalar",
            )
        })?);
        Ok(())
    }

    pub fn set_environment_variables(&mut self, value: &Value) -> Result<(), RuntimeError> {
        let names = text_list(value).ok_or_else(|| {
            invalid(
                "RunMat:batch:InvalidEnvironmentVariables",
                "batch EnvironmentVariables must be a character vector, string array or cell array of character vectors",
            )
        })?;
        if names.iter().any(|name| name.contains('=')) {
            return Err(invalid(
                "RunMat:batch:InvalidEnvironmentVariables",
                "batch EnvironmentVariables names cannot contain '='",
            ));
        }
        self.environment_variables = names;
        Ok(())
    }

    pub fn set_additional_paths(&mut self, value: &Value) -> Result<(), RuntimeError> {
        self.additional_paths = text_list(value).ok_or_else(|| {
            invalid(
                "RunMat:batch:InvalidAdditionalPaths",
                "batch AdditionalPaths must be a character vector, string array or cell array of character vectors",
            )
        })?;
        Ok(())
    }

    pub fn set_auto_add_client_path(&mut self, value: &Value) -> Result<(), RuntimeError> {
        self.auto_add_client_path = logical_scalar(value).ok_or_else(|| {
            invalid(
                "RunMat:batch:InvalidAutoAddClientPath",
                "batch AutoAddClientPath must be a logical scalar",
            )
        })?;
        Ok(())
    }

    /// Resolve against the submitting client: its current folder, its
    /// environment and its path. `CurrentFolder` '.' keeps the folder local
    /// workers start in, which is the folder the client process started in.
    ///
    /// Browser workers have no native folder or process environment: there
    /// the default settings resolve to `None` and explicit ones are refused.
    pub fn resolve(
        self,
        runtime: &RuntimeContext,
    ) -> Result<Option<ResolvedBatchJobSettings>, RuntimeError> {
        if cfg!(target_arch = "wasm32") {
            let default = Self::default();
            return if self.current_folder.is_none()
                && self.environment_variables.is_empty()
                && self.additional_paths.is_empty()
                && self.auto_add_client_path == default.auto_add_client_path
            {
                Ok(None)
            } else {
                Err(invalid(
                    "RunMat:batch:UnsupportedSignature",
                    "batch CurrentFolder, EnvironmentVariables, AdditionalPaths and AutoAddClientPath need a native local worker",
                ))
            };
        }
        let _scope = runtime.enter();
        let client_folder = || {
            runmat_filesystem::current_dir().map_err(|error| {
                invalid(
                    "RunMat:batch:InvalidCurrentFolder",
                    &format!("batch could not read the client's current folder: {error}"),
                )
            })
        };
        let folder = match self.current_folder.as_deref() {
            None => client_folder()?,
            Some(".") => std::env::current_dir().map_err(|error| {
                invalid(
                    "RunMat:batch:InvalidCurrentFolder",
                    &format!("batch could not read the worker start folder: {error}"),
                )
            })?,
            Some(folder) if Path::new(folder).is_absolute() => PathBuf::from(folder),
            Some(folder) => client_folder()?.join(folder),
        };
        let current_folder = folder.to_str().map(str::to_owned).ok_or_else(|| {
            invalid(
                "RunMat:batch:InvalidCurrentFolder",
                "batch CurrentFolder is not valid Unicode",
            )
        })?;
        let client = runtime.environment_snapshot();
        let environment = self
            .environment_variables
            .iter()
            .filter_map(|name| {
                client
                    .iter()
                    .find(|(key, _)| key == name)
                    .map(|(_, value)| (name.clone(), value.clone()))
            })
            .collect();
        let client_path = crate::builtins::common::path_state::current_path_string();
        let mut path: Vec<&str> = self.additional_paths.iter().map(String::as_str).collect();
        if self.auto_add_client_path {
            path.extend(
                client_path
                    .split(PATH_LIST_SEPARATOR)
                    .filter(|entry| !entry.is_empty()),
            );
        }
        let job_path = path.join(&PATH_LIST_SEPARATOR.to_string());
        Ok(Some(ResolvedBatchJobSettings {
            current_folder,
            environment,
            job_path,
        }))
    }
}

/// Settings bound to one submitting client.
#[derive(Clone, Debug)]
pub struct ResolvedBatchJobSettings {
    current_folder: String,
    environment: Vec<(String, String)>,
    /// `AdditionalPaths` followed by the client's path when
    /// `AutoAddClientPath` is true.
    job_path: String,
}

impl ResolvedBatchJobSettings {
    /// Apply to a captured Script: the worker starts in `current_folder`, its
    /// environment holds the named client variables, and its path is
    /// `AdditionalPaths` followed by the client's path when
    /// `AutoAddClientPath` is true.
    pub fn apply(self, invocation: &mut CapturedScriptInvocation) -> Result<(), RuntimeError> {
        invocation.environment = self.environment_for(&invocation.environment)?;
        invocation.current_folder = Some(self.current_folder);
        Ok(())
    }

    fn environment_for(
        &self,
        captured: &runmat_execution::EnvironmentSnapshot,
    ) -> Result<runmat_execution::EnvironmentSnapshot, RuntimeError> {
        let mut entries = captured.entries().to_vec();
        for (name, value) in &self.environment {
            match entries.iter_mut().find(|(key, _)| key == name) {
                Some(entry) => entry.1 = value.clone(),
                None => entries.push((name.clone(), value.clone())),
            }
        }
        entries.retain(|(key, _)| key != "RUNMAT_PATH");
        if !self.job_path.is_empty() {
            entries.push(("RUNMAT_PATH".into(), self.job_path.clone()));
        }
        entries.sort_by(|left, right| left.0.cmp(&right.0));
        runmat_execution::EnvironmentSnapshot::new(entries).map_err(|error| {
            invalid(
                "RunMat:batch:InvalidEnvironmentVariables",
                &format!("batch job environment is invalid: {error}"),
            )
        })
    }

    /// Wrap a selected Script producer so its captured invocation carries
    /// these settings. The producer keeps its own issuing checks.
    pub fn wrap_script(
        self,
        submission: Box<dyn SelectedScriptSubmission>,
    ) -> Box<dyn SelectedScriptSubmission> {
        Box::new(SettingsScriptSubmission {
            inner: submission,
            settings: self,
        })
    }
}

struct SettingsScriptSubmission {
    inner: Box<dyn SelectedScriptSubmission>,
    settings: ResolvedBatchJobSettings,
}

impl SelectedScriptSubmission for SettingsScriptSubmission {
    fn check_issuing_context(&self, runtime: &RuntimeContext) -> Result<(), RuntimeError> {
        self.inner.check_issuing_context(runtime)
    }

    fn into_invocation(
        self: Box<Self>,
        runtime: &RuntimeContext,
    ) -> Result<CapturedScriptInvocation, RuntimeError> {
        let mut invocation = self.inner.into_invocation(runtime)?;
        self.settings.apply(&mut invocation)?;
        Ok(invocation)
    }
}

fn invalid(identifier: &str, message: &str) -> RuntimeError {
    crate::build_runtime_error(message.to_string())
        .with_identifier(identifier)
        .build()
}

fn checked(text: Option<&str>) -> Option<String> {
    text.filter(|text| {
        !text.is_empty() && !text.contains('\0') && text.len() <= MAX_SETTING_TEXT_BYTES
    })
    .map(str::to_owned)
}

fn scalar_text(value: &Value) -> Option<String> {
    match value {
        Value::String(text) => checked(text.as_str()),
        Value::StringArray(array) if array.data().len() == 1 => checked(array.data()[0].as_str()),
        Value::CharArray(chars) if chars.rows == 1 => {
            let text = std::char::decode_utf16(chars.data().iter().map(|unit| unit.raw()))
                .collect::<Result<String, _>>()
                .ok()?;
            checked(Some(&text))
        }
        _ => None,
    }
}

fn text_list(value: &Value) -> Option<Vec<String>> {
    let list: Option<Vec<String>> = match value {
        Value::Cell(cell) => cell.data().iter().map(scalar_text).collect(),
        Value::StringArray(array) => array
            .data()
            .iter()
            .map(|text| checked(text.as_str()))
            .collect(),
        Value::CharArray(chars) if chars.data().is_empty() => Some(Vec::new()),
        Value::String(_) | Value::CharArray(_) => scalar_text(value).map(|text| vec![text]),
        _ => None,
    };
    list.filter(|list| list.len() <= MAX_SETTING_ENTRIES)
}

fn logical_scalar(value: &Value) -> Option<bool> {
    match value {
        Value::Bool(flag) => Some(*flag),
        Value::Num(number) if *number == 0.0 || *number == 1.0 => Some(*number == 1.0),
        Value::Int(int) => match int.to_i64() {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        },
        _ => None,
    }
}

/// MATLAB `batch` logical options other code paths only validate.
pub fn batch_logical_option(value: &Value, name: &str) -> Result<bool, RuntimeError> {
    logical_scalar(value).ok_or_else(|| {
        invalid(
            "RunMat:batch:InvalidOption",
            &format!("batch {name} must be a logical scalar"),
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn job_environment_holds_named_variables_and_the_job_path() {
        let captured = runmat_execution::EnvironmentSnapshot::new(vec![
            ("HOME".into(), "/home/u".into()),
            ("RUNMAT_PATH".into(), "/client/a".into()),
        ])
        .unwrap();
        let settings = ResolvedBatchJobSettings {
            current_folder: "/work".into(),
            environment: vec![("JOBVAR".into(), "1".into()), ("HOME".into(), "/h".into())],
            job_path: "/extra".into(),
        };
        let value = |env: &runmat_execution::EnvironmentSnapshot, name: &str| {
            env.entries()
                .iter()
                .find(|(key, _)| key == name)
                .map(|(_, value)| value.clone())
        };
        let env = settings.environment_for(&captured).unwrap();
        assert_eq!(value(&env, "RUNMAT_PATH").as_deref(), Some("/extra"));
        assert_eq!(value(&env, "JOBVAR").as_deref(), Some("1"));
        assert_eq!(value(&env, "HOME").as_deref(), Some("/h"));
        let env = ResolvedBatchJobSettings {
            job_path: String::new(),
            ..settings
        }
        .environment_for(&captured)
        .unwrap();
        assert_eq!(value(&env, "RUNMAT_PATH"), None);
    }

    #[test]
    fn option_values_are_validated() {
        let mut settings = BatchJobSettings::default();
        assert!(settings.set_current_folder(&Value::Num(1.0)).is_err());
        assert!(settings.set_current_folder(&Value::from("/tmp")).is_ok());
        assert!(settings
            .set_environment_variables(&Value::from("A=B"))
            .is_err());
        assert!(settings
            .set_environment_variables(&Value::from("HOME"))
            .is_ok());
        assert!(settings.set_auto_add_client_path(&Value::Num(2.0)).is_err());
        assert!(settings
            .set_auto_add_client_path(&Value::Bool(false))
            .is_ok());
        assert!(!settings.auto_add_client_path);
    }
}
