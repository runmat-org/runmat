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
/// Largest pool a batch job can request (MATLAB R2024a and later).
const MAX_POOL_WORKERS: u32 = 2000;

/// Options as written by the caller, validated for type but not yet resolved.
#[derive(Clone, Debug)]
pub struct BatchJobSettings {
    current_folder: Option<String>,
    environment_variables: Vec<String>,
    additional_paths: Vec<String>,
    auto_add_client_path: bool,
    capture_diary: bool,
    /// MATLAB `Pool` as written: `[minimum, maximum]` extra workers.
    pool: [u32; 2],
}

/// Console journal kept for `diary(job)` when the host sets no limits.
const DIARY_LIMITS: runmat_execution::console::ConsoleLimits =
    runmat_execution::console::ConsoleLimits {
        max_records: 4096,
        max_text_bytes: 1024 * 1024,
    };

impl Default for BatchJobSettings {
    fn default() -> Self {
        Self {
            current_folder: None,
            environment_variables: Vec::new(),
            additional_paths: Vec::new(),
            auto_add_client_path: true,
            capture_diary: true,
            pool: [0, 0],
        }
    }
}

impl BatchJobSettings {
    /// True when any folder, environment or path option was given.
    pub fn is_explicit(&self) -> bool {
        let default = Self::default();
        self.current_folder.is_some()
            || !self.environment_variables.is_empty()
            || !self.additional_paths.is_empty()
            || self.auto_add_client_path != default.auto_add_client_path
            || self.pool[1] > 0
    }

    /// MATLAB `Pool`: a nonnegative integer number of workers, or a
    /// `[min max]` range, for a pool the job's worker opens in addition to
    /// itself. The cluster needs `N+1` workers. 0 (the default) runs the job
    /// on one worker. The job's worker opens the pool before the job runs,
    /// and the job's `parfor`, `spmd` and `parfeval` use it.
    pub fn set_pool(&mut self, value: &Value) -> Result<(), RuntimeError> {
        let sizes: Vec<f64> = match value {
            Value::Num(number) => vec![*number],
            Value::Int(int) => vec![int.to_f64()],
            Value::Tensor(tensor) if matches!(tensor.len(), 1 | 2) => tensor.materialize_f64(),
            _ => Vec::new(),
        };
        let limit = f64::from(MAX_POOL_WORKERS);
        if sizes.is_empty()
            || sizes
                .iter()
                .any(|size| !size.is_finite() || *size < 0.0 || size.fract() != 0.0)
            || (sizes.len() == 2 && sizes[0] > sizes[1])
        {
            return Err(invalid(
                "RunMat:batch:InvalidPool",
                "batch Pool must be a nonnegative integer or a [min max] range of nonnegative integers",
            ));
        }
        if sizes.iter().any(|size| *size > limit) {
            return Err(invalid(
                "RunMat:batch:InvalidPool",
                "batch supports pools with up to 2000 workers",
            ));
        }
        // Checked above: finite, nonnegative integers no larger than 2000.
        let minimum = sizes[0] as u32;
        let maximum = sizes[sizes.len() - 1] as u32;
        self.pool = [minimum, maximum];
        Ok(())
    }

    /// The pool the job's worker opens on a cluster with `cluster_workers`
    /// workers: as large as possible in the requested range, leaving one
    /// worker for the job itself.
    fn pool_range(&self, cluster_workers: Option<u32>) -> Result<Option<[u32; 2]>, RuntimeError> {
        let [minimum, maximum] = self.pool;
        if maximum == 0 {
            return Ok(None);
        }
        let maximum = match cluster_workers {
            Some(workers) => maximum.min(workers.saturating_sub(1)),
            None => maximum,
        };
        // A `[0 max]` range on a cluster with no spare worker runs the job
        // without a pool, as `Pool` 0 does.
        if minimum == 0 && maximum == 0 {
            return Ok(None);
        }
        let minimum = minimum.max(1);
        if maximum < minimum {
            return Err(invalid(
                "RunMat:batch:InsufficientWorkers",
                &format!(
                    "batch Pool needs {} workers in addition to the worker that runs the job, but the cluster has {} workers",
                    minimum,
                    cluster_workers.unwrap_or(0)
                ),
            ));
        }
        Ok(Some([minimum, maximum]))
    }

    /// MATLAB `CaptureDiary`: keep the job's console journal for
    /// `diary(job)` (default true).
    pub fn set_capture_diary(&mut self, value: &Value) -> Result<(), RuntimeError> {
        self.capture_diary = batch_logical_option(value, "CaptureDiary")?;
        Ok(())
    }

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
    /// `cluster_workers` is the selected cluster object's `NumWorkers`; the
    /// service's local capacity applies when no cluster object selected it.
    pub fn resolve(
        self,
        runtime: &RuntimeContext,
        cluster_workers: Option<u32>,
    ) -> Result<Option<ResolvedBatchJobSettings>, RuntimeError> {
        if cfg!(target_arch = "wasm32") {
            let default = Self::default();
            return if self.current_folder.is_none()
                && self.environment_variables.is_empty()
                && self.additional_paths.is_empty()
                && self.auto_add_client_path == default.auto_add_client_path
                && self.pool[1] == 0
            {
                Ok(None)
            } else {
                Err(invalid(
                    "RunMat:batch:UnsupportedSignature",
                    "batch CurrentFolder, EnvironmentVariables, AdditionalPaths, AutoAddClientPath and Pool need a native local worker",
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
        // `folder` is spelled in the client's namespace (task hooks are read
        // through it below); the worker starts in the host folder it names.
        let current_folder = host_job_folder(&folder)
            .map_err(|error| {
                invalid(
                    "RunMat:batch:InvalidCurrentFolder",
                    &format!(
                        "batch CurrentFolder {} has no host folder: {error}",
                        folder.display()
                    ),
                )
            })?
            .to_str()
            .map(str::to_owned)
            .ok_or_else(|| {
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
        // The job's worker opens a pool as large as possible in this range,
        // leaving one cluster worker for the job itself (the N+1 rule).
        let pool = self.pool_range(cluster_workers.or_else(|| {
            runtime
                .execution()
                .local_cluster_capacity()
                .map(|capacity| capacity.num_workers)
        }))?;
        let task_hooks = super::search_path_task_hooks(runtime, &folder, &self.additional_paths)?;
        Ok(Some(ResolvedBatchJobSettings {
            task_hooks,
            current_folder,
            environment,
            job_path,
            capture_diary: self.capture_diary,
            pool,
        }))
    }
}

/// The host folder a local job's worker starts in for the client folder
/// `folder`. A virtual provider spells its folders rooted with '/' and no
/// drive (`/`, `/project`). That spelling is absolute on Unix, but on Windows
/// it is relative to the current drive, so the worker would refuse it. Such a
/// folder names the same rooted folder on the current drive (`/project` is
/// `D:\project` when the process runs on drive D:), as `cd /project` does on
/// Windows. Every other folder is returned unchanged.
fn host_job_folder(folder: &Path) -> std::io::Result<PathBuf> {
    if folder.has_root() && !folder.is_absolute() {
        std::path::absolute(folder)
    } else {
        Ok(folder.to_path_buf())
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
    capture_diary: bool,
    /// `[min max]` workers of the job's pool; `None` for `Pool` 0.
    pool: Option<[u32; 2]>,
    /// taskStartup.m and taskFinish.m from `AdditionalPaths` or the
    /// installation folder, read when the job was submitted.
    task_hooks: Vec<runmat_execution::SearchPathTaskHook>,
}

impl ResolvedBatchJobSettings {
    /// The client's runtime with the job's search path: the job's
    /// `CurrentFolder`, then `AdditionalPaths`, then the client path when
    /// `AutoAddClientPath` is true. The client captures the Script's user
    /// functions through it, so they resolve as they would on the worker.
    pub fn job_lookup_runtime(&self, runtime: &RuntimeContext) -> RuntimeContext {
        runtime.clone().with_search_path(std::sync::Arc::new(
            crate::builtins::common::path_state::SearchPath::for_job(
                PathBuf::from(&self.current_folder),
                self.job_path.clone(),
            ),
        ))
    }

    /// The job's task hooks below `AttachedFiles`; a Script job's submitter
    /// puts them in its job options.
    pub fn task_hooks(&self) -> &[runmat_execution::SearchPathTaskHook] {
        &self.task_hooks
    }

    /// Apply to a captured Script: the worker starts in `current_folder`, its
    /// environment holds the named client variables, and its path is
    /// `AdditionalPaths` followed by the client's path when
    /// `AutoAddClientPath` is true.
    pub fn apply(self, invocation: &mut CapturedScriptInvocation) -> Result<(), RuntimeError> {
        invocation.environment = self.environment_for(&invocation.environment)?;
        invocation.console = self.console_for(invocation.console);
        invocation.current_folder = Some(self.current_folder);
        invocation.pool = self.pool;
        Ok(())
    }

    /// Apply to a Function job: the same folder, environment and path a
    /// Script job gets.
    pub fn apply_to_call(
        self,
        call: &mut super::DeferredCall,
        options: &mut super::DurableJobOptions,
    ) -> Result<(), RuntimeError> {
        call.environment = self.environment_for(&call.environment)?;
        call.console = self.console_for(call.console);
        options.current_folder = Some(self.current_folder);
        options.pool = self.pool;
        options.task_hooks = self.task_hooks;
        Ok(())
    }

    /// The job keeps a console journal unless `CaptureDiary` is false.
    fn console_for(
        &self,
        host: Option<runmat_execution::console::ConsoleLimits>,
    ) -> Option<runmat_execution::console::ConsoleLimits> {
        self.capture_diary.then(|| host.unwrap_or(DIARY_LIMITS))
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
    fn pool_ranges_leave_one_worker_for_the_job() {
        let mut settings = BatchJobSettings::default();
        assert_eq!(settings.pool_range(Some(8)).unwrap(), None);
        settings.set_pool(&Value::Num(3.0)).unwrap();
        assert!(settings.is_explicit());
        assert_eq!(settings.pool_range(Some(4)).unwrap(), Some([3, 3]));
        assert_eq!(
            settings.pool_range(Some(3)).unwrap_err().identifier(),
            Some("RunMat:batch:InsufficientWorkers")
        );
        let range = Value::Tensor(runmat_value::Tensor::new(vec![2.0, 40.0], vec![1, 2]).unwrap());
        settings.set_pool(&range).unwrap();
        assert_eq!(settings.pool_range(Some(8)).unwrap(), Some([2, 7]));
        for invalid in [Value::Num(-1.0), Value::Num(0.5), Value::Num(2001.0)] {
            assert_eq!(
                settings.set_pool(&invalid).unwrap_err().identifier(),
                Some("RunMat:batch:InvalidPool")
            );
        }
        settings.set_pool(&Value::Num(0.0)).unwrap();
        assert_eq!(settings.pool_range(Some(1)).unwrap(), None);
        // `[0 max]` with no spare worker runs the job without a pool.
        settings
            .set_pool(&Value::Tensor(
                runmat_value::Tensor::new(vec![0.0, 2.0], vec![1, 2]).unwrap(),
            ))
            .unwrap();
        assert_eq!(settings.pool_range(Some(1)).unwrap(), None);
        assert_eq!(settings.pool_range(Some(4)).unwrap(), Some([1, 2]));
    }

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
            capture_diary: true,
            pool: None,
            task_hooks: Vec::new(),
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
            ..settings.clone()
        }
        .environment_for(&captured)
        .unwrap();
        assert_eq!(value(&env, "RUNMAT_PATH"), None);
        assert_eq!(settings.console_for(None), Some(DIARY_LIMITS));
        let host = runmat_execution::console::ConsoleLimits {
            max_records: 7,
            max_text_bytes: 70,
        };
        assert_eq!(settings.console_for(Some(host)), Some(host));
        let no_diary = ResolvedBatchJobSettings {
            capture_diary: false,
            ..settings.clone()
        };
        assert_eq!(no_diary.console_for(Some(host)), None);
    }

    #[test]
    fn virtual_rooted_client_folders_name_absolute_host_folders() {
        // A memory or pinned-input client's folder is spelled `/` or
        // `/project` on every host; the local worker needs an absolute folder.
        for virtual_folder in ["/", "/project", "/project/sub"] {
            let host = host_job_folder(Path::new(virtual_folder)).unwrap();
            assert!(host.is_absolute(), "{virtual_folder} -> {}", host.display());
            if cfg!(windows) {
                // The current drive's root, then the same components.
                let mut components = host.components();
                assert!(matches!(
                    components.next(),
                    Some(std::path::Component::Prefix(_))
                ));
                assert_eq!(
                    components.as_path(),
                    Path::new(&virtual_folder.replace('/', "\\"))
                );
            } else {
                assert_eq!(host, Path::new(virtual_folder));
            }
        }
        #[cfg(windows)]
        {
            let host = host_job_folder(Path::new(r"\project")).unwrap();
            assert!(host.is_absolute() && host.ends_with("project"));
            for absolute in [r"C:\work", r"\\server\share\work"] {
                assert_eq!(
                    host_job_folder(Path::new(absolute)).unwrap(),
                    Path::new(absolute)
                );
            }
        }
        let relative = host_job_folder(Path::new("work")).unwrap();
        assert_eq!(relative, Path::new("work"));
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
