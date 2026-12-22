//! Cluster profile store: the default profile and saved local profiles.
//!
//! MATLAB keeps cluster profiles in the user's parallel settings
//! (R2026a `parallel.defaultProfile`, `saveProfile`, `saveAsProfile`).
//! RunMat keeps them in the session's application preference service, the
//! same persistent store `getpref`/`setpref` use, under one reserved group
//! that `getpref()` does not list. Hosts without a preference service
//! report the service's capability error.
use runmat_execution::BatchScheduler;
use runmat_value::{CellArray, StructValue, Value};

use crate::context::RuntimeContext;
use crate::{BuiltinResult, RuntimeError};

/// Reserved preference group. `getpref()` hides groups with this prefix.
pub const PROFILE_GROUP: &str = "__runmat_parallel_profiles";
pub const RESERVED_GROUP_PREFIX: &str = "__runmat_";
const DEFAULT_NAME: &str = "DefaultProfile";
const PROFILES_NAME: &str = "Profiles";
/// The factory default and the only built-in local profile.
pub const PROCESSES: &str = "Processes";

/// Cluster properties a saved local profile carries. `None` keeps the
/// host's default for that property.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ProfileSettings {
    pub scheduler: Option<BatchScheduler>,
    pub num_workers: Option<u32>,
    /// Computational threads each job worker starts with.
    pub num_threads: Option<u32>,
    /// Workers `parpool(cluster)` starts; `None` follows `NumWorkers`.
    pub preferred_pool_num_workers: Option<u32>,
    /// Absolute folder of the cluster's job store.
    pub job_storage_location: Option<String>,
}

fn positive_integer(value: Option<&Value>) -> Result<Option<u32>, ()> {
    match value {
        None => Ok(None),
        Some(Value::Num(n)) if *n >= 1.0 && n.fract() == 0.0 && *n <= f64::from(u32::MAX) => {
            Ok(Some(*n as u32))
        }
        Some(_) => Err(()),
    }
}

impl ProfileSettings {
    pub(crate) fn cluster_type(&self) -> &'static str {
        match self.scheduler {
            None => "local",
            Some(BatchScheduler::Slurm) => "Slurm",
            Some(BatchScheduler::Generic) => "Generic",
        }
    }
    fn to_value(&self) -> Value {
        let count =
            |name: &str, n: Option<u32>| n.map(|n| (name.to_string(), Value::Num(f64::from(n))));
        Value::Struct(StructValue::from_fields_unbounded(
            [
                Some(("Type".to_owned(), Value::from(self.cluster_type()))),
                count("NumWorkers", self.num_workers),
                count("NumThreads", self.num_threads),
                count("PreferredPoolNumWorkers", self.preferred_pool_num_workers),
                self.job_storage_location
                    .as_deref()
                    .map(|path| ("JobStorageLocation".to_string(), Value::from(path))),
            ]
            .into_iter()
            .flatten(),
        ))
    }

    fn from_value(value: &Value) -> Option<Self> {
        let Value::Struct(fields) = value else {
            return None;
        };
        let job_storage_location = match fields.fields.get("JobStorageLocation") {
            None => None,
            Some(value) => Some(String::try_from(value).ok()?),
        };
        let scheduler = match fields
            .fields
            .get("Type")
            .map(String::try_from)
            .transpose()
            .ok()?
            .as_deref()
        {
            None | Some("local" | "Processes" | "parallel.cluster.Local") => None,
            Some("Slurm" | "parallel.cluster.Slurm") => Some(BatchScheduler::Slurm),
            Some("Generic" | "parallel.cluster.Generic") => Some(BatchScheduler::Generic),
            _ => return None,
        };
        Some(Self {
            scheduler,
            num_workers: positive_integer(fields.fields.get("NumWorkers")).ok()?,
            num_threads: positive_integer(fields.fields.get("NumThreads")).ok()?,
            preferred_pool_num_workers: positive_integer(
                fields.fields.get("PreferredPoolNumWorkers"),
            )
            .ok()?,
            job_storage_location,
        })
    }

    /// Apply the cluster's job settings to a job it submits.
    pub fn apply_to_job_options(&self, options: &mut crate::execution::DurableJobOptions) {
        options.scheduler = self.scheduler;
        options.num_threads = self.num_threads;
        options.job_storage_location = self
            .job_storage_location
            .as_deref()
            .map(std::path::PathBuf::from);
    }
}

/// `Processes` and its pre-R2022b name `local` select the built-in profile.
pub fn builtin_name(name: &str) -> Option<&'static str> {
    matches!(name.to_ascii_lowercase().as_str(), "local" | "processes").then_some(PROCESSES)
}

fn store_error(builtin: &str, source: crate::context::PreferenceServiceError) -> RuntimeError {
    crate::runtime_error::semantic_error(
        "RunMat:parallel:ProfileStoreUnavailable",
        format!("{builtin}: the cluster profile store failed: {source}"),
    )
}

async fn read(
    runtime: &RuntimeContext,
    builtin: &'static str,
) -> BuiltinResult<(Option<String>, Vec<(String, ProfileSettings)>)> {
    let service = runtime
        .service_ports()
        .require_preferences(format!("{builtin} cluster profiles"))
        .map_err(|source| source.into_runtime_error())?
        .clone();
    let Some(values) = service
        .group_values(runtime.clone(), PROFILE_GROUP.into())
        .await
        .map_err(|source| store_error(builtin, source))?
    else {
        return Ok((None, Vec::new()));
    };
    let default = values
        .get(DEFAULT_NAME)
        .and_then(|value| String::try_from(value).ok())
        .filter(|name| !name.is_empty());
    let mut profiles = Vec::new();
    if let Some(Value::Cell(cell)) = values.get(PROFILES_NAME) {
        if cell.shape.len() == 2 && cell.shape[1] == 2 {
            let rows = cell.shape[0];
            for row in 0..rows {
                let name = cell.data().get(row).and_then(|v| String::try_from(v).ok());
                let settings = cell
                    .data()
                    .get(rows + row)
                    .and_then(ProfileSettings::from_value);
                if let (Some(name), Some(settings)) = (name, settings) {
                    profiles.push((name, settings));
                }
            }
        }
    }
    Ok((default, profiles))
}

async fn write(
    runtime: &RuntimeContext,
    builtin: &'static str,
    entries: Vec<(String, Value)>,
) -> BuiltinResult<()> {
    let service = runtime
        .service_ports()
        .require_preferences(format!("{builtin} cluster profiles"))
        .map_err(|source| source.into_runtime_error())?
        .clone();
    service
        .set_many(runtime.clone(), PROFILE_GROUP.into(), entries)
        .await
        .map_err(|source| store_error(builtin, source))
}

fn profiles_value(profiles: &[(String, ProfileSettings)]) -> BuiltinResult<Value> {
    let rows = profiles.len();
    let mut data = Vec::with_capacity(rows * 2);
    data.extend(profiles.iter().map(|(name, _)| Value::from(name.as_str())));
    data.extend(profiles.iter().map(|(_, settings)| settings.to_value()));
    CellArray::new_with_shape(data, vec![rows, 2])
        .map(Value::Cell)
        .map_err(|message| {
            crate::runtime_error::semantic_error("RunMat:parallel:ProfileStoreUnavailable", message)
        })
}

/// The selected profile name and its saved settings. `None` when the name is
/// neither the built-in profile nor a saved one.
pub async fn resolve(
    runtime: &RuntimeContext,
    builtin: &'static str,
    name: &str,
) -> BuiltinResult<Option<(String, ProfileSettings)>> {
    let (_, profiles) = read(runtime, builtin).await?;
    let canonical = builtin_name(name).map(str::to_owned);
    let key = canonical.as_deref().unwrap_or(name);
    if let Some((saved, settings)) = profiles.iter().find(|(saved, _)| saved == key) {
        return Ok(Some((saved.clone(), settings.clone())));
    }
    Ok(canonical.map(|name| (name, ProfileSettings::default())))
}

/// Resolve both outputs from one snapshot, even when preferences change.
pub(crate) async fn list_profiles(
    runtime: &RuntimeContext,
) -> BuiltinResult<(Vec<String>, String)> {
    let (default, profiles) = read(runtime, "parallel.listProfiles").await?;
    let selected = resolved_default(default, &profiles);
    let mut names = vec![PROCESSES.to_owned()];
    for (name, _) in profiles {
        if builtin_name(&name).is_none() && !names.contains(&name) {
            names.push(name);
        }
    }
    Ok((names, selected))
}

/// The default profile name; `Processes` until `parallel.defaultProfile`
/// selects another.
pub async fn default_profile(
    runtime: &RuntimeContext,
    builtin: &'static str,
) -> BuiltinResult<String> {
    let (default, profiles) = read(runtime, builtin).await?;
    Ok(resolved_default(default, &profiles))
}

fn resolved_default(default: Option<String>, profiles: &[(String, ProfileSettings)]) -> String {
    match default {
        // A default whose saved profile was removed falls back to the factory
        // default.
        Some(name)
            if builtin_name(&name).is_some()
                || profiles.iter().any(|(saved, _)| *saved == name) =>
        {
            name
        }
        _ => PROCESSES.into(),
    }
}

/// Select `name` as the default profile and return the previous default.
pub async fn set_default_profile(runtime: &RuntimeContext, name: &str) -> BuiltinResult<String> {
    const BUILTIN: &str = "parallel.defaultProfile";
    let previous = default_profile(runtime, BUILTIN).await?;
    let Some((selected, _)) = resolve(runtime, BUILTIN, name).await? else {
        return Err(crate::runtime_error::semantic_error(
            "RunMat:parallel:defaultProfile:UnknownProfile",
            format!("parallel.defaultProfile: profile '{name}' does not exist; save it with saveAsProfile first"),
        ));
    };
    write(
        runtime,
        BUILTIN,
        vec![(DEFAULT_NAME.into(), Value::from(selected.as_str()))],
    )
    .await?;
    Ok(previous)
}

/// Save `settings` under `name`, replacing an existing profile of that name.
pub async fn save(
    runtime: &RuntimeContext,
    builtin: &'static str,
    name: &str,
    settings: ProfileSettings,
) -> BuiltinResult<()> {
    let (_, mut profiles) = read(runtime, builtin).await?;
    if settings.scheduler.is_some() && builtin_name(name).is_some() {
        return Err(invalid_import(
            "cannot replace the built-in local cluster with a scheduler",
        ));
    }
    let key = builtin_name(name).unwrap_or(name).to_owned();
    match profiles.iter_mut().find(|(saved, _)| *saved == key) {
        Some((_, existing)) => *existing = settings,
        None => profiles.push((key, settings)),
    }
    write(
        runtime,
        builtin,
        vec![(PROFILES_NAME.into(), profiles_value(&profiles)?)],
    )
    .await
}

const IMPORT: &str = "parallel.importProfile";
fn invalid_import(reason: &str) -> RuntimeError {
    crate::runtime_error::semantic_error(
        "RunMat:parallel:importProfile:InvalidProfile",
        format!("{IMPORT}: {reason}"),
    )
}

/// Only accept explicit cluster settings. A plugin profile must never silently
/// turn into a local job because its scheduler type was ignored.
fn parse_profile(fields: &StructValue) -> BuiltinResult<(String, ProfileSettings)> {
    let mut props = Vec::new();
    let mut name = None;
    let mut kind = None;
    for key in fields.field_names() {
        let value = fields
            .fields
            .get(key)
            .ok_or_else(|| invalid_import("missing property"))?;
        let text = || String::try_from(value).map_err(|_| invalid_import("expected scalar text"));
        match key {
            "Name" | "Profile" if name.is_none() => name = Some(text()?),
            "Type" | "ClusterType" if kind.is_none() => kind = Some(text()?),
            "NumWorkers" | "NumThreads" | "PreferredPoolNumWorkers" | "JobStorageLocation" => {
                props.push((key.to_owned(), value.clone()))
            }
            _ => return Err(invalid_import("unsupported or duplicate cluster property")),
        }
    }
    let name = name
        .filter(|s| {
            !s.trim().is_empty() && !s.starts_with("remote:") && !s.chars().any(char::is_control)
        })
        .ok_or_else(|| invalid_import("expected a nonempty profile name"))?;
    let kind = kind.ok_or_else(|| invalid_import("expected an explicit cluster type"))?;
    let kind = if builtin_name(&kind).is_some() {
        "local"
    } else {
        kind.as_str()
    };
    props.push(("Type".to_owned(), Value::from(kind)));
    let settings =
        ProfileSettings::from_value(&Value::Struct(StructValue::from_fields_unbounded(props)))
            .ok_or_else(|| invalid_import("invalid cluster settings"))?;
    if settings
        .job_storage_location
        .as_deref()
        .is_some_and(|s| !std::path::Path::new(s).is_absolute() || s.contains(char::from(0)))
    {
        return Err(invalid_import("job storage must be an absolute path"));
    }
    if settings.scheduler.is_some() && settings.job_storage_location.is_none() {
        return Err(invalid_import(
            "scheduler profiles require a shared JobStorageLocation",
        ));
    }
    Ok((name, settings))
}

async fn read_profile(
    runtime: &RuntimeContext,
    path: &std::path::Path,
) -> BuiltinResult<(String, ProfileSettings)> {
    match path
        .extension()
        .and_then(|s| s.to_str())
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("json") => {
            let data = runmat_filesystem::read_async(path)
                .await
                .map_err(|e| invalid_import(&format!("could not read profile file: {e}")))?;
            // Deriving a named schema also rejects duplicate scheduler
            // selectors instead of keeping the last Type in the file.
            #[derive(serde::Deserialize)]
            #[serde(rename_all = "PascalCase", deny_unknown_fields)]
            struct ImportedProfile {
                #[serde(alias = "Profile")]
                name: String,
                #[serde(rename = "Type", alias = "ClusterType")]
                kind: String,
                num_workers: Option<u32>,
                num_threads: Option<u32>,
                preferred_pool_num_workers: Option<u32>,
                job_storage_location: Option<String>,
            }
            let p: ImportedProfile = serde_json::from_slice(&data)
                .map_err(|_| invalid_import("expected a JSON cluster profile object"))?;
            let mut fields = vec![
                ("Name".to_owned(), Value::from(p.name.as_str())),
                ("Type".to_owned(), Value::from(p.kind.as_str())),
            ];
            for (k, n) in [
                ("NumWorkers", p.num_workers),
                ("NumThreads", p.num_threads),
                ("PreferredPoolNumWorkers", p.preferred_pool_num_workers),
            ] {
                if let Some(n) = n {
                    fields.push((k.to_owned(), Value::Num(f64::from(n))));
                }
            }
            if let Some(path) = p.job_storage_location {
                fields.push(("JobStorageLocation".to_owned(), Value::from(path.as_str())));
            }
            parse_profile(&StructValue::from_fields_unbounded(fields))
        }
        Some("mat") => {
            let data = crate::builtins::io::mat::load::read_mat_file_for_builtin(
                path,
                IMPORT,
                Some(runtime),
            )
            .await?;
            let [(_, Value::Struct(fields))] = data.value().0.as_slice() else {
                return Err(invalid_import("expected one profile struct"));
            };
            parse_profile(fields)
        }
        _ => Err(invalid_import("expected a JSON or MAT profile file")),
    }
}

pub(crate) async fn import(
    runtime: &RuntimeContext,
    path: &std::path::Path,
) -> BuiltinResult<String> {
    let (name, settings) = read_profile(runtime, path).await?;
    let (_, mut profiles) = read(runtime, IMPORT).await?;
    let existing = profiles
        .iter()
        .map(|(key, _)| key.as_str())
        .collect::<std::collections::HashSet<_>>();
    let mut key = name.clone();
    let mut suffix = 1;
    while builtin_name(&key).is_some() || existing.contains(key.as_str()) {
        key = format!("{name}_{suffix}");
        suffix += 1;
    }
    profiles.push((key.clone(), settings));
    write(
        runtime,
        IMPORT,
        vec![(PROFILES_NAME.into(), profiles_value(&profiles)?)],
    )
    .await?;
    Ok(key)
}
