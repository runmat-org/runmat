//! Cluster profile store: the default profile and saved local profiles.
//!
//! MATLAB keeps cluster profiles in the user's parallel settings
//! (R2026a `parallel.defaultProfile`, `saveProfile`, `saveAsProfile`).
//! RunMat keeps them in the session's application preference service, the
//! same persistent store `getpref`/`setpref` use, under one reserved group
//! that `getpref()` does not list. Hosts without a preference service
//! report the service's capability error.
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
    fn to_value(&self) -> Value {
        let count =
            |name: &str, n: Option<u32>| n.map(|n| (name.to_string(), Value::Num(f64::from(n))));
        Value::Struct(StructValue::from_fields_unbounded(
            [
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
        Some(Self {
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
