//! `parallel.cluster.Local`: the handle class `parcluster` returns for the
//! local Processes supervisor. The class registry owns the properties; the
//! execution service owns capacity; the profile store owns saved settings.
//! Properties follow the R2026a parallel.Cluster reference.
use std::collections::HashMap;

use runmat_types::{MemberAccess, MemberName, MethodName};
use runmat_value::{HandleRef, Value};

use super::profiles::ProfileSettings;
use super::{error, CLUSTER_CLASS, SCOPE};
use crate::class_registry::{ClassRegistration, RuntimeClass, RuntimeMethod, RuntimeProperty};
use crate::context::RuntimeContext;
use crate::BuiltinResult;

use runmat_execution::BatchScheduler;
const SLURM: runmat_types::StaticClassIdentity =
    runmat_types::StaticClassIdentity::new("parallel.cluster.Slurm");
const GENERIC: runmat_types::StaticClassIdentity = super::REMOTE_CLUSTER_CLASS;
static REGISTERED_SLURM: ClassRegistration = ClassRegistration::new(SLURM);
static REGISTERED_GENERIC: ClassRegistration = ClassRegistration::new(GENERIC);
static REGISTERED: ClassRegistration = ClassRegistration::new(CLUSTER_CLASS);

/// Backing field of the `NumWorkers` dependent property.
const NUM_WORKERS: &str = "__runmat_cluster_num_workers";
/// Workers the issuing service can run; `NumWorkers` cannot exceed it.
const CAPACITY: &str = "__runmat_cluster_capacity";
pub(crate) const NUM_WORKERS_GETTER: &str = "__runmat_cluster_get_num_workers";
pub(crate) const NUM_WORKERS_SETTER: &str = "__runmat_cluster_set_num_workers";
pub(crate) const JOBS_GETTER: &str = "__runmat_cluster_get_jobs";
pub(crate) const NUM_THREADS_SETTER: &str = "__runmat_cluster_set_num_threads";
pub(crate) const PREFERRED_POOL_SETTER: &str = "__runmat_cluster_set_preferred_pool_num_workers";
pub(crate) const JOB_STORAGE_SETTER: &str = "__runmat_cluster_set_job_storage_location";
/// Threads one worker can use; `NumThreads` cannot exceed it.
const THREAD_CAPACITY: &str = "__runmat_cluster_thread_capacity";
/// Set when the cluster's own value replaces the host default. Jobs and
/// saved profiles carry only explicit values.
const NUM_THREADS_SET: &str = "__runmat_cluster_num_threads_set";
const PREFERRED_SET: &str = "__runmat_cluster_preferred_pool_set";
const JOB_STORAGE_SET: &str = "__runmat_cluster_job_storage_set";

/// Settable stored properties; each has a validating set method.
const SETTABLE: &[(&str, &str)] = &[
    ("NumThreads", NUM_THREADS_SETTER),
    ("PreferredPoolNumWorkers", PREFERRED_POOL_SETTER),
    ("JobStorageLocation", JOB_STORAGE_SETTER),
];

const READ_ONLY: &[&str] = &[
    "Profile",
    "Type",
    "Modified",
    "Host",
    "OperatingSystem",
    "RequiresOnlineLicensing",
    "LicenseNumber",
];

pub(super) fn property(
    name: &str,
    get: MemberAccess,
    set: MemberAccess,
    dependent: bool,
) -> RuntimeProperty {
    RuntimeProperty {
        display: None,
        name: name.into(),
        is_static: false,
        is_constant: false,
        is_dependent: dependent,
        get_access: get,
        set_access: set,
        default_value: None,
    }
}

pub(super) fn method(name: MethodName, binding: &'static str) -> RuntimeMethod {
    RuntimeMethod {
        display: None,
        name,
        is_static: false,
        is_abstract: false,
        is_sealed: true,
        access: MemberAccess::Public,
        function_name: binding.into(),
        implicit_class_argument: None,
        role: runmat_types::ClassMethodRole::Ordinary,
    }
}

fn ensure_class(scheduler: Option<BatchScheduler>) -> runmat_types::StaticClassIdentity {
    let (class, registration) = match scheduler {
        None => (CLUSTER_CLASS, &REGISTERED),
        Some(BatchScheduler::Slurm) => (SLURM, &REGISTERED_SLURM),
        Some(BatchScheduler::Generic) => (GENERIC, &REGISTERED_GENERIC),
    };
    registration.ensure(|| {
        let mut properties = HashMap::new();
        for name in READ_ONLY {
            properties.insert(
                MemberName::from(*name),
                property(name, MemberAccess::Public, MemberAccess::Private, false),
            );
        }
        properties.insert(
            "UserData".into(),
            property(
                "UserData",
                MemberAccess::Public,
                MemberAccess::Public,
                false,
            ),
        );
        properties.insert(
            "NumWorkers".into(),
            property(
                "NumWorkers",
                MemberAccess::Public,
                MemberAccess::Public,
                true,
            ),
        );
        properties.insert(
            "Jobs".into(),
            property("Jobs", MemberAccess::Public, MemberAccess::Private, true),
        );
        // Dependent with a set method only: reads return the stored value.
        for (name, _) in SETTABLE {
            properties.insert(
                MemberName::from(*name),
                property(name, MemberAccess::Public, MemberAccess::Public, true),
            );
        }
        for name in [
            SCOPE,
            NUM_WORKERS,
            CAPACITY,
            THREAD_CAPACITY,
            NUM_THREADS_SET,
            PREFERRED_SET,
            JOB_STORAGE_SET,
        ] {
            properties.insert(
                name.into(),
                property(name, MemberAccess::Private, MemberAccess::Private, false),
            );
        }
        let workers: MemberName = "NumWorkers".into();
        let mut methods = HashMap::new();
        let getter = MethodName::property_getter(&workers);
        methods.insert(getter.clone(), method(getter, NUM_WORKERS_GETTER));
        let setter = MethodName::property_setter(&workers);
        methods.insert(setter.clone(), method(setter, NUM_WORKERS_SETTER));
        let jobs_getter = MethodName::property_getter(&MemberName::from("Jobs"));
        methods.insert(jobs_getter.clone(), method(jobs_getter, JOBS_GETTER));
        for (name, binding) in SETTABLE {
            let setter = MethodName::property_setter(&MemberName::from(*name));
            methods.insert(setter.clone(), method(setter, binding));
        }
        crate::class_registry::register_builtin_class(
            class,
            RuntimeClass {
                display: None,
                name: class.into(),
                parent: Some(runmat_types::standard::HANDLE.into()),
                methods,
                properties,
                events: Default::default(),
            },
        );
    });
    class
}

/// A new cluster handle for `profile` with its saved settings applied.
pub(crate) fn create(
    runtime: &RuntimeContext,
    profile: &str,
    settings: &ProfileSettings,
) -> BuiltinResult<Value> {
    let class = ensure_class(settings.scheduler);
    let capacity = runtime.execution().local_cluster_capacity();
    let scope = runtime.execution().scope_id().to_string();
    let empty = Value::Tensor(
        runmat_value::Tensor::new(Vec::new(), vec![0, 0])
            .map_err(|message| error("RunMat:parcluster:Allocation", message))?,
    );
    let mut fields: Vec<(&str, Value)> = vec![
        ("Profile", Value::from(profile)),
        ("Type", Value::from(settings.cluster_type())),
        ("Modified", Value::Bool(false)),
        ("Host", Value::from(super::host_name().as_str())),
        (
            "OperatingSystem",
            Value::from(super::operating_system_name()),
        ),
        ("RequiresOnlineLicensing", Value::Bool(false)),
        ("LicenseNumber", Value::from("")),
        ("UserData", empty),
        (SCOPE, Value::from(scope.as_str())),
        (crate::HANDLE_VALID_FLAG_PROPERTY, Value::Bool(true)),
    ];
    if let Some(capacity) = capacity {
        let workers = settings.num_workers.map_or(capacity.num_workers, |saved| {
            saved.min(capacity.num_workers)
        });
        let threads = settings.num_threads.map_or(capacity.num_threads, |saved| {
            saved.min(capacity.num_threads)
        });
        // A saved store applies only where the host keeps a job store.
        let storage = capacity
            .job_storage_location
            .as_ref()
            .map(|default| settings.job_storage_location.as_ref().unwrap_or(default));
        fields.push((CAPACITY, Value::Num(f64::from(capacity.num_workers))));
        fields.push((NUM_WORKERS, Value::Num(f64::from(workers))));
        fields.push((
            "PreferredPoolNumWorkers",
            Value::Num(f64::from(
                settings.preferred_pool_num_workers.unwrap_or(workers),
            )),
        ));
        fields.push((
            PREFERRED_SET,
            Value::Bool(settings.preferred_pool_num_workers.is_some()),
        ));
        fields.push((THREAD_CAPACITY, Value::Num(f64::from(capacity.num_threads))));
        fields.push(("NumThreads", Value::Num(f64::from(threads))));
        fields.push((NUM_THREADS_SET, Value::Bool(settings.num_threads.is_some())));
        fields.push((
            "JobStorageLocation",
            // A character vector, as MATLAB reports it; empty in the browser.
            Value::CharArray(runmat_value::CharArray::new_row(
                storage.map(String::as_str).unwrap_or_default(),
            )),
        ));
        fields.push((
            JOB_STORAGE_SET,
            Value::Bool(storage.is_some() && settings.job_storage_location.is_some()),
        ));
    }
    let object = crate::execution::object::construct_object_from_borrowed_fields(
        Some(runtime),
        class.display_name(),
        fields.iter().map(|(name, value)| (*name, value)),
    )?;
    object.with_owned(|object| {
        let target = runmat_gc::gc_allocate_rooted(object).map_err(|cause| {
            error(
                "RunMat:parcluster:Allocation",
                format!("cluster allocation failed: {cause}"),
            )
        })?;
        let handle = Value::HandleObject(HandleRef {
            class_name: class.into(),
            target: target.handle(),
            valid: true,
        });
        target.unroot().map_err(|cause| {
            error(
                "RunMat:parcluster:Allocation",
                format!("cluster publication failed: {cause}"),
            )
        })?;
        Ok(handle)
    })
}

/// The live object behind a local cluster handle of this class.
fn live_object(value: &Value) -> Option<(HandleRef, runmat_value::ObjectInstance)> {
    let Value::HandleObject(handle) = value else {
        return None;
    };
    let class = [CLUSTER_CLASS, SLURM, GENERIC]
        .into_iter()
        .find(|&class| handle.class_name.is(class))?;
    if !handle.valid || !crate::is_handle_valid(handle) {
        return None;
    }
    runmat_gc::gc_with_value(&handle.target, |target| match target {
        Value::Object(object) if object.is_class(class) => Some(object.clone()),
        _ => None,
    })
    .ok()
    .flatten()
    .map(|object| (handle.clone(), object))
}

pub(crate) fn is_local_cluster(value: &Value) -> bool {
    live_object(value).is_some()
}

/// Profile and saved settings of a local cluster issued by this session.
pub(crate) fn session_cluster(
    runtime: &RuntimeContext,
    value: &Value,
) -> Option<(String, ProfileSettings)> {
    let (_, object) = live_object(value)?;
    let scope = runtime.execution().scope_id().to_string();
    if object.property(SCOPE) != Some(&Value::from(scope.as_str())) {
        return None;
    }
    let profile = object
        .property("Profile")
        .and_then(|v| String::try_from(v).ok())?;
    let count = |name: &str| match object.property(name) {
        Some(Value::Num(n)) => Some(*n as u32),
        _ => None,
    };
    let explicit = |flag: &str| object.property(flag) == Some(&Value::Bool(true));
    let settings = ProfileSettings {
        scheduler: if object.is_class(SLURM) {
            Some(BatchScheduler::Slurm)
        } else if object.is_class(GENERIC) {
            Some(BatchScheduler::Generic)
        } else {
            None
        },
        num_workers: count(NUM_WORKERS),
        num_threads: count("NumThreads").filter(|_| explicit(NUM_THREADS_SET)),
        preferred_pool_num_workers: count("PreferredPoolNumWorkers")
            .filter(|_| explicit(PREFERRED_SET)),
        job_storage_location: object
            .property("JobStorageLocation")
            .and_then(|value| String::try_from(value).ok())
            .filter(|_| explicit(JOB_STORAGE_SET)),
    };
    Some((profile, settings))
}

/// `NumWorkers` of a local cluster that this session issued.
pub(crate) fn cluster_num_workers(runtime: &RuntimeContext, value: &Value) -> Option<u32> {
    session_cluster(runtime, value)?.1.num_workers
}

/// Workers `parpool(cluster)` starts: `PreferredPoolNumWorkers`, at most
/// `NumWorkers`.
pub(crate) fn preferred_pool_size(runtime: &RuntimeContext, value: &Value) -> Option<u32> {
    let (_, settings) = session_cluster(runtime, value)?;
    let workers = settings.num_workers?;
    Some(
        settings
            .preferred_pool_num_workers
            .map_or(workers, |preferred| preferred.min(workers)),
    )
}

fn invalid_cluster(builtin: &str) -> crate::RuntimeError {
    error(
        &format!("RunMat:{builtin}:InvalidCluster"),
        format!(
            "{builtin} requires a local cluster object that parcluster returned in this session"
        ),
    )
}

fn publish(
    runtime: &RuntimeContext,
    handle: &HandleRef,
    snapshot: &runmat_value::ObjectInstance,
    updates: &[(&str, Value)],
) -> BuiltinResult<()> {
    publish_object(runtime, "parcluster", handle, snapshot, updates)
}

/// Replace properties of a live builtin handle object, provided no other
/// write changed it since `snapshot` was read.
pub(super) fn publish_object(
    runtime: &RuntimeContext,
    builtin: &str,
    handle: &HandleRef,
    snapshot: &runmat_value::ObjectInstance,
    updates: &[(&str, Value)],
) -> BuiltinResult<()> {
    let allocation = format!("RunMat:{builtin}:Allocation");
    let invalid = format!("RunMat:{builtin}:InvalidProperty");
    let mut replacement = snapshot.clone();
    crate::execution::object::replacement::replace_properties(
        Some(runtime),
        &mut replacement,
        updates.iter().map(|(name, value)| (*name, value)),
        |message, source| {
            crate::context::host_allocation::host_allocation_runtime_error(
                Some(runtime),
                &allocation,
                message,
                source,
            )
        },
        |message| error(&invalid, message),
    )?;
    let replacement = Value::Object(replacement);
    let old = runmat_gc::gc_with_value_mut(&handle.target, |target| {
        let Value::Object(live) = target else {
            return Err(error(&invalid, "handle target is not an object"));
        };
        if !live.shares_generation_with(snapshot) {
            return Err(error(&invalid, "properties changed before publication"));
        }
        runmat_gc::gc_record_handle_write(&handle.target, &replacement);
        Ok(std::mem::replace(target, replacement))
    })
    .map_err(|cause| error(&invalid, cause.to_string()))??;
    // Old children can retire arbitrary owners; never drop them under the
    // GC's mutable target borrow.
    drop(old);
    Ok(())
}

/// `c.Jobs`: the jobs in the cluster's job store, oldest first, as an
/// N-by-1 cell of job objects. Native clusters list the local supervisor's
/// jobs, including jobs other sessions submitted; browser clusters list the
/// jobs this session submitted.
pub(crate) fn jobs(runtime: &RuntimeContext, value: &Value) -> BuiltinResult<Value> {
    live_object(value).ok_or_else(|| invalid_cluster("parcluster"))?;
    let store = session_cluster(runtime, value)
        .and_then(|(_, settings)| settings.job_storage_location)
        .map(std::path::PathBuf::from);
    let jobs = runtime
        .execution()
        .list_local_jobs(store.as_deref())
        .map_err(|failure| failure.into_runtime_error())?
        .into_iter()
        .map(|handle| Value::Job(handle.into()))
        .collect::<Vec<_>>();
    let rows = jobs.len();
    runmat_value::CellArray::new(jobs, rows, 1)
        .map(Value::Cell)
        .map_err(|message| error("RunMat:parcluster:Allocation", message))
}

pub(crate) fn num_workers(value: &Value) -> BuiltinResult<Value> {
    let (_, object) = live_object(value).ok_or_else(|| invalid_cluster("parcluster"))?;
    Ok(object
        .property(NUM_WORKERS)
        .cloned()
        .unwrap_or(Value::Num(0.0)))
}

/// `c.NumWorkers = n`: a positive integer no larger than the workers the
/// local supervisor can run. Marks the cluster Modified.
pub(crate) fn set_num_workers(
    runtime: &RuntimeContext,
    receiver: Value,
    value: &Value,
) -> BuiltinResult<Value> {
    let (handle, object) = live_object(&receiver).ok_or_else(|| invalid_cluster("parcluster"))?;
    let capacity = match object.property(CAPACITY) {
        Some(Value::Num(n)) => *n,
        _ => 0.0,
    };
    let requested = f64::try_from(value)
        .ok()
        .filter(|n| *n >= 1.0 && n.fract() == 0.0)
        .ok_or_else(|| {
            error(
                "RunMat:parcluster:InvalidNumWorkers",
                "NumWorkers must be a positive integer scalar",
            )
        })?;
    if requested > capacity {
        return Err(error(
            "RunMat:parcluster:InvalidNumWorkers",
            format!("NumWorkers cannot exceed the {capacity} workers the local supervisor can run"),
        ));
    }
    let mut updates = vec![
        (NUM_WORKERS, Value::Num(requested)),
        ("Modified", Value::Bool(true)),
    ];
    // Until it is set, PreferredPoolNumWorkers follows NumWorkers.
    if object.property(PREFERRED_SET) != Some(&Value::Bool(true)) {
        updates.push(("PreferredPoolNumWorkers", Value::Num(requested)));
    }
    publish(runtime, &handle, &object, &updates)?;
    Ok(receiver)
}

fn positive_integer(value: &Value) -> Option<f64> {
    f64::try_from(value)
        .ok()
        .filter(|n| *n >= 1.0 && n.fract() == 0.0 && *n <= f64::from(u32::MAX))
}

/// `c.NumThreads = n`: a positive integer no larger than the threads one
/// worker can use. Jobs the cluster submits start with `n` computational
/// threads.
pub(crate) fn set_num_threads(
    runtime: &RuntimeContext,
    receiver: Value,
    value: &Value,
) -> BuiltinResult<Value> {
    let (handle, object) = live_object(&receiver).ok_or_else(|| invalid_cluster("parcluster"))?;
    let capacity = match object.property(THREAD_CAPACITY) {
        Some(Value::Num(n)) => *n,
        _ => 0.0,
    };
    let requested = positive_integer(value).ok_or_else(|| {
        error(
            "RunMat:parcluster:InvalidNumThreads",
            "NumThreads must be a positive integer scalar",
        )
    })?;
    if requested > capacity {
        return Err(error(
            "RunMat:parcluster:InvalidNumThreads",
            format!(
                "NumThreads cannot exceed the {capacity} threads one worker of this host can use"
            ),
        ));
    }
    publish(
        runtime,
        &handle,
        &object,
        &[
            ("NumThreads", Value::Num(requested)),
            (NUM_THREADS_SET, Value::Bool(true)),
            ("Modified", Value::Bool(true)),
        ],
    )?;
    Ok(receiver)
}

/// `c.PreferredPoolNumWorkers = n`: a positive integer. `parpool(c)` starts
/// `min(n, c.NumWorkers)` workers.
pub(crate) fn set_preferred_pool_num_workers(
    runtime: &RuntimeContext,
    receiver: Value,
    value: &Value,
) -> BuiltinResult<Value> {
    let (handle, object) = live_object(&receiver).ok_or_else(|| invalid_cluster("parcluster"))?;
    let requested = positive_integer(value).ok_or_else(|| {
        error(
            "RunMat:parcluster:InvalidPreferredPoolNumWorkers",
            "PreferredPoolNumWorkers must be a positive integer scalar",
        )
    })?;
    publish(
        runtime,
        &handle,
        &object,
        &[
            ("PreferredPoolNumWorkers", Value::Num(requested)),
            (PREFERRED_SET, Value::Bool(true)),
            ("Modified", Value::Bool(true)),
        ],
    )?;
    Ok(receiver)
}

/// `c.JobStorageLocation = folder`: an absolute folder. Jobs the cluster
/// submits, and `c.Jobs`, use the job store in that folder; the store is
/// created on first use. Hosts without a file job store refuse.
pub(crate) fn set_job_storage_location(
    runtime: &RuntimeContext,
    receiver: Value,
    value: &Value,
) -> BuiltinResult<Value> {
    let (handle, object) = live_object(&receiver).ok_or_else(|| invalid_cluster("parcluster"))?;
    if runtime
        .execution()
        .local_cluster_capacity()
        .and_then(|capacity| capacity.job_storage_location)
        .is_none()
    {
        return Err(error(
            "RunMat:parcluster:JobStorageUnavailable",
            "this host keeps jobs in the session and has no job storage folder to select",
        ));
    }
    let folder = match value {
        Value::String(_) | Value::StringArray(_) | Value::CharArray(_) => {
            String::try_from(value).ok()
        }
        _ => None,
    }
    .filter(|folder| !folder.is_empty() && std::path::Path::new(folder).is_absolute())
    .ok_or_else(|| {
        error(
            "RunMat:parcluster:InvalidJobStorageLocation",
            "JobStorageLocation must be scalar text naming an absolute folder",
        )
    })?;
    publish(
        runtime,
        &handle,
        &object,
        &[
            (
                "JobStorageLocation",
                Value::CharArray(runmat_value::CharArray::new_row(&folder)),
            ),
            (JOB_STORAGE_SET, Value::Bool(true)),
            ("Modified", Value::Bool(true)),
        ],
    )?;
    Ok(receiver)
}

/// `saveProfile(c)` and `saveAsProfile(c, name)`: write the cluster's
/// settings to the profile store, then mark it unmodified under `name`.
pub(crate) async fn save(
    runtime: &RuntimeContext,
    builtin: &'static str,
    receiver: &Value,
    name: Option<&str>,
) -> BuiltinResult<()> {
    let (profile, settings) =
        session_cluster(runtime, receiver).ok_or_else(|| invalid_cluster(builtin))?;
    let target = name.unwrap_or(&profile).to_owned();
    super::profiles::save(runtime, builtin, &target, settings).await?;
    // Saving may suspend; publish against the object as it is now.
    let (handle, object) = live_object(receiver).ok_or_else(|| invalid_cluster(builtin))?;
    let stored = super::profiles::builtin_name(&target)
        .unwrap_or(&target)
        .to_owned();
    publish(
        runtime,
        &handle,
        &object,
        &[
            ("Profile", Value::from(stored.as_str())),
            ("Modified", Value::Bool(false)),
        ],
    )
}
