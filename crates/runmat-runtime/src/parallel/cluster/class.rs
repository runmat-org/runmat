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

static REGISTERED: ClassRegistration = ClassRegistration::new(CLUSTER_CLASS);

/// Backing field of the `NumWorkers` dependent property.
const NUM_WORKERS: &str = "__runmat_cluster_num_workers";
/// Workers the issuing service can run; `NumWorkers` cannot exceed it.
const CAPACITY: &str = "__runmat_cluster_capacity";
pub(crate) const NUM_WORKERS_GETTER: &str = "__runmat_cluster_get_num_workers";
pub(crate) const NUM_WORKERS_SETTER: &str = "__runmat_cluster_set_num_workers";
pub(crate) const JOBS_GETTER: &str = "__runmat_cluster_get_jobs";

const READ_ONLY: &[&str] = &[
    "Profile",
    "Type",
    "Modified",
    "Host",
    "OperatingSystem",
    "RequiresOnlineLicensing",
    "LicenseNumber",
    "PreferredPoolNumWorkers",
    "NumThreads",
    "JobStorageLocation",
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

fn ensure_class() {
    REGISTERED.ensure(|| {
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
        for name in [SCOPE, NUM_WORKERS, CAPACITY] {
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
        crate::class_registry::register_builtin_class(
            CLUSTER_CLASS,
            RuntimeClass {
                display: None,
                name: CLUSTER_CLASS.into(),
                parent: Some(runmat_types::standard::HANDLE.into()),
                methods,
                properties,
                events: Default::default(),
            },
        );
    });
}

/// A new local cluster handle for `profile` with its saved settings applied.
pub(crate) fn create(
    runtime: &RuntimeContext,
    profile: &str,
    settings: &ProfileSettings,
) -> BuiltinResult<Value> {
    ensure_class();
    let capacity = runtime.execution().local_cluster_capacity();
    let scope = runtime.execution().scope_id().to_string();
    let empty = Value::Tensor(
        runmat_value::Tensor::new(Vec::new(), vec![0, 0])
            .map_err(|message| error("RunMat:parcluster:Allocation", message))?,
    );
    let mut fields: Vec<(&str, Value)> = vec![
        ("Profile", Value::from(profile)),
        ("Type", Value::from("local")),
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
        fields.push((CAPACITY, Value::Num(f64::from(capacity.num_workers))));
        fields.push((NUM_WORKERS, Value::Num(f64::from(workers))));
        fields.push(("PreferredPoolNumWorkers", Value::Num(f64::from(workers))));
        fields.push(("NumThreads", Value::Num(f64::from(capacity.num_threads))));
        fields.push((
            "JobStorageLocation",
            Value::from(capacity.job_storage_location.unwrap_or_default().as_str()),
        ));
    }
    let object = crate::execution::object::construct_object_from_borrowed_fields(
        Some(runtime),
        CLUSTER_CLASS.display_name(),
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
            class_name: CLUSTER_CLASS.into(),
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
    if !handle.class_name.is(CLUSTER_CLASS) || !handle.valid || !crate::is_handle_valid(handle) {
        return None;
    }
    runmat_gc::gc_with_value(&handle.target, |target| match target {
        Value::Object(object) if object.is_class(CLUSTER_CLASS) => Some(object.clone()),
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
    let num_workers = match object.property(NUM_WORKERS) {
        Some(Value::Num(n)) => Some(*n as u32),
        _ => None,
    };
    Some((profile, ProfileSettings { num_workers }))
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
    let jobs = runtime
        .execution()
        .list_local_jobs()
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
    publish(
        runtime,
        &handle,
        &object,
        &[
            (NUM_WORKERS, Value::Num(requested)),
            ("PreferredPoolNumWorkers", Value::Num(requested)),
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
