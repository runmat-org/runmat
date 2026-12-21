use runmat_execution::{PoolBackend, ProgramExecutionAssignment};
use runmat_value::{Tensor, UnboundedObjectBuilder, Value};

use crate::context::RuntimeContext;

mod attachments;
pub use attachments::attached_files;
pub(crate) use attachments::{project_attached_files, AttachmentSuffix};

const TASK_CLASS: runmat_types::StaticClassIdentity =
    runmat_types::StaticClassIdentity::new("parallel.Task");
pub(crate) const WORKER_CLASS: runmat_types::StaticClassIdentity =
    runmat_types::StaticClassIdentity::new("parallel.Worker");
const JOB_CLASS: runmat_types::StaticClassIdentity =
    runmat_types::StaticClassIdentity::new("parallel.Job");

pub fn task(context: &RuntimeContext) -> Value {
    context
        .execution_assignment()
        .map(task_object)
        .unwrap_or_else(empty_double)
}

pub fn worker(context: &RuntimeContext) -> Value {
    context
        .execution_assignment()
        .map(worker_object)
        .unwrap_or_else(empty_double)
}

pub fn job(context: &RuntimeContext) -> Value {
    context
        .execution_job()
        .map(job_object)
        .unwrap_or_else(empty_double)
}

pub fn cluster(context: &RuntimeContext) -> crate::BuiltinResult<Value> {
    let Some(assignment) = context.execution_assignment() else {
        if context.execution_job().is_some() {
            return Err(cluster_authority_unavailable());
        }
        return Ok(empty_double());
    };
    match assignment.backend {
        PoolBackend::Serial | PoolBackend::LocalThreads | PoolBackend::LocalProcesses => {
            super::cluster::local_for_worker(context)
        }
        PoolBackend::BrowserWorkers | PoolBackend::Remote => Err(cluster_authority_unavailable()),
    }
}

fn cluster_authority_unavailable() -> crate::RuntimeError {
    crate::runtime_error::semantic_error(
        "RunMat:getCurrentCluster:ClusterAuthorityUnavailable",
        "this worker invocation does not carry an authenticated parent cluster selection; getCurrentCluster cannot infer it from a job, pool or backend name",
    )
}

fn task_object(assignment: ProgramExecutionAssignment) -> Value {
    let mut object = UnboundedObjectBuilder::new(TASK_CLASS.to_string());
    insert_text(&mut object, "ID", assignment.task_id);
    insert_text(&mut object, "AttemptID", assignment.attempt_id);
    insert_text(&mut object, "PoolID", assignment.pool_id);
    insert_text(&mut object, "WorkerID", assignment.worker_id);
    object.insert("State".into(), Value::String("running".into()));
    Value::Object(object.finish())
}

/// A worker snapshot contains descriptive metadata only. It cannot grant
/// access to the pool, a task or the issuing session.
pub(crate) fn register_worker() {
    use crate::class_registry::{
        declaration::{immutable_properties, register_value_class},
        ClassRegistration,
    };
    use crate::execution::value_codec::{
        register_immutable_value_class, ImmutableValueClassSchema,
    };
    const FIELDS: &[&str] = &["ID", "PoolID", "Backend"];
    static SCHEMA: std::sync::Once = std::sync::Once::new();
    SCHEMA.call_once(|| {
        register_immutable_value_class(ImmutableValueClassSchema {
            class_name: WORKER_CLASS.display_name(),
            type_identity: "runmat.parallel.worker",
            schema_version: 1,
            allowed_fields: FIELDS,
            required_fields: FIELDS,
            validate: |object| {
                let fields = object.properties();
                let text = |name: &str| fields.get(name).and_then(Value::string_text);
                if object.has_native_payload()
                    || fields.len() != FIELDS.len()
                    || text("ID")
                        .and_then(|s| s.parse::<runmat_execution::identity::WorkerId>().ok())
                        .is_none()
                    || text("PoolID")
                        .and_then(|s| s.parse::<runmat_execution::PoolId>().ok())
                        .is_none()
                    || ![
                        PoolBackend::Serial,
                        PoolBackend::LocalProcesses,
                        PoolBackend::LocalThreads,
                        PoolBackend::BrowserWorkers,
                        PoolBackend::Remote,
                    ]
                    .into_iter()
                    .any(|b| Some(backend_name(b)) == text("Backend"))
                {
                    return Err("invalid parallel worker metadata".into());
                }
                Ok(())
            },
        })
        .expect("unique worker metadata schema");
    });
    static CLASS: ClassRegistration = ClassRegistration::new(WORKER_CLASS);
    CLASS.ensure(|| {
        register_value_class(
            WORKER_CLASS.display_name(),
            immutable_properties(FIELDS),
            Default::default(),
        )
    });
}

fn worker_object(assignment: ProgramExecutionAssignment) -> Value {
    register_worker();
    let mut object = UnboundedObjectBuilder::new(WORKER_CLASS.to_string());
    insert_text(&mut object, "ID", assignment.worker_id);
    insert_text(&mut object, "PoolID", assignment.pool_id);
    object.insert(
        "Backend".into(),
        Value::String(backend_name(assignment.backend).into()),
    );
    Value::Object(object.finish())
}

fn job_object(job_id: runmat_execution::JobId) -> Value {
    let mut object = UnboundedObjectBuilder::new(JOB_CLASS.to_string());
    insert_text(&mut object, "ID", job_id);
    Value::Object(object.finish())
}

fn insert_text(object: &mut UnboundedObjectBuilder, property: &str, value: impl std::fmt::Display) {
    object.insert(property.into(), Value::string(value.to_string()));
}

const fn backend_name(backend: PoolBackend) -> &'static str {
    match backend {
        PoolBackend::Serial => "serial",
        PoolBackend::LocalProcesses => "local_processes",
        PoolBackend::LocalThreads => "local_threads",
        PoolBackend::BrowserWorkers => "browser_workers",
        PoolBackend::Remote => "remote",
    }
}

fn empty_double() -> Value {
    Value::Tensor(Tensor::new(Vec::new(), vec![0, 0]).expect("empty matrix shape is valid"))
}

/// A value that names the issuing session's parallel resources: a job or task
/// (handle or `parallel.Job`/`parallel.Task` object), a pool, a future, a
/// Composite or a cluster object. No other process can use it, so a Script
/// job's workspace transfer leaves it out (MATLAB R2026a `batch`: "Job and
/// task objects are not copied to workers").
pub fn is_session_handle(value: &Value) -> bool {
    match value {
        Value::Job(_)
        | Value::Task(_)
        | Value::Pool(_)
        | Value::Future(_)
        | Value::Composite(_) => true,
        // A `createJob` job is a job object; MATLAB copies no job objects
        // (its `createTask` tasks are handled with the other task objects).
        Value::HandleObject(_) => {
            super::cluster::is_cluster(value) || super::cluster::job_group::is_job(value)
        }
        Value::Object(object) => {
            let class = object.class_name();
            class.is(JOB_CLASS)
                || class.is(TASK_CLASS)
                || class.is(super::future::FEVAL_FUTURE_CLASS)
                || class.is(super::future::FEVAL_ON_ALL_FUTURE_CLASS)
                || super::cluster::is_cluster(value)
                || super::cluster::job_group::is_task(value)
        }
        Value::ObjectArray(array) => {
            let class = array.class_name();
            class.is(super::future::FEVAL_FUTURE_CLASS)
                || class.is(super::future::FEVAL_ON_ALL_FUTURE_CLASS)
                || class.is(JOB_CLASS)
                || class.is(TASK_CLASS)
                || super::cluster::job_group::is_task(value)
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use std::rc::Rc;

    use runmat_execution::identity::{AttemptId, WorkerId};
    use runmat_execution::{ExecutionScopeId, JobId, PoolId, ProgramExecutionAssignment, TaskId};
    use runmat_value::Value;

    use super::{attached_files, cluster, job, task, worker};
    use crate::context::RuntimeContext;
    use crate::execution::RuntimeExecutionService;

    fn assignment() -> ProgramExecutionAssignment {
        ProgramExecutionAssignment {
            scope_id: ExecutionScopeId::derive(&[b"scope"]),
            pool_id: PoolId::derive(&[b"pool"]),
            task_id: TaskId::derive(&[b"task"]),
            attempt_id: AttemptId::derive(&[b"attempt"]),
            worker_id: WorkerId::derive(&[b"worker"]),
            backend: runmat_execution::PoolBackend::LocalProcesses,
            resources: Default::default(),
        }
    }

    fn runtime() -> RuntimeContext {
        RuntimeContext::new(Rc::new(RuntimeExecutionService::new()))
    }

    #[test]
    fn driver_introspection_is_empty() {
        let runtime = runtime();
        for value in [
            task(&runtime),
            worker(&runtime),
            job(&runtime),
            cluster(&runtime).unwrap(),
        ] {
            assert!(
                matches!(value, runmat_value::Value::Tensor(tensor) if tensor.shape() == [0, 0] && tensor.is_empty())
            );
        }
        let _job = runtime.enter_execution_job(Some(JobId::derive(&[b"job-only-driver"])));
        assert_eq!(
            cluster(&runtime).unwrap_err().identifier(),
            Some("RunMat:getCurrentCluster:ClusterAuthorityUnavailable"),
            "a job ID without a cluster association is not ordinary client execution"
        );
    }

    #[test]
    fn worker_introspection_projects_the_scheduler_assignment() {
        let runtime = runtime();
        let assignment = assignment();
        let _guard = runtime.enter_execution_assignment(Some(assignment.clone()));
        let _job_guard = runtime.enter_execution_job(Some(JobId::derive(&[b"job"])));

        let runmat_value::Value::Object(task) = task(&runtime) else {
            panic!("task assignment should produce an object");
        };
        assert_eq!(task.class_name().display_name(), "parallel.Task");
        assert_eq!(
            task.properties().get("ID"),
            Some(&runmat_value::Value::String(
                assignment.task_id.to_string().into()
            ))
        );

        let runmat_value::Value::Object(worker) = worker(&runtime) else {
            panic!("worker assignment should produce an object");
        };
        assert_eq!(worker.class_name().display_name(), "parallel.Worker");
        assert_eq!(
            worker.properties().get("Backend"),
            Some(&runmat_value::Value::String("local_processes".into()))
        );

        let runmat_value::Value::Object(job) = job(&runtime) else {
            panic!("job assignment should produce an object");
        };
        assert_eq!(job.class_name().display_name(), "parallel.Job");

        let cluster_value = cluster(&runtime).unwrap();
        let runmat_value::Value::HandleObject(handle) = &cluster_value else {
            panic!("local worker assignment should produce the local cluster handle");
        };
        assert_eq!(handle.class_name.display_name(), "parallel.cluster.Local");
        let profile = runmat_gc::gc_with_value(&handle.target, |target| match target {
            runmat_value::Value::Object(object) => object.property("Profile").cloned(),
            _ => None,
        })
        .unwrap();
        assert_eq!(profile, Some(runmat_value::Value::string("Processes")));
        // Introspection cannot turn the worker's serial execution service into
        // a durable-job submitter or borrow the parent's privileges.
        assert!(crate::parallel::cluster::job_target(&runtime, &cluster_value).is_err());
    }

    #[test]
    fn nested_execution_identity_is_scoped_and_restored() {
        let runtime = runtime();
        let outer_assignment = assignment();
        let outer_job = JobId::derive(&[b"outer-job"]);
        let _outer_assignment_guard =
            runtime.enter_execution_assignment(Some(outer_assignment.clone()));
        let _outer_job_guard = runtime.enter_execution_job(Some(outer_job));
        let outer_cluster = cluster(&runtime).unwrap();

        {
            let inner_assignment = ProgramExecutionAssignment {
                task_id: TaskId::derive(&[b"inner-task"]),
                backend: runmat_execution::PoolBackend::Remote,
                ..assignment()
            };
            let _inner_assignment_guard =
                runtime.enter_execution_assignment(Some(inner_assignment.clone()));
            let _inner_job_guard =
                runtime.enter_execution_job(Some(JobId::derive(&[b"inner-job"])));
            assert_eq!(runtime.execution_assignment(), Some(inner_assignment));
            assert!(
                cluster(&runtime).is_err(),
                "a remote pool ID is not a selected cluster authority"
            );
        }

        assert_eq!(runtime.execution_assignment(), Some(outer_assignment));
        assert_eq!(runtime.execution_job(), Some(outer_job));
        // Each call issues a new cluster handle for the restored assignment.
        let restored = cluster(&runtime).unwrap();
        assert!(crate::parallel::cluster::is_cluster(&restored));
        assert!(crate::parallel::cluster::is_cluster(&outer_cluster));
    }

    #[test]
    fn attachment_lookup_uses_only_top_level_host_receipts_and_exact_invocation() {
        use crate::context::{
            CapturedTaskHookSource, CapturedWorkerAttachments, RuntimeWorkerAttachmentRoot,
            WorkerAttachedFile, WorkerAttachmentInvocation, WorkerTaskHook,
        };
        #[derive(Debug)]
        struct FixtureRoot {
            directory: tempfile::TempDir,
            entries: Vec<WorkerAttachedFile>,
        }
        impl RuntimeWorkerAttachmentRoot for FixtureRoot {
            fn root(&self) -> &std::path::Path {
                self.directory.path()
            }
            fn top_level_entries(&self) -> &[WorkerAttachedFile] {
                &self.entries
            }
        }
        let runtime = runtime();
        let empty =
            Value::CharArray(runmat_value::CharArray::from_code_units(Vec::new(), 0, 0).unwrap());
        assert_eq!(attached_files(&runtime, None).unwrap(), empty);
        assert_eq!(attached_files(&runtime, Some("data.csv")).unwrap(), empty);
        let assigned = assignment();
        let _assignment = runtime.enter_execution_assignment(Some(assigned.clone()));
        assert!(attached_files(&runtime, None).is_err());
        assert!(WorkerAttachmentInvocation::new(None, None).is_err());
        let invalid_directory = tempfile::tempdir().unwrap();
        let invalid_destination = invalid_directory.path().join("../outside");
        let invalid_root = Rc::new(FixtureRoot {
            directory: invalid_directory,
            entries: vec![WorkerAttachedFile {
                logical_name: "escape".into(),
                destination: invalid_destination,
            }],
        });
        assert!(CapturedWorkerAttachments::from_host_root(
            WorkerAttachmentInvocation::new(Some(assignment()), None).unwrap(),
            invalid_root
        )
        .is_err());
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().to_path_buf();
        let first_path = path.join("first-🙂.csv");
        std::fs::write(&first_path, "captured fixture one").unwrap();
        std::fs::write(path.join("second.csv"), "captured fixture two").unwrap();
        std::fs::create_dir(path.join("folder")).unwrap();
        std::fs::write(path.join("folder/hidden.csv"), "directory child").unwrap();
        let startup = WorkerTaskHook::Startup.file_name();
        let startup_source = "function taskStartup(task)\ndisp(task.ID);\nend";
        std::fs::write(path.join(startup), startup_source).unwrap();
        std::fs::write(path.join("folder/taskFinish.m"), "uncaptured hook").unwrap();
        let root = Rc::new(FixtureRoot {
            directory,
            entries: vec![
                WorkerAttachedFile {
                    logical_name: "a/🙂-data.csv".into(),
                    destination: first_path.clone(),
                },
                WorkerAttachedFile {
                    logical_name: "b/data.csv".into(),
                    destination: path.join("second.csv"),
                },
                WorkerAttachedFile {
                    logical_name: "folder".into(),
                    destination: path.join("folder"),
                },
                WorkerAttachedFile {
                    logical_name: startup.into(),
                    destination: path.join(startup),
                },
            ],
        });
        let owning_job = JobId::derive(&[b"owned-job"]);
        let _job = runtime.enter_execution_job(Some(owning_job));
        let invocation =
            WorkerAttachmentInvocation::new(Some(assigned.clone()), Some(owning_job)).unwrap();
        let captured = CapturedTaskHookSource {
            kind: WorkerTaskHook::Startup,
            logical_name: startup.into(),
            content_digest: runmat_execution::Digest::sha256(startup_source.as_bytes()),
            text: startup_source.into(),
        };
        let mut mismatched = captured.clone();
        mismatched.text = "function taskStartup(task), error('changed'); end".into();
        assert!(CapturedWorkerAttachments::from_host_root_with_task_hooks(
            invocation.clone(),
            root.clone(),
            vec![mismatched]
        )
        .is_err());
        let mut unlisted = captured.clone();
        unlisted.logical_name = "folder/taskStartup.m".into();
        assert!(CapturedWorkerAttachments::from_host_root_with_task_hooks(
            invocation.clone(),
            root.clone(),
            vec![unlisted]
        )
        .is_err());
        let receipt = Rc::new(
            CapturedWorkerAttachments::from_host_root_with_task_hooks(
                invocation,
                root,
                vec![captured],
            )
            .unwrap(),
        );
        let retired_hook;
        {
            let _receipt = runtime.enter_worker_attachments(Some(receipt.clone()));
            let selected = runtime
                .select_attached_task_hook(WorkerTaskHook::Startup)
                .unwrap();
            assert!(
                runtime
                    .resolve_certified_attached_task_hook(WorkerTaskHook::Finish)
                    .is_err(),
                "this receipt has a positive hook but did not certify its directory contents"
            );
            std::fs::write(path.join(startup), "mutated destination").unwrap();
            assert_eq!(
                selected.source(&runtime).unwrap().text.as_ref(),
                startup_source
            );
            {
                let _replacement = runtime.scoped_cancellation_token(
                    runmat_execution::cancellation::CancellationSource::new().token(),
                );
                assert!(selected.source(&runtime).is_err());
            }
            let foreign = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
            let _foreign_assignment = foreign.enter_execution_assignment(Some(assigned.clone()));
            let _foreign_job = foreign.enter_execution_job(Some(owning_job));
            let _foreign_root = foreign.enter_worker_attachments(Some(receipt.clone()));
            let _foreign_token = foreign.scoped_cancellation_token(runtime.cancellation());
            assert!(selected.source(&foreign).is_err());
            drop(_foreign_root);
            assert!(runtime
                .select_attached_task_hook(WorkerTaskHook::Finish)
                .is_err());
            assert_eq!(
                attached_files(&runtime, None).unwrap(),
                Value::CharArray(runmat_value::CharArray::new_row(path.to_str().unwrap()))
            );
            assert_eq!(
                attached_files(&runtime, Some("a\\🙂-data.csv")).unwrap(),
                Value::CharArray(runmat_value::CharArray::new_row(
                    first_path.to_str().unwrap()
                ))
            );
            let Value::Cell(matches) = attached_files(&runtime, Some("data.csv")).unwrap() else {
                panic!("multiple attachments must return cellstr");
            };
            assert_eq!(matches.data().len(), 2);
            assert_eq!(
                matches.data()[0],
                Value::CharArray(runmat_value::CharArray::new_row(
                    first_path.to_str().unwrap()
                ))
            );
            assert_eq!(
                matches.data()[1],
                Value::CharArray(runmat_value::CharArray::new_row(
                    path.join("second.csv").to_str().unwrap()
                ))
            );
            let Value::Cell(none) = attached_files(&runtime, Some("hidden.csv")).unwrap() else {
                panic!("directory children are not top-level selections");
            };
            assert!(none.data().is_empty());
            assert_finite_attachment_lookup(&receipt, &assigned, owning_job, &path, &first_path);
            {
                let _inner = runtime.enter_execution_assignment(Some(ProgramExecutionAssignment {
                    attempt_id: AttemptId::derive(&[b"other-attempt"]),
                    ..assignment()
                }));
                assert!(
                    attached_files(&runtime, None).is_err(),
                    "nested attempts cannot borrow a parent root"
                );
                assert!(selected.source(&runtime).is_err());
            }
            assert!(attached_files(&runtime, None).is_ok());
            {
                let _other_job = runtime.enter_execution_job(Some(JobId::derive(&[b"other-job"])));
                assert!(
                    attached_files(&runtime, None).is_err(),
                    "a different job cannot borrow the same task's receipt"
                );
                assert!(selected.source(&runtime).is_err());
            }
            assert!(attached_files(&runtime, None).is_ok());
            retired_hook = selected;
            drop(receipt);
            assert!(
                path.exists(),
                "installed receipt retains the host root lease"
            );
        }
        assert!(retired_hook.source(&runtime).is_err());
        drop(retired_hook);
        assert!(
            !path.exists(),
            "retiring the last receipt retires its private root"
        );
        assert!(attached_files(&runtime, None).is_err());
    }

    fn assert_finite_attachment_lookup(
        receipt: &Rc<crate::context::CapturedWorkerAttachments>,
        assignment: &ProgramExecutionAssignment,
        job: JobId,
        path: &std::path::Path,
        first_path: &std::path::Path,
    ) {
        use crate::context::host_effect::ManagedHostEffectLedger;
        use crate::context::{
            ParallelCapability, RuntimeParallelResources, RuntimeParallelService,
            RuntimeServicePorts,
        };
        use runmat_execution::{cancellation::CancellationSource, CancellationReason};
        use runmat_value::{CharArray, Utf16CodeUnit};

        struct Managed(ManagedHostEffectLedger);
        impl RuntimeParallelService for Managed {
            fn supports(&self, _: ParallelCapability) -> bool {
                false
            }
            fn placement_resources(&self) -> RuntimeParallelResources {
                let snapshot = self.0.snapshot();
                RuntimeParallelResources {
                    memory_available_bytes: Some(snapshot.free_bytes()),
                    epoch: snapshot.epoch,
                    ..RuntimeParallelResources::default()
                }
            }
            fn managed_host_effect_ledger(&self) -> Option<ManagedHostEffectLedger> {
                Some(self.0.clone())
            }
        }

        let ledger = ManagedHostEffectLedger::new(65_536);
        let runtime = runtime().with_service_ports(
            RuntimeServicePorts::default().with_parallel(Rc::new(Managed(ledger.clone()))),
        );
        let baseline = ledger.snapshot();
        let call = |arguments: &[Value]| {
            futures::executor::block_on(crate::call_builtin_async_with_outputs_in_context(
                &runtime,
                "getAttachedFilesFolder",
                arguments,
                1,
            ))
        };
        let expect_char = |value: &Value, expected: &str| {
            let Value::CharArray(value) = value else {
                panic!("expected character-vector path")
            };
            assert_eq!(value.row_string().as_deref(), Some(expected));
            assert_eq!(value.shape(), &[1, expected.encode_utf16().count()]);
            assert!(value.data_owner().is_exact() && value.shape.is_admitted());
        };
        let client = call(&[Value::string("data.csv")]).unwrap();
        let Value::CharArray(client_empty) = client.value() else {
            panic!("expected the empty client character array")
        };
        assert_eq!(client_empty.shape(), &[0, 0]);
        assert!(client_empty.data_owner().is_exact() && client_empty.shape.is_admitted());
        drop(client);
        let _assignment = runtime.enter_execution_assignment(Some(assignment.clone()));
        let _job = runtime.enter_execution_job(Some(job));
        let _receipt = runtime.enter_worker_attachments(Some(receipt.clone()));
        let bare = call(&[]).unwrap();
        expect_char(bare.value(), path.to_str().unwrap());
        drop(bare);
        let char_query = Value::CharArray(CharArray::new_row("a\\🙂-data.csv"));
        let single = call(&[char_query]).unwrap();
        expect_char(single.value(), first_path.to_str().unwrap());
        drop(single);
        let multi = call(&[Value::string("data.csv")]).unwrap();
        let Value::Cell(matches) = multi.value() else {
            panic!("expected row cell of paths")
        };
        assert_eq!(matches.shape.as_slice(), &[1, 2]);
        assert!(matches.data_owner().is_exact() && matches.shape.is_admitted());
        expect_char(&matches.data()[0], first_path.to_str().unwrap());
        expect_char(
            &matches.data()[1],
            path.join("second.csv").to_str().unwrap(),
        );
        let alias = multi.value().clone();
        let retained = ledger.snapshot().live_reserved_bytes;
        assert!(retained > baseline.live_reserved_bytes);
        drop(multi);
        assert_eq!(ledger.snapshot().live_reserved_bytes, retained);
        drop(alias);
        assert_eq!(
            ledger.snapshot().live_reserved_bytes,
            baseline.live_reserved_bytes
        );

        let none = call(&[Value::string("hidden.csv")]).unwrap();
        let Value::Cell(empty) = none.value() else {
            panic!("expected empty cell")
        };
        assert_eq!(empty.shape.as_slice(), &[0, 0]);
        assert!(empty.data_owner().is_exact() && empty.shape.is_admitted());
        drop(none);
        let bad = Value::CharArray(
            CharArray::from_code_units(vec![Utf16CodeUnit::from_raw(0xd800)], 1, 1).unwrap(),
        );
        assert_eq!(
            call(&[bad]).unwrap_err().identifier(),
            Some("RunMat:getAttachedFilesFolder:InvalidInput")
        );
        let over_bound = Value::CharArray(CharArray::new_row(&"é".repeat(2049)));
        assert_eq!(
            call(&[over_bound]).unwrap_err().identifier(),
            Some("RunMat:getAttachedFilesFolder:InvalidInput")
        );
        assert_eq!(
            ledger.snapshot().live_reserved_bytes,
            baseline.live_reserved_bytes
        );

        let snapshot = ledger.snapshot();
        let pressure = ledger
            .reserve_retained_allocation(snapshot.free_bytes(), snapshot.epoch)
            .unwrap();
        assert_eq!(
            attached_files(&runtime, None).unwrap_err().identifier(),
            Some("RunMat:getAttachedFilesFolder:Output")
        );
        assert_eq!(
            ledger.snapshot().live_reserved_bytes,
            snapshot.capacity_bytes
        );
        drop(pressure);
        let cancellation = CancellationSource::new();
        let _cancelled = runtime.scoped_cancellation_token(cancellation.token());
        cancellation.cancel(CancellationReason::User);
        assert_eq!(
            attached_files(&runtime, None).unwrap_err().identifier(),
            Some("RunMat:Cancelled")
        );
        assert_eq!(
            ledger.snapshot().live_reserved_bytes,
            baseline.live_reserved_bytes
        );
        assert_eq!(
            ledger.snapshot().live_claimed_bytes,
            baseline.live_claimed_bytes
        );
    }
}
