use runmat_execution::{PoolBackend, ProgramExecutionAssignment};
use runmat_value::{Tensor, UnboundedObjectBuilder, Value};

use crate::context::RuntimeContext;

const TASK_CLASS: runmat_types::StaticClassIdentity =
    runmat_types::StaticClassIdentity::new("parallel.Task");
const WORKER_CLASS: runmat_types::StaticClassIdentity =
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
        PoolBackend::Serial | PoolBackend::LocalProcesses => {
            Ok(super::cluster::local_for_scope(assignment.scope_id))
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

pub fn attached_files(
    context: &RuntimeContext,
    filename: Option<&str>,
) -> crate::BuiltinResult<Value> {
    if context.execution_assignment().is_none() && context.execution_job().is_none() {
        return Ok(Value::CharArray(
            runmat_value::CharArray::from_code_units(Vec::new(), 0, 0)
                .expect("empty character matrix shape"),
        ));
    }
    let attachments = context.worker_attachments().ok_or_else(|| crate::runtime_error::semantic_error(
        "RunMat:getAttachedFilesFolder:AttachmentRootUnavailable",
        "this worker has no captured attachment-root receipt for its exact invocation; program source, foreign-artifact staging and ambient directories are not job attachments",
    ))?;
    crate::context::host_allocation::require_unbounded_workspace(
        Some(context),
        "getAttachedFilesFolder",
        "attachment path projection does not yet have a finite metadata allocation plan",
    )?;
    let character_path = |path: &std::path::Path| {
        path.to_str()
            .map(|text| Value::CharArray(runmat_value::CharArray::new_row(text)))
            .ok_or_else(|| {
                crate::runtime_error::semantic_error(
                    "RunMat:getAttachedFilesFolder:UnrepresentablePath",
                    "the captured worker attachment path cannot be represented as MATLAB text",
                )
            })
    };
    let Some(filename) = filename else {
        return character_path(attachments.root());
    };
    let suffix = filename.replace('\\', "/");
    // Match only explicitly captured top-level selections, never walk an
    // attached directory or reopen an ambient path to discover children.
    let paths = attachments
        .entries()
        .iter()
        .filter(|entry| entry.logical_name.ends_with(&suffix))
        .map(|entry| character_path(&entry.destination))
        .collect::<crate::BuiltinResult<Vec<_>>>()?;
    if paths.len() == 1 {
        return Ok(paths.into_iter().next().expect("one matching path"));
    }
    let count = paths.len();
    Ok(Value::Cell(
        runmat_value::CellArray::new(paths, if count == 0 { 0 } else { 1 }, count)
            .map_err(|cause| crate::build_runtime_error(cause).build())?,
    ))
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

fn worker_object(assignment: ProgramExecutionAssignment) -> Value {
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
        PoolBackend::BrowserWorkers => "browser_workers",
        PoolBackend::Remote => "remote",
    }
}

fn empty_double() -> Value {
    Value::Tensor(Tensor::new(Vec::new(), vec![0, 0]).expect("empty matrix shape is valid"))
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
        let runmat_value::Value::Object(cluster) = &cluster_value else {
            panic!("local worker assignment should produce the local cluster adapter");
        };
        assert_eq!(
            cluster.class_name().display_name(),
            "parallel.cluster.Local"
        );
        assert_eq!(
            cluster.properties().get("Profile"),
            Some(&runmat_value::Value::string("Processes"))
        );
        assert_eq!(
            cluster.properties().get("__runmat_execution_scope"),
            Some(&runmat_value::Value::string(
                assignment.scope_id.to_string()
            ))
        );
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
        assert_eq!(cluster(&runtime).unwrap(), outer_cluster);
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
        std::fs::write(path.join("first.csv"), "captured fixture one").unwrap();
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
                    logical_name: "a/data.csv".into(),
                    destination: path.join("first.csv"),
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
            let _foreign_assignment = foreign.enter_execution_assignment(Some(assigned));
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
                attached_files(&runtime, Some("a/data.csv")).unwrap(),
                Value::CharArray(runmat_value::CharArray::new_row(
                    path.join("first.csv").to_str().unwrap()
                ))
            );
            let Value::Cell(matches) = attached_files(&runtime, Some("data.csv")).unwrap() else {
                panic!("multiple attachments must return cellstr");
            };
            assert_eq!(matches.data().len(), 2);
            assert_eq!(
                matches.data()[0],
                Value::CharArray(runmat_value::CharArray::new_row(
                    path.join("first.csv").to_str().unwrap()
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
}
