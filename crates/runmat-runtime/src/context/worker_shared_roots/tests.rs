use super::*;
use runmat_execution::{
    cancellation::CancellationSource,
    identity::{AttemptId, ExecutionScopeId, PoolId, TaskId, WorkerId},
    CancellationReason,
};
use runmat_filesystem::FsResourceRevision;
use std::{
    cell::{Cell, RefCell},
    fs,
    sync::atomic::{AtomicBool, Ordering},
};

#[derive(Default)]
struct LiveLease(AtomicBool);

impl FsResourceLease for LiveLease {
    fn contract(&self) -> FsResourceContract {
        FsResourceContract {
            revision: FsResourceRevision::for_provider("test", b"shared-read-root"),
            opened_input_handle: Some(FsFilePayloadContract::CallerOwnedBuffer),
            opened_output_handle: None,
        }
    }

    fn is_valid(&self) -> bool {
        !self.0.load(Ordering::Acquire)
    }
}

struct TestRoot {
    dir: tempfile::TempDir,
    approved: Arc<LiveLease>,
    opened: RefCell<Arc<LiveLease>>,
    attempts: Cell<usize>,
    error: Cell<Option<io::ErrorKind>>,
}

impl TestRoot {
    fn new(files: &[(&str, &[u8])]) -> Rc<Self> {
        let approved = Arc::new(LiveLease::default());
        let root = Rc::new(Self {
            dir: tempfile::tempdir().unwrap(),
            approved: approved.clone(),
            opened: RefCell::new(approved),
            attempts: Cell::new(0),
            error: Cell::new(None),
        });
        for (path, bytes) in files {
            let path = root.dir.path().join(path);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, bytes).unwrap();
        }
        root
    }
}

impl WorkerSharedReadRoot for TestRoot {
    fn resource_lease(&self) -> Arc<dyn FsResourceLease> {
        self.approved.clone()
    }

    fn open_relative(&self, relative: &str) -> io::Result<Option<FsBoundedInput>> {
        self.attempts.set(self.attempts.get() + 1);
        if let Some(error) = self.error.get() {
            return Err(error.into());
        }
        // Only synthetic files in this fixture. This path-based probe is
        // not the production confined host implementation.
        let file = match fs::File::open(self.dir.path().join(relative)) {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(error),
        };
        let metadata = file.metadata()?;
        FsBoundedInput::new(
            Box::new(file),
            metadata.into(),
            self.opened.borrow().clone(),
        )
        .map(Some)
    }
}

#[test]
fn open_uses_ordered_exact_shared_root_and_fences_scope_lifetime() {
    let cancellation = CancellationSource::new();
    let runtime = RuntimeContext::with_cancellation(
        Rc::new(crate::execution::RuntimeExecutionService::new()),
        cancellation.token(),
    );
    let assignment = ProgramExecutionAssignment {
        scope_id: ExecutionScopeId::derive(&[b"scope"]),
        pool_id: PoolId::derive(&[b"pool"]),
        task_id: TaskId::derive(&[b"task"]),
        attempt_id: AttemptId::derive(&[b"attempt"]),
        worker_id: WorkerId::derive(&[b"worker"]),
        backend: PoolBackend::LocalProcesses,
        resources: Default::default(),
    };
    let job = JobId::derive(&[b"job"]);
    let _assignment = runtime.enter_execution_assignment(Some(assignment.clone()));
    let owner = runtime.enter_execution_job(Some(job));
    let first = TestRoot::new(&[("source.m", b"x = 7;")]);
    let second = TestRoot::new(&[("source.m", b"x = 8;"), ("data/a.bin", b"payload")]);
    let a = Digest::sha256(b"profile A@1");
    let b = Digest::sha256(b"profile B@1");
    let grants = || {
        vec![
            WorkerSharedReadGrant::from_configured_host(a, first.clone()).unwrap(),
            WorkerSharedReadGrant::from_configured_host(b, second.clone()).unwrap(),
        ]
    };
    let bind = |retained: &[Digest]| {
        SelectedWorkerSharedRoots::bind(
            &runtime,
            &owner,
            assignment.clone(),
            job,
            retained,
            grants(),
        )
    };
    assert!(bind(&[b, a]).is_err());
    assert!(bind(&[a, a]).is_err());
    assert!(bind(&[a]).is_err());
    assert!(SelectedWorkerSharedRoots::bind(
        &runtime,
        &owner,
        assignment.clone(),
        JobId::derive(&[b"foreign job"]),
        &[a, b],
        grants(),
    )
    .is_err());
    let foreign_runtime =
        RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
    let foreign_owner = foreign_runtime.enter_execution_job(Some(job));
    assert!(SelectedWorkerSharedRoots::bind(
        &runtime,
        &foreign_owner,
        assignment.clone(),
        job,
        &[a, b],
        grants(),
    )
    .is_err());
    assert_eq!(first.attempts.get(), 0);
    let exact = bind(&[a, b]).unwrap();

    for denied in [
        "/source.m",
        "../source.m",
        "C:source.m",
        "data//a.bin",
        "data\\a.bin",
    ] {
        assert_eq!(
            exact.open(denied).err().unwrap().kind(),
            io::ErrorKind::InvalidInput
        );
    }
    assert_eq!(first.attempts.get(), 0);
    let mut source = exact.open("source.m").unwrap().unwrap();
    assert_eq!(source.root_identity(), a);
    assert_eq!(second.attempts.get(), 0);
    let mut code = [0; 6];
    source.read_exact(&mut code).unwrap();
    assert_eq!(&code, b"x = 7;");

    let mut data = exact.open("data/a.bin").unwrap().unwrap();
    assert_eq!(data.root_identity(), b);
    assert_eq!(data.opened_extent().unwrap(), 7);
    let mut chunk = [0; 4];
    data.read_exact(&mut chunk).unwrap();
    assert_eq!(&chunk, b"payl");
    assert_eq!(data.read(&mut chunk).unwrap(), 3);
    assert_eq!(&chunk[..3], b"oad");
    assert!(exact.open("missing").unwrap().is_none());

    let second_before = second.attempts.get();
    for error in [io::ErrorKind::PermissionDenied, io::ErrorKind::NotFound] {
        first.error.set(Some(error));
        assert_eq!(
            exact.open("data/a.bin").err().unwrap().kind(),
            io::ErrorKind::PermissionDenied
        );
        assert_eq!(second.attempts.get(), second_before);
    }
    first.error.set(None);
    // Revision collision cannot make another root's handle authoritative.
    assert_eq!(first.approved.contract(), second.approved.contract());
    *first.opened.borrow_mut() = second.approved.clone();
    assert!(exact.open("source.m").is_err());
    assert_eq!(second.attempts.get(), second_before);

    {
        let another_attempt = ProgramExecutionAssignment {
            attempt_id: AttemptId::derive(&[b"next attempt"]),
            ..assignment.clone()
        };
        let _other = runtime.enter_execution_assignment(Some(another_attempt));
        assert!(exact.open("source.m").is_err());
        assert!(data.seek(SeekFrom::Start(0)).is_err());
    }
    {
        let next_generation = CancellationSource::new();
        let _other = runtime.scoped_cancellation_token(next_generation.token());
        assert!(data.opened_extent().is_err());
    }
    {
        let _other = runtime.enter_execution_job(None);
        assert!(data.read(&mut chunk).is_err());
    }
    second.approved.0.store(true, Ordering::Release);
    assert!(data.read(&mut chunk).is_err());
    cancellation.cancel(CancellationReason::User);
    assert!(source.read_exact(&mut code).is_err());
}
