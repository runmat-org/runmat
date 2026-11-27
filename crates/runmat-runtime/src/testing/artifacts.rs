//! Captured local filesystem authority for an in-program test artifact.
//! Local paths never become portable test-worker artifact references.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fmt;
use std::path::{Component, Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;

use runmat_filesystem::{AtomicCreateResult, CapturedFsResourceLease, FsProvider};
#[cfg(feature = "plot-core")]
use runmat_value::GraphicsReceiverRef;

#[cfg(feature = "plot-core")]
use crate::builtins::plotting::figure_persistence::{
    DiagnosticFigureFormat, DiagnosticFigureSnapshot,
};
use crate::context::RuntimeContext;
use crate::{BuiltinResult, RuntimeError};

pub struct CapturedTestArtifact {
    authority: Rc<ArtifactAuthority>,
    path: PathBuf,
}

struct ArtifactAuthority {
    provider: Arc<dyn FsProvider>,
    lease: Option<CapturedFsResourceLease>,
    cancellation: runmat_execution::cancellation::CancellationToken,
}

pub struct CapturedTestArtifactDirectory {
    authority: Rc<ArtifactAuthority>,
    root: PathBuf,
}

pub struct ReservedTestArtifactDirectory {
    authority: Rc<ArtifactAuthority>,
    path: PathBuf,
}

/// One selected local test run owns at most one artifact directory.
#[doc(hidden)]
#[derive(Clone)]
pub struct LocalTestArtifacts {
    directory: Rc<RefCell<LocalTestArtifactDirectoryState>>,
    receipts: Rc<RefCell<BTreeMap<uuid::Uuid, Rc<[LocalTestArtifactReceipt]>>>>,
}

enum LocalTestArtifactDirectoryState {
    Pending(CapturedTestArtifactDirectory),
    #[cfg(feature = "plot-core")]
    Reserving,
    #[cfg(feature = "plot-core")]
    Ready(Rc<ReservedTestArtifactDirectory>),
    Unavailable,
    WorkerUnavailable(Rc<std::cell::Cell<bool>>),
}

/// An observed process cannot publish artifacts without a selected portable
/// destination. Keep that refusal on the actual run, including constructor
/// and nested test sessions, and record concrete attempts before any write.
#[doc(hidden)]
pub struct WorkerTestArtifactBoundary {
    state: Rc<crate::context::RuntimeContextState>,
    artifacts: LocalTestArtifacts,
}

impl WorkerTestArtifactBoundary {
    pub fn install(runtime: &RuntimeContext) -> BuiltinResult<Self> {
        Self::enter(
            runtime,
            LocalTestArtifacts::new(LocalTestArtifactDirectoryState::WorkerUnavailable(Rc::new(
                std::cell::Cell::new(false),
            ))),
        )
    }

    pub fn inherit(
        caller: Option<&RuntimeContext>,
        selected: &RuntimeContext,
    ) -> BuiltinResult<Option<Self>> {
        caller
            .and_then(|caller| caller.state().test_worker_artifacts.borrow().clone())
            .map(|policy| Self::enter(selected, policy))
            .transpose()
    }

    fn enter(runtime: &RuntimeContext, artifacts: LocalTestArtifacts) -> BuiltinResult<Self> {
        let state = Rc::clone(runtime.state());
        {
            let mut current = state.test_worker_artifacts.borrow_mut();
            if current.is_some() {
                return Err(artifact_error(
                    "a worker artifact boundary is already selected",
                ));
            }
            *current = Some(artifacts.clone());
        }
        Ok(Self { state, artifacts })
    }

    pub fn artifacts(&self) -> &LocalTestArtifacts {
        &self.artifacts
    }

    /// A nested reporting plugin also needs the caller's actual destination.
    pub fn check_caller_publication(runtime: &RuntimeContext) -> BuiltinResult<()> {
        let policy = runtime.state().test_worker_artifacts.borrow().clone();
        if let Some(policy) = policy {
            policy.check_before_publication()?;
        }
        Ok(())
    }

    pub fn ensure_no_artifacts_requested(&self) -> Result<(), &'static str> {
        let state = self.artifacts.directory.borrow();
        if matches!(&*state, LocalTestArtifactDirectoryState::WorkerUnavailable(requested) if requested.get())
        {
            return Err("parallel native workers cannot publish selected test artifacts");
        }
        Ok(())
    }
}

impl Drop for WorkerTestArtifactBoundary {
    fn drop(&mut self) {
        let mut current = self.state.test_worker_artifacts.borrow_mut();
        if current
            .as_ref()
            .is_some_and(|artifacts| Rc::ptr_eq(&artifacts.directory, &self.artifacts.directory))
        {
            current.take();
        }
    }
}

impl fmt::Debug for LocalTestArtifacts {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("LocalTestArtifacts")
    }
}

/// Distinguish actual completed writes from a failed later format.
#[derive(Debug)]
#[cfg(feature = "plot-core")]
pub(crate) struct FigureArtifactPublication {
    pub(crate) completed: Vec<LocalTestArtifactReceipt>,
    pub(crate) failure: Option<RuntimeError>,
}

/// A completed write to a selected local provider. The logical path is
/// display data, not permission to reopen the file on a different provider.
#[derive(Debug)]
pub struct LocalTestArtifactReceipt {
    pub path: PathBuf,
    pub byte_len: usize,
    pub sha256: runmat_execution::Digest,
}

impl CapturedTestArtifact {
    pub fn capture(runtime: &RuntimeContext, path: &Path) -> BuiltinResult<Self> {
        let _scope = runtime.enter();
        let (provider, path) = runmat_filesystem::capture_provider_path(path).map_err(|error| {
            artifact_error(format!("could not resolve artifact destination: {error}"))
        })?;
        let lease = runmat_filesystem::capture_resource_lease_for_effect(provider.clone())
            .map_err(|error| {
                artifact_error(format!("could not retain artifact destination: {error}"))
            })?;
        let authority = Rc::new(ArtifactAuthority {
            provider,
            lease,
            cancellation: runtime.cancellation(),
        });
        let selected = Self { authority, path };
        selected.check_before_write()?;
        Ok(selected)
    }

    pub fn check_before_write(&self) -> BuiltinResult<()> {
        self.authority.check()
    }

    pub async fn publish(self, bytes: &[u8]) -> BuiltinResult<LocalTestArtifactReceipt> {
        self.check_before_write()?;
        let byte_len = bytes.len();
        let sha256 = runmat_execution::Digest::sha256(bytes);
        self.check_before_write()?;
        self.authority
            .provider
            .write(&self.path, bytes)
            .await
            .map_err(|error| artifact_error(format!("could not write test artifact: {error}")))?;
        // Once the provider confirms success, late cancellation is not an
        // unwritten file. Keep the completed receipt.
        Ok(LocalTestArtifactReceipt {
            path: self.path,
            byte_len,
            sha256,
        })
    }

    /// Artifact names within an exclusively reserved run directory must
    /// never replace an existing entry or retry against a different provider.
    pub async fn publish_new(self, bytes: &[u8]) -> BuiltinResult<LocalTestArtifactReceipt> {
        self.check_before_write()?;
        let byte_len = bytes.len();
        let sha256 = runmat_execution::Digest::sha256(bytes);
        self.check_before_write()?;
        let result = self
            .authority
            .provider
            .atomic_create_new(&self.path, bytes)
            .await
            .map_err(|error| {
                artifact_error(format!("could not publish new test artifact: {error}"))
            })?;
        match result {
            AtomicCreateResult::Published { .. } => Ok(LocalTestArtifactReceipt {
                path: self.path,
                byte_len,
                sha256,
            }),
            _ => Err(artifact_error(
                "test artifact destination was already occupied or publication was not confirmed",
            )),
        }
    }
}

impl ArtifactAuthority {
    fn check(&self) -> BuiltinResult<()> {
        if self.cancellation.is_cancelled() {
            return Err(artifact_error(
                "test run canceled before writing the artifact",
            ));
        }
        if self.lease.as_ref().is_some_and(|lease| !lease.is_valid()) {
            return Err(artifact_error(
                "test artifact filesystem authority was revoked",
            ));
        }
        Ok(())
    }
}

impl CapturedTestArtifactDirectory {
    pub fn capture(runtime: &RuntimeContext, root: &Path) -> BuiltinResult<Self> {
        let selected = CapturedTestArtifact::capture(runtime, root)?;
        Ok(Self {
            authority: selected.authority,
            root: selected.path,
        })
    }

    /// Reserve this run's own directory only when a real artifact is ready.
    /// The selected root must already exist and be writable.
    pub async fn reserve(self) -> BuiltinResult<ReservedTestArtifactDirectory> {
        self.authority.check()?;
        let path = self.root.join(uuid::Uuid::new_v4().to_string());
        self.authority
            .provider
            .create_dir(&path)
            .await
            .map_err(|error| {
                artifact_error(format!(
                    "could not reserve test artifact directory: {error}"
                ))
            })?;
        self.authority.check()?;
        Ok(ReservedTestArtifactDirectory {
            authority: self.authority,
            path,
        })
    }
}

impl ReservedTestArtifactDirectory {
    pub fn select(&self, filename: &str) -> BuiltinResult<CapturedTestArtifact> {
        self.authority.check()?;
        let mut components = Path::new(filename).components();
        if filename.is_empty()
            || filename.contains(['/', '\\', ':', '\0'])
            || !matches!(components.next(), Some(Component::Normal(_)))
            || components.next().is_some()
        {
            return Err(artifact_error(
                "test artifact filename must be one nonempty path component",
            ));
        }
        Ok(CapturedTestArtifact {
            authority: Rc::clone(&self.authority),
            path: self.path.join(filename),
        })
    }
}

impl LocalTestArtifacts {
    pub fn capture(runtime: &RuntimeContext, root: &Path) -> BuiltinResult<Self> {
        let selected = CapturedTestArtifactDirectory::capture(runtime, root)?;
        Ok(Self::new(LocalTestArtifactDirectoryState::Pending(
            selected,
        )))
    }

    fn new(directory: LocalTestArtifactDirectoryState) -> Self {
        Self {
            directory: Rc::new(RefCell::new(directory)),
            receipts: Rc::new(RefCell::new(BTreeMap::new())),
        }
    }

    /// Capture the caller's provider at run entry. A test suite not producing
    /// artifacts can run without a writable destination or temporary grant.
    pub fn capture_for_runner(runtime: &RuntimeContext, root: Option<&str>) -> Self {
        let _scope = runtime.enter();
        let root = match root {
            Some(root) => Some(PathBuf::from(root)),
            None => crate::builtins::common::env::temp_dir().ok(),
        };
        root.and_then(|root| {
            runtime
                .service_ports()
                .require_selected_local_effect(runmat_types::EffectKind::FilesystemWrite)
                .ok()?;
            Self::capture(runtime, &root).ok()
        })
        .unwrap_or_else(|| Self::new(LocalTestArtifactDirectoryState::Unavailable))
    }

    #[cfg(feature = "plot-core")]
    pub(super) fn capture_interactive(runtime: &RuntimeContext) -> BuiltinResult<Self> {
        let _scope = runtime.enter();
        runtime
            .service_ports()
            .require_selected_local_effect(runmat_types::EffectKind::FilesystemWrite)?;
        let root = crate::builtins::common::env::temp_dir()?;
        let selected = CapturedTestArtifactDirectory::capture(runtime, &root)?;
        Ok(Self::new(LocalTestArtifactDirectoryState::Ready(Rc::new(
            ReservedTestArtifactDirectory {
                authority: selected.authority,
                path: selected.root,
            },
        ))))
    }

    #[cfg(feature = "plot-core")]
    async fn reserve(&self) -> BuiltinResult<Rc<ReservedTestArtifactDirectory>> {
        let pending = {
            let mut state = self.directory.borrow_mut();
            if let LocalTestArtifactDirectoryState::Ready(directory) = &*state {
                return Ok(Rc::clone(directory));
            }
            let LocalTestArtifactDirectoryState::Pending(pending) =
                std::mem::replace(&mut *state, LocalTestArtifactDirectoryState::Reserving)
            else {
                return Err(artifact_error(
                    "artifact directory reservation did not complete",
                ));
            };
            pending
        };
        // No second attempt to acquire a different directory after a failed
        // or canceled reservation. Do not hold a RefCell borrow over I/O.
        let directory = Rc::new(pending.reserve().await?);
        *self.directory.borrow_mut() =
            LocalTestArtifactDirectoryState::Ready(Rc::clone(&directory));
        Ok(directory)
    }

    #[cfg(feature = "plot-core")]
    pub(crate) async fn publish_figure(
        &self,
        runtime: &RuntimeContext,
        receiver: &GraphicsReceiverRef,
        formats: &[DiagnosticFigureFormat],
        prefix: &str,
    ) -> FigureArtifactPublication {
        const NAME: &str = "matlab.unittest.diagnostics.FigureDiagnostic";
        let mut completed = Vec::new();
        let publication = async {
            if formats.is_empty()
                || formats.len() > 2
                || formats.len() == 2 && formats[0] == formats[1]
                || !valid_figure_prefix(prefix)
            {
                return Err(artifact_error(
                    "invalid FigureDiagnostic formats or filename prefix",
                ));
            }
            self.check_before_publication()?;
            let snapshot = DiagnosticFigureSnapshot::capture(receiver, NAME)?;
            let id = uuid::Uuid::new_v4();
            for &format in formats {
                self.check_before_publication()?;
                let bytes = snapshot.encode(runtime, format, NAME).await?;
                let directory = self.reserve().await?;
                let name = format!("{prefix}{id}.{}", format.standard_extension());
                let receipt = directory.select(&name)?.publish_new(&bytes).await?;
                completed.push(receipt);
            }
            Ok(())
        }
        .await;
        FigureArtifactPublication {
            completed,
            failure: publication.err(),
        }
    }

    fn check_before_publication(&self) -> BuiltinResult<()> {
        match &*self.directory.borrow() {
            LocalTestArtifactDirectoryState::Pending(directory) => directory.authority.check(),
            #[cfg(feature = "plot-core")]
            LocalTestArtifactDirectoryState::Ready(directory) => directory.authority.check(),
            #[cfg(feature = "plot-core")]
            LocalTestArtifactDirectoryState::Reserving => Err(artifact_error(
                "artifact directory reservation did not complete",
            )),
            LocalTestArtifactDirectoryState::Unavailable => Err(artifact_error(
                "test run has no selected writable artifact destination",
            )),
            LocalTestArtifactDirectoryState::WorkerUnavailable(requested) => {
                requested.set(true);
                Err(artifact_error(
                    "parallel native workers cannot publish selected test artifacts",
                ))
            }
        }
    }

    #[cfg(feature = "plot-core")]
    pub(crate) fn retain_publication(
        &self,
        publication: FigureArtifactPublication,
    ) -> (String, Option<String>, Option<RuntimeError>) {
        let count = publication.completed.len();
        let receipt = (count != 0).then(|| {
            let id = uuid::Uuid::new_v4();
            self.receipts
                .borrow_mut()
                .insert(id, publication.completed.into());
            id.to_string()
        });
        let text = match (count, publication.failure.is_some()) {
            (0, _) => "Figure diagnostic did not save an artifact.".into(),
            (1, false) => "Figure diagnostic saved one artifact.".into(),
            (1, true) => {
                "Figure diagnostic saved one artifact; another format did not complete.".into()
            }
            (_, _) => format!("Figure diagnostic saved {count} artifacts."),
        };
        (text, receipt, publication.failure)
    }

    pub(crate) fn receipts(&self, id: &str) -> Option<Rc<[LocalTestArtifactReceipt]>> {
        self.receipts
            .borrow()
            .get(&uuid::Uuid::parse_str(id).ok()?)
            .cloned()
    }
}

#[cfg(feature = "plot-core")]
pub(super) fn valid_figure_prefix(prefix: &str) -> bool {
    prefix.len() <= 160
        && !prefix.contains(['/', '\\', ':', '*', '?', '"', '<', '>', '|'])
        && !prefix.chars().any(char::is_control)
}

fn artifact_error(message: impl Into<String>) -> RuntimeError {
    crate::build_runtime_error(message)
        .with_identifier("RunMat:Testing:ArtifactPublication")
        .build()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::rc::Rc;

    #[test]
    fn selected_artifact_retains_provider_and_original_cancellation() {
        let _filesystem_state =
            crate::builtins::common::test_support::filesystem_state_test_guard();
        #[cfg(feature = "plot-core")]
        let _graphics = crate::builtins::plotting::state::lock_plot_test_registry();
        let original = Arc::new(runmat_filesystem::MemoryFsProvider::with_current_dir("/"));
        let selected = runmat_filesystem::replace_provider(original.clone());
        let cancellation = runmat_execution::cancellation::CancellationSource::new();
        let runtime =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
                .with_cancellation_token(cancellation.token());
        let worker = WorkerTestArtifactBoundary::install(&runtime).unwrap();
        worker.ensure_no_artifacts_requested().unwrap();
        let nested = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
        let inherited = WorkerTestArtifactBoundary::inherit(Some(&runtime), &nested)
            .unwrap()
            .expect("nested runner inherits the worker refusal");
        assert!(WorkerTestArtifactBoundary::check_caller_publication(&nested).is_err());
        assert!(worker.ensure_no_artifacts_requested().is_err());
        drop(inherited);
        drop(worker);
        WorkerTestArtifactBoundary::check_caller_publication(&runtime).unwrap();
        let target =
            CapturedTestArtifact::capture(&runtime, Path::new("/test-report.xml")).unwrap();
        let canceled =
            CapturedTestArtifact::capture(&runtime, Path::new("/not-written.xml")).unwrap();
        let directory = CapturedTestArtifactDirectory::capture(&runtime, Path::new("/")).unwrap();
        #[cfg(feature = "plot-core")]
        let figure_artifacts = {
            futures::executor::block_on(original.create_dir(Path::new("/artifacts"))).unwrap();
            LocalTestArtifacts::capture_for_runner(&runtime, Some("/artifacts"))
        };
        drop(selected);
        let replacement = Arc::new(runmat_filesystem::MemoryFsProvider::with_current_dir("/"));
        let _replacement = runmat_filesystem::replace_provider(replacement.clone());

        let bytes = b"<testsuite/>";
        let receipt = futures::executor::block_on(target.publish(bytes)).unwrap();
        assert_eq!(receipt.path.as_path(), Path::new("/test-report.xml"));
        assert_eq!(receipt.byte_len, bytes.len());
        assert_eq!(receipt.sha256, runmat_execution::Digest::sha256(bytes));
        assert_eq!(original.read_project_path(&receipt.path).unwrap(), bytes);
        assert!(replacement.read_project_path(&receipt.path).is_err());

        let directory = futures::executor::block_on(directory.reserve()).unwrap();
        assert!(directory.select("../outside.xml").is_err());
        let exact = futures::executor::block_on(
            directory.select("plot.fig").unwrap().publish_new(b"first"),
        )
        .unwrap();
        let duplicate = futures::executor::block_on(
            directory.select("plot.fig").unwrap().publish_new(b"second"),
        );
        assert!(duplicate.is_err());
        assert_eq!(original.read_project_path(&exact.path).unwrap(), b"first");
        assert!(replacement.read_project_path(&exact.path).is_err());

        #[cfg(not(feature = "plot-core"))]
        {
            use super::super::figure_diagnostic;
            let arguments = crate::call::BuiltinArguments::from_borrowed(&[], Some(&runtime))
                .expect("empty argument pack");
            let unsupported = Some("RunMat:Testing:FigureDiagnosticUnavailable");
            let Err(constructor_error) = figure_diagnostic::construct(&runtime, arguments) else {
                panic!("a headless runtime must refuse a Figure diagnostic");
            };
            assert_eq!(constructor_error.identifier(), unsupported);
            let diagnostic = runmat_value::Value::string("ordinary text");
            let diagnose_error =
                futures::executor::block_on(figure_diagnostic::diagnose(&runtime, &diagnostic))
                    .expect_err("a headless runtime must not diagnose a Figure");
            assert_eq!(diagnose_error.identifier(), unsupported);
            assert!(
                figure_diagnostic::FigureDiagnostic::from_value(&runtime, &diagnostic)
                    .expect("text retains its ordinary diagnostic path")
                    .is_none()
            );
        }

        #[cfg(feature = "plot-core")]
        {
            use crate::builtins::plotting::state::{
                close_figure, figure_graphics_receiver, import_figure, select_figure,
            };
            let handle = import_figure(runmat_plot::plots::Figure::new());
            let receiver = figure_graphics_receiver(handle).unwrap().unwrap();
            let publication = futures::executor::block_on(figure_artifacts.publish_figure(
                &runtime,
                &receiver,
                &[DiagnosticFigureFormat::Fig],
                "Witness_",
            ));
            assert!(publication.failure.is_none(), "{:?}", publication.failure);
            let [real] = publication.completed.as_slice() else {
                panic!("expected exactly one actual FIG receipt");
            };
            let saved = original.read_project_path(&real.path).unwrap();
            assert!(saved.starts_with(b"RUNMAT-FIGURE-ARCHIVE-V2\n"));
            assert_eq!(real.sha256, runmat_execution::Digest::sha256(&saved));
            assert!(replacement.read_project_path(&real.path).is_err());
            assert!(real.path.starts_with("/artifacts"));
            let expected_path = real.path.clone();
            let (message, receipt, failure) = figure_artifacts.retain_publication(publication);
            assert!(failure.is_none(), "{failure:?}");
            let mut diagnostic = runmat_test::result::Diagnostic {
                identifier: "RunMat:Test:Log".into(),
                message,
                severity: runmat_test::result::DiagnosticSeverity::Information,
                phase: runmat_test::lifecycle::ExecutionPhase::TestBody,
                source: None,
                details: vec![runmat_test::result::DiagnosticDetail {
                    label: "Verbosity".into(),
                    value: "1".into(),
                }],
            };
            diagnostic.set_local_artifact_receipt(receipt.unwrap());
            assert!(!format!("{diagnostic:?}").contains(expected_path.to_str().unwrap()));
            let event = runmat_test::event::TestEvent {
                sequence: 1,
                run_id: runmat_test::identity::RunId::derive("fixture", "run"),
                payload: runmat_test::event::TestEventPayload::Diagnostic {
                    test_id: runmat_test::identity::TestId::derive(
                        &runmat_test::identity::TestIdentityInput {
                            owner_identity: "fixture",
                            relative_source_identity: "TestArtifact.m",
                            semantic_scheme: "function",
                            semantic_item_path: "testArtifact",
                            parameter_identity: "",
                            fixture_identity: "",
                        },
                    ),
                    attempt: 1,
                    diagnostic,
                },
            };
            let recorded = super::super::recorded_test_details_in_context(
                &runtime,
                "testArtifact",
                &[event],
                &BTreeMap::new(),
                Default::default(),
                Some(&figure_artifacts),
            )
            .unwrap();
            let runmat_value::Value::Struct(recorded) = recorded.value() else {
                panic!("invalid recorded details");
            };
            let Some(runmat_value::Value::Object(record)) = recorded.fields.get("DiagnosticRecord")
            else {
                panic!("invalid logged record");
            };
            let Some(runmat_value::Value::Object(diagnostic)) =
                record.property("LoggedDiagnosticResult")
            else {
                panic!("invalid diagnostic result");
            };
            let Some(runmat_value::Value::HandleObject(artifact)) =
                diagnostic.property("Artifacts")
            else {
                panic!("expected one exact FileArtifact");
            };
            assert_eq!(
                artifact.class_name,
                runmat_types::standard::UNIT_TEST_FILE_ARTIFACT
            );
            runmat_gc::gc_with_value(&artifact.target, |value| {
                let runmat_value::Value::Object(object) = value else {
                    panic!("invalid FileArtifact");
                };
                let Some(runmat_value::Value::String(path)) = object.property("FullPath") else {
                    panic!("invalid artifact path");
                };
                assert_eq!(path.as_str(), expected_path.to_str());
            })
            .unwrap();

            close_figure(Some(handle)).unwrap();
            select_figure(handle);
            let stale = futures::executor::block_on(figure_artifacts.publish_figure(
                &runtime,
                &receiver,
                &[DiagnosticFigureFormat::Fig],
                "Stale_",
            ));
            assert!(stale.completed.is_empty());
            assert!(stale.failure.is_some());
            close_figure(Some(handle)).unwrap();
        }

        cancellation.cancel(runmat_execution::CancellationReason::User);
        let error = futures::executor::block_on(canceled.publish(bytes)).unwrap_err();
        assert_eq!(
            error.identifier(),
            Some("RunMat:Testing:ArtifactPublication")
        );
        assert!(original.read_project_path("/not-written.xml").is_err());
        assert!(replacement.read_project_path("/not-written.xml").is_err());
    }
}
