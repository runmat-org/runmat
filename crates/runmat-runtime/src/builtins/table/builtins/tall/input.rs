//! Exact selected pinned filesystem, workspace and allocation authority.
use super::{allocation_error, error, file_datastore::unsupported};
use crate::context::{
    host_allocation::{CapturedHostAllocation, HostAllocationError},
    RuntimeContext,
};
use crate::{BuiltinResult, RuntimeError};
use runmat_filesystem::SelectedPinnedInputView;
use runmat_value::{CharArray, DeferredFileDatastoreLocation, ObjectInstance, Value};
pub(in crate::builtins::table) mod locations;
use std::{
    future::{poll_fn, Future},
    path::{Path, PathBuf},
    sync::Weak,
};

pub(super) fn resolve_file_locations(
    input: &FileInput,
    descriptor: &ObjectInstance,
) -> BuiltinResult<Vec<DeferredFileDatastoreLocation>> {
    let paths = super::super::super::parsing::string_list(
        descriptor
            .property("Files")
            .ok_or_else(|| unsupported("tall"))?,
    )?;
    if paths.is_empty() {
        return Err(unsupported("tall"));
    }
    paths
        .iter()
        .map(|path| locations::select_file_location(path, input))
        .collect()
}

pub(super) fn authored_locations(descriptor: &ObjectInstance) -> BuiltinResult<Vec<String>> {
    let locations = super::super::super::parsing::string_list(
        descriptor.property("Files").ok_or_else(invalid_location)?,
    )?;
    if locations.is_empty() {
        return Err(invalid_location());
    }
    Ok(locations)
}

/// Validate the public location carrier without enumerating the filesystem
/// or copying UTF-8/UTF-16 paths. Source selection interprets the same value.
pub(in crate::builtins::table) fn validate_parquet_constructor_location(
    location: &Value,
) -> BuiltinResult<()> {
    let valid_text = |name: &str| !name.trim().is_empty() && !name.contains('\0');
    let valid =
        match location {
            Value::String(text) => text.as_str().is_some_and(valid_text),
            Value::StringArray(names) => {
                !names.data().is_empty()
                    && names
                        .data()
                        .iter()
                        .all(|name| name.as_str().is_some_and(valid_text))
            }
            Value::CharArray(chars) => valid_path_char_row(chars),
            Value::Cell(paths) => !paths.data().is_empty()
                && paths.data().iter().all(
                    |path| matches!(path, Value::CharArray(chars) if valid_path_char_row(chars)),
                ),
            // The FileSet owner authenticates session, snapshot and cursor
            // after the constructor admits the class spelling here.
            Value::HandleObject(handle) => handle.class_name.is(runmat_builtins::FILE_SET_CLASS),
            _ => false,
        };
    if valid {
        Ok(())
    } else {
        let descriptor = runmat_builtins::PARQUET_DATASTORE_LOCATION_ERROR;
        Err(error(
            "parquetDatastore",
            descriptor.identifier.expect("Parquet location identifier"),
            descriptor.message,
        ))
    }
}

fn valid_path_char_row(chars: &CharArray) -> bool {
    if chars.rows != 1 || chars.validate_layout().is_err() {
        return false;
    }
    let mut nonblank = false;
    for unit in char::decode_utf16(chars.data().iter().map(|unit| unit.raw())) {
        match unit {
            Ok('\0') | Err(_) => return false,
            Ok(character) => nonblank |= !character.is_whitespace(),
        }
    }
    nonblank
}

pub(super) fn resolve_authored_locations(
    input: &SelectedPinnedInputView,
    locations: &[String],
) -> BuiltinResult<Vec<PathBuf>> {
    resolve_specs(|path| input.resolve_path(path), locations, false)
}

pub(super) fn resolve_parquet_locations(
    input: &FileInput,
    locations: &[String],
) -> BuiltinResult<Vec<PathBuf>> {
    resolve_specs(|path| input.resolve_path(path), locations, true)
}

fn resolve_specs(
    resolve: impl Fn(&Path) -> std::io::Result<PathBuf>,
    locations: &[String],
    allow_patterns: bool,
) -> BuiltinResult<Vec<PathBuf>> {
    locations
        .iter()
        .map(|location| {
            if location.trim().is_empty() || (!allow_patterns && location.contains('*')) {
                return Err(invalid_location());
            }
            let path = resolve(Path::new(location)).map_err(|source| filesystem("tall", source))?;
            if path.to_str().is_none() {
                return Err(invalid_location());
            }
            Ok(path)
        })
        .collect()
}

fn invalid_location() -> RuntimeError {
    error(
        "tall",
        "RunMat:tall:PinnedLocation",
        "expected explicit file or folder paths in the selected immutable inventory",
    )
}

pub(super) enum FileInput {
    Pinned(SelectedPinnedInputView),
    Live(runmat_filesystem::LiveDatastoreScope),
}

impl FileInput {
    pub(super) async fn file(
        &self,
        path: &Path,
    ) -> std::io::Result<crate::builtins::table::import::DatastoreFile<'_>> {
        use crate::builtins::table::import::DatastoreFile;
        match self {
            Self::Pinned(input) => input.file(path).await.map(DatastoreFile::Pinned),
            Self::Live(scope) => {
                let path = scope.resolve_path(path)?;
                scope
                    .run_readonly(async move {
                        let handle = runmat_filesystem::File::open_async(&path).await?;
                        let metadata = handle.metadata_async().await?;
                        if !metadata.is_file() {
                            return Err(std::io::ErrorKind::InvalidInput.into());
                        }
                        Ok(DatastoreFile::Native {
                            path,
                            size: metadata.len(),
                            handle: std::sync::Mutex::new(handle),
                        })
                    })
                    .await?
            }
        }
    }

    pub(super) fn resolve_path(&self, path: &Path) -> std::io::Result<PathBuf> {
        match self {
            Self::Pinned(view) => view.resolve_path(path),
            Self::Live(view) => view.resolve_path(path),
        }
    }

    pub(super) async fn run_readonly<F: Future>(&self, future: F) -> std::io::Result<F::Output> {
        match self {
            Self::Pinned(view) => view.run_readonly(future).await,
            Self::Live(view) => view.run_readonly(future).await,
        }
    }
}

pub(super) trait InputOwner: Sized {
    fn capture() -> std::io::Result<Self>;
    fn input_generation(&self) -> std::io::Result<Weak<()>>;
}

impl InputOwner for SelectedPinnedInputView {
    fn capture() -> std::io::Result<Self> {
        Self::capture()
    }
    fn input_generation(&self) -> std::io::Result<Weak<()>> {
        self.input_generation()
    }
}
impl InputOwner for FileInput {
    fn capture() -> std::io::Result<Self> {
        // The live path admits only selected native execution. A pinned,
        // denied or read-only scope cannot issue a live selection.
        if let Ok(view) = runmat_filesystem::LiveDatastoreScope::capture() {
            return Ok(Self::Live(view));
        }
        SelectedPinnedInputView::capture().map(Self::Pinned)
    }
    fn input_generation(&self) -> std::io::Result<Weak<()>> {
        match self {
            Self::Pinned(view) => view.input_generation(),
            Self::Live(view) => view.input_generation(),
        }
    }
}

pub(super) struct BatchAuthority<'a, I = SelectedPinnedInputView> {
    pub(super) runtime: &'a RuntimeContext,
    pub(super) allocation: &'a CapturedHostAllocation,
    pub(super) input: I,
    original_generation: &'a Weak<()>,
    workspace: Option<std::rc::Rc<dyn crate::context::RuntimeWorkspaceService>>,
}

impl<'a> BatchAuthority<'a> {
    pub(super) fn selected(
        runtime: &'a RuntimeContext,
        allocation: &'a CapturedHostAllocation,
        generation: &'a Weak<()>,
    ) -> BuiltinResult<Self> {
        Self::capture(runtime, allocation, generation)
    }
}
impl<'a, I: InputOwner> BatchAuthority<'a, I> {
    pub(super) fn capture(
        runtime: &'a RuntimeContext,
        allocation: &'a CapturedHostAllocation,
        generation: &'a Weak<()>,
    ) -> BuiltinResult<Self> {
        let input = I::capture().map_err(|source| filesystem("gather", source))?;
        let owner = Self {
            runtime,
            allocation,
            input,
            original_generation: generation,
            workspace: runtime.service_ports().workspace().cloned(),
        };
        owner.check()?;
        Ok(owner)
    }

    pub(super) fn check(&self) -> BuiltinResult<()> {
        self.allocation
            .check(self.runtime)
            .map_err(|source| allocation_error(self.runtime, "gather", source))?;
        if let Some(workspace) = self.workspace.as_ref() {
            workspace.ensure_effect_authority_with_context(self.runtime)?;
        }
        let current = self
            .input
            .input_generation()
            .map_err(|source| filesystem("gather", source))?;
        if !current.ptr_eq(self.original_generation) {
            return Err(error(
                "gather",
                "RunMat:tall:StaleInput",
                "the immutable datastore input selection has changed",
            ));
        }
        Ok(())
    }

    pub(super) async fn guard<T>(
        &self,
        future: impl Future<Output = BuiltinResult<T>>,
    ) -> BuiltinResult<T> {
        let mut future = std::pin::pin!(future);
        let work = std::pin::pin!(poll_fn(|cx| {
            self.check()?;
            let result = future.as_mut().poll(cx);
            self.check()?;
            result
        }));
        let original = self.allocation.cancellation_token();
        let cancelled = std::pin::pin!(original.cancelled());
        match futures::future::select(work, cancelled).await {
            futures::future::Either::Left((result, _)) => result,
            futures::future::Either::Right((_, _)) => Err(allocation_error(
                self.runtime,
                "gather",
                HostAllocationError::Cancelled,
            )),
        }
    }
}

pub(super) fn filesystem(caller: &'static str, source: std::io::Error) -> RuntimeError {
    let message = match source.kind() {
        std::io::ErrorKind::NotFound => "datastore input not found",
        std::io::ErrorKind::InvalidInput => "invalid datastore input",
        _ => "datastore requires its original input scope",
    };
    crate::build_runtime_error(format!("{caller}: {message}"))
        .with_builtin(caller)
        .with_identifier("RunMat:tall:FileDatastoreInput")
        .with_source(source)
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}
