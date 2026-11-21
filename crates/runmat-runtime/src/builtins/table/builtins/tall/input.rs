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
    input: &SelectedPinnedInputView,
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
            // The native FileSet owner authenticates session, snapshot and cursor
            // after the constructor admits the class spelling here.
            Value::HandleObject(handle) if cfg!(not(target_arch = "wasm32")) => {
                handle.class_name.is(runmat_builtins::FILE_SET_CLASS)
            }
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
    resolve_specs(input, locations, false)
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) fn resolve_parquet_locations(
    input: &SelectedPinnedInputView,
    locations: &[String],
) -> BuiltinResult<Vec<PathBuf>> {
    resolve_specs(input, locations, true)
}

fn resolve_specs(
    input: &SelectedPinnedInputView,
    locations: &[String],
    allow_patterns: bool,
) -> BuiltinResult<Vec<PathBuf>> {
    locations
        .iter()
        .map(|location| {
            if location.trim().is_empty()
                || (!allow_patterns && location.contains('*'))
                || location.contains("://")
            {
                return Err(invalid_location());
            }
            let path = input
                .resolve_path(Path::new(location))
                .map_err(|source| filesystem("tall", source))?;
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

pub(super) struct BatchAuthority<'a> {
    pub(super) runtime: &'a RuntimeContext,
    pub(super) allocation: &'a CapturedHostAllocation,
    pub(super) input: SelectedPinnedInputView,
    original_generation: &'a Weak<()>,
    workspace: Option<std::rc::Rc<dyn crate::context::RuntimeWorkspaceService>>,
}

impl<'a> BatchAuthority<'a> {
    pub(super) fn selected(
        runtime: &'a RuntimeContext,
        allocation: &'a CapturedHostAllocation,
        generation: &'a Weak<()>,
    ) -> BuiltinResult<Self> {
        let input =
            SelectedPinnedInputView::capture().map_err(|source| filesystem("gather", source))?;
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
    crate::build_runtime_error(format!(
        "{caller}: datastore requires its original immutable input scope"
    ))
    .with_builtin(caller)
    .with_identifier("RunMat:tall:FileDatastoreInput")
    .with_source(source)
    .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
    .build()
}
