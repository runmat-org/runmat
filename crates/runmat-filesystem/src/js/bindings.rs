use crate::workspace::streaming::MAX_WORKSPACE_HOST_PART_BYTES;
use crate::{
    DirEntry, FsMetadata, OpenFileDialogRequest, OpenFileDialogSelection, ReadManyEntry,
    SaveFileDialogRequest, SaveFileDialogSelection,
};
use js_sys::{Array, Function, Promise, Reflect};
use std::io::{self, ErrorKind};
use std::path::{Path, PathBuf};
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;
use wasm_bindgen_futures::JsFuture;

use super::convert::{
    js_error, js_value_to_bytes, js_value_to_exact_bytes, map_js_error, open_file_request_to_js,
    parse_dir_entries, parse_metadata, parse_open_file_selection, parse_save_file_selection,
    path_to_string, save_file_request_to_js,
};
use super::workspace_streaming::JsWorkspaceTransfer;

#[cfg(test)]
mod replacement_tests;
#[cfg(test)]
mod pinned_tests;

#[derive(Clone)]
pub(super) struct JsFsFuncs {
    bindings: JsValue,
    pub(super) workspace_token: crate::WorkspaceToken,
    pub(super) workspace_transfer: Option<JsWorkspaceTransfer>,
    local_workspace_transactions: bool,
    read_file: Option<Function>,
    read_version: Option<Function>,
    read_version_range: Option<Function>,
    lookup_pinned_input: Option<Function>,
    read_pinned_input_directory_page: Option<Function>,
    atomic_create_new: Option<Function>,
    capture_workspace: Option<Function>,
    lookup_workspace_publication: Option<Function>,
    publish_workspace: Option<Function>,
    publish_output: Option<Function>,
    remove_output: Option<Function>,
    read_many: Option<Function>,
    write_file: Option<Function>,
    remove_file: Option<Function>,
    metadata: Option<Function>,
    symlink_metadata: Option<Function>,
    read_dir: Option<Function>,
    canonicalize: Option<Function>,
    create_dir: Option<Function>,
    create_dir_all: Option<Function>,
    remove_dir: Option<Function>,
    remove_dir_all: Option<Function>,
    rename: Option<Function>,
    rename_replace: Option<Function>,
    set_readonly: Option<Function>,
    select_file_open: Option<Function>,
    select_file_save: Option<Function>,
}

impl JsFsFuncs {
    /// A scoped transfer (the signed-in cloud bridge) or the in-process
    /// journal of a local browser workspace (memory or IndexedDB) can each
    /// capture and atomically publish a workspace transaction.
    pub(super) fn supports_workspace_transactions(&self) -> bool {
        self.workspace_transfer.is_some() || self.supports_local_async_workspace()
    }
    pub(super) fn supports_local_async_workspace(&self) -> bool {
        self.local_workspace_transactions
            && self.capture_workspace.is_some()
            && self.lookup_workspace_publication.is_some()
            && self.publish_workspace.is_some()
    }
    pub(super) fn supports_read(&self) -> bool {
        self.read_file.is_some()
    }

    pub(super) fn supports_write(&self) -> bool {
        self.write_file.is_some()
    }

    pub(super) fn supports_pinned_inputs(&self) -> bool {
        self.read_version.is_some()
            && self.lookup_pinned_input.is_some()
            && self.read_pinned_input_directory_page.is_some()
    }

    pub(super) fn new(bindings: &JsValue) -> Result<Self, JsValue> {
        if !bindings.is_object() {
            return Err(js_error("fsProvider must be an object"));
        }
        Ok(Self {
            bindings: bindings.clone(),
            workspace_token: super::workspace_token::workspace_token(bindings)?,
            workspace_transfer: JsWorkspaceTransfer::optional(bindings)?,
            local_workspace_transactions: Reflect::get(
                bindings,
                &"localWorkspaceTransactions".into(),
            )?
            .as_bool()
                == Some(true),
            read_file: get_fn(bindings, "readFile")?,
            read_version: get_fn(bindings, "readVersion")?,
            read_version_range: get_fn(bindings, "readVersionRange")?,
            lookup_pinned_input: get_fn(bindings, "lookupPinnedInput")?,
            read_pinned_input_directory_page: get_fn(bindings, "readPinnedInputDirectoryPage")?,
            atomic_create_new: get_fn(bindings, "atomicCreateNew")?,
            capture_workspace: get_fn(bindings, "captureWorkspace")?,
            lookup_workspace_publication: get_fn(bindings, "lookupWorkspacePublication")?,
            publish_workspace: get_fn(bindings, "publishWorkspace")?,
            publish_output: get_fn(bindings, "publishOutput")?,
            remove_output: get_fn(bindings, "removeOutput")?,
            read_many: get_fn(bindings, "readMany")?,
            write_file: get_fn(bindings, "writeFile")?,
            remove_file: get_fn(bindings, "removeFile")?,
            metadata: get_fn(bindings, "metadata")?,
            symlink_metadata: get_fn(bindings, "symlinkMetadata")?,
            read_dir: get_fn(bindings, "readDir")?,
            canonicalize: get_fn(bindings, "canonicalize")?,
            create_dir: get_fn(bindings, "createDir")?,
            create_dir_all: get_fn(bindings, "createDirAll")?,
            remove_dir: get_fn(bindings, "removeDir")?,
            remove_dir_all: get_fn(bindings, "removeDirAll")?,
            rename: get_fn(bindings, "rename")?,
            rename_replace: get_fn(bindings, "renameReplace")?,
            set_readonly: get_fn(bindings, "setReadonly")?,
            select_file_open: get_fn(bindings, "selectFileOpen")?,
            select_file_save: get_fn(bindings, "selectFileSave")?,
        })
    }

    pub(super) fn read_file(&self, path: &Path) -> io::Result<Vec<u8>> {
        let func = self.require_fn(&self.read_file, "readFile")?;
        let js_path = JsValue::from(path_to_string(path));
        let result = func.call1(&self.bindings, &js_path);
        match result {
            Ok(value) => js_value_to_bytes(value, "readFile"),
            Err(err) => Err(map_js_error("readFile", err)),
        }
    }

    pub(super) async fn read_file_async(&self, path: &Path) -> io::Result<Vec<u8>> {
        let func = self.require_fn(&self.read_file, "readFile")?;
        let js_path = JsValue::from(path_to_string(path));
        let value = func
            .call1(&self.bindings, &js_path)
            .map_err(|err| map_js_error("readFile", err))?;
        let resolved = resolve_maybe_promise(value, "readFile").await?;
        js_value_to_bytes(resolved, "readFile")
    }

    pub(super) async fn publish_output_async(
        &self,
        path: &Path,
        data: &[u8],
        expected: Option<&str>,
    ) -> io::Result<String> {
        let func = self.require_fn(&self.publish_output, "publishOutput")?;
        let bytes = js_sys::Uint8Array::from(data);
        let expected = expected.map(JsValue::from).unwrap_or(JsValue::NULL);
        let value = func
            .call3(
                &self.bindings,
                &JsValue::from(path_to_string(path)),
                &bytes,
                &expected,
            )
            .map_err(|error| map_js_error("publishOutput", error))?;
        resolve_maybe_promise(value, "publishOutput")
            .await?
            .as_string()
            .filter(|version| !version.is_empty() && version.len() <= 160)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid output version response",
                )
            })
    }

    pub(super) async fn remove_output_async(&self, path: &Path, expected: &str) -> io::Result<()> {
        let func = self.require_fn(&self.remove_output, "removeOutput")?;
        let value = func
            .call2(
                &self.bindings,
                &JsValue::from(path_to_string(path)),
                &JsValue::from(expected),
            )
            .map_err(|error| map_js_error("removeOutput", error))?;
        resolve_maybe_promise(value, "removeOutput").await?;
        Ok(())
    }

    pub(super) async fn atomic_create_new_async(
        &self,
        path: &Path,
        data: &[u8],
    ) -> io::Result<crate::AtomicCreateResult> {
        let func = self.require_fn(&self.atomic_create_new, "atomicCreateNew")?;
        let bytes = js_sys::Uint8Array::from(data);
        let value = func
            .call2(&self.bindings, &JsValue::from(path_to_string(path)), &bytes)
            .map_err(|error| map_js_error("atomicCreateNew", error))?;
        let value = resolve_maybe_promise(value, "atomicCreateNew").await?;
        serde_wasm_bindgen::from_value(value)
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error.to_string()))
    }

    pub(super) async fn read_version_async(
        &self,
        path: &Path,
        version: &str,
        size: u64,
        snapshot: &str,
    ) -> io::Result<Vec<u8>> {
        let func = self.require_fn(&self.read_version, "readVersion")?;
        let value = func
            .apply(
                &self.bindings,
                &js_sys::Array::of4(
                    &JsValue::from(path_to_string(path)),
                    &JsValue::from(version),
                    &JsValue::from_f64(size as f64),
                    &JsValue::from(snapshot),
                ),
            )
            .map_err(|error| map_js_error("readVersion", error))?;
        js_value_to_bytes(
            resolve_maybe_promise(value, "readVersion").await?,
            "readVersion",
        )
    }

    pub(super) async fn read_version_range_async(
        &self,
        path: &Path,
        version: &str,
        size: u64,
        snapshot: &str,
        offset: u64,
        length: usize,
    ) -> io::Result<Vec<u8>> {
        const OP: &str = "readVersionRange";
        const MAX_JS_SAFE_INTEGER: u64 = (1 << 53) - 1;
        if size > MAX_JS_SAFE_INTEGER
            || length > MAX_WORKSPACE_HOST_PART_BYTES
            || !size
                .checked_sub(offset)
                .is_some_and(|remaining| length as u64 <= remaining)
        {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                "readVersionRange requires a JavaScript-safe range within the pinned size and at most 256 KiB",
            ));
        }
        let function = self.require_fn(&self.read_version_range, OP)?;
        let value = function
            .call6(
                &self.bindings,
                &JsValue::from(path_to_string(path)),
                &JsValue::from(version),
                &JsValue::from_f64(size as f64),
                &JsValue::from(snapshot),
                &JsValue::from_f64(offset as f64),
                &JsValue::from(length as u32),
            )
            .map_err(|error| map_js_error(OP, error))?;
        js_value_to_exact_bytes(resolve_maybe_promise(value, OP).await?, length, OP)
    }

    pub(super) async fn lookup_pinned_input(
        &self,
        snapshot: &str,
        path: &str,
    ) -> io::Result<crate::pinned::PinnedInputLookup> {
        const OP: &str = "lookupPinnedInput";
        let function = self.require_fn(&self.lookup_pinned_input, OP)?;
        let response = function
            .call2(&self.bindings, &snapshot.into(), &path.into())
            .map_err(|error| map_js_error(OP, error))?;
        decode_pinned_response(response, OP).await
    }

    pub(super) async fn pinned_input_directory_page(
        &self,
        snapshot: &str,
        directory: &str,
        after: Option<&str>,
    ) -> io::Result<crate::pinned::PinnedInputPage> {
        const OP: &str = "readPinnedInputDirectoryPage";
        let function = self.require_fn(&self.read_pinned_input_directory_page, OP)?;
        let after = after.map(JsValue::from_str).unwrap_or(JsValue::NULL);
        let response = function
            .call3(&self.bindings, &snapshot.into(), &directory.into(), &after)
            .map_err(|error| map_js_error(OP, error))?;
        decode_pinned_response(response, OP).await
    }

    pub(super) fn write_file(&self, path: &Path, data: &[u8]) -> io::Result<()> {
        let func = self.require_fn(&self.write_file, "writeFile")?;
        let js_path = JsValue::from(path_to_string(path));
        let array = js_sys::Uint8Array::new_with_length(data.len() as u32);
        array.copy_from(data);
        func.call2(&self.bindings, &js_path, &array.into())
            .map_err(|err| map_js_error("writeFile", err))?;
        Ok(())
    }

    pub(super) async fn write_file_async(&self, path: &Path, data: &[u8]) -> io::Result<()> {
        let func = self.require_fn(&self.write_file, "writeFile")?;
        let js_path = JsValue::from(path_to_string(path));
        let array = js_sys::Uint8Array::new_with_length(data.len() as u32);
        array.copy_from(data);
        let value = func
            .call2(&self.bindings, &js_path, &array.into())
            .map_err(|err| map_js_error("writeFile", err))?;
        let _ = resolve_maybe_promise(value, "writeFile").await?;
        Ok(())
    }

    pub(super) async fn read_many(&self, paths: &[PathBuf]) -> io::Result<Vec<ReadManyEntry>> {
        let Some(func) = &self.read_many else {
            let mut entries = Vec::with_capacity(paths.len());
            for path in paths {
                let bytes = self.read_file_async(path).await.ok();
                entries.push(ReadManyEntry::new(path.clone(), bytes));
            }
            return Ok(entries);
        };
        let js_paths = Array::new();
        for path in paths {
            js_paths.push(&JsValue::from(path_to_string(path)));
        }
        let value = func
            .call1(&self.bindings, &js_paths.into())
            .map_err(|err| map_js_error("readMany", err))?;
        let value = resolve_maybe_promise(value, "readMany").await?;
        if !Array::is_array(&value) {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                "readMany must return an array",
            ));
        }
        let items = Array::from(&value);
        let mut out = Vec::with_capacity(paths.len());
        for (index, path) in paths.iter().enumerate() {
            let item = items.get(index as u32);
            if item.is_null() || item.is_undefined() {
                out.push(ReadManyEntry::new(path.clone(), None));
            } else {
                let bytes = js_value_to_bytes(item, "readMany")?;
                out.push(ReadManyEntry::new(path.clone(), Some(bytes)));
            }
        }
        Ok(out)
    }

    pub(super) async fn remove_file_async(&self, path: &Path) -> io::Result<()> {
        let func = self.require_fn(&self.remove_file, "removeFile")?;
        let js_path = JsValue::from(path_to_string(path));
        let value = func
            .call1(&self.bindings, &js_path)
            .map_err(|err| map_js_error("removeFile", err))?;
        let _ = resolve_maybe_promise(value, "removeFile").await?;
        Ok(())
    }

    pub(super) async fn metadata_async(&self, path: &Path) -> io::Result<FsMetadata> {
        let func = self.require_fn(&self.metadata, "metadata")?;
        let js_path = JsValue::from(path_to_string(path));
        let value = func
            .call1(&self.bindings, &js_path)
            .map_err(|err| map_js_error("metadata", err))?;
        let value = resolve_maybe_promise(value, "metadata").await?;
        parse_metadata(value).ok_or_else(|| {
            io::Error::new(
                ErrorKind::InvalidData,
                "fsProvider.metadata returned invalid payload",
            )
        })
    }

    pub(super) async fn symlink_metadata_async(&self, path: &Path) -> io::Result<FsMetadata> {
        if let Some(func) = &self.symlink_metadata {
            let js_path = JsValue::from(path_to_string(path));
            let value = func
                .call1(&self.bindings, &js_path)
                .map_err(|err| map_js_error("symlinkMetadata", err))?;
            let value = resolve_maybe_promise(value, "symlinkMetadata").await?;
            parse_metadata(value).ok_or_else(|| {
                io::Error::new(
                    ErrorKind::InvalidData,
                    "fsProvider.symlinkMetadata returned invalid payload",
                )
            })
        } else {
            self.metadata_async(path).await
        }
    }

    pub(super) async fn read_dir_async(&self, path: &Path) -> io::Result<Vec<DirEntry>> {
        let func = self.require_fn(&self.read_dir, "readDir")?;
        let js_path = JsValue::from(path_to_string(path));
        let value = func
            .call1(&self.bindings, &js_path)
            .map_err(|err| map_js_error("readDir", err))?;
        let value = resolve_maybe_promise(value, "readDir").await?;
        parse_dir_entries(value)
    }

    pub(super) async fn canonicalize_async(&self, path: &Path) -> io::Result<PathBuf> {
        if let Some(func) = &self.canonicalize {
            let js_path = JsValue::from(path_to_string(path));
            let value = func
                .call1(&self.bindings, &js_path)
                .map_err(|err| map_js_error("canonicalize", err))?;
            let value = resolve_maybe_promise(value, "canonicalize").await?;
            value.as_string().map(PathBuf::from).ok_or_else(|| {
                io::Error::new(ErrorKind::InvalidData, "canonicalize must return a string")
            })
        } else {
            Ok(path.to_path_buf())
        }
    }

    pub(super) async fn create_dir_async(&self, path: &Path) -> io::Result<()> {
        if let Some(func) = &self.create_dir {
            let js_path = JsValue::from(path_to_string(path));
            let value = func
                .call1(&self.bindings, &js_path)
                .map_err(|err| map_js_error("createDir", err))?;
            let _ = resolve_maybe_promise(value, "createDir").await?;
            Ok(())
        } else {
            Err(io::Error::new(
                ErrorKind::Unsupported,
                "fsProvider.createDir not implemented",
            ))
        }
    }

    pub(super) async fn create_dir_all_async(&self, path: &Path) -> io::Result<()> {
        if let Some(func) = &self.create_dir_all {
            let js_path = JsValue::from(path_to_string(path));
            let value = func
                .call1(&self.bindings, &js_path)
                .map_err(|err| map_js_error("createDirAll", err))?;
            let _ = resolve_maybe_promise(value, "createDirAll").await?;
            Ok(())
        } else {
            self.create_dir_async(path).await
        }
    }

    pub(super) async fn remove_dir_async(&self, path: &Path) -> io::Result<()> {
        if let Some(func) = &self.remove_dir {
            let js_path = JsValue::from(path_to_string(path));
            let value = func
                .call1(&self.bindings, &js_path)
                .map_err(|err| map_js_error("removeDir", err))?;
            let _ = resolve_maybe_promise(value, "removeDir").await?;
            Ok(())
        } else {
            Err(io::Error::new(
                ErrorKind::Unsupported,
                "fsProvider.removeDir not implemented",
            ))
        }
    }

    pub(super) async fn remove_dir_all_async(&self, path: &Path) -> io::Result<()> {
        if let Some(func) = &self.remove_dir_all {
            let js_path = JsValue::from(path_to_string(path));
            let value = func
                .call1(&self.bindings, &js_path)
                .map_err(|err| map_js_error("removeDirAll", err))?;
            let _ = resolve_maybe_promise(value, "removeDirAll").await?;
            Ok(())
        } else {
            self.remove_dir_async(path).await
        }
    }

    pub(super) async fn rename_async(&self, from: &Path, to: &Path) -> io::Result<()> {
        if let Some(func) = &self.rename {
            let js_from = JsValue::from(path_to_string(from));
            let js_to = JsValue::from(path_to_string(to));
            let value = func
                .call2(&self.bindings, &js_from, &js_to)
                .map_err(|err| map_js_error("rename", err))?;
            let _ = resolve_maybe_promise(value, "rename").await?;
            Ok(())
        } else {
            Err(io::Error::new(
                ErrorKind::Unsupported,
                "fsProvider.rename not implemented",
            ))
        }
    }

    pub(super) async fn rename_replace_async(&self, from: &Path, to: &Path) -> io::Result<()> {
        let func = self.require_fn(&self.rename_replace, "renameReplace")?;
        let value = func
            .call2(
                &self.bindings,
                &JsValue::from(path_to_string(from)),
                &JsValue::from(path_to_string(to)),
            )
            .map_err(|error| map_js_error("renameReplace", error))?;
        resolve_maybe_promise(value, "renameReplace").await?;
        Ok(())
    }

    pub(super) async fn set_readonly_async(&self, path: &Path, readonly: bool) -> io::Result<()> {
        if let Some(func) = &self.set_readonly {
            let js_path = JsValue::from(path_to_string(path));
            let js_flag = JsValue::from(readonly);
            let value = func
                .call2(&self.bindings, &js_path, &js_flag)
                .map_err(|err| map_js_error("setReadonly", err))?;
            let _ = resolve_maybe_promise(value, "setReadonly").await?;
            Ok(())
        } else {
            Err(io::Error::new(
                ErrorKind::Unsupported,
                "fsProvider.setReadonly not implemented",
            ))
        }
    }

    pub(super) async fn select_file_open_async(
        &self,
        request: &OpenFileDialogRequest,
    ) -> io::Result<Option<OpenFileDialogSelection>> {
        let Some(func) = &self.select_file_open else {
            return Ok(None);
        };
        let js_request = open_file_request_to_js(request)?;
        let value = func
            .call1(&self.bindings, &js_request)
            .map_err(|err| map_js_error("selectFileOpen", err))?;
        let value = resolve_maybe_promise(value, "selectFileOpen").await?;
        parse_open_file_selection(value)
    }

    pub(super) async fn select_file_save_async(
        &self,
        request: &SaveFileDialogRequest,
    ) -> io::Result<Option<SaveFileDialogSelection>> {
        let Some(func) = &self.select_file_save else {
            return Ok(None);
        };
        let js_request = save_file_request_to_js(request)?;
        let value = func
            .call1(&self.bindings, &js_request)
            .map_err(|err| map_js_error("selectFileSave", err))?;
        let value = resolve_maybe_promise(value, "selectFileSave").await?;
        parse_save_file_selection(value)
    }

    pub(super) async fn capture_workspace(
        &self,
        request: &crate::workspace::WorkspaceCaptureRequest,
    ) -> io::Result<crate::workspace::WorkspaceSnapshot> {
        self.call_contract(&self.capture_workspace, "captureWorkspace", request)
            .await
    }

    pub(super) async fn lookup_workspace_publication(
        &self,
        request: &crate::workspace::WorkspacePublicationRequest,
    ) -> io::Result<Option<crate::workspace::WorkspacePublicationOutcome>> {
        self.call_contract(
            &self.lookup_workspace_publication,
            "lookupWorkspacePublication",
            request,
        )
        .await
    }

    pub(super) async fn publish_workspace(
        &self,
        request: &crate::workspace::WorkspacePublicationRequest,
        budget: crate::workspace::WorkspaceBudget,
    ) -> io::Result<crate::workspace::WorkspacePublicationOutcome> {
        let function = self.require_fn(&self.publish_workspace, "publishWorkspace")?;
        let invalid = |error: serde_wasm_bindgen::Error| {
            io::Error::new(ErrorKind::InvalidInput, error.to_string())
        };
        let request = serde_wasm_bindgen::to_value(request).map_err(invalid)?;
        let budget = serde_wasm_bindgen::to_value(&budget).map_err(invalid)?;
        // The run's budget travels with every publication; the JS provider
        // enforces it instead of a fixed ceiling.
        let response = function
            .call2(&self.bindings, &request, &budget)
            .map_err(|error| map_js_error("publishWorkspace", error))?;
        let response = resolve_maybe_promise(response, "publishWorkspace").await?;
        serde_wasm_bindgen::from_value(response)
            .map_err(|error| io::Error::new(ErrorKind::InvalidData, error.to_string()))
    }

    async fn call_contract<I: serde::Serialize, O: serde::de::DeserializeOwned>(
        &self,
        function: &Option<Function>,
        operation: &'static str,
        request: &I,
    ) -> io::Result<O> {
        let function = self.require_fn(function, operation)?;
        let request = serde_wasm_bindgen::to_value(request)
            .map_err(|error| io::Error::new(ErrorKind::InvalidInput, error.to_string()))?;
        let response = function
            .call1(&self.bindings, &request)
            .map_err(|error| map_js_error(operation, error))?;
        let response = resolve_maybe_promise(response, operation).await?;
        serde_wasm_bindgen::from_value(response)
            .map_err(|error| io::Error::new(ErrorKind::InvalidData, error.to_string()))
    }

    fn require_fn<'a>(
        &'a self,
        func: &'a Option<Function>,
        name: &'static str,
    ) -> io::Result<&'a Function> {
        func.as_ref().ok_or_else(|| {
            io::Error::new(
                ErrorKind::Unsupported,
                format!("fsProvider.{name} is not implemented"),
            )
        })
    }
}

async fn decode_pinned_response<T: serde::de::DeserializeOwned>(
    response: JsValue,
    operation: &'static str,
) -> io::Result<T> {
    serde_wasm_bindgen::from_value(resolve_maybe_promise(response, operation).await?)
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error.to_string()))
}

async fn resolve_maybe_promise(value: JsValue, op: &'static str) -> io::Result<JsValue> {
    if value.is_instance_of::<Promise>() {
        let promise: Promise = value.unchecked_into();
        JsFuture::from(promise)
            .await
            .map_err(|err| map_js_error(op, err))
    } else {
        Ok(value)
    }
}

fn get_fn(obj: &JsValue, name: &str) -> Result<Option<Function>, JsValue> {
    let value = Reflect::get(obj, &JsValue::from_str(name))?;
    if value.is_undefined() || value.is_null() {
        Ok(None)
    } else if value.is_function() {
        Ok(Some(value.unchecked_into()))
    } else {
        Err(js_error(&format!(
            "fsProvider.{name} must be a function if provided",
        )))
    }
}
