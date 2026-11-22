//! This port uses the already-selected JavaScript filesystem. Byte callbacks
//! exchange one acknowledged part at a time; they never receive a Rust handle.

use super::{convert::js_error, provider::JsFsProvider};
use crate::{
    workspace::{streaming::*, WorkspacePublicationId, WorkspacePublicationOutcome},
    workspace_access::SealedWorkspaceCommitKey,
    FileHandle,
};
use async_trait::async_trait;
use js_sys::{Array, Function, Promise, Reflect, Uint8Array};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use std::{
    future::{poll_fn, Future},
    io::{self, ErrorKind},
    task::Poll,
};
use wasm_bindgen::{JsCast, JsValue};
use wasm_bindgen_futures::JsFuture;
use web_sys::{AbortController, AbortSignal};

#[derive(Clone)]
pub(super) struct JsWorkspaceTransfer {
    pub(super) reserved_roots: Vec<String>,
    owner: JsValue,
    manifest: Function,
    open_download: Function,
    open_upload: Function,
    start: Function,
    append: Function,
    finish: Function,
    lookup: Function,
    publication_attempt: Option<Function>,
    draft_authority: Option<JsDraftAuthority>,
    seals: Option<JsWorkspaceSeals>,
    pub(super) transaction_scratch: Option<super::JsWorkspaceScratch>,
}

#[derive(Clone)]
struct JsDraftAuthority {
    owner: JsValue,
    retired: AbortSignal,
    resolve: Function,
}

#[derive(Clone)]
struct JsWorkspaceSeals {
    owner: JsValue,
    retired: AbortSignal,
    resolve: Function,
    retain: Function,
    confirm: Function,
}

impl JsWorkspaceSeals {
    fn optional(transfer: &JsValue) -> Result<Option<Self>, JsValue> {
        let owner = Reflect::get(transfer, &"workspaceSeals".into())?;
        if owner.is_undefined() {
            return Ok(None);
        }
        if !owner.is_object() {
            return Err(js_error(
                "workspaceTransfer.workspaceSeals must be an object",
            ));
        }
        let retired = Reflect::get(&owner, &"retired".into())?
            .dyn_into::<AbortSignal>()
            .map_err(|_| js_error("workspace seals require a provider retirement signal"))?;
        Ok(Some(Self {
            resolve: method(&owner, "resolveAuthority")?,
            retain: method(&owner, "retain")?,
            confirm: method(&owner, "confirm")?,
            owner,
            retired,
        }))
    }

    async fn call<T>(
        &self,
        function: &Function,
        key: Option<&SealedWorkspaceCommitKey>,
        checkpoint: WorkspaceTransferCheckpoint<'_>,
        parse: impl FnOnce(JsValue) -> io::Result<T>,
    ) -> io::Result<T> {
        let mut check = || {
            checkpoint()?;
            if self.retired.aborted() {
                return Err(io::Error::new(
                    ErrorKind::PermissionDenied,
                    "workspace seal authority was retired",
                ));
            }
            Ok(())
        };
        check()?;
        let call = TransferCall::new()?;
        let signal: JsValue = call.signal().into();
        let value = if let Some(key) = key {
            invoke(&self.owner, function, &[encode(key)?, signal], &mut check).await?
        } else {
            invoke(&self.owner, function, &[signal], &mut check).await?
        };
        let result = parse(value)?;
        check()?;
        call.complete();
        Ok(result)
    }
}

impl JsWorkspaceTransfer {
    pub(super) fn optional(fs: &JsValue) -> Result<Option<Self>, JsValue> {
        let owner = Reflect::get(fs, &"workspaceTransfer".into())?;
        if owner.is_undefined() || owner.is_null() {
            return Ok(None);
        }
        if !owner.is_object() {
            return Err(js_error("fsProvider.workspaceTransfer must be an object"));
        }
        let reserved = Reflect::get(&owner, &"reservedWorkspaceRoots".into())?;
        let mut reserved_roots = Vec::new();
        if !reserved.is_undefined() {
            let roots: Array = reserved.dyn_into().map_err(|_| {
                js_error("workspaceTransfer.reservedWorkspaceRoots must be an array")
            })?;
            if roots.length() as usize > MAX_WORKSPACE_SCOPE_EXCLUSIONS {
                return Err(js_error("too many reserved workspace roots"));
            }
            for value in roots.iter() {
                let root = value.as_string().ok_or_else(|| {
                    js_error("workspaceTransfer.reservedWorkspaceRoots must contain strings")
                })?;
                validate_scope(&WorkspaceTransferScope {
                    root: root.clone(),
                    excluded_subtrees: Vec::new(),
                })
                .map_err(|error| js_error(&error.to_string()))?;
                reserved_roots.push(root);
            }
            reserved_roots.sort_unstable();
            reserved_roots.dedup();
        }
        let draft = Reflect::get(&owner, &"draftAuthority".into())?;
        let draft_authority = if draft.is_undefined() {
            None
        } else {
            let retired = Reflect::get(&draft, &"retired".into())?
                .dyn_into::<AbortSignal>()
                .map_err(|_| {
                    js_error("workspace draft authority requires a provider retirement signal")
                })?;
            Some(JsDraftAuthority {
                resolve: method(&draft, "resolve")?,
                owner: draft,
                retired,
            })
        };
        let disposition = Reflect::get(&owner, &"publicationAttempt".into())?;
        let publication_attempt =
            if disposition.is_undefined() {
                None
            } else {
                Some(disposition.dyn_into().map_err(|_| {
                    js_error("workspaceTransfer.publicationAttempt must be a function")
                })?)
            };
        Ok(Some(Self {
            transaction_scratch: super::JsWorkspaceScratch::optional(&owner)?,
            seals: JsWorkspaceSeals::optional(&owner)?,
            reserved_roots,
            manifest: method(&owner, "manifest")?,
            open_download: method(&owner, "openDownload")?,
            open_upload: method(&owner, "openUpload")?,
            start: method(&owner, "startPublication")?,
            append: method(&owner, "appendPublication")?,
            finish: method(&owner, "finishPublication")?,
            lookup: method(&owner, "lookupPublication")?,
            publication_attempt,
            draft_authority,
            owner,
        }))
    }

    async fn control<I: Serialize, O: DeserializeOwned>(
        &self,
        function: &Function,
        request: &I,
        checkpoint: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<O> {
        let call = TransferCall::new()?;
        let value = invoke(
            &self.owner,
            function,
            &[encode(request)?, call.signal().into()],
            checkpoint,
        )
        .await?;
        // Keep the original host operation live through response decoding.
        let result = decode(value)?;
        checkpoint()?;
        call.complete();
        Ok(result)
    }
}

impl JsFsProvider {
    pub fn workspace_seal_retirement(&self) -> Option<AbortSignal> {
        self.streaming_host()
            .ok()?
            .seals
            .as_ref()
            .map(|port| port.retired.clone())
    }

    pub fn workspace_draft_retirement(&self) -> Option<AbortSignal> {
        self.streaming_host()
            .ok()?
            .draft_authority
            .as_ref()
            .map(|port| port.retired.clone())
    }

    /// Ask this selected host to fetch the Server's authority. No runtime
    /// invocation can supply an identity or make an absent port authoritative.
    pub async fn resolve_workspace_draft_authority(
        &self,
        checkpoint: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<WorkspaceDraftAuthority> {
        let port = self
            .streaming_host()?
            .draft_authority
            .as_ref()
            .ok_or_else(|| {
                io::Error::new(
                    ErrorKind::Unsupported,
                    "workspace draft authority is unavailable",
                )
            })?;
        let mut check = || {
            checkpoint()?;
            if port.retired.aborted() {
                return Err(io::Error::new(
                    ErrorKind::PermissionDenied,
                    "workspace draft authority was retired",
                ));
            }
            Ok(())
        };
        let call = TransferCall::new()?;
        let value = invoke(
            &port.owner,
            &port.resolve,
            &[call.signal().into()],
            &mut check,
        )
        .await?;
        let authority = parse_authority(value, "workspace draft authority is invalid")?;
        check()?;
        call.complete();
        Ok(authority)
    }
}

#[async_trait(?Send)]
impl WorkspaceTransfer for JsFsProvider {
    async fn prepare_workspace_seal(
        &self,
        checkpoint: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<WorkspaceDraftAuthority> {
        let port = self
            .streaming_host()?
            .seals
            .as_ref()
            .ok_or_else(seals_unavailable)?;
        port.call(&port.resolve, None, checkpoint, |value| {
            parse_authority(value, "workspace seal authority is invalid")
        })
        .await
    }

    async fn retain_workspace_seal(
        &self,
        key: &SealedWorkspaceCommitKey,
        checkpoint: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<()> {
        let port = self
            .streaming_host()?
            .seals
            .as_ref()
            .ok_or_else(seals_unavailable)?;
        port.call(&port.retain, Some(key), checkpoint, |value| {
            if value.is_undefined() {
                Ok(())
            } else {
                Err(invalid("invalid workspace seal acknowledgement"))
            }
        })
        .await
    }

    async fn confirm_workspace_seal(
        &self,
        key: &SealedWorkspaceCommitKey,
        checkpoint: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<bool> {
        let port = self
            .streaming_host()?
            .seals
            .as_ref()
            .ok_or_else(seals_unavailable)?;
        port.call(&port.confirm, Some(key), checkpoint, |value| {
            value
                .as_bool()
                .ok_or_else(|| invalid("invalid workspace seal confirmation"))
        })
        .await
    }

    async fn publication_attempt(
        &self,
        action: WorkspacePublicationAttemptAction,
        request: &WorkspacePublicationAttempt,
        checkpoint: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<WorkspacePublicationAttemptStatus> {
        request.validate().map_err(input_error)?;
        let host = self.streaming_host()?;
        let (Some(port), Some(operation)) = (&host.draft_authority, &host.publication_attempt)
        else {
            return Err(io::Error::new(
                ErrorKind::Unsupported,
                "workspace draft attempt authority is unavailable",
            ));
        };
        let mut check = || {
            checkpoint()?;
            if port.retired.aborted() {
                return Err(io::Error::new(
                    ErrorKind::PermissionDenied,
                    "workspace draft authority was retired",
                ));
            }
            Ok(())
        };
        let call = TransferCall::new()?;
        let value = invoke(
            &host.owner,
            operation,
            &[encode(&action)?, encode(request)?, call.signal().into()],
            &mut check,
        )
        .await?;
        let result = decode(value)?;
        check()?;
        call.complete();
        Ok(result)
    }

    async fn manifest(
        &self,
        request: &WorkspaceManifestRequest,
        checkpoint: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<WorkspaceManifestOutcome> {
        request.validate().map_err(input_error)?;
        let host = self.streaming_host()?;
        let outcome = host.control(&host.manifest, request, checkpoint).await?;
        match &outcome {
            WorkspaceManifestOutcome::Page { page }
                if page.entries.len() > MAX_WORKSPACE_PAGE_ENTRIES
                    || request
                        .cursor
                        .as_ref()
                        .is_some_and(|cursor| cursor.revision != page.revision) =>
            {
                Err(invalid("workspace manifest returned an invalid page"))
            }
            WorkspaceManifestOutcome::MissingRoot { .. }
                if request.cursor.is_some() || request.selection.root == "/" =>
            {
                Err(invalid(
                    "workspace manifest returned an invalid missing root",
                ))
            }
            _ => Ok(outcome),
        }
    }

    async fn read_file(
        &self,
        request: &WorkspaceContentReadRequest,
        expected: WorkspaceContentIdentity,
        destination: &mut dyn FileHandle,
        checkpoint: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<()> {
        request.validate().map_err(input_error)?;
        expected.validate().map_err(input_error)?;
        let host = self.streaming_host()?;
        let call = TransferCall::new()?;
        let file = invoke(
            &host.owner,
            &host.open_download,
            &[encode(request)?, encode(&expected)?, call.signal().into()],
            checkpoint,
        )
        .await?;
        let next = handle_method(&file, "next")?;
        let mut verifier = WorkspaceContentVerifier::new(expected);
        loop {
            let part = invoke(
                &file,
                &next,
                &[JsValue::from(MAX_WORKSPACE_HOST_PART_BYTES as u32)],
                checkpoint,
            )
            .await?;
            if part.is_null() {
                break;
            }
            let bytes: Uint8Array = part
                .dyn_into()
                .map_err(|_| invalid("workspace download must return a byte part or null"))?;
            if bytes.length() == 0 || bytes.length() as usize > MAX_WORKSPACE_HOST_PART_BYTES {
                return Err(invalid(
                    "workspace download returned an invalid part length",
                ));
            }
            let owned = bytes.to_vec();
            verifier.update(&owned).map_err(response_error)?;
            let mut remaining = owned.as_slice();
            while !remaining.is_empty() {
                let written = fenced(destination.write_async(remaining), checkpoint).await?;
                if written == 0 || written > remaining.len() {
                    return Err(io::Error::new(
                        ErrorKind::WriteZero,
                        "workspace staging write stalled",
                    ));
                }
                remaining = &remaining[written..];
            }
        }
        verifier.verify().map_err(response_error)?;
        fenced(destination.flush_async(), checkpoint).await?;
        call.complete();
        Ok(())
    }

    async fn stage_file(
        &self,
        expected: WorkspaceContentIdentity,
        source: &mut dyn FileHandle,
        checkpoint: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<StagedWorkspaceContent> {
        expected.validate().map_err(input_error)?;
        let host = self.streaming_host()?;
        let mut verifier = Some(WorkspaceContentVerifier::new(expected));
        if expected.size == 0 {
            require_eof(source, checkpoint).await?;
            verifier.take().unwrap().verify().map_err(response_error)?;
        }
        let call = TransferCall::new()?;
        let file = invoke(
            &host.owner,
            &host.open_upload,
            &[encode(&expected)?, call.signal().into()],
            checkpoint,
        )
        .await?;
        let demand = handle_method(&file, "demand")?;
        let write = handle_method(&file, "write")?;
        let finish = handle_method(&file, "finish")?;
        let mut buffer = vec![0; expected.size.min(MAX_WORKSPACE_HOST_PART_BYTES as u64) as usize];
        let mut offset = 0;
        while offset < expected.size {
            let part: UploadDemand = decode(invoke(&file, &demand, &[], checkpoint).await?)?;
            let length = part.length as usize;
            if part.offset != offset
                || length == 0
                || length > buffer.len()
                || u64::from(part.length) > expected.size - offset
            {
                return Err(invalid("workspace upload requested an invalid part"));
            }
            fill(source, &mut buffer[..length], checkpoint).await?;
            let chunk = &buffer[..length];
            let verify = verifier.as_mut().expect("nonterminal upload");
            verify.update(chunk).map_err(response_error)?;
            let next_offset = offset + u64::from(part.length);
            if next_offset == expected.size {
                require_eof(source, checkpoint).await?;
                // The JavaScript host can complete its store request once it
                // sees all bytes. Never hand it the last part before verifying.
                verifier.take().unwrap().verify().map_err(response_error)?;
            }
            let ack = invoke(
                &file,
                &write,
                &[
                    JsValue::from_f64(offset as f64),
                    Uint8Array::from(chunk).into(),
                ],
                checkpoint,
            )
            .await?;
            if !ack.is_undefined() {
                return Err(invalid(
                    "workspace upload returned an invalid part acknowledgement",
                ));
            }
            offset = next_offset;
        }
        let receipt: StagedWorkspaceContent =
            decode(invoke(&file, &finish, &[], checkpoint).await?)?;
        receipt.validate().map_err(response_error)?;
        if receipt.content != expected {
            return Err(invalid(
                "workspace upload receipt changed the content identity",
            ));
        }
        checkpoint()?;
        call.complete();
        Ok(receipt)
    }

    async fn start_publication(
        &self,
        request: &WorkspacePublicationStart,
        checkpoint: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<WorkspacePublicationAppendAck> {
        request.selection.validate().map_err(input_error)?;
        let host = self.streaming_host()?;
        host.control(&host.start, request, checkpoint).await
    }

    async fn append_publication(
        &self,
        request: &WorkspacePublicationAppend,
        checkpoint: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<WorkspacePublicationAppendAck> {
        let expected = request.validate().map_err(input_error)?;
        let host = self.streaming_host()?;
        let ack = host.control(&host.append, request, checkpoint).await?;
        if ack != expected {
            return Err(invalid("workspace append acknowledged a different offset"));
        }
        Ok(ack)
    }

    async fn finish_publication(
        &self,
        request: &WorkspacePublicationFinish,
        checkpoint: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<WorkspacePublicationOutcome> {
        let host = self.streaming_host()?;
        let outcome = host.control(&host.finish, request, checkpoint).await?;
        match_receipt(request.id, &outcome)?;
        Ok(outcome)
    }

    async fn lookup_publication(
        &self,
        request: &WorkspacePublicationFinish,
        checkpoint: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<Option<WorkspacePublicationOutcome>> {
        let host = self.streaming_host()?;
        let outcome = host.control(&host.lookup, request, checkpoint).await?;
        if let Some(outcome) = &outcome {
            match_receipt(request.id, outcome)?;
        }
        Ok(outcome)
    }
}

impl JsFsProvider {
    fn streaming_host(&self) -> io::Result<&JsWorkspaceTransfer> {
        self.funcs.workspace_transfer.as_ref().ok_or_else(|| {
            io::Error::new(
                ErrorKind::Unsupported,
                "JavaScript filesystem has no workspace transfer authority",
            )
        })
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct UploadDemand {
    offset: u64,
    length: u32,
}

fn method(object: &JsValue, name: &str) -> Result<Function, JsValue> {
    Reflect::get(object, &JsValue::from_str(name))?
        .dyn_into()
        .map_err(|_| js_error(&format!("workspaceTransfer.{name} must be a function")))
}

fn handle_method(object: &JsValue, name: &str) -> io::Result<Function> {
    method(object, name).map_err(|_| invalid("workspace transfer returned an invalid file handle"))
}

pub(super) struct TransferCall(Option<AbortController>);

impl TransferCall {
    pub(super) fn new() -> io::Result<Self> {
        AbortController::new()
            .map(|value| Self(Some(value)))
            .map_err(host_error)
    }

    pub(super) fn signal(&self) -> AbortSignal {
        self.0.as_ref().expect("active workspace call").signal()
    }

    fn complete(mut self) {
        self.0.take();
    }
}

impl Drop for TransferCall {
    fn drop(&mut self) {
        if let Some(controller) = &self.0 {
            controller.abort();
        }
    }
}

pub(super) async fn invoke(
    owner: &JsValue,
    function: &Function,
    args: &[JsValue],
    checkpoint: WorkspaceTransferCheckpoint<'_>,
) -> io::Result<JsValue> {
    checkpoint()?;
    let args = args.iter().collect::<Array>();
    let pending = function.apply(owner, &args).map_err(host_error)?;
    fenced(
        async {
            JsFuture::from(Promise::resolve(&pending))
                .await
                .map_err(host_error)
        },
        checkpoint,
    )
    .await
}

async fn fenced<T>(
    future: impl Future<Output = io::Result<T>>,
    checkpoint: WorkspaceTransferCheckpoint<'_>,
) -> io::Result<T> {
    let mut future = std::pin::pin!(future);
    poll_fn(|cx| {
        if let Err(error) = checkpoint() {
            return Poll::Ready(Err(error));
        }
        match future.as_mut().poll(cx) {
            Poll::Pending => Poll::Pending,
            Poll::Ready(value) => Poll::Ready(checkpoint().and(value)),
        }
    })
    .await
}

async fn require_eof(
    source: &mut dyn FileHandle,
    checkpoint: WorkspaceTransferCheckpoint<'_>,
) -> io::Result<()> {
    if fenced(source.read_async(&mut [0]), checkpoint).await? != 0 {
        return Err(invalid("staged workspace input exceeds its stated size"));
    }
    Ok(())
}

async fn fill(
    source: &mut dyn FileHandle,
    mut bytes: &mut [u8],
    checkpoint: WorkspaceTransferCheckpoint<'_>,
) -> io::Result<()> {
    while !bytes.is_empty() {
        let read = fenced(source.read_async(bytes), checkpoint).await?;
        if read == 0 || read > bytes.len() {
            return Err(invalid(
                "staged workspace input ended before its stated size",
            ));
        }
        bytes = &mut bytes[read..];
    }
    Ok(())
}

fn match_receipt(
    id: WorkspacePublicationId,
    outcome: &WorkspacePublicationOutcome,
) -> io::Result<()> {
    match outcome {
        WorkspacePublicationOutcome::Published { receipt }
        | WorkspacePublicationOutcome::CommittedPendingRecovery { receipt }
        | WorkspacePublicationOutcome::DurabilityIndeterminate { receipt }
            if receipt.id != id =>
        {
            Err(invalid(
                "workspace receipt did not match the original publication",
            ))
        }
        _ => Ok(()),
    }
}

fn encode(input: &impl Serialize) -> io::Result<JsValue> {
    input
        .serialize(&serde_wasm_bindgen::Serializer::new().serialize_missing_as_null(true))
        .map_err(input_error)
}

fn decode<T: DeserializeOwned>(value: JsValue) -> io::Result<T> {
    serde_wasm_bindgen::from_value(value).map_err(response_error)
}

fn parse_authority(value: JsValue, message: &'static str) -> io::Result<WorkspaceDraftAuthority> {
    let authority: WorkspaceDraftAuthority = decode(value)?;
    let project = authority.project_id.strip_prefix("proj_");
    if authority.identity == [0; 32]
        || !project.is_some_and(|project| {
            project.len() == 32
                && project
                    .bytes()
                    .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
        })
    {
        return Err(invalid(message));
    }
    Ok(authority)
}

fn input_error(error: impl std::fmt::Display) -> io::Error {
    io::Error::new(ErrorKind::InvalidInput, error.to_string())
}

fn response_error(error: impl std::fmt::Display) -> io::Error {
    io::Error::new(ErrorKind::InvalidData, error.to_string())
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(ErrorKind::InvalidData, message)
}

fn host_error(error: JsValue) -> io::Error {
    let code = Reflect::get(&error, &"code".into())
        .ok()
        .and_then(|value| value.as_string());
    let kind = match code.as_deref() {
        Some("ProviderMismatch" | "PermissionDenied") => ErrorKind::PermissionDenied,
        Some("NotFound") => ErrorKind::NotFound,
        Some("Timeout") => ErrorKind::TimedOut,
        Some("Cancelled") => ErrorKind::Interrupted,
        Some("Unavailable") => ErrorKind::Unsupported,
        Some("InvalidInput") => ErrorKind::InvalidInput,
        _ => ErrorKind::Other,
    };
    io::Error::new(kind, "selected JavaScript workspace transfer failed")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{workspace_access::WorkspaceTransaction, FsProvider, MemoryFsProvider, OpenFlags};
    use sha2::{Digest, Sha256};
    use std::{
        cell::{Cell, RefCell},
        io::SeekFrom,
        path::Path,
        sync::Arc,
    };
    use wasm_bindgen_test::wasm_bindgen_test;

    fn provider(workspace: &JsValue) -> JsFsProvider {
        let bindings = js_sys::Object::new();
        let forbidden = Function::new_no_args("throw new Error('inline route must not run')");
        Reflect::set(&bindings, &"captureWorkspace".into(), &forbidden).unwrap();
        Reflect::set(&bindings, &"publishWorkspace".into(), &forbidden).unwrap();
        Reflect::set(&bindings, &"lookupWorkspacePublication".into(), &forbidden).unwrap();
        Reflect::set(&bindings, &"workspaceTransfer".into(), workspace).unwrap();
        JsFsProvider::new(bindings.as_ref()).unwrap()
    }

    #[wasm_bindgen_test]
    async fn exchange_bounded_parts_on_original_host_and_retire_a_cancelled_wait() {
        let inline_only = provider(&JsValue::UNDEFINED);
        assert!(inline_only.workspace_transfer().is_none());
        assert!(inline_only.workspace_draft_retirement().is_none());
        assert!(inline_only.workspace_seal_retirement().is_none());
        assert!(!inline_only.supports_workspace_transactions());
        let host = Function::new_no_args(r#"
            return {
                reservedWorkspaceRoots: ['/__runmat/packages'],
                manifest(req, signal) {
                    this.manifestSignal = signal;
                    this.selection = req.selection;
                    if (req.selection.root === '/') {
                        return Promise.resolve({type: 'page',
                            page: {revision: Array(32).fill(0), entries: [], next: null}});
                    }
                    return Promise.resolve({type: 'missing_root', revision: Array(32).fill(0)});
                },
                openDownload(req, expected, signal) {
                    if (req.path !== 'a.txt' || expected.size !== 4 || signal.aborted) throw new Error('scope');
                    let part = 0;
                    return { next(max) {
                        if (max !== 262144 || signal.aborted) throw new Error('part');
                        return Promise.resolve([new Uint8Array([1, 2]), new Uint8Array([3, 4]), null][part++]);
                    }};
                },
                openUpload(expected, signal) {
                    let offset = 0;
                    const owner = this;
                    this.uploaded = 0;
                    this.uploadSignal = signal;
                    return {
                        demand() { return { offset, length: 2 }; },
                        write(at, bytes) {
                            if (at !== offset || bytes.length !== 2 || signal.aborted) throw new Error('part');
                            offset += bytes.length;
                            owner.uploaded = offset;
                        },
                        finish() {
                            if (offset !== 4) throw new Error('size');
                            return { stage_id: 'verified', content: expected };
                        }
                    };
                },
                startPublication() { return { next: 0 }; },
                appendPublication() { throw new Error('not requested'); },
                finishPublication() { throw new Error('not requested'); },
                lookupPublication() { return null; }
            };
        "#).call0(&JsValue::UNDEFINED).unwrap();
        let fs = provider(&host);
        assert!(fs.supports_workspace_transactions());
        let namespaced = |root: &str| WorkspaceTransferScope {
            root: root.into(),
            excluded_subtrees: vec!["private".into()],
        };
        for path in ["/__runmat/packages/main.m", "/__runmat"] {
            let project = crate::workspace_access::WorkspaceTransaction::capture(
                std::sync::Arc::new(provider(&host)),
                "/".into(),
                true,
                256 * 1024,
                &mut || Ok(()),
            )
            .await
            .unwrap();
            let observed: WorkspaceTransferScope =
                decode(Reflect::get(&host, &"selection".into()).unwrap()).unwrap();
            assert_eq!(observed.root, "/");
            assert_eq!(observed.excluded_subtrees, ["__runmat/packages"]);
            let path = Path::new(path);
            let view = project.view();
            view.create_dir_all(path.parent().unwrap()).await.unwrap();
            view.write(path, b"blocked").await.unwrap();
            let error = project.commit(&mut || Ok(())).await.unwrap_err();
            assert_eq!(error.kind(), ErrorKind::PermissionDenied);
        }
        assert!(Reflect::get(&host, &"uploaded".into())
            .unwrap()
            .is_undefined());
        let bound = fs
            .open_workspace_transfer(namespaced("/__runmat"), false)
            .unwrap()
            .unwrap();
        assert_eq!(bound.wire.excluded_subtrees, ["private", "packages"]);
        let sibling = fs
            .open_workspace_transfer(namespaced("/__runmat/packages-backup"), true)
            .unwrap()
            .unwrap();
        assert_eq!(sibling.wire.excluded_subtrees, ["private"]);
        assert!(matches!(
            fs.open_workspace_transfer(namespaced("/__runmat/packages/a"), false),
            Err(error) if error.kind() == ErrorKind::PermissionDenied
        ));
        let selection = WorkspaceTransferScope {
            root: "/sub".into(),
            excluded_subtrees: vec![],
        };
        assert!(fs.workspace_transfer().is_none());
        let selected = fs
            .open_workspace_transfer(selection.clone(), true)
            .unwrap()
            .unwrap();
        let transfer = selected.transfer;
        let identity = WorkspaceContentIdentity {
            size: 4,
            sha256: WorkspaceContentDigest(Sha256::digest([1, 2, 3, 4]).into()),
        };
        let memory = MemoryFsProvider::default();
        let flags = OpenFlags {
            create: true,
            write: true,
            read: true,
            ..Default::default()
        };
        let mut file = memory.open(Path::new("/copy"), &flags).unwrap();
        transfer
            .read_file(
                &WorkspaceContentReadRequest {
                    selection: selection.clone(),
                    revision: crate::workspace::WorkspaceRevision([0; 32]),
                    path: "a.txt".into(),
                    version: "selected".into(),
                },
                identity,
                file.as_mut(),
                &mut || Ok(()),
            )
            .await
            .unwrap();
        file.seek(SeekFrom::Start(0)).unwrap();
        assert_eq!(
            transfer
                .stage_file(identity, file.as_mut(), &mut || Ok(()))
                .await
                .unwrap()
                .stage_id,
            "verified"
        );
        file.seek(SeekFrom::Start(0)).unwrap();
        let wrong = WorkspaceContentIdentity {
            sha256: WorkspaceContentDigest([0; 32]),
            ..identity
        };
        assert_eq!(
            transfer
                .stage_file(wrong, file.as_mut(), &mut || Ok(()))
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidData
        );
        let uploaded = Reflect::get(&host, &"uploaded".into()).unwrap();
        assert_eq!(uploaded.as_f64(), Some(2.0));
        let signal: AbortSignal = Reflect::get(&host, &"uploadSignal".into())
            .unwrap()
            .dyn_into()
            .unwrap();
        assert!(signal.aborted());

        let revoked = Cell::new(false);
        let mut checkpoint = || {
            if revoked.get() {
                Err(io::Error::new(
                    ErrorKind::Interrupted,
                    "original call revoked",
                ))
            } else {
                Ok(())
            }
        };
        let request = WorkspaceManifestRequest {
            selection,
            cursor: None,
        };
        let mut awaiting = transfer.manifest(&request, &mut checkpoint);
        assert!(futures::poll!(&mut awaiting).is_pending());
        revoked.set(true);
        assert_eq!(awaiting.await.unwrap_err().kind(), ErrorKind::Interrupted);
        let signal: AbortSignal = Reflect::get(&host, &"manifestSignal".into())
            .unwrap()
            .dyn_into()
            .unwrap();
        assert!(signal.aborted());
    }

    #[wasm_bindgen_test]
    async fn selected_draft_port_reauthorizes_and_refuses_retired_calls() {
        let host = Function::new_no_args(
            r#"
            const controller = new AbortController();
            return {
                revoke() { controller.abort(); },
                draftAuthority: {
                    retired: controller.signal,
                    generation: 0,
                    resolve(signal) {
                        if (signal.aborted) throw new Error('cancelled');
                        return Promise.resolve({project_id: 'proj_' + 'a'.repeat(32),
                            identity: Array(32).fill(++this.generation)});
                    }
                },
                manifest() {}, openDownload() {}, openUpload() {}, startPublication() {},
                appendPublication() {}, finishPublication() {}, lookupPublication() {}
            };
        "#,
        )
        .call0(&JsValue::UNDEFINED)
        .unwrap();
        let fs = provider(&host);
        assert!(!fs.workspace_draft_retirement().unwrap().aborted());
        let first = fs
            .resolve_workspace_draft_authority(&mut || Ok(()))
            .await
            .unwrap();
        let next = fs
            .resolve_workspace_draft_authority(&mut || Ok(()))
            .await
            .unwrap();
        assert_eq!(first.identity, [1; 32]);
        assert_eq!(next.identity, [2; 32]);
        method(&host, "revoke").unwrap().call0(&host).unwrap();
        assert!(fs.workspace_draft_retirement().unwrap().aborted());
        let error = fs
            .resolve_workspace_draft_authority(&mut || Ok(()))
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::PermissionDenied);
    }

    #[wasm_bindgen_test]
    async fn selected_seal_retains_original_mapped_key_before_finish_and_fences_recovery() {
        let host = Function::new_no_args(
            r#"
            const retired = new AbortController();
            const host = {
                reservedWorkspaceRoots: ['/__runmat/packages'],
                events: [], identity: 3, refuseSeal: true,
                retire() { retired.abort(); },
                manifest() {
                    this.events.push('manifest');
                    return {type: 'page', page: {revision: Array(32).fill(1), entries: [], next: null}};
                },
                openDownload() { throw new Error('unexpected download'); },
                openUpload(expected) {
                    this.events.push('upload');
                    return {
                        demand() { throw new Error('unexpected demand'); },
                        write() { throw new Error('unexpected write'); },
                        finish() { return {stage_id: 'selected-upload', content: expected}; }
                    };
                },
                startPublication() {
                    this.events.push('start');
                    return {next: 0};
                },
                appendPublication(request) {
                    this.events.push('append');
                    return {next: request.start + request.edits.length};
                },
                finishPublication(request) {
                    if (!this.recorded || !this.key || JSON.stringify(request) !== JSON.stringify(this.key.finish))
                        throw new Error('finish must use the exact retained and recorded key');
                    this.events.push('finish');
                    this.outcome = {type: 'published', receipt: {id: request.id, revision: Array(32).fill(2)}};
                    throw Object.assign(new Error('lost finish reply'), {code: 'Timeout'});
                },
                lookupPublication(request) {
                    if (!this.outcome || JSON.stringify(request) !== JSON.stringify(this.key.finish))
                        throw new Error('lookup must use the exact original finish');
                    this.events.push('lookup');
                    if (this.rotateOnLookup) this.identity = 4;
                    return this.hideReceipt ? null : this.outcome;
                },
                workspaceSeals: {
                    retired: retired.signal,
                    resolveAuthority(signal) {
                        if (signal.aborted) throw new Error('cancelled');
                        host.events.push('attest');
                        return {project_id: 'proj_' + 'a'.repeat(32), identity: Array(32).fill(host.identity)};
                    },
                    retain(key, signal) {
                        if (signal.aborted) throw new Error('cancelled');
                        host.events.push('retain');
                        if (host.refuseSeal) throw Object.assign(new Error('refused'), {code: 'PermissionDenied'});
                        host.key = key;
                    },
                    confirm(key, signal) {
                        if (signal.aborted) throw new Error('cancelled');
                        host.events.push('confirm');
                        if (JSON.stringify(key) !== JSON.stringify(host.key)) throw new Error('changed key');
                        return true;
                    }
                }
            };
            return host;
        "#,
        )
        .call0(&JsValue::UNDEFINED)
        .unwrap();
        let selected: Arc<dyn FsProvider> = Arc::new(provider(&host));
        let recorded = RefCell::new(None);
        // A rejected seal leaves the caller's record unset. A writer change
        // after recording the key leaves the key intact and still prevents Finish.
        for (refuse, switch_writer) in [(true, false), (false, true), (false, false)] {
            Reflect::set(&host, &"refuseSeal".into(), &JsValue::from_bool(refuse)).unwrap();
            let txn = WorkspaceTransaction::capture(
                Arc::clone(&selected),
                "/".into(),
                true,
                256 * 1024,
                &mut || Ok(()),
            )
            .await
            .unwrap();
            txn.view()
                .write(Path::new("/study.fea"), b"")
                .await
                .unwrap();
            let result = txn
                .commit_with_selected_seal(&mut || Ok(()), &mut || Ok(()), |key| {
                    *recorded.borrow_mut() = Some(key);
                    Reflect::set(&host, &"recorded".into(), &JsValue::TRUE).unwrap();
                    if switch_writer {
                        Reflect::set(&host, &"identity".into(), &4.into()).unwrap();
                    }
                    async { Ok(()) }
                })
                .await;
            let events: Vec<String> =
                decode(Reflect::get(&host, &"events".into()).unwrap()).unwrap();
            let before_finish = ["manifest", "attest", "upload", "start", "append", "retain"];
            if refuse {
                assert_eq!(result.unwrap_err().kind(), ErrorKind::PermissionDenied);
                assert!(recorded.borrow().is_none());
                assert_eq!(events, before_finish);
                Reflect::set(&host, &"events".into(), &Array::new()).unwrap();
            } else if switch_writer {
                assert_eq!(result.unwrap_err().kind(), ErrorKind::PermissionDenied);
                assert!(recorded.borrow().is_some());
                assert_eq!(&events[..6], &before_finish);
                assert_eq!(&events[6..], ["attest"]);
                *recorded.borrow_mut() = None;
                Reflect::set(&host, &"identity".into(), &3.into()).unwrap();
                Reflect::set(&host, &"recorded".into(), &JsValue::FALSE).unwrap();
                Reflect::set(&host, &"events".into(), &Array::new()).unwrap();
            } else {
                assert!(matches!(
                    result.unwrap(),
                    Some(WorkspacePublicationOutcome::Published { .. })
                ));
                assert_eq!(&events[..6], &before_finish);
                assert_eq!(&events[6..], ["attest", "finish", "attest", "lookup"]);
            }
        }

        let key = recorded.into_inner().unwrap();
        let retained: SealedWorkspaceCommitKey =
            decode(Reflect::get(&host, &"key".into()).unwrap()).unwrap();
        assert!(key == retained);
        assert!(key.logical_selection().excluded_subtrees.is_empty());
        assert_eq!(
            key.wire_selection().excluded_subtrees,
            ["__runmat/packages"]
        );
        let expected = key.finish_request();
        Reflect::set(
            &host,
            &"reservedWorkspaceRoots".into(),
            &Array::of1(&"/private".into()),
        )
        .unwrap();
        let remapped: Arc<dyn FsProvider> = Arc::new(provider(&host));
        assert_eq!(
            key.confirm_with_selected_provider(&remapped, expected, &mut || Ok(()))
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::PermissionDenied,
        );
        assert!(key
            .confirm_with_selected_provider(&selected, expected, &mut || Ok(()))
            .await
            .unwrap());
        Reflect::set(&host, &"identity".into(), &4.into()).unwrap();
        assert_eq!(
            key.confirm_with_selected_provider(&selected, expected, &mut || Ok(()))
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::PermissionDenied,
        );
        method(&host, "retire").unwrap().call0(&host).unwrap();
        assert_eq!(
            key.confirm_with_selected_provider(&selected, expected, &mut || Ok(()))
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::PermissionDenied,
        );
        let events: Vec<String> = decode(Reflect::get(&host, &"events".into()).unwrap()).unwrap();
        assert_eq!(&events[10..], ["attest", "confirm", "attest"]);

        // Reconnect with a new provider and abort controller. Only the
        // retained wire key carries over; the old host is retired.
        let fresh = Function::new_with_args(
            "previous",
            r#"
                const events = [];
                const retired = new AbortController();
                const reconnected = {
                    ...previous,
                    events, identity: 3, reservedWorkspaceRoots: ['/__runmat/packages'],
                    workspaceSeals: {
                        retired: retired.signal,
                        resolveAuthority() {
                            events.push('attest');
                            return { project_id: 'proj_' + 'a'.repeat(32), identity: Array(32).fill(reconnected.identity) };
                        },
                        retain() { throw new Error('reconnect must not restage'); },
                        confirm() { throw new Error('seal retention is not a finish receipt'); }
                    }
                };
                return reconnected;
            "#,
        )
        .call1(&JsValue::UNDEFINED, &host)
        .unwrap();
        let reconnected: Arc<dyn FsProvider> = Arc::new(provider(&fresh));
        assert!(matches!(
            retained
                .lookup_with_selected_provider(&reconnected, expected, &mut || Ok(()))
                .await
                .unwrap(),
            Some(WorkspacePublicationOutcome::Published { .. })
        ));
        Reflect::set(&fresh, &"hideReceipt".into(), &JsValue::TRUE).unwrap();
        assert!(retained
            .lookup_with_selected_provider(&reconnected, expected, &mut || Ok(()))
            .await
            .unwrap()
            .is_none());
        Reflect::set(&fresh, &"hideReceipt".into(), &JsValue::FALSE).unwrap();
        Reflect::set(&fresh, &"rotateOnLookup".into(), &JsValue::TRUE).unwrap();
        assert_eq!(
            retained
                .lookup_with_selected_provider(&reconnected, expected, &mut || Ok(()))
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::PermissionDenied,
        );
        let events: Vec<String> = decode(Reflect::get(&fresh, &"events".into()).unwrap()).unwrap();
        assert_eq!(
            events,
            [
                "attest", "lookup", "attest", "attest", "lookup", "attest", "attest", "lookup",
                "attest"
            ]
        );

        let capture = || async {
            WorkspaceTransaction::capture_with_selected_seal(
                Arc::clone(&reconnected),
                "/".into(),
                256 * 1024,
                &mut || Ok(()),
            )
            .await
        };
        Reflect::set(&fresh, &"identity".into(), &3.into()).unwrap();
        let events = Reflect::get(&fresh, &"events".into()).unwrap();
        let events: Array = events.dyn_into().unwrap();
        events.set_length(0);
        let selected_write = capture().await.unwrap();
        assert_eq!(
            selected_write
                .commit(&mut || Ok(()))
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::PermissionDenied
        );
        let selected_write = capture().await.unwrap();
        selected_write
            .view()
            .write(Path::new("/study.fea"), b"")
            .await
            .unwrap();
        Reflect::set(&fresh, &"identity".into(), &4.into()).unwrap();
        let replaced = selected_write
            .commit_with_selected_seal(&mut || Ok(()), &mut || Ok(()), |_| async {
                panic!("a changed writer cannot record a sealed key")
            })
            .await
            .unwrap_err();
        assert_eq!(replaced.kind(), ErrorKind::PermissionDenied);
        let events: Vec<String> = decode(events.into()).unwrap();
        assert_eq!(
            events,
            ["attest", "manifest", "attest", "manifest", "attest"]
        );
    }
}
