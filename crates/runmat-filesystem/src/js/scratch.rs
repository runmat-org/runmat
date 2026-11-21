//! The selected worker provisions scratch; Rust never selects ambient storage.
use super::{
    convert::js_error,
    workspace_streaming::{invoke, TransferCall},
};
use crate::{
    workspace::streaming::WorkspaceTransferCheckpoint,
    workspace_access::{ScratchBacking, SelectedScratch},
    FsFilePayloadContract, FsResourceContract, FsResourceLease, FsResourceLeaseHandle,
    FsResourceRevision,
};
use js_sys::{Function, Reflect, Uint8Array};
use std::{io, io::ErrorKind, sync::Arc};
use wasm_bindgen::{JsCast, JsValue};
use web_sys::AbortSignal;

#[derive(Clone)]
pub(crate) struct JsWorkspaceScratch {
    owner: JsValue,
    retired: AbortSignal,
    open: Function,
}

impl JsWorkspaceScratch {
    pub(super) fn optional(transfer: &JsValue) -> Result<Option<Self>, JsValue> {
        let owner = Reflect::get(transfer, &"transactionScratch".into())?;
        if owner.is_undefined() {
            return Ok(None);
        }
        let retired = Reflect::get(&owner, &"retired".into())?
            .dyn_into::<AbortSignal>()
            .map_err(|_| js_error("workspace scratch requires its provider retirement signal"))?;
        Ok(Some(Self {
            open: method(&owner, "open")?,
            owner,
            retired,
        }))
    }

    pub(crate) async fn open(
        &self,
        checkpoint: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<SelectedScratch> {
        let operation = TransferCall::new()?;
        let signal = operation.signal();
        let mut check = || {
            checkpoint()?;
            if self.retired.aborted() {
                return Err(io::Error::new(
                    ErrorKind::PermissionDenied,
                    "selected Browser workspace scratch provider retired",
                ));
            }
            Ok(())
        };
        // Also abort the tentative object if setup or Rust admission fails.
        let file = invoke(
            &self.owner,
            &self.open,
            &[signal.clone().into()],
            &mut check,
        )
        .await?;
        let maximum =
            integer(Reflect::get(&file, &"maximumBytes".into()).map_err(|_| host_error())?)?;
        let parse = |name| method(&file, name).map_err(|_| host_error());
        let backing = JsScratchBacking {
            size: parse("size")?,
            read: parse("readAt")?,
            write: parse("writeAt")?,
            flush: parse("flush")?,
            close: parse("close")?,
            file,
            lease: Arc::new(JsScratchLease {
                retired: self.retired.clone(),
                operation: signal,
                revision: FsResourceRevision::for_provider(
                    "browser-workspace-scratch/v1",
                    uuid::Uuid::new_v4().as_bytes(),
                ),
            }),
            _operation: operation,
        };
        let selected = SelectedScratch::admit(Box::new(backing), maximum)?;
        check()?;
        Ok(selected)
    }
}

struct JsScratchLease {
    retired: AbortSignal,
    operation: AbortSignal,
    revision: FsResourceRevision,
}
struct JsScratchBacking {
    file: JsValue,
    size: Function,
    read: Function,
    write: Function,
    flush: Function,
    close: Function,
    lease: Arc<JsScratchLease>,
    _operation: TransferCall,
}

// The enclosing JS module rejects shared-memory Wasm. These values stay in
// the same Wasm instance and on the same JS agent as the filesystem callbacks.
unsafe impl Send for JsScratchBacking {}
unsafe impl Sync for JsScratchBacking {}
unsafe impl Send for JsScratchLease {}
unsafe impl Sync for JsScratchLease {}

impl FsResourceLease for JsScratchLease {
    fn contract(&self) -> FsResourceContract {
        FsResourceContract {
            revision: self.revision,
            opened_input_handle: Some(FsFilePayloadContract::CallerOwnedBuffer),
            opened_output_handle: Some(FsFilePayloadContract::CallerOwnedBuffer),
        }
    }
    fn is_valid(&self) -> bool {
        !self.retired.aborted() && !self.operation.aborted()
    }
}

impl ScratchBacking for JsScratchBacking {
    fn resource_lease(&self) -> Option<FsResourceLeaseHandle> {
        Some(FsResourceLeaseHandle::Owned(self.lease.clone()))
    }
    fn existing_extent(&self) -> io::Result<u64> {
        integer(self.size.call0(&self.file).map_err(|_| host_error())?)
    }
    fn read_at(&mut self, offset: u64, output: &mut [u8]) -> io::Result<usize> {
        let part = Uint8Array::new_with_length(output.len() as u32);
        let count = integer(
            self.read
                .call2(&self.file, &JsValue::from_f64(offset as f64), &part)
                .map_err(|_| host_error())?,
        )?;
        let count = usize::try_from(count).map_err(|_| host_error())?;
        if count > output.len() {
            return Err(host_error());
        }
        part.subarray(0, count as u32).copy_to(&mut output[..count]);
        Ok(count)
    }
    fn write_at(&mut self, offset: u64, input: &[u8]) -> io::Result<usize> {
        let part = Uint8Array::from(input);
        let count = integer(
            self.write
                .call2(&self.file, &JsValue::from_f64(offset as f64), &part)
                .map_err(|_| host_error())?,
        )?;
        usize::try_from(count).map_err(|_| host_error())
    }
    fn flush(&mut self) -> io::Result<()> {
        self.flush
            .call0(&self.file)
            .map(|_| ())
            .map_err(|_| host_error())
    }
    fn close(self: Box<Self>) -> io::Result<()> {
        self.close
            .call0(&self.file)
            .map(|_| ())
            .map_err(|_| host_error())
    }
}

fn integer(value: JsValue) -> io::Result<u64> {
    value
        .as_f64()
        .filter(|n| (0.0..=9_007_199_254_740_991.0).contains(n) && n.fract() == 0.0)
        .map(|n| n as u64)
        .ok_or_else(host_error)
}
fn method(owner: &JsValue, name: &str) -> Result<Function, JsValue> {
    Reflect::get(owner, &name.into())?
        .dyn_into::<Function>()
        .map_err(|_| {
            js_error("workspace scratch backing does not supply its required synchronous method")
        })
}
fn host_error() -> io::Error {
    io::Error::other("selected Browser transaction scratch request failed")
}
