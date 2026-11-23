//! Capture only the exact worker hook name from the authorized next tier.
//! The source string adopts its original buffer and retains the same charge.

use super::{denied, SelectedWorkerSharedRoots};
use crate::context::{
    host_allocation::HostControlAllocationOwner, selected_file_input::read_exact_extent,
    CapturedWorkerAttachments, RuntimeContext, WorkerTaskHook,
};
use runmat_execution::Digest;
use runmat_value::{exact_capacity_vec, ExactHostAllocationClaim};
use std::{io, rc::Rc};

// Independently bound the accepted source extent. This is not a compiler
// workspace claim and gives no authority to load imports or companions.
const MAX_SHARED_HOOK_BYTES: usize = 1024 * 1024;

pub struct SelectedSharedWorkerTaskHook<'a> {
    roots: &'a SelectedWorkerSharedRoots<'a>,
    kind: WorkerTaskHook,
    inventory: Rc<CapturedWorkerAttachments>,
    grant: Digest,
    index: usize,
    digest: Digest,
    text: String,
    _charge: Option<ExactHostAllocationClaim>,
    owner: Option<HostControlAllocationOwner>,
}

impl<'a> SelectedWorkerSharedRoots<'a> {
    /// Search shared roots only after the complete AttachedFiles tier
    /// certified a miss for this phase. The output is not a pathname.
    pub fn capture_task_hook(
        &'a self,
        kind: WorkerTaskHook,
    ) -> io::Result<Option<SelectedSharedWorkerTaskHook<'a>>> {
        self.check_selection()?;
        if self
            .runtime
            .resolve_certified_attached_task_hook(kind)
            .map_err(io::Error::other)?
            .is_some()
        {
            return Err(denied("the selected hook belongs to AttachedFiles"));
        }
        let inventory = self
            .runtime
            .worker_attachment_inventory()
            .ok_or_else(|| denied("shared hook lacks the original AttachedFiles inventory"))?;
        let owner = HostControlAllocationOwner::capture(self.runtime).map_err(io::Error::other)?;
        let Some(mut input) = self.open(kind.file_name())? else {
            return Ok(None);
        };
        let size = usize::try_from(input.opened_extent()?)
            .ok()
            .filter(|size| *size != 0 && *size <= MAX_SHARED_HOOK_BYTES)
            .ok_or_else(|| io::Error::from(io::ErrorKind::InvalidData))?;
        let grant = input.root_identity();
        let index = input.index;
        let charge = owner
            .as_ref()
            .map(|owner| owner.claim(size))
            .transpose()
            .map_err(io::Error::other)?;
        let mut bytes = exact_capacity_vec::<u8>(size).map_err(io::Error::other)?;
        bytes.resize(size, 0);
        let check = || {
            self.check_invocation()?;
            if let Some(owner) = &owner {
                owner.checkpoint(self.runtime).map_err(io::Error::other)?;
            }
            Ok(())
        };
        read_exact_extent(&mut input, &mut bytes, "selected worker hook", &check)?;
        check()?;
        let text =
            String::from_utf8(bytes).map_err(|_| io::Error::from(io::ErrorKind::InvalidData))?;
        let digest = Digest::sha256(text.as_bytes());
        let captured = SelectedSharedWorkerTaskHook {
            roots: self,
            kind,
            inventory,
            grant,
            index,
            digest,
            text,
            _charge: charge,
            owner,
        };
        captured.validate(self.runtime)?;
        Ok(Some(captured))
    }
}

impl SelectedSharedWorkerTaskHook<'_> {
    pub fn validate(&self, runtime: &RuntimeContext) -> io::Result<()> {
        self.roots.check_invocation()?;
        if runtime.local_identity() != self.roots.runtime.local_identity()
            || !self.roots.invocation.matches(runtime)
            || runtime.is_cancelled()
            || !self
                .roots
                .cancellation
                .same_generation(&runtime.cancellation())
            || !runtime
                .worker_attachment_inventory()
                .is_some_and(|current| Rc::ptr_eq(&current, &self.inventory))
        {
            return Err(denied(
                "the selected shared hook no longer belongs to this invocation",
            ));
        }
        if let Some(owner) = &self.owner {
            owner.checkpoint(runtime).map_err(io::Error::other)?;
        }
        self.roots.grants[self.index].check()
    }

    pub fn source<'a>(&'a self, runtime: &RuntimeContext) -> io::Result<&'a str> {
        self.validate(runtime)?;
        Ok(&self.text)
    }

    pub fn kind(&self) -> WorkerTaskHook {
        self.kind
    }

    pub fn grant_identity(&self) -> Digest {
        self.grant
    }

    pub fn source_digest(&self) -> Digest {
        self.digest
    }
}
