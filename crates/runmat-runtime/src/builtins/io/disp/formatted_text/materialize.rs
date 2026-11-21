//! Size and fill the canonical retained text owner from an immutable view.
use super::{allocation_error, CapturedHostAllocation, RuntimeContext};
use crate::context::host_allocation::{HostAllocationError, HostAllocationPlan};
use crate::BuiltinResult;
use runmat_value::{Utf8Text, Utf8TextCharBuilder};
use std::fmt::{self, Write};

pub(super) fn write(
    runtime: &RuntimeContext,
    authority: &CapturedHostAllocation,
    mut render: impl FnMut(&mut dyn Write) -> fmt::Result,
) -> BuiltinResult<Utf8Text> {
    let admission = |cause| allocation_error(runtime, cause);
    authority.check(runtime).map_err(admission)?;
    let check = || authority.check(runtime);
    let failure = |cause: Option<HostAllocationError>| cause.map_or_else(render_error, admission);
    let length = Pass::new(&check, None)
        .run(&mut render)
        .map_err(failure)?
        .bytes;
    authority.check(runtime).map_err(admission)?;
    let physical =
        Utf8Text::requested_bytes_for_capacity(length).map_err(|cause| admission(cause.into()))?;
    let physical = u64::try_from(physical).map_err(|_| admission(HostAllocationError::Overflow))?;
    let retained =
        HostAllocationPlan::retained_exact_output_bytes(physical, usize::from(length != 0))
            .map_err(admission)?;
    let plan = HostAllocationPlan::new(0, retained).map_err(admission)?;
    let receipt = authority
        .admit(runtime, plan)
        .map_err(admission)?
        .ok_or_else(|| admission(HostAllocationError::MissingManagedOwner))?;
    let permit = receipt.output_permit(runtime).map_err(admission)?;
    let result =
        Utf8TextCharBuilder::try_new(length, &permit).map_err(|cause| admission(cause.into()))?;
    let check = || receipt.checkpoint(runtime);
    let filled = Pass::new(&check, Some(result))
        .run(&mut render)
        .map_err(failure)?;
    receipt.checkpoint(runtime).map_err(admission)?;
    if filled.bytes != length {
        return Err(render_error());
    }
    let text = filled
        .result
        .expect("fill pass owns the retained string")
        .try_finish()
        .map_err(|cause| admission(cause.into()))?;
    authority.check(runtime).map_err(admission)?;
    Ok(text)
}

struct Pass<'a> {
    check: &'a dyn Fn() -> Result<(), HostAllocationError>,
    result: Option<Utf8TextCharBuilder>,
    bytes: usize,
    failure: Option<HostAllocationError>,
}

impl<'a> Pass<'a> {
    fn new(
        check: &'a dyn Fn() -> Result<(), HostAllocationError>,
        result: Option<Utf8TextCharBuilder>,
    ) -> Self {
        Self {
            check,
            result,
            bytes: 0,
            failure: None,
        }
    }

    fn run(
        mut self,
        render: impl FnOnce(&mut dyn Write) -> fmt::Result,
    ) -> Result<Self, Option<HostAllocationError>> {
        render(&mut self).map_err(|_| self.failure.take())?;
        Ok(self)
    }

    fn checked(&mut self, result: Result<(), HostAllocationError>) -> fmt::Result {
        result.map_err(|cause| {
            self.failure = Some(cause);
            fmt::Error
        })
    }
}

impl Write for Pass<'_> {
    fn write_str(&mut self, mut text: &str) -> fmt::Result {
        self.bytes = self.bytes.checked_add(text.len()).ok_or_else(|| {
            self.failure = Some(HostAllocationError::Overflow);
            fmt::Error
        })?;
        self.checked((self.check)())?;
        if self.result.is_none() {
            return Ok(());
        }
        while !text.is_empty() {
            let mut boundary = text.len().min(4096);
            while !text.is_char_boundary(boundary) {
                boundary -= 1;
            }
            let (part, rest) = text.split_at(boundary);
            let result = self.result.as_mut().expect("fill pass").try_push_str(part);
            self.checked(result.map_err(Into::into))?;
            self.checked((self.check)())?;
            text = rest;
        }
        Ok(())
    }
}

fn render_error() -> crate::RuntimeError {
    crate::build_runtime_error(
        "formattedDisplayText: display rendering did not produce stable text",
    )
    .with_builtin(super::NAME)
    .with_identifier("RunMat:formattedDisplayText:OutputRender")
    .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
    .build()
}
