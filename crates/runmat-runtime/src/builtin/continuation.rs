use std::future::Future;

use crate::context::host_allocation::HostAllocationError;
use crate::context::RuntimeContext;
use crate::execution::rooted_continuation::{
    admit_rooted_future, admit_rooted_future_with, rooted_future_layout,
};
use crate::execution::RootedValueSequence;
use crate::RuntimeError;

use super::{builtin_control_error, BuiltinContinuationInput, RuntimeBuiltinFuture};

/// Preserve an ingress failure without allocating a continuation or acquiring
/// new execution authority for a builtin body that will never run.
#[doc(hidden)]
pub fn rejected_builtin_future(error: RuntimeError) -> RuntimeBuiltinFuture {
    crate::execution::RuntimeContinuationFuture::rejected(error)
}

/// Erase a concrete builtin continuation once, at the canonical rooted call
/// boundary. Admission precedes the one heap allocation and the first poll.
#[doc(hidden)]
pub fn admitted_builtin_future<F>(
    runtime: Option<&RuntimeContext>,
    builtin: &'static str,
    future: F,
) -> RuntimeBuiltinFuture
where
    F: Future<Output = Result<RootedValueSequence, RuntimeError>> + 'static,
{
    admit_rooted_future(runtime, builtin, builtin_control_error, future)
}

/// Factory form used by generated canonical bindings. Keeping the concrete
/// body out of the generated wrapper avoids materializing a target-sized
/// async state on an already nested interpreter poll stack. Admission still
/// measures that exact body type and precedes the one erased heap owner.
#[doc(hidden)]
#[inline(never)]
pub fn admitted_builtin_future_with<F>(
    runtime: Option<RuntimeContext>,
    builtin: &'static str,
    make_future: impl FnOnce(Option<RuntimeContext>) -> F,
) -> RuntimeBuiltinFuture
where
    F: Future<Output = Result<RootedValueSequence, RuntimeError>> + 'static,
{
    admit_rooted_future_with(runtime, builtin, builtin_control_error, make_future)
}

/// Measure the very same generated body type used by the wrapper without
/// constructing arguments, a future, or a dummy invocation. This layout is
/// target-specific and must be queried from the selected worker binary.
#[doc(hidden)]
pub fn continuation_layout_for<F>(
    _: fn(BuiltinContinuationInput) -> F,
) -> Result<u64, HostAllocationError>
where
    F: Future<Output = Result<RootedValueSequence, RuntimeError>>,
{
    rooted_future_layout::<F, RootedValueSequence>()
}

#[cfg(test)]
mod tests;
