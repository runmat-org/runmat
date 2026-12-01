//! Construct binary16 values and widen them into the existing host owners.

use crate::{
    context::{
        host_allocation::{
            host_allocation_runtime_error, CapturedHostAllocation, HostAllocationError,
            HostAllocationPlan, HostAllocationPolicy, HostAllocationReceipt,
        },
        RuntimeContext,
    },
    execution::CpuCooperationBudget,
    BuiltinResult,
};
use runmat_value::{
    Binary16, ComplexElement, ComplexStorage, ComplexTensor, ExactHostComplexTensorAllocation,
    HalfArray, NumericDType, NumericStorage, Tensor, Value,
};

#[runmat_macros::runtime_builtin(
    name = "half",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::elementwise::floating_conversions::half",
    context = true,
    requested_outputs = true
)]
async fn half_builtin(
    runtime: Option<RuntimeContext>,
    requested_outputs: Option<usize>,
    arguments: crate::call::BuiltinArguments,
) -> BuiltinResult<crate::execution::RootedValue> {
    let runtime = runtime.ok_or_else(|| {
        crate::runtime_error::semantic_error(
            "RunMat:half:RuntimeContextUnavailable",
            "half requires a selected runtime context",
        )
    })?;
    runtime
        .construct_half_value(arguments.view(), requested_outputs.unwrap_or(1))
        .await
}

mod widen;
pub(crate) use widen::{widen, Target};
