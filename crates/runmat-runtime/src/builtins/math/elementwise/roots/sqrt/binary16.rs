use runmat_value::{Binary16, ComplexElement, Value};

use super::{complex, host, BUILTIN_NAME};
use crate::context::RuntimeContext;
use crate::execution::RootedValue;
use crate::BuiltinResult;

/// Square root of a binary16 array; `None` when `value` is not one.
pub(super) async fn evaluate(
    runtime: Option<&RuntimeContext>,
    value: &Value,
) -> Option<BuiltinResult<RootedValue>> {
    let Value::Object(object) = value else {
        return None;
    };
    let input = object.half_array()?;
    if runtime.is_some_and(|runtime| {
        runtime.vm_fusion_host_route().is_some()
            || runtime.native_region_host_route().is_some()
            || runtime.prepared_host_execution().is_some()
    }) {
        return Some(Err(crate::build_runtime_error(
            "prepared sqrt does not own a binary16 representation",
        )
        .with_builtin(BUILTIN_NAME)
        .with_identifier("RunMat:Placement:InvalidDecision")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()));
    }
    Some(
        crate::execution::half::map_promoting_unary(
            runtime,
            input,
            |component| component.to_f64() < 0.0,
            |component| round_half_root(host::real_parts_f64(component.to_f64()).0),
            |ComplexElement(real, imag)| {
                let (real, imag) = complex::parts_f64(real.to_f64(), imag.to_f64());
                ComplexElement(round_half_root(real), round_half_root(imag))
            },
        )
        .await,
    )
}

fn round_half_root(value: f64) -> Binary16 {
    let value = Binary16::from_f64(value);
    if value.to_bits() & 0x7fff == 0 {
        Binary16::ZERO
    } else {
        value
    }
}
