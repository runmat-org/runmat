mod admission;
mod complex;
mod errors;
mod evaluation;
mod fusion_sign;
mod host;
mod provider;
mod preparation;
mod publication;
mod specs;
#[cfg(test)]
mod tests;

#[cfg(target_arch = "wasm32")]
pub(crate) use specs::{
    __runmat_wasm_register_fusion_spec_FUSION_SPEC, __runmat_wasm_register_gpu_spec_GPU_SPEC,
};

use runmat_macros::runtime_builtin;
use runmat_value::{Binary16, ComplexElement, Value};

use crate::context::RuntimeContext;
use crate::execution::{RootedValue, RootedValueLease};
use crate::BuiltinResult;

pub(super) const BUILTIN_NAME: &str = "sqrt";

#[runtime_builtin(
    name = "sqrt",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::elementwise::roots::sqrt"
)]
async fn sqrt_builtin(runtime: Option<RuntimeContext>, value: Value) -> BuiltinResult<RootedValue> {
    crate::output_count::validate_fixed_outputs(
        &runmat_builtins::SQRT_DESCRIPTOR,
        &runmat_builtins::SQRT_ERROR_TOO_MANY_OUTPUTS,
        "sqrt",
    )?;
    if let Value::Object(object) = &value {
        if let Some(input) = object.half_array() {
            if runtime.as_ref().is_some_and(|runtime| {
                runtime.vm_fusion_host_route().is_some()
                    || runtime.native_region_host_route().is_some()
                    || runtime.prepared_host_execution().is_some()
            }) {
                return Err(crate::build_runtime_error(
                    "prepared sqrt does not own a binary16 representation",
                )
                .with_builtin(BUILTIN_NAME)
                .with_identifier("RunMat:Placement:InvalidDecision")
                .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
                .build());
            }
            return crate::execution::half::map_promoting_unary(
                runtime.as_ref(),
                input,
                |component| component.to_f64() < 0.0,
                |component| round_half_root(host::real_parts_f64(component.to_f64()).0),
                |ComplexElement(real, imag)| {
                    let (real, imag) = complex::parts_f64(real.to_f64(), imag.to_f64());
                    ComplexElement(round_half_root(real), round_half_root(imag))
                },
            )
            .await;
        }
    }
    let _input = RootedValueLease::for_values(std::iter::once(&value))
        .map_err(|cause| cause.into_runtime_error())?;
    if let Some(symbolic) = admission::admit(&value).await? {
        return Ok(symbolic);
    }
    preparation::execute(runtime.as_ref(), value).await
}

fn round_half_root(value: f64) -> Binary16 {
    let value = Binary16::from_f64(value);
    if value.to_bits() & 0x7fff == 0 {
        Binary16::ZERO
    } else {
        value
    }
}

#[cfg(test)]
use complex::parts_f32 as sqrt_complex_parts_f32;
