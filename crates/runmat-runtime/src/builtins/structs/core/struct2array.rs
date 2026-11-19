//! Legacy structure-to-array conversion through selected horizontal concatenation.

use crate::call::BuiltinArguments;
use crate::context::RuntimeContext;
use crate::execution::RootedValue;
use crate::{BuiltinResult, RuntimeError};
use runmat_builtins::{STRUCT2ARRAY_DESCRIPTOR, STRUCT2ARRAY_INPUT, STRUCT2ARRAY_OUTPUTS};
use runmat_macros::runtime_builtin;
use runmat_value::Value;

const NAME: &str = "struct2array";

#[runtime_builtin(
    name = "struct2array",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::structs::core::struct2array"
)]
async fn struct2array_builtin(
    runtime: Option<RuntimeContext>,
    arguments: BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    let runtime = runtime.as_ref();
    crate::output_count::validate_bounded_outputs_in(
        &STRUCT2ARRAY_DESCRIPTOR,
        &STRUCT2ARRAY_OUTPUTS,
        NAME,
        runtime,
    )?;
    if arguments.len() != 1 {
        return Err(invalid_input());
    }
    let fields = match &arguments[0] {
        Value::Struct(value) => {
            project_fields(
                &arguments,
                value.fields.len(),
                value.fields.values(),
                runtime,
            )
            .await?
        }
        Value::StructArray(value) => {
            let count = value
                .len()
                .checked_mul(value.field_names().len())
                .ok_or_else(invalid_input)?;
            project_fields(
                &arguments,
                count,
                value.elements().flat_map(|element| element.fields.values()),
                runtime,
            )
            .await?
        }
        _ => return Err(invalid_input()),
    };
    crate::dispatcher::call_retained_builtin_single("horzcat", fields, runtime).await
}

async fn project_fields<'a>(
    source: &BuiltinArguments,
    count: usize,
    mut fields: impl Iterator<Item = &'a Value>,
    runtime: Option<&RuntimeContext>,
) -> BuiltinResult<BuiltinArguments> {
    let mut cooperation = runtime.map(RuntimeContext::cpu_cooperation);
    source
        .try_map_preserving_roots_async(count, runtime, async |_| {
            if let Some(cooperation) = &mut cooperation {
                cooperation
                    .checkpoint(1)
                    .await
                    .map_err(|error| error.into_runtime_error_in_context(runtime))?;
            }
            fields.next().cloned().ok_or_else(invalid_input)
        })
        .await
}

fn invalid_input() -> RuntimeError {
    crate::build_runtime_error(STRUCT2ARRAY_INPUT.message)
        .with_builtin(NAME)
        .with_identifier("RunMat:struct2array:InvalidInput")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}
