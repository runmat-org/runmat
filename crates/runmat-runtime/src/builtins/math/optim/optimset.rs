//! Optimization option construction and resident-payload materialization.

use crate::{build_runtime_error, BuiltinResult, RuntimeError, RuntimeErrorBuilder};
use runmat_builtins::{
    BuiltinErrorDescriptor, OPTIMSET_ERROR_INVALID_ARGUMENT, OPTIMSET_ERROR_INVALID_INPUT,
    OPTIMSET_INTEGER_OPTION_EXTENSION as INTEGER_OPTION_EXTENSION,
    OPTIMSET_RESIDENT_OPTION_EXTENSION as RESIDENT_OPTION_EXTENSION,
};
use runmat_macros::runtime_builtin;
use runmat_value::Value;

mod admission;

const NAME: &str = "optimset";

fn optimset_error_with_detail(
    error: &'static BuiltinErrorDescriptor,
    detail: impl AsRef<str>,
) -> RuntimeError {
    optimset_error_builder(error, detail).build()
}

fn optimset_error_builder(
    error: &'static BuiltinErrorDescriptor,
    detail: impl AsRef<str>,
) -> RuntimeErrorBuilder {
    let detail = detail.as_ref();
    let message = if detail.starts_with("optimset:") {
        detail.to_string()
    } else {
        format!("{}: {detail}", error.message)
    };
    let mut builder = build_runtime_error(message).with_builtin(NAME);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder
}

#[runtime_builtin(
    name = "optimset",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::optim::optimset"
)]
async fn optimset_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    crate::context::host_allocation::require_unbounded_workspace(
        runtime.as_ref(),
        NAME,
        "finite host-memory execution is unsupported for option metadata construction",
    )?;
    crate::output_count::validate_fixed_outputs(
        &runmat_builtins::OPTIMSET_DESCRIPTOR,
        &OPTIMSET_ERROR_INVALID_ARGUMENT,
        NAME,
    )?;
    let _sources = rest.fork();
    // All names and pair grammar are admitted before any resident gather.
    let defaults = if rest.is_empty() {
        Some(false)
    } else if rest.len() == 1 {
        let name = match &rest[0] {
            Value::FunctionHandle(_) => {
                let _entry = runtime.as_ref().map(crate::context::RuntimeContext::enter);
                match crate::canonicalize_callback_handle_for_semantic_resolution(rest[0].clone())? {
                    Value::FunctionHandle(handle)=>Some(handle.name().to_owned()),
                    _=>return Err(optimset_error_with_detail(&OPTIMSET_ERROR_INVALID_ARGUMENT,"solver defaults require a builtin solver handle, not a selected user callback")),
                }
            }
            value => crate::builtins::common::validation::value_text_scalar_string(value),
        };
        match name {
            Some(name) if name.eq_ignore_ascii_case("fminsearch") => Some(true),
            Some(_) => {
                return Err(optimset_error_with_detail(
                    &OPTIMSET_ERROR_INVALID_ARGUMENT,
                    "solver defaults are currently available for fminsearch only",
                ))
            }
            None => None,
        }
    } else {
        None
    };
    if let Some(solver_defaults) = defaults {
        if rest.is_empty() && crate::output_count::current_output_count() == Some(0) {
            let _entry = runtime.as_ref().map(crate::context::RuntimeContext::enter);
            for field in runmat_builtins::FminsearchOptionName::ALL {
                use runmat_builtins::FminsearchOptionName::*;
                let choices = match field {
                    Display => "off | none | notify | final | iter",
                    FunValCheck => "off | on",
                    OutputFcn => "function handle | cell of handles | []",
                    PlotFcns => "function handle/name | cell of handles/names | []",
                    TolX | TolFun => "positive floating scalar",
                    MaxIter | MaxFunEvals => {
                        "positive integer-valued floating scalar | 200*numberOfVariables"
                    }
                };
                crate::console::record_console_line(
                    crate::console::ConsoleStream::Stdout,
                    format!("{}: {choices}", field.name()),
                )?;
            }
        }
        return default_options(solver_defaults, runtime.as_ref());
    }
    let steps = admission::admit(rest)?;
    let mut fields = runmat_value::UnboundedStructValueBuilder::new();
    for step in steps {
        match step {
            admission::Step::Copy(existing, nonempty_only) => {
                for (name, value) in existing.into_fields_unbounded() {
                    if nonempty_only && value_is_empty(&value) {
                        continue;
                    }
                    let name = admission::canonical_name(name);
                    let value = prepare_optimset_payload(&name, value, runtime.as_ref()).await?;
                    fields.insert(name, value);
                }
            }
            admission::Step::Pair(name, value) => {
                let name = name.into_public_name();
                let value = prepare_optimset_payload(&name, value, runtime.as_ref()).await?;
                fields.insert(name, value);
            }
        }
    }
    Ok(Value::Struct(fields.finish()))
}

fn callback_field(name: &str) -> bool {
    matches!(runmat_builtins::OptimParameterName::resolve(name),runmat_builtins::OptimParameterLookup::Matched(field)if field.is_callback())
}
fn value_is_empty(value: &Value) -> bool {
    crate::value_fact::value_fact(value).shape.element_count() == Some(0)
}
fn default_options(
    solver: bool,
    runtime: Option<&crate::context::RuntimeContext>,
) -> BuiltinResult<Value> {
    let empty = super::common::output_callback::empty(runtime)?;
    let mut fields = runmat_value::UnboundedStructValueBuilder::new();
    for field in runmat_builtins::FminsearchOptionName::ALL {
        use runmat_builtins::FminsearchOptionName::*;
        let value = if !solver {
            empty.clone()
        } else {
            match field {
                Display => Value::from("notify"),
                FunValCheck => Value::from("off"),
                MaxIter | MaxFunEvals => Value::from(runmat_builtins::FMINSEARCH_DEFAULT_BUDGET),
                TolX | TolFun => Value::Num(1e-4),
                OutputFcn | PlotFcns => empty.clone(),
            }
        };
        fields.insert(field.name(), value);
    }
    Ok(Value::Struct(fields.finish()))
}
fn ensure_optimset_extensions(args: crate::call::FunctionArgumentView<'_>) -> BuiltinResult<()> {
    let mut integer = false;
    let mut explicit = false;
    let mut inspect = |name: &str, value: &Value| {
        if callback_field(name) {
            return;
        }
        integer |= crate::builtins::common::validation::value_contains_native_integer_class(value);
        explicit |= crate::builtins::common::validation::value_contains_explicit_gpu(value);
    };
    let mut start = 0;
    if let Some(value) = args.first() {
        if let Value::Struct(value) = value {
            for (name, value) in &value.fields {
                inspect(name, value);
            }
            start = 1;
        } else if matches!(value,Value::Tensor(value)if value.is_empty()) {
            start = 1;
        }
    }
    if args.len() == 2 && start == 1 {
        if let Value::Struct(value) = &args[1] {
            for (name, value) in &value.fields {
                inspect(name, value);
            }
        }
    } else {
        let mut index = start;
        while index + 1 < args.len() {
            let name = super::common::field_name(&args[index]).unwrap_or_default();
            inspect(&name, &args[index + 1]);
            index += 2;
        }
    }
    if integer {
        crate::compatibility::ensure_builtin_extension_enabled(&INTEGER_OPTION_EXTENSION, NAME)?;
    }
    if explicit {
        crate::compatibility::ensure_builtin_extension_enabled(&RESIDENT_OPTION_EXTENSION, NAME)?;
    }
    Ok(())
}
async fn prepare_optimset_payload(
    name: &str,
    value: Value,
    runtime: Option<&crate::context::RuntimeContext>,
) -> BuiltinResult<Value> {
    // Callback payloads and captures retain their original execution authority.
    if callback_field(name)
        || crate::builtins::common::validation::value_contains_explicit_gpu(&value)
    {
        return Ok(value);
    }
    let prepared = crate::dispatcher::gather_if_needed_in_context_async(&value, runtime)
        .await
        .map_err(|mut error| {
            if crate::runtime_error::error_has_control_cancellation_origin(&error) {
                error.gpu_gather_retry = crate::GpuGatherRetry::Never;
                return error;
            }
            let origin = error.failure_origin();
            optimset_error_builder(
                &OPTIMSET_ERROR_INVALID_INPUT,
                format!("failed to gather option value: {error}"),
            )
            .with_failure_origin(origin)
            .with_source(error)
            .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
            .build()
        })?;
    if let Some(runtime) = runtime {
        let mut budget = runtime.cpu_cooperation();
        budget
            .checkpoint(0)
            .await
            .map_err(|source| source.into_runtime_error_in_context(Some(runtime)))?;
    }
    Ok(prepared)
}

#[cfg(test)]
mod tests;
