use runmat_builtins::BuiltinErrorDescriptor;
use runmat_builtins::{
    UNIFRND_ERROR_INTERNAL, UNIFRND_ERROR_INVALID_ARGUMENT,
    UNIFRND_ERROR_LOWER_BOUND_MUST_BE_LESS_THAN_UPPER_BOUND,
    UNIFRND_INTEGER_LOWER_BOUND_EXTENSION as INTEGER_LOWER_BOUND_EXTENSION,
    UNIFRND_INTEGER_SIZE_EXTENSION as INTEGER_SIZE_EXTENSION,
    UNIFRND_INTEGER_UPPER_BOUND_EXTENSION as INTEGER_UPPER_BOUND_EXTENSION,
};
use runmat_macros::runtime_builtin;
#[cfg(test)]
use runmat_value::Tensor;
use runmat_value::Value;

use crate::build_runtime_error;
use crate::builtins::common::random;
use crate::builtins::common::random_args::extract_dims;
use crate::builtins::common::tensor;
#[path = "unifrnd/output.rs"]
mod output;

const BUILTIN_NAME: &str = "unifrnd";

fn unifrnd_error_with(
    error: &'static BuiltinErrorDescriptor,
    message: impl Into<String>,
) -> crate::RuntimeError {
    let mut builder = build_runtime_error(message).with_builtin(BUILTIN_NAME);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn unifrnd_error(error: &'static BuiltinErrorDescriptor) -> crate::RuntimeError {
    unifrnd_error_with(error, error.message)
}

fn unifrnd_internal_error(message: impl Into<String>) -> crate::RuntimeError {
    unifrnd_error_with(&UNIFRND_ERROR_INTERNAL, message)
}

#[runtime_builtin(
    name = "unifrnd",
    binding_variant = "default",
    builtin_path = "crate::builtins::stats::random::unifrnd"
)]
async fn unifrnd_builtin(args: crate::call::BuiltinArguments) -> crate::BuiltinResult<Value> {
    enforce_integer_extensions(args.view()).await?;
    let (a, b, shape) = parse_args(args).await?;
    if a >= b {
        return Err(unifrnd_error(
            &UNIFRND_ERROR_LOWER_BOUND_MUST_BE_LESS_THAN_UPPER_BOUND,
        ));
    }
    let mut turn = random::acquire_turn(None, "unifrnd").await?;
    output::generate(&mut turn, a, b, &shape).await
}

async fn enforce_integer_extensions(
    args: crate::call::FunctionArgumentView<'_>,
) -> crate::BuiltinResult<()> {
    if let Some(value) = args.first() {
        crate::builtins::common::validation::ensure_runmat_integer_f64_boundary(
            value,
            &INTEGER_LOWER_BOUND_EXTENSION,
            BUILTIN_NAME,
            "lower-bound",
        )
        .await?;
    }
    if let Some(value) = args.get(1) {
        crate::builtins::common::validation::ensure_runmat_integer_f64_boundary(
            value,
            &INTEGER_UPPER_BOUND_EXTENSION,
            BUILTIN_NAME,
            "upper-bound",
        )
        .await?;
    }
    if args
        .iter()
        .skip(2)
        .any(crate::builtins::common::validation::value_has_native_integer_class)
    {
        crate::compatibility::ensure_builtin_extension_enabled(
            &INTEGER_SIZE_EXTENSION,
            BUILTIN_NAME,
        )?;
    }
    Ok(())
}

async fn parse_args(
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<(f64, f64, Vec<usize>)> {
    if args.len() < 2 {
        return Err(unifrnd_error_with(
            &UNIFRND_ERROR_INVALID_ARGUMENT,
            "unifrnd: requires at least two arguments (a, b)",
        ));
    }
    let a = scalar_f64(&args[0]).await?;
    let b = scalar_f64(&args[1]).await?;
    let shape = parse_shape_args(args.view().range(2..)?).await?;
    Ok((a, b, shape))
}

async fn scalar_f64(value: &Value) -> crate::BuiltinResult<f64> {
    tensor::scalar_f64_from_value_async(value)
        .await
        .map_err(|err| {
            unifrnd_error_with(&UNIFRND_ERROR_INVALID_ARGUMENT, format!("unifrnd: {err}"))
        })?
        .ok_or_else(|| {
            unifrnd_error_with(
                &UNIFRND_ERROR_INVALID_ARGUMENT,
                format!(
                    "unifrnd: expected scalar parameter, got {__vt_value}",
                    __vt_value = crate::value_text!(value)
                ),
            )
        })
}

async fn parse_shape_args(
    rest: crate::call::FunctionArgumentView<'_>,
) -> crate::BuiltinResult<Vec<usize>> {
    if rest.is_empty() {
        return Ok(vec![1, 1]);
    }
    let mut dims: Vec<usize> = Vec::new();
    for arg in rest {
        match extract_dims(arg, "unifrnd").await? {
            Some(d) => dims.extend(d),
            None => {
                return Err(unifrnd_error_with(
                    &UNIFRND_ERROR_INVALID_ARGUMENT,
                    format!(
                        "unifrnd: invalid size argument: {__vt_arg}",
                        __vt_arg = crate::value_text!(arg)
                    ),
                ))
            }
        }
    }
    Ok(normalize_dims(dims))
}

fn normalize_dims(dims: Vec<usize>) -> Vec<usize> {
    if dims.is_empty() {
        vec![0, 0]
    } else if dims.len() == 1 {
        vec![dims[0], dims[0]]
    } else {
        dims
    }
}

#[cfg(test)]
mod tests;
