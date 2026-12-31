//! Shared host execution for ordinary and modified Bessel functions and Hankel functions.

mod execution;
mod input;

use runmat_builtins::{BesselControl, BesselError, BesselFamily};
use runmat_macros::runtime_builtin;
use runmat_value::Value;

use crate::context::RuntimeContext;
use crate::{build_runtime_error, BuiltinResult, RuntimeError};

fn error(family: BesselFamily, kind: BesselError, detail: impl AsRef<str>) -> RuntimeError {
    let descriptor = family.error(kind);
    let mut builder = build_runtime_error(format!("{}: {}", descriptor.message, detail.as_ref()))
        .with_builtin(family.entry().identity.name);
    if let Some(identifier) = descriptor.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

#[runtime_builtin(
    name = "besselj",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::elementwise::bessel_functions::besselj"
)]
async fn besselj_builtin(
    runtime: Option<RuntimeContext>,
    order: Value,
    argument: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    run(BesselFamily::J, runtime, order, argument, rest).await
}

#[runtime_builtin(
    name = "besseli",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::elementwise::bessel_functions::besselj"
)]
async fn besseli_builtin(
    runtime: Option<RuntimeContext>,
    order: Value,
    argument: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    run(BesselFamily::I, runtime, order, argument, rest).await
}

#[runtime_builtin(
    name = "bessely",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::elementwise::bessel_functions::besselj"
)]
async fn bessely_builtin(
    runtime: Option<RuntimeContext>,
    order: Value,
    argument: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    run(BesselFamily::Y, runtime, order, argument, rest).await
}

#[runtime_builtin(
    name = "besselk",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::elementwise::bessel_functions::besselj"
)]
async fn besselk_builtin(
    runtime: Option<RuntimeContext>,
    order: Value,
    argument: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    run(BesselFamily::K, runtime, order, argument, rest).await
}

#[runtime_builtin(
    name = "besselh",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::elementwise::bessel_functions::besselj"
)]
async fn besselh_builtin(
    runtime: Option<RuntimeContext>,
    order: Value,
    argument: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    run(BesselFamily::H, runtime, order, argument, rest).await
}

async fn run(
    family: BesselFamily,
    runtime: Option<RuntimeContext>,
    order: Value,
    second: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    if matches!(crate::output_count::current_output_count(), Some(count) if count > 1) {
        return Err(error(
            family,
            BesselError::TooManyOutputs,
            "only one output is defined",
        ));
    }
    let form = family
        .select(2 + rest.len())
        .ok_or_else(|| error(family, BesselError::InvalidArgument, family.arity_message()))?;
    let arg = |index| match index {
        0 => &order,
        1 => &second,
        _ => rest.get(index - 2).expect("declared argument"),
    };
    let control = |index, option: BesselControl| {
        input::scalar(arg(index))
            .filter(|value| option.accepts(*value))
            .ok_or_else(|| error(family, BesselError::InvalidArgument, option.requirement()))
    };
    let second_kind = form
        .kind
        .map(|i| control(i, BesselControl::Kind))
        .transpose()?
        == Some(2.0);
    let scaled = form
        .scale
        .map(|i| control(i, BesselControl::Scale))
        .transpose()?
        == Some(1.0);
    let invalid = |detail| error(family, BesselError::InvalidInput, detail);
    let order = input::Order::parse(&order).map_err(invalid)?;
    let argument = input::Argument::parse(arg(form.argument)).map_err(invalid)?;
    let shape = input::shape(&order, &argument).ok_or_else(|| {
        error(
            family,
            BesselError::SizeMismatch,
            "nu and Z must match in size or one must be scalar",
        )
    })?;
    execution::Kernel {
        family,
        second_kind,
        scaled,
    }
    .evaluate(runtime.as_ref(), &order, &argument, shape)
    .await
}

#[cfg(test)]
mod family_tests;
#[cfg(test)]
mod tests;
