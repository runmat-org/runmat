//! `lime`: local interpretable model-agnostic explanations.
//!
//! The `lime` object explains one prediction of a black-box model with a
//! simple model fitted to weighted synthetic samples around a query point.
//! The black box is a model object (predicted through `predict`) or a
//! function handle. Synthetic data, distances, sample weights, predictor
//! selection and the simple models run on the shared owners: `mvnrnd` and
//! `rand` for sampling, `knnsearch`/`pdist2` for distances, the weighted
//! group-OMP and ridge services for the linear regression model, `fitclinear`
//! and `fitctree` for classification.

use runmat_macros::runtime_builtin;
use runmat_value::Value;

use crate::context::RuntimeContext;
use crate::{BuiltinResult, RuntimeError};

#[path = "lime/data.rs"]
mod data;
#[path = "lime/fit.rs"]
mod fitting;
#[path = "lime/object.rs"]
mod object;
#[path = "lime/options.rs"]
mod options;
#[cfg(feature = "plot-core")]
#[path = "lime/plot.rs"]
mod plot;
#[path = "lime/regression_tree.rs"]
mod regression_tree;
#[path = "lime/surrogate.rs"]
mod surrogate;
#[path = "lime/synthetic.rs"]
mod synthetic;
#[path = "lime/weights.rs"]
mod weights;

pub(crate) use object::is_lime_object;
#[cfg(feature = "plot-core")]
pub(crate) use plot::plot_lime;

const LIME: &str = "lime";

#[runtime_builtin(
    name = "lime",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::stats::ml::lime"
)]
async fn lime_builtin(
    runtime: Option<RuntimeContext>,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let runtime = require_runtime(runtime.as_ref())?;
    let args = gather(rest, runtime).await?;
    fitting::construct(runtime, args).await
}

#[runtime_builtin(
    name = "fit",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::stats::ml::lime"
)]
async fn fit_builtin(
    runtime: Option<RuntimeContext>,
    results: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let runtime = require_runtime(runtime.as_ref())?;
    if !is_lime_object(&results) {
        return Err(error(
            "RunMat:fit:UnsupportedObject",
            "fit: the first input must be a lime object",
        ));
    }
    let args = gather(rest, runtime).await?;
    fitting::refit(runtime, results, args).await
}

fn require_runtime(runtime: Option<&RuntimeContext>) -> BuiltinResult<&RuntimeContext> {
    runtime.ok_or_else(|| invalid("lime requires an execution context"))
}

async fn gather(
    args: crate::call::BuiltinArguments,
    runtime: &RuntimeContext,
) -> BuiltinResult<Vec<Value>> {
    Ok(
        crate::dispatcher::gather_builtin_arguments_async(args, Some(runtime))
            .await?
            .into_iter()
            .collect(),
    )
}

/// Call a public builtin through the dispatcher and keep its first output.
async fn call(runtime: &RuntimeContext, name: &str, args: &[Value]) -> BuiltinResult<Value> {
    Ok(crate::call_builtin_async_in_context(runtime, name, args)
        .await?
        .value()
        .clone())
}

fn invalid(message: impl Into<String>) -> RuntimeError {
    error("RunMat:lime:InvalidArgument", message)
}

fn error(identifier: &'static str, message: impl Into<String>) -> RuntimeError {
    let message = message.into();
    let message = if message.starts_with("lime:") || message.starts_with("fit:") {
        message
    } else {
        format!("lime: {message}")
    };
    crate::build_runtime_error(message)
        .with_builtin(LIME)
        .with_identifier(identifier)
        .build()
}

#[cfg(test)]
#[path = "lime/tests.rs"]
mod tests;
