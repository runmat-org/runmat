//! Supervised public entrypoints over the shared typed network executor.

use runmat_macros::runtime_builtin;
use runmat_value::{Tensor, Value};

use crate::BuiltinResult;

use super::deep_learning_error;

mod admission;
mod config;
mod native;
mod targets;

use admission::*;
use config::*;
use native::admission::TrainingCaller;
use targets::*;

#[runtime_builtin(
    name = "trainNetwork",
    binding_variant = "default",
    context = true,
    requested_outputs = true,
    builtin_path = "crate::builtins::deep_learning::supervised"
)]
async fn train_network_builtin_registered(
    runtime: Option<crate::context::RuntimeContext>,
    requested_outputs: Option<usize>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<crate::execution::RootedValue> {
    train_network_in_runtime(runtime.as_ref(), requested_outputs, args).await
}

#[cfg(test)]
pub(super) async fn train_network_builtin(
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<crate::execution::RootedValue> {
    train_network_in_runtime(None, crate::output_count::current_output_count(), args).await
}

async fn train_network_in_runtime(
    runtime: Option<&crate::context::RuntimeContext>,
    requested_outputs: Option<usize>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<crate::execution::RootedValue> {
    admit_training_output_count("trainNetwork", requested_outputs)?;
    // trainNetwork(imds,layers,options): the datastore's images and Labels
    // are the predictors and responses.
    if args.len() == 3 {
        if let Some((predictors, labels)) =
            crate::builtins::table::builtins::datastores::image_observations(
                runtime,
                &args[0],
                "trainNetwork",
            )
            .await?
        {
            let labels = labels.ok_or_else(|| {
                deep_learning_error(
                    "trainNetwork",
                    "trainNetwork: the image datastore has no Labels",
                )
            })?;
            let mut config = TrainingConfig::from_value(&args[2], "trainNetwork")?;
            resolve_validation(runtime, &mut config, "trainNetwork").await?;
            return native::trainer::train(
                runtime,
                requested_outputs,
                TrainingCaller::TrainNetwork,
                &predictors,
                &labels,
                &args[1],
                None,
                config,
            )
            .await;
        }
    }
    if args.len() != 4 {
        return Err(deep_learning_error(
            "trainNetwork",
            "trainNetwork: expected X, Y, layers, and trainingOptions",
        ));
    }
    let mut config = TrainingConfig::from_value(&args[3], "trainNetwork")?;
    resolve_validation(runtime, &mut config, "trainNetwork").await?;
    native::trainer::train(
        runtime,
        requested_outputs,
        TrainingCaller::TrainNetwork,
        &args[0],
        &args[1],
        &args[2],
        None,
        config,
    )
    .await
}

#[runtime_builtin(
    name = "trainnet",
    binding_variant = "default",
    context = true,
    requested_outputs = true,
    builtin_path = "crate::builtins::deep_learning::supervised"
)]
async fn trainnet_builtin_registered(
    runtime: Option<crate::context::RuntimeContext>,
    requested_outputs: Option<usize>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<crate::execution::RootedValue> {
    trainnet_in_runtime(runtime.as_ref(), requested_outputs, args).await
}

#[cfg(test)]
pub(super) async fn trainnet_builtin(
    args: Vec<Value>,
) -> BuiltinResult<crate::execution::RootedValue> {
    trainnet_in_runtime(
        None,
        crate::output_count::current_output_count(),
        crate::builtins::common::test_support::builtin_arguments(args),
    )
    .await
}

async fn trainnet_in_runtime(
    runtime: Option<&crate::context::RuntimeContext>,
    requested_outputs: Option<usize>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<crate::execution::RootedValue> {
    admit_training_output_count("trainnet", requested_outputs)?;
    if args.len() != 5 {
        return Err(deep_learning_error(
            "trainnet",
            "trainnet: expected X, Y, net, lossFcn, and trainingOptions",
        ));
    }
    let loss = parse_trainnet_loss(&args[3])?;
    let mut config = TrainingConfig::from_value(&args[4], "trainnet")?;
    resolve_validation(runtime, &mut config, "trainnet").await?;
    native::trainer::train(
        runtime,
        requested_outputs,
        TrainingCaller::Trainnet,
        &args[0],
        &args[1],
        &args[2],
        Some(loss),
        config,
    )
    .await
}

fn output_network(
    network: Value,
    info: Option<Value>,
    function: &'static str,
    requested_outputs: Option<usize>,
) -> BuiltinResult<Value> {
    match requested_outputs {
        None => Ok(network),
        Some(0) => Ok(Value::output_list(Vec::new())),
        Some(1) => Ok(Value::output_list(vec![network])),
        Some(2) => Ok(Value::output_list(vec![
            network,
            info.expect("second result is constructed for two outputs"),
        ])),
        Some(requested) => Err(deep_learning_error(
            function,
            format!("{function}: requested {requested} outputs, but at most 2 are supported"),
        )),
    }
}

/// Reads `ValidationData` into predictors and responses: a `{X,Y}` cell
/// array, or an image datastore with Labels.
async fn resolve_validation(
    runtime: Option<&crate::context::RuntimeContext>,
    config: &mut TrainingConfig,
    function: &'static str,
) -> BuiltinResult<()> {
    let Some(data) = config.validation_data.take() else {
        return Ok(());
    };
    if let Value::Cell(cell) = &data {
        if cell.data().len() == 2 {
            config.validation = Some((cell.data()[0].clone(), cell.data()[1].clone()));
            return Ok(());
        }
    }
    if let Some((predictors, labels)) =
        crate::builtins::table::builtins::datastores::image_observations(runtime, &data, function)
            .await?
    {
        let labels = labels.ok_or_else(|| {
            deep_learning_error(
                function,
                format!("{function}: the validation image datastore has no Labels"),
            )
        })?;
        config.validation = Some((predictors, labels));
        return Ok(());
    }
    Err(deep_learning_error(
        function,
        format!(
            "{function}: ValidationData must be a {{X,Y}} cell array or an image datastore with Labels"
        ),
    ))
}

/// What trainNetwork records at each iteration: its `info` output.
#[derive(Default)]
pub(super) struct TrainingHistory {
    /// The mini-batch loss of each iteration.
    pub(super) loss: Vec<f64>,
    /// The mini-batch accuracy (percent) of each iteration; classification only.
    pub(super) accuracy: Vec<f64>,
    /// (iteration, loss, accuracy) of each validation.
    pub(super) validation: Vec<(usize, f64, Option<f64>)>,
    pub(super) classification: bool,
}

fn row(values: Vec<f64>, function: &'static str) -> BuiltinResult<Value> {
    let count = values.len();
    Tensor::new(values, vec![1, count])
        .map(Value::Tensor)
        .map_err(|error| deep_learning_error(function, error))
}

/// trainNetwork's `info`: one entry per iteration in TrainingLoss,
/// TrainingAccuracy (classification), BaseLearnRate, ValidationLoss and
/// ValidationAccuracy (NaN at iterations without validation), plus the final
/// validation metrics and OutputNetworkIteration.
fn training_info(
    config: &TrainingConfig,
    history: &TrainingHistory,
    iteration: usize,
    function: &'static str,
) -> BuiltinResult<Value> {
    let count = history.loss.len();
    let mut validation_loss = vec![f64::NAN; count];
    let mut validation_accuracy = vec![f64::NAN; count];
    for &(at, loss, accuracy) in &history.validation {
        if let Some(slot) = at.checked_sub(1).filter(|index| *index < count) {
            validation_loss[slot] = loss;
            validation_accuracy[slot] = accuracy.unwrap_or(f64::NAN);
        }
    }
    let last = history.validation.last();
    let mut info = runmat_value::UnboundedStructValueBuilder::new();
    info.insert("TrainingLoss", row(history.loss.clone(), function)?);
    if history.classification {
        info.insert("TrainingAccuracy", row(history.accuracy.clone(), function)?);
    }
    info.insert("ValidationLoss", row(validation_loss, function)?);
    if history.classification {
        info.insert("ValidationAccuracy", row(validation_accuracy, function)?);
    }
    info.insert(
        "BaseLearnRate",
        row(vec![config.learn_rate; count], function)?,
    );
    info.insert(
        "FinalValidationLoss",
        Value::Num(last.map_or(f64::NAN, |entry| entry.1)),
    );
    if history.classification {
        info.insert(
            "FinalValidationAccuracy",
            Value::Num(last.and_then(|entry| entry.2).unwrap_or(f64::NAN)),
        );
    }
    info.insert("OutputNetworkIteration", Value::Num(iteration as f64));
    info.insert("SolverName", Value::String(config.solver.as_str().into()));
    info.insert("MaxEpochs", Value::Num(config.max_epochs as f64));
    info.insert("MiniBatchSize", Value::Num(config.mini_batch_size as f64));
    info.insert("InitialLearnRate", Value::Num(config.learn_rate));
    info.insert("Iteration", Value::Num(iteration as f64));
    info.insert("Epoch", Value::Num(config.max_epochs as f64));
    info.insert(
        "FinalLoss",
        Value::Num(*history.loss.last().unwrap_or(&0.0)),
    );
    info.insert(
        "StopReason",
        Value::string("MaxEpochs completed".to_string()),
    );
    Ok(Value::Struct(info.finish()))
}
