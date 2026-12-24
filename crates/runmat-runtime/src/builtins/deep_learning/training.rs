//! Deep-learning training entrypoints.

use super::{
    autodiff, deep_learning_error, ensure_dlarray_class_registered, object, object_with_identity,
    parse_name_values, scalar_text, text_or_missing,
};
use crate::BuiltinResult;
use runmat_macros::runtime_builtin;
use runmat_value::Value;

mod adam;
mod dlupdate;
#[cfg(target_arch = "wasm32")]
pub(crate) use adam::__runmat_wasm_register_builtin_adamupdate_builtin;
#[cfg(test)]
pub(super) use adam::adamupdate_builtin;
#[cfg(target_arch = "wasm32")]
pub(crate) use dlupdate::__runmat_wasm_register_builtin_dlupdate_builtin_registered;
#[cfg(test)]
pub(super) use dlupdate::dlupdate_builtin;

#[runtime_builtin(
    name = "trainingOptions",
    binding_variant = "default",
    builtin_path = "crate::builtins::deep_learning::training"
)]
pub(super) async fn training_options_builtin(
    solver: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    super::errors::admit_single_output(
        "trainingOptions",
        &runmat_builtins::TRAINING_OPTIONS_INVALID_INPUT,
    )?;
    let solver_name = scalar_text(&solver, "trainingOptions")?;
    let solver = runmat_builtins::TrainingSolver::from_name(&solver_name).ok_or_else(|| {
        deep_learning_error(
            "trainingOptions",
            format!("trainingOptions: unsupported solver '{solver_name}'"),
        )
    })?;
    let mut properties = vec![
        (
            "SolverName".to_string(),
            Value::String(solver.as_str().into()),
        ),
        ("MaxEpochs".to_string(), Value::Num(30.0)),
        ("MiniBatchSize".to_string(), Value::Num(128.0)),
        (
            "InitialLearnRate".to_string(),
            Value::Num(solver.default_initial_learn_rate()),
        ),
        ("Shuffle".to_string(), Value::String("once".into())),
        ("Verbose".to_string(), Value::Bool(true)),
        ("ResetInputNormalization".to_string(), Value::Bool(true)),
        ("L2Regularization".to_string(), Value::Num(0.0001)),
        ("Plots".to_string(), Value::String("none".into())),
        (
            "ExecutionEnvironment".to_string(),
            Value::String("auto".into()),
        ),
    ];
    if solver != runmat_builtins::TrainingSolver::Sgdm {
        properties.push((
            "SquaredGradientDecayFactor".to_string(),
            Value::Num(solver.default_squared_gradient_decay_factor()),
        ));
    }
    // An options object stores its values; construction has no reason to
    // download resident values just to copy them into metadata.
    for (key, value) in parse_name_values(
        rest,
        &runmat_builtins::TRAINING_OPTIONS_DESCRIPTOR,
        1,
        "trainingOptions",
    )? {
        if runmat_builtins::TrainingOptionKey::from_name(&key)
            == Some(runmat_builtins::TrainingOptionKey::SolverName)
        {
            return Err(deep_learning_error(
                "trainingOptions",
                "trainingOptions: solver is supplied by the required positional argument, not SolverName",
            ));
        }
        properties.push((runmat_builtins::canonical_training_option_name(&key), value));
    }
    object_with_identity(solver.class_identity(), properties)
}

#[runtime_builtin(
    name = "dlarray",
    binding_variant = "default",
    builtin_path = "crate::builtins::deep_learning::training"
)]
pub(super) async fn dlarray_builtin(
    data: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    super::errors::admit_single_output("dlarray", &runmat_builtins::DLARRAY_INVALID_INPUT)?;
    validate_dlarray_data(&data)?;
    if rest.len() > 1 {
        return Err(deep_learning_error(
            "dlarray",
            "dlarray: only the optional dimension-label format argument is supported",
        ));
    }
    // Format is host text, so a non-text resident value must fail without
    // downloading it. Data itself remains in its original owner/residency.
    let format = text_or_missing(rest.first(), "", "dlarray")?;
    let (data, format) = canonical_dlarray_storage(data, &format).await?;
    ensure_dlarray_class_registered();
    autodiff::annotate_dlarray_value(object(
        runmat_types::standard::DL_ARRAY.display_name(),
        vec![
            (runmat_builtins::DLARRAY_DATA_PROPERTY, data),
            ("Format", Value::string(format.clone())),
            ("Labels", Value::string(format)),
        ],
    )?)
}

/// Stores dlarray data in the documented dimension order: spatial, channel,
/// batch, time, then unspecified. `dlarray(rand(10,15,12),"CTB")` permutes the
/// data to 10-by-12-by-15 and reports the format "CBT".
/// https://www.mathworks.com/help/releases/R2026a/deeplearning/ref/dlarray.html
async fn canonical_dlarray_storage(data: Value, format: &str) -> BuiltinResult<(Value, String)> {
    if format.is_empty() {
        return Ok((data, String::new()));
    }
    let shape = dlarray_data_shape(&data);
    let mut rank = shape.len();
    while rank > 2 && shape[rank - 1] == 1 {
        rank -= 1;
    }
    let non_singleton = shape.iter().filter(|&&extent| extent != 1).count();
    let mut format = format.to_string();
    let mut data = data;
    if format.chars().count() == 1 && non_singleton <= 1 {
        // dlarray(v,dim): a vector (at most one nonsingleton dimension), row or
        // column, becomes an N-by-1 column labelled dim and "U".
        let elements = shape.iter().product::<usize>();
        data = reshape_dlarray_data(data, vec![elements, 1])?;
        format.push('U');
    } else if format.chars().count() < rank {
        return Err(deep_learning_error(
            "dlarray",
            format!(
                "dlarray: the format must contain at least as many dimension labels ({}) as the data has dimensions ({rank})",
                format.chars().count()
            ),
        ));
    }
    let labels = format.chars().count();
    let layout =
        runmat_builtins::DeepLearningAxisLayout::parse(&format, labels).map_err(|error| {
            deep_learning_error(
                "dlarray",
                format!("dlarray: invalid format \"{format}\": {error}"),
            )
        })?;
    let canonical = layout.canonical();
    // Extra labels add singleton dimensions, so dlarray(rand(5,4),'SSC')
    // labels a 5-by-4-by-1 array. Store the data with one extent per label.
    let stored = dlarray_data_shape(&data);
    if matches!(
        data,
        Value::Tensor(_) | Value::LogicalArray(_) | Value::ComplexTensor(_)
    ) && stored.len() != labels
    {
        let mut padded = stored;
        padded.truncate(rank.max(2).min(labels.max(2)));
        padded.resize(labels, 1);
        data = reshape_dlarray_data(data, padded)?;
    }
    if canonical != layout {
        let order = layout
            .permutation_to(&canonical)
            .map_err(|error| deep_learning_error("dlarray", format!("dlarray: {error}")))?
            .target_to_source()
            .iter()
            .map(|source| source + 1)
            .collect::<Vec<_>>();
        data = permute_dlarray_data(data, &order).await?;
    }
    // Singleton trailing "U" dimensions after the second are dropped.
    let mut labels = canonical.labels();
    let mut stored = dlarray_data_shape(&data);
    let mut trimmed = false;
    while labels.len() > 2 && labels.ends_with('U') && stored.get(labels.len() - 1) == Some(&1) {
        labels.pop();
        trimmed = true;
    }
    if trimmed && stored.len() > labels.len() {
        stored.truncate(labels.len());
        data = reshape_dlarray_data(data, stored)?;
    }
    Ok((data, labels))
}

fn dlarray_data_shape(data: &Value) -> Vec<usize> {
    match data {
        Value::Tensor(tensor) => tensor.shape().to_vec(),
        Value::LogicalArray(array) => array.shape.as_slice().to_vec(),
        Value::ComplexTensor(tensor) => tensor.shape().to_vec(),
        Value::GpuTensor(handle) => handle.shape().to_vec(),
        _ => vec![1, 1],
    }
}

fn reshape_dlarray_data(data: Value, shape: Vec<usize>) -> BuiltinResult<Value> {
    crate::builtins::array::shape::reshape::reshape_value(data, &shape)
}

async fn permute_dlarray_data(data: Value, order: &[usize]) -> BuiltinResult<Value> {
    use crate::builtins::array::shape::permute as p;
    match data {
        Value::Tensor(tensor) => p::permute_tensor("dlarray", tensor, order)
            .map(crate::builtins::common::tensor::tensor_into_value),
        Value::LogicalArray(array) => {
            p::permute_logical_array("dlarray", array, order).map(Value::LogicalArray)
        }
        Value::ComplexTensor(tensor) => {
            p::permute_complex_tensor("dlarray", tensor, order).map(Value::ComplexTensor)
        }
        Value::GpuTensor(handle) => p::permute_gpu("dlarray", handle, order).await,
        scalar @ (Value::Num(_) | Value::Bool(_) | Value::Complex(..)) => Ok(scalar),
        _ => Err(deep_learning_error(
            "dlarray",
            "dlarray: sparse data supports only formats already in S, C, B, T, U order",
        )),
    }
}

fn validate_dlarray_data(data: &Value) -> BuiltinResult<()> {
    if !crate::builtins::common::shape::array_payload_storage_matches(
        data,
        runmat_types::ClassArrayPayload::NumericOrLogical,
    ) {
        return Err(deep_learning_error(
            "dlarray",
            "dlarray: Data must be a numeric or logical scalar, array, sparse array, or gpuArray",
        ));
    }
    if crate::builtins::common::validation::value_has_native_integer_class(data) {
        return Err(deep_learning_error(
            "dlarray",
            "dlarray: integer data is not supported; use double, single, logical, or gpuArray data",
        ));
    }
    Ok(())
}

#[runtime_builtin(
    name = "dlfeval",
    binding_variant = "default",
    context = true,
    requested_outputs = true,
    builtin_path = "crate::builtins::deep_learning::training"
)]
async fn dlfeval_builtin_registered(
    runtime: Option<crate::context::RuntimeContext>,
    requested_outputs: Option<usize>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<crate::execution::RootedValue> {
    dlfeval_in_runtime(runtime.as_ref(), requested_outputs, args).await
}

#[cfg(test)]
pub(super) async fn dlfeval_builtin(
    args: Vec<Value>,
) -> BuiltinResult<crate::execution::RootedValue> {
    dlfeval_in_runtime(
        None,
        crate::output_count::current_output_count(),
        crate::builtins::common::test_support::builtin_arguments(args),
    )
    .await
}

async fn dlfeval_in_runtime(
    runtime: Option<&crate::context::RuntimeContext>,
    requested_outputs: Option<usize>,
    mut args: crate::call::BuiltinArguments,
) -> BuiltinResult<crate::execution::RootedValue> {
    let Some(function) = args.first() else {
        return Err(super::errors::descriptor_error(
            "dlfeval",
            "dlfeval: expected a function handle followed by input arguments",
            &runmat_builtins::DLFEVAL_INVALID_FUNCTION,
        ));
    };
    if !matches!(
        function,
        Value::ScopedFunctionHandle(_)
            | Value::FunctionHandle(_)
            | Value::ExternalFunctionHandle(_)
            | Value::MethodFunctionHandle(_)
            | Value::BoundFunctionHandle(_)
            | Value::Closure(_)
    ) {
        return Err(super::errors::descriptor_error(
            "dlfeval",
            format!("dlfeval: expected a function handle, got {function:?}"),
            &runmat_builtins::DLFEVAL_INVALID_FUNCTION,
        ));
    }
    let requested_outputs = requested_outputs.unwrap_or(1);
    // Admission is complete. Move the call arguments into the tape future
    // without an additional whole-tree clone at this boundary.
    let function = args.pop_front().expect("validated argument prefix");
    autodiff::with_tape_context(runtime, function, args, requested_outputs).await
}
