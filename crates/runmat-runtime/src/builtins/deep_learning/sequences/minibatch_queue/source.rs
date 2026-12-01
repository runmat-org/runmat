//! Datastore source adapter and output publication. Observations come
//! from the datastore owner (`table::builtins::datastores`), so the queue
//! reads every datastore class the same way `read` does.

use runmat_value::{IntegerStorage, Tensor, Value};

use crate::{
    builtins::{
        deep_learning::{scalar_text, DLARRAY_CLASS},
        table::builtins::datastores,
    },
    context::RuntimeContext,
    execution::{RootedValue, RootedValueLease},
    indexing::value as indexing,
    BuiltinResult,
};

use super::{
    fail,
    options::{Options, Output},
    unsupported,
};

/// A queue source: an arrayDatastore, a datastore handle, or a subsettable
/// custom datastore. (A custom datastore that is not subsettable is read as
/// a stream; see `minibatch_queue::stream`.)
pub(super) struct Dataset<'a> {
    data: &'a Value,
    count: usize,
    custom: bool,
}

impl<'a> Dataset<'a> {
    pub(super) async fn admit(
        source: &'a Value,
        runtime: Option<&RuntimeContext>,
        function: &'static str,
    ) -> BuiltinResult<Self> {
        if datastores::custom::custom(source).is_some() {
            let count = datastores::custom::count(runtime, source, function).await?;
            return Ok(Self {
                data: source,
                count,
                custom: true,
            });
        }
        let array = matches!(source, Value::Object(object)
            if object.class_name().is(runmat_builtins::ARRAY_DATASTORE_CLASS));
        if !array && datastores::kind_of(source).is_none() {
            return Err(unsupported(
                function,
                "the source must be an arrayDatastore, imageDatastore, augmentedImageDatastore, a combined or transformed datastore, or a custom datastore derived from matlab.io.Datastore",
            ));
        }
        let count = datastores::count(source, function)?;
        Ok(Self {
            data: source,
            count,
            custom: false,
        })
    }

    pub(super) fn count(&self) -> usize {
        self.count
    }

    /// The number of variables one observation provides. A custom
    /// datastore's is the width of its first observation (the doc's "results
    /// of `read`"), read through `subsetByReadIndices`.
    pub(super) async fn variables(
        &self,
        runtime: Option<&RuntimeContext>,
    ) -> BuiltinResult<Option<usize>> {
        if self.custom {
            if self.count == 0 {
                return Ok(None);
            }
            return Ok(self.select(&[0], runtime).await?.first().map(Vec::len));
        }
        Ok(datastores::variable_count(self.data))
    }

    /// Reads the observations `indices`; each is a list of variables.
    pub(super) async fn select(
        &self,
        indices: &[u64],
        runtime: Option<&RuntimeContext>,
    ) -> BuiltinResult<Vec<Vec<Value>>> {
        if indices.iter().any(|&index| index as usize >= self.count) {
            return Err(fail(
                "next",
                "stored observation index is not in the source",
            ));
        }
        if self.custom {
            // Only these observations are read: a subset datastore from the
            // subclass's subsetByReadIndices, read from its start.
            let subset =
                datastores::custom::select(runtime, self.data, indices.to_vec(), "next").await?;
            let rows = datastores::custom::rows(runtime, subset.value(), "next").await?;
            if rows.len() != indices.len() {
                return Err(fail(
                    "next",
                    "the subset from subsetByReadIndices does not read one observation per index",
                ));
            }
            return Ok(rows);
        }
        let mut observations = Vec::new();
        for &index in indices {
            observations.push(
                datastores::observation(runtime, self.data, index as usize, "next")
                    .await?
                    .vars,
            );
        }
        Ok(observations)
    }
}

pub(super) fn ordered(count: usize) -> BuiltinResult<Value> {
    let mut order = Vec::new();
    order
        .try_reserve_exact(count)
        .map_err(|error| fail("minibatchqueue", error))?;
    order.extend((0..count).map(|index| index as u64));
    order_tensor(order)
}

pub(super) fn order_tensor(order: Vec<u64>) -> BuiltinResult<Value> {
    let len = order.len();
    Tensor::new_integer(IntegerStorage::U64(order), vec![1, len])
        .map(Value::Tensor)
        .map_err(|error| fail("minibatchqueue", error))
}

async fn builtin(
    runtime: Option<&RuntimeContext>,
    name: &str,
    args: &[Value],
) -> BuiltinResult<RootedValue> {
    match runtime {
        Some(runtime) => {
            crate::call_builtin_async_with_outputs_in_context(runtime, name, args, 1).await
        }
        None => crate::call_builtin_async_with_outputs(name, args, 1).await,
    }
}

async fn collate(
    runtime: Option<&RuntimeContext>,
    mut observations: Vec<Value>,
) -> BuiltinResult<RootedValue> {
    let Some(first) = observations.first() else {
        return Err(fail("next", "no observations to collate"));
    };
    let shape =
        indexing::shape(first).ok_or_else(|| fail("next", "observation has no collation shape"))?;
    if observations
        .iter()
        .skip(1)
        .any(|observation| indexing::shape(observation).as_deref() != Some(shape.as_slice()))
    {
        return Err(fail(
            "next",
            "observations have different shapes; use MiniBatchFcn",
        ));
    }
    // ArrayDatastore rows (including scalars) concatenate down; column
    // observations concatenate across. A matrix or page uses a new axis.
    let dim = match shape.as_slice() {
        [1] | [1, _] => 1,
        [_] | [_, 1] => 2,
        _ => shape.len().max(2) + 1,
    };
    observations.insert(0, Value::Num(dim as f64));
    builtin(runtime, "cat", &observations).await
}

async fn preprocess(
    observations: Vec<Vec<Value>>,
    options: &Options,
    runtime: Option<&RuntimeContext>,
) -> BuiltinResult<RootedValue> {
    let width = observations.first().map_or(0, Vec::len);
    if observations.iter().any(|vars| vars.len() != width) {
        return Err(fail(
            "next",
            "observations have different numbers of variables",
        ));
    }
    let _observations = RootedValueLease::for_values(observations.iter().flatten())
        .map_err(|error| error.into_runtime_error())?;
    let count = observations.len();
    if let Some(function) = &options.processor {
        // One N-by-1 cell per datastore variable.
        let mut args = Vec::with_capacity(width);
        for variable in 0..width {
            let column: Vec<Value> = observations
                .iter()
                .map(|vars| vars[variable].clone())
                .collect();
            args.push(
                crate::execution::structure::cell::from_values(runtime, &[count, 1], &column)?
                    .value()
                    .clone(),
            );
        }
        let call = match runtime {
            Some(runtime) => match worker_route(runtime, function, &options.environment)? {
                Some(batch) => {
                    let budget = crate::execution::CpuCooperationBudget::new(
                        runtime.execution().clone(),
                        runtime.cancellation(),
                    );
                    batch
                        .start_call(args, options.outputs.len(), &budget)?
                        .await
                        .and_then(crate::call::arguments::project_rooted_legacy_builtin_value_abi)
                }
                None => {
                    crate::call_feval_async_with_outputs_in_context(
                        runtime,
                        function.clone(),
                        &args,
                        options.outputs.len(),
                    )
                    .await
                }
            },
            None if options.environment == "parallel" => {
                return Err(super::unsupported(
                    "next",
                    "PreprocessingEnvironment 'parallel' needs a runtime with a worker pool",
                ))
            }
            None => {
                crate::call_feval_async_with_outputs(function.clone(), &args, options.outputs.len())
                    .await
            }
        };
        return call.map_err(|error| {
            crate::build_runtime_error(format!("next: MiniBatchFcn failed: {error}"))
                .with_builtin("next")
                .with_identifier("RunMat:minibatchqueue:MiniBatchFcn")
                .with_source(error)
                .build()
        });
    }
    if width != options.outputs.len() {
        return Err(fail(
            "next",
            format!(
                "the source provides {width} variables but the queue has {} outputs; use MiniBatchFcn",
                options.outputs.len()
            ),
        ));
    }
    let mut collated = Vec::with_capacity(width);
    for variable in 0..width {
        let column: Vec<Value> = observations
            .iter()
            .map(|vars| vars[variable].clone())
            .collect();
        collated.push(collate(runtime, column).await?.value().clone());
    }
    let value = if collated.len() == 1 {
        collated.pop().expect("one variable")
    } else {
        Value::output_list(collated)
    };
    RootedValue::in_optional_context(value, runtime)
}

/// The worker route for MiniBatchFcn. 'parallel' runs it on the current
/// process (or browser worker) pool and opens one with the default profile
/// when none is open; 'background' uses the current pool when one is open
/// and otherwise runs on the client. Both use the callback batch owner that
/// the optimization solvers' UseParallel option uses.
fn worker_route(
    runtime: &RuntimeContext,
    function: &Value,
    environment: &str,
) -> BuiltinResult<Option<crate::execution::CallbackBatch>> {
    let mode = match environment {
        "parallel" => crate::execution::CallbackParallelMode::On,
        "background" => crate::execution::CallbackParallelMode::Auto,
        _ => return Ok(None),
    };
    crate::execution::CallbackBatch::select(Some(runtime), function, mode)
}

async fn reshape_to_format(
    runtime: Option<&RuntimeContext>,
    data: Value,
    format: &str,
) -> BuiltinResult<RootedValue> {
    const NEXT: &str = "next";
    let Some(mut shape) = indexing::shape(&data) else {
        return Err(fail(NEXT, "MiniBatchFormat requires an array output"));
    };
    let rank = format.chars().count();
    if shape.len() == rank {
        return RootedValue::in_optional_context(data, runtime);
    }
    if shape
        .get(rank..)
        .is_some_and(|extents| extents.iter().any(|&extent| extent != 1))
    {
        return Err(fail(
            NEXT,
            "MiniBatchFormat has fewer labels than data dimensions",
        ));
    }
    shape.resize(rank, 1);
    let data = match data {
        Value::Tensor(tensor) => {
            Value::Tensor(tensor.reshape(shape).map_err(|error| fail(NEXT, error))?)
        }
        Value::ComplexTensor(mut tensor) => {
            tensor
                .reshape_in_place(shape)
                .map_err(|error| fail(NEXT, error))?;
            Value::ComplexTensor(tensor)
        }
        data => {
            let rank = shape.len();
            let dimensions = Tensor::new_integer(
                IntegerStorage::U64(shape.into_iter().map(|extent| extent as u64).collect()),
                vec![1, rank],
            )
            .map_err(|error| fail(NEXT, error))?;
            return builtin(runtime, "reshape", &[data, Value::Tensor(dimensions)]).await;
        }
    };
    RootedValue::in_optional_context(data, runtime)
}

async fn postprocess(
    runtime: Option<&RuntimeContext>,
    value: &Value,
    options: &Output,
) -> BuiltinResult<RootedValue> {
    const NEXT: &str = "next";
    let (data, existing) = match value {
        Value::Object(object) if object.class_name().is(DLARRAY_CLASS) => (
            object
                .property("Data")
                .ok_or_else(|| fail(NEXT, "callback dlarray is missing Data"))?,
            object
                .property("Format")
                .map(|value| scalar_text(value, NEXT))
                .transpose()?,
        ),
        value => (value, None),
    };
    // Casting applies to numeric and logical data; categorical, text and
    // cell outputs pass through unchanged.
    let numeric = matches!(
        data,
        Value::Num(_)
            | Value::Int(_)
            | Value::Bool(_)
            | Value::Tensor(_)
            | Value::ComplexTensor(_)
            | Value::LogicalArray(_)
            | Value::GpuTensor(_)
    );
    let mut output = if options.cast.is_empty() || !numeric {
        RootedValue::in_optional_context(data.clone(), runtime)?
    } else {
        builtin(runtime, &options.cast, std::slice::from_ref(data)).await?
    };
    let format = if options.format.is_empty() {
        existing.as_deref().unwrap_or_default()
    } else {
        options.format.as_str()
    };
    if options.dlarray && !format.is_empty() {
        output = reshape_to_format(runtime, output.value().clone(), format).await?;
    }
    let to_gpu = options.environment == "gpu"
        || options.environment == "auto" && runmat_accelerate_api::provider().is_some();
    if to_gpu && !matches!(output.value(), Value::GpuTensor(_)) {
        output = builtin(runtime, "gpuArray", &[output.value().clone()]).await?;
    } else if !to_gpu && matches!(output.value(), Value::GpuTensor(_)) {
        output = builtin(runtime, "gather", &[output.value().clone()]).await?;
    }
    if options.dlarray {
        builtin(
            runtime,
            "dlarray",
            &[output.value().clone(), Value::string(format)],
        )
        .await
    } else {
        Ok(output)
    }
}

pub(super) async fn prepare(
    observations: Vec<Vec<Value>>,
    options: Options,
    requested: usize,
    runtime: Option<&RuntimeContext>,
) -> BuiltinResult<RootedValue> {
    let preprocessed = preprocess(observations, &options, runtime).await?;
    let values = match preprocessed.value() {
        Value::OutputList(values) if values.len() == options.outputs.len() => values.as_slice(),
        value if options.outputs.len() == 1 && !matches!(value, Value::OutputList(_)) => {
            std::slice::from_ref(value)
        }
        _ => {
            return Err(fail(
                "next",
                "MiniBatchFcn did not return the declared number of outputs",
            ))
        }
    };
    let mut processed = Vec::new();
    // Process the batch atomically even when the caller assigns only a
    // prefix. A failure in a later output leaves the cursor unchanged.
    for (value, output) in values.iter().zip(options.outputs.iter()) {
        processed.push(postprocess(runtime, value, output).await?);
    }
    let mut result = processed
        .iter()
        .take(requested)
        .map(|value| value.value().clone())
        .collect::<Vec<_>>();
    let value = if result.len() == 1 {
        result.pop().expect("one requested output")
    } else {
        Value::output_list(result)
    };
    RootedValue::in_optional_context(value, runtime)
}
