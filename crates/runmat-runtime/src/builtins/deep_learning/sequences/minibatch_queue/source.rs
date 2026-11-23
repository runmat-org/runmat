//! ArrayDatastore source adapter and output publication.

use runmat_builtins::ARRAY_DATASTORE_CLASS;
use runmat_value::{IntegerStorage, Tensor, Value};

use crate::{
    builtins::deep_learning::{positive_usize, scalar_text, DLARRAY_CLASS},
    context::RuntimeContext,
    execution::{RootedValue, RootedValueLease},
    indexing::{plan, selectors::SliceSelector, value as indexing},
    BuiltinResult,
};

use super::{
    fail,
    options::{Options, Output},
    unsupported,
};

pub(super) struct Dataset<'a> {
    data: &'a Value,
    shape: Vec<usize>,
    axis: usize,
}

impl<'a> Dataset<'a> {
    pub(super) fn admit(source: &'a Value, function: &'static str) -> BuiltinResult<Self> {
        let Value::Object(source) = source else {
            return Err(unsupported(function, "expected an arrayDatastore source"));
        };
        if !source.class_name().is(ARRAY_DATASTORE_CLASS) {
            return Err(unsupported(
                function,
                "only arrayDatastore sources are implemented",
            ));
        }
        let property = |name| {
            source
                .property(name)
                .ok_or_else(|| fail(function, format!("arrayDatastore is missing {name}")))
        };
        let data = property("Data")?;
        let _ = positive_usize(property("ReadSize")?, function, "ReadSize")?;
        let axis = positive_usize(
            property("IterationDimension")?,
            function,
            "IterationDimension",
        )? - 1;
        let output = scalar_text(property("OutputType")?, function)?;
        if output != "cell" && (output != "same" || axis != 0) {
            return Err(fail(
                function,
                "invalid datastore OutputType or IterationDimension",
            ));
        }
        if !matches!(
            data,
            Value::Num(_)
                | Value::Int(_)
                | Value::Tensor(_)
                | Value::ComplexTensor(_)
                | Value::SparseTensor(_)
                | Value::LogicalArray(_)
                | Value::Bool(_)
                | Value::String(_)
                | Value::StringArray(_)
                | Value::CharArray(_)
                | Value::Cell(_)
        ) {
            return Err(unsupported(
                function,
                "arrayDatastore payload must be a host numeric, logical, text, or cell array",
            ));
        }
        let shape = indexing::shape(data)
            .ok_or_else(|| fail(function, "source data has no array shape"))?;
        if axis >= shape.len() {
            return Err(fail(
                function,
                "IterationDimension exceeds the source array rank",
            ));
        }
        Ok(Self { data, shape, axis })
    }

    pub(super) fn count(&self) -> usize {
        self.shape[self.axis]
    }

    pub(super) fn select(
        &self,
        indices: &[u64],
        runtime: Option<&RuntimeContext>,
    ) -> BuiltinResult<Vec<Value>> {
        let rank = self.shape.len().max(2);
        let mut selectors = vec![SliceSelector::Colon; rank];
        let mut observations = Vec::new();
        observations
            .try_reserve_exact(indices.len())
            .map_err(|error| fail("next", error))?;
        for &index in indices {
            let index = usize::try_from(index)
                .ok()
                .filter(|&index| index < self.count())
                .ok_or_else(|| fail("next", "stored observation index is not in the source"))?;
            selectors[self.axis] = SliceSelector::Scalar(index + 1);
            let plan = match runtime {
                Some(runtime) => {
                    plan::build_index_plan_in_context(runtime, &selectors, rank, &self.shape)?
                }
                None => plan::build_index_plan(&selectors, rank, &self.shape)?,
            };
            let observation =
                indexing::read_with_plan_in_context(runtime, self.data.clone(), &plan)?;
            let observation = match observation {
                Value::Cell(cell) if cell.data().len() == 1 => cell.data()[0].clone(),
                observation => observation,
            };
            observations.push(observation);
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
    observations: Vec<Value>,
    options: &Options,
    runtime: Option<&RuntimeContext>,
) -> BuiltinResult<RootedValue> {
    let _observations = RootedValueLease::for_values(observations.iter())
        .map_err(|error| error.into_runtime_error())?;
    if let Some(function) = &options.processor {
        let batch = crate::execution::structure::cell::from_values(
            runtime,
            &[observations.len(), 1],
            &observations,
        )?;
        return batch
            .with_owned_async(|value| async move {
                let args = [value];
                let call = match runtime {
                    Some(runtime) => {
                        crate::call_feval_async_with_outputs_in_context(
                            runtime,
                            function.clone(),
                            &args,
                            options.outputs.len(),
                        )
                        .await
                    }
                    None => {
                        crate::call_feval_async_with_outputs(
                            function.clone(),
                            &args,
                            options.outputs.len(),
                        )
                        .await
                    }
                };
                call.map_err(|error| {
                    crate::build_runtime_error(format!("next: MiniBatchFcn failed: {error}"))
                        .with_builtin("next")
                        .with_identifier("RunMat:minibatchqueue:MiniBatchFcn")
                        .with_source(error)
                        .build()
                })
            })
            .await;
    }
    collate(runtime, observations).await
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
    let mut output = if options.cast.is_empty() {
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
    observations: Vec<Value>,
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
