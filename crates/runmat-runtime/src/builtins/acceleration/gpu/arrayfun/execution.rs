use crate::execution::{RootedValue, RootedValuesBuilder};
use crate::{gather_if_needed_async, BuiltinResult};
use runmat_value::Value;

use super::error::{arrayfun_flow, arrayfun_flow_with_source, format_handler_error};
use super::error_context::make_error_struct;
use super::gpu;
use super::options::Invocation;
use super::output::{empty_uniform, maybe_upload_uniform, OutputContract, UniformCollector};
use super::plan::InputPlan;

pub(super) async fn execute(
    context: Option<&crate::context::RuntimeContext>,
    func: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    let _function_root =
        crate::builtins::common::mapped_callable::root_callable_value(&func, context)?;
    let invocation = Invocation::parse(func, rest)?;
    let Invocation {
        callable,
        inputs,
        uniform_output,
        error_handler,
    } = invocation;
    let resident_inputs: Vec<_> = inputs
        .iter()
        .filter_map(|value| match value {
            Value::GpuTensor(handle) => Some(handle.clone()),
            _ => None,
        })
        .collect();
    let has_gpu_input = !resident_inputs.is_empty();
    // One mapped array per requested callback output, as cellfun returns.
    let requested = crate::current_requested_outputs();
    if uniform_output && requested == 1 {
        if let Some(gpu_result) =
            gpu::try_fast_path(context, &callable, &inputs, error_handler.as_ref()).await?
        {
            return Ok(gpu_result);
        }
    }

    let plan = InputPlan::prepare(context, &inputs, has_gpu_input).await?;
    let base_shape = plan.output_shape;
    let prepared_inputs = plan.inputs;

    let total_len = base_shape.iter().product();

    let mut collectors = (0..requested)
        .map(|_| {
            if uniform_output {
                Collector::Uniform(UniformCollector::Pending)
            } else {
                Collector::Cell(RootedValuesBuilder::with_capacity(total_len))
            }
        })
        .collect::<Vec<_>>();

    for idx in 0..total_len {
        let args = inputs
            .try_map_preserving_roots_async(prepared_inputs.len(), context, async |slot| {
                prepared_inputs[slot].value_at(idx, &base_shape)
            })
            .await?;

        let result = match callable
            .call_retained(context, args.fork(), requested)
            .await
        {
            Ok(value) => value,
            Err(err) => {
                let handler = match error_handler.as_ref() {
                    Some(handler) => handler,
                    None => {
                        return Err(arrayfun_flow_with_source(
                            format!("arrayfun: {}", err.message()),
                            err,
                        ))
                    }
                };
                let err_message = format_handler_error(&err);
                let prefix = make_error_struct(context, &err_message, idx)?;
                let handler_args =
                    crate::builtins::common::mapped_callable::prepend_rooted_argument(
                        &args, prefix, context,
                    )
                    .await?;
                handler
                    .call_retained(context, handler_args, requested)
                    .await?
            }
        };
        if requested == 0 {
            continue;
        }
        let outputs = crate::builtins::common::mapped_callable::split_outputs(result, requested)?
            .ok_or_else(|| {
            arrayfun_flow("arrayfun: callback did not return the requested number of outputs")
        })?;
        for (collector, output) in collectors.iter_mut().zip(outputs) {
            let host_result = gather_if_needed_async(output.value()).await?;
            if matches!(collector, Collector::Uniform(UniformCollector::Pending)) {
                if let Some(kind) = AggregateKind::of(&host_result) {
                    *collector =
                        Collector::Aggregate(kind, RootedValuesBuilder::with_capacity(total_len));
                }
            }
            match collector {
                Collector::Aggregate(kind, values) => {
                    if AggregateKind::of(&host_result).as_ref() != Some(&*kind) {
                        return Err(inconsistent_output());
                    }
                    values
                        .push(host_result)
                        .map_err(|error| error.into_runtime_error())?;
                }
                Collector::Uniform(collector) => collector.push(&host_result)?,
                Collector::Cell(values) => values
                    .push(host_result)
                    .map_err(|error| error.into_runtime_error())?,
            }
        }
    }

    let mut outputs = RootedValuesBuilder::with_capacity(collectors.len());
    for collector in collectors {
        let value = match collector {
            Collector::Uniform(_) if total_len == 0 => {
                let contract = OutputContract::infer(&callable, &prepared_inputs);
                maybe_upload_uniform(empty_uniform(&base_shape, contract)?, &resident_inputs)?
            }
            Collector::Uniform(collector) => {
                maybe_upload_uniform(collector.finish(&base_shape)?, &resident_inputs)?
            }
            Collector::Aggregate(kind, values) => values
                .finish()
                .map_err(|error| error.into_runtime_error())?
                .with_unbounded_values(|values| kind.finish(values, &base_shape))??,
            Collector::Cell(values) => values
                .finish()
                .map_err(|error| error.into_runtime_error())?
                .with_unbounded_values(|values| {
                    runmat_value::CellArray::from_column_major(values, base_shape.clone())
                        .map(Value::Cell)
                        .map_err(|e| arrayfun_flow(format!("arrayfun: {e}")))
                })??,
        };
        outputs
            .push(value)
            .map_err(|error| error.into_runtime_error())?;
    }
    outputs
        .finish()
        .map_err(|error| error.into_runtime_error())?
        .with_owned_output_storage(|values| {
            let value = if requested == 1 {
                values
                    .try_into_first()
                    .map_err(|_| {
                        crate::sequence::sequence_error_to_runtime(
                            runmat_value::ValueSequenceError::SharedOutputStorage,
                        )
                    })?
                    .expect("one output")
            } else {
                Value::OutputList(values)
            };
            RootedValue::new(value).map_err(|error| error.into_runtime_error())
        })
}

enum Collector {
    Uniform(UniformCollector),
    Cell(RootedValuesBuilder),
    Aggregate(AggregateKind, RootedValuesBuilder),
}

#[derive(PartialEq)]
enum AggregateKind {
    Cell,
    Structure,
    Text,
}

fn inconsistent_output() -> crate::RuntimeError {
    super::error::arrayfun_error_with_detail(
        &runmat_builtins::ARRAYFUN_ERROR_UNIFORM_OUTPUT_TYPE,
        "Expected scalar results of the same class and matching structure fields",
    )
}

impl AggregateKind {
    fn of(value: &Value) -> Option<Self> {
        match value {
            Value::Cell(c) if c.shape().iter().all(|&n| n == 1) => Some(Self::Cell),
            Value::Struct(_) => Some(Self::Structure),
            Value::String(_) => Some(Self::Text),
            Value::StringArray(a) if a.data().len() == 1 => Some(Self::Text),
            _ => None,
        }
    }

    // Keep the original callback values rooted while building the shaped result.
    fn finish(self, values: Vec<Value>, shape: &[usize]) -> BuiltinResult<Value> {
        match self {
            Self::Cell => {
                let data = values
                    .iter()
                    .map(|v| match v {
                        Value::Cell(c) => c
                            .get_column_major(0)
                            .cloned()
                            .ok_or_else(inconsistent_output),
                        _ => Err(inconsistent_output()),
                    })
                    .collect::<BuiltinResult<Vec<_>>>()?;
                runmat_value::CellArray::from_column_major(data, shape.to_vec())
                    .map(Value::Cell)
                    .map_err(|e| arrayfun_flow(format!("arrayfun: {e}")))
            }
            Self::Structure => {
                let elements = values
                    .into_iter()
                    .map(|v| match v {
                        Value::Struct(s) => Ok(s),
                        _ => Err(inconsistent_output()),
                    })
                    .collect::<BuiltinResult<Vec<_>>>()?;
                let first = elements.first().ok_or_else(inconsistent_output)?;
                let names = first.field_names().map(str::to_owned).collect();
                runmat_value::StructArray::normalize(names, elements, shape.to_vec())
                    .map_err(|_| inconsistent_output())
            }
            Self::Text => {
                let data = values
                    .into_iter()
                    .map(|v| match v {
                        Value::String(s) => Ok(s),
                        Value::StringArray(a) => {
                            a.data().first().cloned().ok_or_else(inconsistent_output)
                        }
                        _ => Err(inconsistent_output()),
                    })
                    .collect::<BuiltinResult<Vec<_>>>()?;
                runmat_value::StringArray::from_elements_unbounded(data, shape.to_vec())
                    .map(Value::StringArray)
                    .map_err(|e| arrayfun_flow(format!("arrayfun: {e}")))
            }
        }
    }
}
