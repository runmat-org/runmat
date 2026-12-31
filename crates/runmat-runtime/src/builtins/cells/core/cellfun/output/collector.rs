use crate::builtins::common::uniform_scalar_output::UniformScalarCollector;
use crate::execution::{RootedValue, RootedValuesBuilder};
use crate::{gather_if_needed_async, BuiltinResult};
use runmat_value::{CellArray, Value};

pub(in crate::builtins::cells::core::cellfun) enum Collector {
    Uniform(UniformScalarCollector<'static>),
    ScalarCells(RootedValuesBuilder),
    Cell(RootedValuesBuilder),
}
impl Collector {
    pub(in crate::builtins::cells::core::cellfun) fn new(uniform: bool) -> Self {
        if uniform {
            Self::Uniform(UniformScalarCollector::new())
        } else {
            Self::Cell(RootedValuesBuilder::default())
        }
    }
    pub(in crate::builtins::cells::core::cellfun) async fn push(
        &mut self,
        value: RootedValue,
    ) -> BuiltinResult<()> {
        // Concatenating scalar cells removes one cell layer. Nonuniform
        // collection instead keeps each callback result intact.
        if matches!(self, Self::Uniform(UniformScalarCollector::Pending))
            && matches!(value.value(), Value::Cell(_))
        {
            *self = Self::ScalarCells(RootedValuesBuilder::default());
        }
        match self {
            Self::ScalarCells(values) => {
                let Value::Cell(cell) = value.value() else {
                    return Err(super::super::error::uniform(
                        "cellfun: expected a scalar cell on every invocation",
                    ));
                };
                let [item] = cell.data() else {
                    return Err(super::super::error::uniform(
                        "cellfun: expected a scalar cell when UniformOutput is true",
                    ));
                };
                values
                    .push(item.clone())
                    .map_err(|error| error.into_runtime_error())
            }
            Self::Uniform(_) if matches!(value.value(), Value::Cell(_)) => {
                Err(super::super::error::uniform(
                    "cellfun: callback outputs must have the same data type on every invocation",
                ))
            }
            Self::Uniform(collector) => collector
                .push(&gather_if_needed_async(value.value()).await?)
                .map_err(super::map_error),
            Self::Cell(values) => value
                .with_owned(|value| values.push(value))
                .map_err(|error| error.into_runtime_error()),
        }
    }
    pub(in crate::builtins::cells::core::cellfun) fn finish(
        self,
        shape: &[usize],
    ) -> BuiltinResult<RootedValue> {
        match self {
            Self::Uniform(collector) => {
                RootedValue::new(collector.finish(shape).map_err(super::map_error)?)
                    .map_err(|error| error.into_runtime_error())
            }
            Self::ScalarCells(values) | Self::Cell(values) => values
                .finish()
                .map_err(|error| error.into_runtime_error())?
                .with_unbounded_values(|values| {
                    RootedValue::new(
                        CellArray::from_column_major(values, shape.to_vec())
                            .map(Value::Cell)
                            .map_err(|reason| {
                                super::super::error::internal(format!("cellfun: {reason}"))
                            })?,
                    )
                    .map_err(|error| error.into_runtime_error())
                })?,
        }
    }
}
pub(in crate::builtins::cells::core::cellfun) fn normalize(
    value: RootedValue,
    count: usize,
) -> BuiltinResult<Vec<RootedValue>> {
    crate::builtins::common::mapped_callable::split_outputs(value, count)?.ok_or_else(|| {
        super::super::error::invalid(
            "cellfun: callback did not return the requested number of outputs",
        )
    })
}
