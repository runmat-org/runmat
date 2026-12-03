//! Splits one callback result into the outputs a mapping builtin requested.
use crate::execution::RootedValue;
use crate::BuiltinResult;
use runmat_value::Value;

/// The `count` outputs of one callback call, or `None` when the callback
/// returned a different number of values.
pub(crate) fn split_outputs(
    value: RootedValue,
    count: usize,
) -> BuiltinResult<Option<Vec<RootedValue>>> {
    value.with_owned(|value| {
        let values = match value {
            Value::OutputList(values) if values.len() == count => {
                values.try_into_owned().map_err(|_| {
                    crate::sequence::sequence_error_to_runtime(
                        runmat_value::ValueSequenceError::SharedOutputStorage,
                    )
                })?
            }
            value if count == 1 && !matches!(value, Value::OutputList(_)) => {
                runmat_value::OutputListStorage::unbounded(vec![value])
                    .try_into_owned()
                    .expect("unique unbounded output")
            }
            _ => return Ok(None),
        };
        values
            .into_iter()
            .map(|value| RootedValue::new(value).map_err(|error| error.into_runtime_error()))
            .collect::<BuiltinResult<Vec<_>>>()
            .map(Some)
    })
}
