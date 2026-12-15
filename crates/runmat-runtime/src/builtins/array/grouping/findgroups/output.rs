use runmat_value::{Tensor, Value};

use crate::builtins::array::grouping::variables::label_columns;
use crate::builtins::common::grouping_keys::GroupIndex;
use crate::builtins::table::table_from_columns;
use crate::BuiltinResult;

use super::error;
use super::input::FindGroupsInput;

pub(super) fn build(input: &FindGroupsInput, index: &GroupIndex) -> BuiltinResult<Value> {
    let output_shape = match input {
        FindGroupsInput::Vectors { output_shape, .. } => output_shape.clone(),
        FindGroupsInput::Table { rows, .. } => vec![*rows, 1],
    };
    let g = Tensor::new(index.ids.clone(), output_shape)
        .map(Value::Tensor)
        .map_err(error::internal)?;
    let labels = label_columns(input.columns(), index)
        .map_err(|source| source.attach(error::internal("group label publication failed")))?;
    let mut outputs = vec![g];
    match input {
        FindGroupsInput::Vectors { output_shape, .. } => {
            for label in labels {
                let label = if output_shape[0] == 1 && !matches!(label, Value::Object(_)) {
                    crate::builtins::array::shape::reshape::reshape_value(
                        label,
                        &[1, index.keys.len()],
                    )?
                } else {
                    label
                };
                outputs.push(label);
            }
        }
        FindGroupsInput::Table { columns, .. } => {
            let names = columns.iter().map(|column| column.name.clone()).collect();
            outputs.push(table_from_columns(names, labels)?);
        }
    }
    super::super::requested_outputs::finish(outputs)
}
