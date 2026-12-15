mod character;
mod complex;
mod containers;
mod numeric;
mod sparse;
mod values;

use runmat_value::{CellArray, Value};

use super::{error, input, plan::PartitionPlan};

pub(super) fn convert_managed_strings(
    array: runmat_value::StringArray,
    dimensions: Option<&Value>,
    runtime: &crate::context::RuntimeContext,
) -> crate::BuiltinResult<Value> {
    values::managed_strings::convert(array, dimensions, runtime)
}

pub(super) fn convert(
    value: Value,
    dimensions: &[usize],
    runtime: Option<&crate::context::RuntimeContext>,
) -> crate::BuiltinResult<Value> {
    match input::classify(value) {
        input::Input::Numeric(array) => numeric::convert(array, dimensions),
        input::Input::Sparse(array) => sparse::convert(array, dimensions, runtime),
        input::Input::Complex(array) => complex::convert(array, dimensions),
        input::Input::Logical(array) => values::logical(array, dimensions),
        input::Input::String(array) => values::strings(array, dimensions, runtime),
        input::Input::Character(array) => character::convert(array, dimensions),
        input::Input::Symbolic(array) => values::symbolic(array, dimensions),
        input::Input::Cell(array) => containers::cells(array, dimensions),
        input::Input::Object(array) => containers::objects(array, dimensions),
        input::Input::Scalar(value) if dimensions.is_empty() => {
            CellArray::from_column_major(vec![value], vec![1, 1])
                .map(Value::Cell)
                .map_err(error::internal)
        }
        input::Input::Scalar(_) => Err(error::invalid_input(
            "grouped dimensions require an array input",
        )),
        input::Input::Unsupported => Err(error::invalid_input("unsupported input value")),
    }
}

pub(super) fn output(plan: &PartitionPlan, cells: Vec<Value>) -> crate::BuiltinResult<Value> {
    // Numeric and other rank-zero scalar arrays own one element, but a cell
    // shape of [] denotes zero cells. Preserve that distinction at the cell
    // construction boundary without changing the partition plan's indexing.
    let shape = if plan.output_shape.is_empty() && cells.len() == 1 {
        vec![1, 1]
    } else {
        plan.output_shape.clone()
    };
    CellArray::new_with_shape(cells, shape)
        .map(Value::Cell)
        .map_err(error::internal)
}

/// Use the owning class's scalar indexing so time-zone, format and
/// category metadata survive conversion.
pub(super) async fn standard_elements(
    value: Value,
    runtime: Option<&crate::context::RuntimeContext>,
) -> crate::BuiltinResult<Value> {
    use crate::object::{
        dispatch,
        indexing::{ObjectIndexOp, ObjectIndexSelector, ObjectSubscript, ObjectSubscriptPath},
    };
    let shape = crate::builtins::common::shape::value_dimensions(&value).await?;
    let plan = PartitionPlan::new(&shape, &[])?;
    let resolution = dispatch::resolve_object_index_protocol(&value, ObjectIndexOp::Subsref, None)?;
    let count = super::plan::PartitionGeometry::output_count(&plan);
    let mut cells = Vec::new();
    cells
        .try_reserve_exact(count)
        .map_err(|_| error::internal("cell output exceeds available memory"))?;
    for slot in 0..count {
        let index = plan.source_index(slot, 0)? + 1;
        let path = ObjectSubscriptPath::single(ObjectSubscript::parentheses(
            ObjectIndexSelector::IndexValues {
                components: runmat_value::ExactArrayStorage::shared_unbounded(vec![Value::Num(
                    index as f64,
                )
                .into()]),
            },
        ));
        let result = match runtime {
            Some(ctx) => {
                dispatch::invoke_resolved_object_index_path_method_in_context(
                    ctx,
                    &resolution,
                    value.clone(),
                    path,
                    1,
                )
                .await?
            }
            None => {
                dispatch::invoke_resolved_object_index_path_method(
                    &resolution,
                    value.clone(),
                    path,
                    1,
                )
                .await?
            }
        };
        cells.push(result.try_into_single()?.value().clone());
    }
    output(&plan, cells)
}
