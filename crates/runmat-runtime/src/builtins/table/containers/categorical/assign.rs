//! Parenthesis indexing of categorical and nominal arrays: `A(i)`,
//! `A(i) = values` and `A(i) = []`.
//!
//! Follows www.mathworks.com/help/matlab/ref/categorical.html and
//! www.mathworks.com/help/matlab/matlab_prog/add-and-remove-categories.html:
//! assigned values may be categorical arrays or text (character vector, string
//! array, cell array of character vectors); a value that is not yet a category
//! of an unprotected array becomes a new category at the end; a protected or
//! ordinal array admits only its existing categories; `''`, `<undefined>` and
//! missing strings assign undefined elements; growth fills the gap with
//! undefined elements; and `A(i) = []` deletes elements. Category planning is
//! shared with concatenation (`categorical_union_codes`) and the codes move
//! through the numeric indexing owners, so shape rules and finite-workspace
//! admission stay in one place.
use super::concat::{categorical_union_codes, UnionMode};
use super::*;
use crate::object::indexing::ObjectSubscript;

fn codes_of(object: &ObjectInstance, context: &str) -> BuiltinResult<Tensor> {
    match object.property("Codes") {
        Some(Value::Tensor(codes)) => Ok(codes.clone()),
        _ => Err(invalid_variable(format!(
            "{context}: missing observation codes"
        ))),
    }
}

async fn plan_for(
    runtime: Option<&crate::context::RuntimeContext>,
    shape: &[usize],
    step: &ObjectSubscript,
    assignment: bool,
) -> BuiltinResult<crate::indexing::plan::IndexPlan> {
    match runtime {
        Some(runtime) => {
            crate::object::indexing::plan_for_shape_in_context(runtime, shape, step, assignment)
                .await
        }
        None => crate::object::indexing::plan_for_shape(shape, step, assignment).await,
    }
}

fn code_tensor(value: Value, context: &str) -> BuiltinResult<Tensor> {
    match value {
        Value::Tensor(tensor) => Ok(tensor),
        Value::Num(code) => Tensor::new(vec![code], vec![1, 1]).map_err(invalid_variable),
        other => Err(invalid_variable(format!(
            "{context}: categorical codes became an unexpected value {other:?}"
        ))),
    }
}

fn publish_codes(
    runtime: Option<&crate::context::RuntimeContext>,
    mut object: ObjectInstance,
    codes: Tensor,
    context: &str,
) -> BuiltinResult<Value> {
    crate::execution::object::replacement::replace_property(
        runtime,
        &mut object,
        "Codes",
        Value::Tensor(codes),
        |_, cause| {
            crate::context::host_allocation::host_allocation_runtime_error(
                runtime,
                "RunMat:categorical:AllocationFailed",
                format!("{context}: categorical result publication failed"),
                cause,
            )
        },
        invalid_variable,
    )?;
    Ok(Value::Object(object))
}

/// `A(i)`: select observations; the result keeps every category.
pub(crate) async fn categorical_paren_read(
    runtime: Option<&crate::context::RuntimeContext>,
    object: ObjectInstance,
    step: &ObjectSubscript,
    context: &str,
) -> BuiltinResult<Value> {
    let codes = codes_of(&object, context)?;
    let plan = plan_for(runtime, codes.shape(), step, false).await?;
    let selected = crate::indexing::read_slice::read_tensor_array_from_plan_in_context(
        runtime, &codes, &plan,
    )?;
    publish_codes(runtime, object, selected, context)
}

fn is_deletion(rhs: &Value) -> bool {
    matches!(rhs, Value::Tensor(tensor) if tensor.shape() == [0, 0])
}

/// `A(i) = rhs` and `A(i) = []`.
pub(crate) async fn categorical_paren_assign(
    runtime: Option<&crate::context::RuntimeContext>,
    object: ObjectInstance,
    step: &ObjectSubscript,
    rhs: Value,
    context: &str,
) -> BuiltinResult<Value> {
    let codes = codes_of(&object, context)?;
    if is_deletion(&rhs) {
        // Deletion selects existing elements: the read plan carries the
        // whole-row/whole-column facts the numeric deletion owner needs.
        let plan = plan_for(runtime, codes.shape(), step, false).await?;
        let remaining = crate::indexing::write_slice::delete_tensor_with_plan_in_context(
            runtime, codes, &plan, &rhs,
        )?;
        return publish_codes(runtime, object, code_tensor(remaining, context)?, context);
    }
    let plan = plan_for(runtime, codes.shape(), step, true).await?;
    // An empty character vector names no category: it assigns undefined.
    let rhs = match rhs {
        Value::CharArray(text) if text.rows * text.cols == 0 => Value::String(String::new().into()),
        rhs => rhs,
    };
    let (union, mut parts) = categorical_union_codes(
        &[Value::Object(object), rhs],
        context,
        UnionMode::AssignInto,
    )?;
    let (Some(rhs_codes), Some(Value::Tensor(target_codes))) = (parts.pop(), parts.pop()) else {
        return Err(invalid_variable(format!(
            "{context}: categorical assignment planned no target codes"
        )));
    };
    let assigned = crate::indexing::write_slice::assign_tensor_with_plan_in_context(
        runtime,
        target_codes,
        &plan,
        &rhs_codes,
    )
    .await?;
    let assigned = code_tensor(assigned, context)?;
    // Codes start at 1; growth fills the gap with 0, which is undefined.
    let data = assigned
        .as_f64_slice()
        .ok_or_else(|| invalid_variable(format!("{context}: categorical codes must be double")))?
        .iter()
        .map(|&code| if code == 0.0 { f64::NAN } else { code })
        .collect();
    let assigned = Tensor::new(data, assigned.shape().to_vec()).map_err(invalid_variable)?;
    categorical_concat_finish(union, Value::Tensor(assigned))
}
