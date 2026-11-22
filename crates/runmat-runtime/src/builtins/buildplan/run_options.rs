//! Decode the ordinary flattened name-value arguments for selected Plan.run.

use super::error;
use crate::call::FunctionArgumentView;
use crate::context::{decode_task_names, RuntimeBuildPlanRunOptions};
use crate::{BuiltinResult, RuntimeError};
use runmat_value::{NumericScalar, Value};

pub(super) fn parse(
    arguments: FunctionArgumentView<'_>,
) -> BuiltinResult<(Vec<String>, RuntimeBuildPlanRunOptions)> {
    // The receiver is always present. An odd suffix has one explicit task
    // selection followed by pairs. An even suffix may also be the unsupported
    // taskName/taskArgs form; do not guess when its first pair could be one.
    let explicit = arguments.len().saturating_sub(1) % 2 == 1;
    let requested = if explicit {
        let names = decode_task_names(&arguments[1], "taskName")?;
        if names.is_empty() {
            return Err(error(
                "RunMat:buildplan:InvalidRunInput",
                "omit taskName for default tasks or supply at least one task name",
            ));
        }
        names
    } else {
        Vec::new()
    };
    let first_pair = 1 + usize::from(explicit);
    let mut skip = None;
    let mut continue_on_failure = None;
    for index in (first_pair..arguments.len()).step_by(2) {
        let name = crate::builtins::common::validation::value_text_scalar_string(&arguments[index])
            .ok_or_else(unavailable)?;
        let value = &arguments[index + 1];
        if name.eq_ignore_ascii_case("Skip") {
            if !explicit && index == first_pair && matches!(value, Value::Cell(_)) {
                return Err(error(
                    "RunMat:buildplan:AmbiguousRunOptions",
                    "use a string vector for the first Skip option, or supply taskName before a cell Skip option",
                ));
            }
            if skip.is_some() {
                return Err(duplicate("Skip"));
            }
            skip = Some(decode_task_names(value, "Skip")?);
        } else if name.eq_ignore_ascii_case("ContinueOnFailure") {
            if continue_on_failure.is_some() {
                return Err(duplicate("ContinueOnFailure"));
            }
            continue_on_failure = Some(continue_flag(value).ok_or_else(|| {
                error(
                    "RunMat:buildplan:InvalidRunInput",
                    "ContinueOnFailure requires a logical scalar or numeric 0 or 1",
                )
            })?);
        } else {
            return Err(unavailable());
        }
    }
    Ok((
        requested,
        RuntimeBuildPlanRunOptions {
            skip: skip.unwrap_or_default(),
            continue_on_failure: continue_on_failure.unwrap_or_default(),
        },
    ))
}

fn unavailable() -> RuntimeError {
    error(
        "RunMat:buildplan:RunOptionsUnavailable",
        "the selected Plan.run accepts Skip and ContinueOnFailure but does not accept task arguments",
    )
}

fn duplicate(name: &'static str) -> RuntimeError {
    crate::build_runtime_error(format!("Plan.run option {name} may appear only once"))
        .with_identifier("RunMat:buildplan:InvalidRunInput")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}

fn continue_flag(value: &Value) -> Option<bool> {
    fn integer(value: &runmat_value::IntValue) -> Option<bool> {
        match value.try_to_u64()? {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        }
    }
    fn real(value: f64) -> Option<bool> {
        match value {
            0.0 => Some(false),
            1.0 => Some(true),
            _ => None,
        }
    }
    match value {
        Value::Bool(value) => Some(*value),
        Value::Num(value) => real(*value),
        Value::Int(value) => integer(value),
        Value::LogicalArray(array) if array.len() == 1 => match array.data[0] {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        },
        Value::Tensor(array) if array.len() == 1 => match array.numeric_value_at(0)? {
            NumericScalar::F64(value) => real(value),
            NumericScalar::F32(value) => real(f64::from(value)),
            value => integer(&value.into_int_value()?),
        },
        _ => None,
    }
}
