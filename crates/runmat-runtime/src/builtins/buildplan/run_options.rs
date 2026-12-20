//! Decode authored Plan.run options and the unambiguous legacy forms.

use super::error;
use crate::call::BuiltinArguments;
use crate::context::{
    decode_task_names, RuntimeBuildPlanRunOptions, RuntimeBuildTaskArguments, RuntimeContext,
};
use crate::{BuiltinResult, RuntimeError};
use runmat_value::{NumericScalar, Value};

pub(super) fn parse(
    arguments: &BuiltinArguments,
    runtime: &RuntimeContext,
) -> BuiltinResult<(Vec<String>, RuntimeBuildPlanRunOptions)> {
    let authored = arguments.authored_arguments()?;
    let arguments = arguments.view();
    let first_pair = if let Some(authored) = authored {
        let positions = authored.named_pair_starts();
        let width = positions.len().checked_mul(2).ok_or_else(unavailable)?;
        let start = arguments.len().checked_sub(width).ok_or_else(unavailable)?;
        // After the selected Plan, the only positional inputs are taskName
        // and its optional taskArgs. Authored options form a distinct suffix.
        if !(1..=3).contains(&start) || !positions.eq((start..arguments.len()).step_by(2)) {
            return Err(unavailable());
        }
        start
    } else {
        // Older native artifacts and value-only embedding calls do not have
        // source positions. Preserve the unambiguous historical forms.
        1 + arguments.len().saturating_sub(1) % 2
    };
    let explicit = first_pair > 1;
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
    let mut skip = None;
    let mut continue_on_failure = None;
    for index in (first_pair..arguments.len()).step_by(2) {
        let name = crate::builtins::common::validation::value_text_scalar_string(&arguments[index])
            .ok_or_else(unavailable)?;
        let value = &arguments[index + 1];
        if name.eq_ignore_ascii_case("Skip") {
            if authored.is_none()
                && !explicit
                && index == first_pair
                && matches!(value, Value::Cell(_))
            {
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
    let task_arguments = if first_pair == 3 {
        Some(RuntimeBuildTaskArguments::retain(
            runtime,
            &arguments[2],
            requested.len(),
        )?)
    } else {
        None
    };
    Ok((
        requested,
        RuntimeBuildPlanRunOptions {
            skip: skip.unwrap_or_default(),
            continue_on_failure: continue_on_failure.unwrap_or_default(),
            task_arguments,
            verbosity: Default::default(),
            // Plan.run has no Parallel option (R2026a run reference).
            parallel: false,
        },
    ))
}

fn unavailable() -> RuntimeError {
    error(
        "RunMat:buildplan:RunOptionsUnavailable",
        "the selected Plan.run requires explicit name-value options after the positional task inputs",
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

#[cfg(test)]
mod tests;
