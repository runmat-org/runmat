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
    let names = runmat_builtins::builtin_catalog_entry_by_name("matlab.buildtool.Plan.run")
        .and_then(|entry| entry.descriptor.option_names(first_pair, arguments.len()))
        .ok_or_else(unavailable)?;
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
    for index in names {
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
mod tests {
    use super::*;
    use crate::execution::RootedValues;
    use runmat_types::AuthoredCallLayout;
    use runmat_value::{CellArray, CharArray};

    #[test]
    fn authored_cell_skip_differs_from_positional_task_args_and_legacy() {
        let values = || {
            RootedValues::new(vec![
                // The method has already validated the receiver.
                Value::Num(0.),
                Value::String("Skip".into()),
                Value::Cell(
                    CellArray::new(vec![Value::CharArray(CharArray::new_row("a"))], 1, 1).unwrap(),
                ),
            ])
            .unwrap()
        };
        let runtime = RuntimeContext::new(std::rc::Rc::new(
            crate::execution::RuntimeExecutionService::new(),
        ));
        let named = AuthoredCallLayout::from_syntax([true]);
        let arguments = crate::call::RootedFunctionArguments::ordinary(values())
            .with_authored_arguments(named.expand(&[1, 1]).unwrap(), 1, None)
            .unwrap();
        let builtins = BuiltinArguments::new(arguments);
        let (tasks, options) = parse(&builtins.fork(), &runtime).unwrap();
        assert!(tasks.is_empty());
        assert_eq!(options.skip, ["a"]);
        assert!(options.task_arguments.is_none());
        assert!(builtins
            .range(1..)
            .unwrap()
            .authored_arguments()
            .unwrap()
            .is_some());
        assert!(builtins.range(2..).unwrap().authored_arguments().is_err());

        let positional = AuthoredCallLayout::from_syntax([false, false, false]);
        let arguments = crate::call::RootedFunctionArguments::ordinary(values())
            .with_authored_arguments(positional.expand(&[1, 1, 1]).unwrap(), 0, None)
            .unwrap();
        let (tasks, options) = parse(&arguments.into(), &runtime).unwrap();
        assert_eq!(tasks, ["Skip"]);
        assert!(options.skip.is_empty());
        assert_eq!(options.task_arguments.unwrap().task_count(), 1);

        let with_options = AuthoredCallLayout::from_syntax([false, false, false, true]);
        let values_with_options = RootedValues::new(vec![
            Value::Num(0.),
            Value::string("compile"),
            Value::Cell(CellArray::new(vec![Value::Num(7.)], 1, 1).unwrap()),
            Value::string("Skip"),
            Value::Cell(
                CellArray::new(vec![Value::CharArray(CharArray::new_row("check"))], 1, 1).unwrap(),
            ),
        ])
        .unwrap();
        let arguments = crate::call::RootedFunctionArguments::ordinary(values_with_options)
            .with_authored_arguments(with_options.expand(&[1; 5]).unwrap(), 0, None)
            .unwrap();
        let (tasks, options) = parse(&arguments.into(), &runtime).unwrap();
        assert_eq!(tasks, ["compile"]);
        assert_eq!(options.skip, ["check"]);
        assert_eq!(options.task_arguments.unwrap().task_count(), 1);

        let error = parse(&values().into(), &runtime)
            .err()
            .expect("legacy input is ambiguous");
        assert_eq!(
            error.identifier.as_deref(),
            Some("RunMat:buildplan:AmbiguousRunOptions")
        );
    }
}
