use crate::builtins::common::shape::effective_rank;
use crate::builtins::strings::common::{scalar_text_input, TextInput};
use crate::builtins::strings::core::compat::pattern_regex;
use crate::call::BuiltinArguments;
use crate::context::host_allocation::{
    host_allocation_runtime_error, require_unbounded_workspace, HostAllocationError,
    HostAllocationPlan, HostAllocationReceipt,
};
use crate::context::RuntimeContext;
use crate::execution::CpuCooperationBudget;
use crate::{BuiltinResult, GpuGatherRetry, RuntimeError};
use regex::{Regex, RegexBuilder};
use runmat_value::{NumericDType, Tensor, Value};

const NAME: &str = "count";
const SCALAR: &[usize] = &[1, 1];

#[runmat_macros::runtime_builtin(
    name = "count",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::strings::search::count"
)]
async fn count_builtin(
    runtime: Option<RuntimeContext>,
    text: Value,
    pattern: Value,
    rest: BuiltinArguments,
) -> BuiltinResult<Value> {
    let runtime = runtime.as_ref();
    if crate::output_count::current_output_count_in(runtime).is_some_and(|n| n > 1) {
        return Err(invalid("expected at most one output"));
    }
    let owner = HostAllocationReceipt::capture_owner(runtime)
        .map_err(|source| allocation(runtime, source))?;
    let ignore_case = ignore_case(&rest, runtime)?;
    let text = TextArray::new(&text)?;
    let pattern = Matcher::new(&pattern, ignore_case, runtime)?;
    let mut budget = runtime.map(RuntimeContext::cpu_cooperation);
    if text.len == 1 {
        let subject = text.at(0, runtime)?;
        let number = pattern
            .count(subject.as_ref(), &mut budget, runtime)
            .await?;
        if let (Some(owner), Some(runtime)) = (&owner, runtime) {
            owner
                .check(runtime)
                .map_err(|source| allocation(Some(runtime), source))?;
        }
        return Ok(Value::Num(number));
    }

    let retained = HostAllocationPlan::retained_tensor_bytes(NumericDType::F64, text.shape)
        .map_err(|source| allocation(runtime, source))?;
    let plan =
        HostAllocationPlan::new(0, retained).map_err(|source| allocation(runtime, source))?;
    let receipt = HostAllocationReceipt::admit(runtime, plan)
        .map_err(|source| allocation(runtime, source))?;
    let tensor = if let Some(receipt) = receipt {
        let active =
            runtime.ok_or_else(|| allocation(runtime, HostAllocationError::StaleAuthority))?;
        let mut output = receipt
            .exact_output_tensor(active, NumericDType::F64, text.shape)
            .map_err(|source| allocation(runtime, source))?;
        fill(
            output.as_f64_slice_mut().expect("count output is double"),
            &text,
            &pattern,
            &mut budget,
            runtime,
        )
        .await?;
        receipt
            .checkpoint(active)
            .map_err(|source| allocation(runtime, source))?;
        output
            .into_tensor()
            .map_err(|source| allocation(runtime, source.into()))?
    } else {
        let mut values = runmat_value::exact_capacity_vec(text.len)
            .map_err(|source| allocation(runtime, source.into()))?;
        values.resize(text.len, 0.0);
        fill(&mut values, &text, &pattern, &mut budget, runtime).await?;
        require_unbounded_workspace(
            runtime,
            NAME,
            "host allocation policy changed during counting",
        )?;
        Tensor::new(values, text.shape.to_vec()).map_err(|source| invalid(&source))?
    };
    Ok(Value::Tensor(tensor))
}

fn ignore_case(rest: &BuiltinArguments, runtime: Option<&RuntimeContext>) -> BuiltinResult<bool> {
    if rest.is_empty() {
        return Ok(false);
    }
    if rest.len() != 2 {
        return Err(invalid("expected at most one IgnoreCase name-value pair"));
    }
    let name = as_scalar_text(&rest[0], runtime)?;
    if !name.is_some_and(|name| name.as_str().eq_ignore_ascii_case("IgnoreCase")) {
        return Err(invalid("the only supported option is IgnoreCase"));
    }
    match &rest[1] {
        Value::Bool(value) => Ok(*value),
        Value::LogicalArray(value) if value.data.len() == 1 => Ok(value.data[0] != 0),
        _ => Err(invalid("IgnoreCase must be a logical scalar")),
    }
}

fn as_scalar_text<'a>(
    value: &'a Value,
    runtime: Option<&RuntimeContext>,
) -> BuiltinResult<Option<TextInput<'a>>> {
    match value {
        Value::String(_) => {}
        Value::StringArray(array) if array.data().len() == 1 => {}
        Value::CharArray(array) if array.rows <= 1 && effective_rank(array.shape()) <= 2 => {}
        _ => return Err(invalid("expected a string scalar or character vector")),
    }
    scalar_text_input(value, runtime, |active, source| {
        allocation(Some(active), source)
    })
}

struct TextArray<'a> {
    value: &'a Value,
    shape: &'a [usize],
    len: usize,
}

impl<'a> TextArray<'a> {
    fn new(value: &'a Value) -> BuiltinResult<Self> {
        let (shape, len) = match value {
            Value::String(_) => (SCALAR, 1),
            Value::CharArray(chars) if chars.rows <= 1 && effective_rank(chars.shape()) <= 2 => {
                (SCALAR, 1)
            }
            Value::StringArray(array) => (array.shape(), array.data().len()),
            Value::Cell(array) => (array.shape(), array.data().len()),
            _ => {
                return Err(invalid(
                    "expected a string array, character vector, or cell array of character vectors",
                ))
            }
        };
        Ok(Self { value, shape, len })
    }

    fn at(
        &self,
        index: usize,
        runtime: Option<&RuntimeContext>,
    ) -> BuiltinResult<Option<TextInput<'a>>> {
        match self.value {
            Value::StringArray(array) => Ok(array.data()[index].as_str().map(TextInput::Borrowed)),
            Value::Cell(array) => {
                let value = array
                    .get_column_major(index)
                    .ok_or_else(|| invalid("invalid cell storage"))?;
                if !matches!(value, Value::CharArray(_)) {
                    return Err(invalid("every cell must contain a character vector"));
                }
                as_scalar_text(value, runtime)
            }
            value => as_scalar_text(value, runtime),
        }
    }
}

enum Matcher<'a> {
    Literal(Option<TextInput<'a>>),
    Regex(Option<Regex>),
}

impl<'a> Matcher<'a> {
    fn new(
        pattern: &'a Value,
        ignore_case: bool,
        runtime: Option<&RuntimeContext>,
    ) -> BuiltinResult<Self> {
        let regular_pattern = matches!(pattern, Value::Object(object) if object.is_class(runmat_types::standard::PATTERN))
            || matches!(pattern, Value::ObjectArray(array) if array.class_name().is(runmat_types::standard::PATTERN));
        let text = if regular_pattern {
            None
        } else {
            Some(TextArray::new(pattern)?)
        };
        if let Some(text) = &text {
            if text.len == 1 && !ignore_case {
                return Ok(Self::Literal(text.at(0, runtime)?));
            }
            if text.len == 0 {
                return Ok(Self::Literal(None));
            }
        }
        require_unbounded_workspace(
            runtime,
            NAME,
            "pattern compilation requires an unbounded regex workspace",
        )?;
        let mut expression = String::new();
        let mut any = false;
        let mut append = |fragment: &str| {
            if any {
                expression.push('|');
            }
            any = true;
            expression.push_str("(?:");
            expression.push_str(fragment);
            expression.push(')');
        };
        if let Some(text) = &text {
            for index in 0..text.len {
                if let Some(text) = text.at(index, runtime)? {
                    append(&regex::escape(text.as_str()));
                }
            }
        } else if let Value::ObjectArray(array) = pattern {
            for value in array.data() {
                append(&pattern_regex(value, NAME)?);
            }
        } else {
            append(&pattern_regex(pattern, NAME)?);
        }
        if !any {
            return Ok(Self::Regex(None));
        }
        let regex = RegexBuilder::new(&expression)
            .case_insensitive(ignore_case)
            .build()
            .map_err(|source| {
                crate::build_runtime_error("count: invalid search pattern")
                    .with_builtin(NAME)
                    .with_identifier("RunMat:count:InvalidArgument")
                    .with_source(source)
                    .build()
            })?;
        Ok(Self::Regex(Some(regex)))
    }

    async fn count(
        &self,
        subject: Option<&TextInput<'_>>,
        budget: &mut Option<CpuCooperationBudget>,
        runtime: Option<&RuntimeContext>,
    ) -> BuiltinResult<f64> {
        let Some(subject) = subject else {
            return Ok(f64::NAN);
        };
        let subject = subject.as_str();
        let mut count = 0usize;
        match self {
            Self::Literal(Some(pattern)) => {
                let pattern = pattern.as_str();
                let mut resume = 0;
                if pattern.is_empty() {
                    count = 1;
                }
                for (index, (offset, _)) in subject.char_indices().enumerate() {
                    if index.is_multiple_of(256) {
                        checkpoint(budget, runtime, 256).await?;
                    }
                    if offset >= resume && subject[offset..].starts_with(pattern) {
                        count += 1;
                        resume = offset + pattern.len();
                    }
                }
            }
            Self::Regex(Some(regex)) => {
                require_unbounded_workspace(
                    runtime,
                    NAME,
                    "regex counting requires an unbounded workspace",
                )?;
                for (index, _match) in regex.find_iter(subject).enumerate() {
                    if index.is_multiple_of(256) {
                        checkpoint(budget, runtime, 256).await?;
                        require_unbounded_workspace(
                            runtime,
                            NAME,
                            "regex counting requires an unbounded workspace",
                        )?;
                    }
                    count += 1;
                }
            }
            Self::Literal(None) | Self::Regex(None) => {}
        }
        Ok(count as f64)
    }
}

async fn fill(
    output: &mut [f64],
    text: &TextArray<'_>,
    pattern: &Matcher<'_>,
    budget: &mut Option<CpuCooperationBudget>,
    runtime: Option<&RuntimeContext>,
) -> BuiltinResult<()> {
    for (index, slot) in output.iter_mut().enumerate() {
        let subject = text.at(index, runtime)?;
        *slot = pattern.count(subject.as_ref(), budget, runtime).await?;
        checkpoint(budget, runtime, 1).await?;
    }
    Ok(())
}

async fn checkpoint(
    budget: &mut Option<CpuCooperationBudget>,
    runtime: Option<&RuntimeContext>,
    work: u64,
) -> BuiltinResult<()> {
    if let Some(budget) = budget {
        budget
            .checkpoint(work)
            .await
            .map_err(|source| source.into_runtime_error_in_context(runtime))?;
    }
    Ok(())
}

fn invalid(message: &str) -> RuntimeError {
    crate::build_runtime_error(format!("{NAME}: {message}"))
        .with_builtin(NAME)
        .with_identifier("RunMat:count:InvalidArgument")
        .with_gpu_gather_retry(GpuGatherRetry::Never)
        .build()
}

fn allocation(runtime: Option<&RuntimeContext>, cause: HostAllocationError) -> RuntimeError {
    host_allocation_runtime_error(
        runtime,
        "RunMat:count:AllocationFailed",
        "count: could not allocate text or results",
        cause,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builtins::common::test_support::builtin_arguments;
    use futures::executor::block_on;
    use runmat_value::{CellArray, CharArray, StringArray};

    fn count(text: Value, pattern: Value, options: Vec<Value>) -> BuiltinResult<Value> {
        block_on(count_builtin(
            None,
            text,
            pattern,
            builtin_arguments(options),
        ))
    }

    #[test]
    fn count_matches_once_and_keeps_insertions_for_an_empty_pattern() {
        for (text, pattern, expected) in [
            ("abcab", "a", 2.0),
            ("aaaaa", "aa", 2.0),
            ("", "", 1.0),
            ("a🙂", "", 3.0),
            ("x.y.z", ".", 2.0),
        ] {
            assert_eq!(
                count(Value::from(text), Value::from(pattern), vec![]).unwrap(),
                Value::Num(expected)
            );
        }
    }

    #[test]
    fn count_preserves_subject_geometry_for_text_and_pattern_alternatives() {
        let words = Value::Cell(
            CellArray::new(
                ["Blue red", "none", "blueblue", "red"]
                    .into_iter()
                    .map(|text| Value::CharArray(CharArray::new_row(text)))
                    .collect(),
                2,
                2,
            )
            .unwrap(),
        );
        let patterns = Value::StringArray(
            StringArray::new(vec!["blue".into(), "red".into()], vec![1, 2]).unwrap(),
        );
        let result = count(
            words,
            patterns,
            vec![Value::from("IgnoreCase"), Value::Bool(true)],
        )
        .unwrap();
        let Value::Tensor(result) = result else {
            panic!("array result")
        };
        assert_eq!(result.shape(), &[2, 2]);
        assert_eq!(result.as_f64_slice().unwrap(), &[2.0, 2.0, 0.0, 1.0]);
        let regex = crate::builtins::strings::core::compat::pattern_object(r"\d");
        assert_eq!(
            count(Value::from("Q7-27"), regex, vec![]).unwrap(),
            Value::Num(3.0)
        );
    }
}
