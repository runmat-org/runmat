use crate::builtins::strings::common::{
    text_match::{self, as_scalar_text, checkpoint, Matcher, TextArray},
    TextInput,
};
use crate::call::BuiltinArguments;
use crate::context::host_allocation::{
    require_unbounded_workspace, HostAllocationError, HostAllocationPlan, HostAllocationReceipt,
};
use crate::context::RuntimeContext;
use crate::execution::CpuCooperationBudget;
use crate::{BuiltinResult, RuntimeError};
use runmat_value::{NumericDType, Tensor, Value};

const NAME: &str = "count";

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
    let text = TextArray::new(NAME, &text)?;
    let pattern = Matcher::new(NAME, &pattern, ignore_case, runtime).await?;
    let mut budget = runtime.map(RuntimeContext::cpu_cooperation);
    if text.len == 1 {
        let subject = text.at(0, runtime)?;
        let number = count_matches(&pattern, subject.as_ref(), &mut budget, runtime).await?;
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
    let name = as_scalar_text(NAME, &rest[0], runtime)?;
    if !name.is_some_and(|name| name.as_str().eq_ignore_ascii_case("IgnoreCase")) {
        return Err(invalid("the only supported option is IgnoreCase"));
    }
    match &rest[1] {
        Value::Bool(value) => Ok(*value),
        Value::LogicalArray(value) if value.data.len() == 1 => Ok(value.data[0] != 0),
        _ => Err(invalid("IgnoreCase must be a logical scalar")),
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
        *slot = count_matches(pattern, subject.as_ref(), budget, runtime).await?;
        checkpoint(budget, runtime, 1).await?;
    }
    Ok(())
}

async fn count_matches(
    pattern: &Matcher<'_>,
    subject: Option<&TextInput<'_>>,
    budget: &mut Option<CpuCooperationBudget>,
    runtime: Option<&RuntimeContext>,
) -> BuiltinResult<f64> {
    let Some(subject) = subject else {
        return Ok(f64::NAN);
    };
    let mut count = 0usize;
    pattern
        .visit(NAME, subject.as_str(), budget, runtime, |_| {
            count += 1;
            Ok(())
        })
        .await?;
    Ok(count as f64)
}

fn invalid(message: &str) -> RuntimeError {
    text_match::invalid(NAME, message)
}

fn allocation(runtime: Option<&RuntimeContext>, cause: HostAllocationError) -> RuntimeError {
    text_match::allocation(NAME, runtime, cause)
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
            let literal = block_on(crate::builtins::strings::core::pattern::pattern_builtin(
                None,
                Value::from(pattern),
            ))
            .unwrap();
            assert!(matches!(
                block_on(Matcher::new(NAME, &literal, false, None)).unwrap(),
                Matcher::Literal(Some(_))
            ));
            assert_eq!(
                count(Value::from(text), literal, vec![]).unwrap(),
                Value::Num(expected)
            );
        }
        for (text, pattern) in [("KkK", "k"), ("Σσς", "σ"), ("ẞßss", "ß"), ("a🙂", "")]
        {
            let reference = regex::RegexBuilder::new(&regex::escape(pattern))
                .case_insensitive(true)
                .build()
                .unwrap();
            let expected = Value::Num(reference.find_iter(text).count() as f64);
            let literal = block_on(crate::builtins::strings::core::pattern::pattern_builtin(
                None,
                Value::from(pattern),
            ))
            .unwrap();
            for pattern in [Value::from(pattern), literal] {
                assert_eq!(
                    count(
                        Value::from(text),
                        pattern,
                        vec![Value::from("IgnoreCase"), Value::Bool(true)],
                    )
                    .unwrap(),
                    expected
                );
            }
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
