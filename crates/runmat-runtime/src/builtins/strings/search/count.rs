use crate::builtins::strings::common::{
    text_match::{self, Matcher, TextArray, Work},
    TextInput,
};
use crate::call::BuiltinArguments;
use crate::context::host_allocation::{HostAllocationError, HostAllocationPlan};
use crate::context::RuntimeContext;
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
    let mut work = Work::new(NAME, runtime)?;
    let ignore_case = ignore_case(&rest, &work)?;
    if let Value::Object(object) = &text {
        if object.is_class(runmat_types::standard::MISSING) {
            Matcher::new(&pattern, ignore_case, &mut work).await?;
            work.check()?;
            return Ok(Value::Num(0.0));
        }
        if object.is_class(runmat_types::standard::TALL) {
            // Validate the pattern now; the tall plan retains it for gather.
            Matcher::new(&pattern, ignore_case, &mut work).await?;
            return crate::builtins::table::builtins::count_tall(
                runtime,
                object,
                pattern,
                ignore_case,
            );
        }
    }
    let text = TextArray::new(NAME, &text)?;
    let mut pattern = Matcher::new(&pattern, ignore_case, &mut work).await?;
    if text.len == 1 {
        let subject = text.at_selected(0, &work)?;
        let number = count_matches(&mut pattern, subject.as_ref(), &mut work).await?;
        work.check()?;
        return Ok(Value::Num(number));
    }

    let retained = HostAllocationPlan::retained_tensor_bytes(NumericDType::F64, text.shape)
        .map_err(|source| allocation(runtime, source))?;
    let plan =
        HostAllocationPlan::new(0, retained).map_err(|source| allocation(runtime, source))?;
    let receipt = work.admit(plan)?;
    let tensor = if let Some(receipt) = receipt {
        let active =
            runtime.ok_or_else(|| allocation(runtime, HostAllocationError::StaleAuthority))?;
        let mut output = receipt
            .exact_output_tensor(active, NumericDType::F64, text.shape)
            .map_err(|source| allocation(runtime, source))?;
        fill(
            output.as_f64_slice_mut().expect("count output is double"),
            &text,
            &mut pattern,
            &mut work,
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
        fill(&mut values, &text, &mut pattern, &mut work).await?;
        work.check()?;
        Tensor::new(values, text.shape.to_vec()).map_err(|source| invalid(&source))?
    };
    work.check()?;
    Ok(Value::Tensor(tensor))
}

fn ignore_case(rest: &BuiltinArguments, work: &Work<'_>) -> BuiltinResult<bool> {
    if rest.is_empty() {
        return Ok(false);
    }
    if rest.len() != 2 {
        return Err(invalid("expected at most one IgnoreCase name-value pair"));
    }
    let name = work.scalar_text(&rest[0])?;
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
    pattern: &mut Matcher<'_>,
    work: &mut Work<'_>,
) -> BuiltinResult<()> {
    for (index, slot) in output.iter_mut().enumerate() {
        let subject = text.at_selected(index, work)?;
        *slot = count_matches(pattern, subject.as_ref(), work).await?;
        work.checkpoint(1).await?;
    }
    Ok(())
}

async fn count_matches(
    pattern: &mut Matcher<'_>,
    subject: Option<&TextInput<'_>>,
    work: &mut Work<'_>,
) -> BuiltinResult<f64> {
    let Some(subject) = subject else {
        return Ok(0.0);
    };
    let mut count = 0usize;
    pattern
        .visit(subject.as_str(), work, |_| {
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
        assert_eq!(
            count(
                Value::String(runmat_value::StringElement::Missing),
                Value::from("a"),
                vec![]
            )
            .unwrap(),
            Value::Num(0.)
        );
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
                block_on(Matcher::new(
                    &literal,
                    false,
                    &mut Work::new(NAME, None).unwrap()
                ))
                .unwrap(),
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

    struct Finite(crate::context::host_effect::ManagedHostEffectLedger);
    impl crate::context::RuntimeParallelService for Finite {
        fn supports(&self, _: crate::context::ParallelCapability) -> bool {
            false
        }
        fn placement_resources(&self) -> crate::context::RuntimeParallelResources {
            let snapshot = self.0.snapshot();
            crate::context::RuntimeParallelResources {
                memory_available_bytes: Some(snapshot.free_bytes()),
                epoch: snapshot.epoch,
                ..Default::default()
            }
        }
        fn managed_host_effect_ledger(
            &self,
        ) -> Option<crate::context::host_effect::ManagedHostEffectLedger> {
            Some(self.0.clone())
        }
    }

    fn finite(
        bytes: u64,
    ) -> (
        crate::context::host_effect::ManagedHostEffectLedger,
        RuntimeContext,
    ) {
        let ledger = crate::context::host_effect::ManagedHostEffectLedger::new(bytes);
        let runtime = RuntimeContext::new(std::rc::Rc::new(
            crate::execution::RuntimeExecutionService::new(),
        ))
        .with_service_ports(
            crate::context::RuntimeServicePorts::default()
                .with_parallel(std::rc::Rc::new(Finite(ledger.clone()))),
        );
        (ledger, runtime)
    }

    fn call(runtime: &RuntimeContext, name: &str, args: &[Value]) -> BuiltinResult<Value> {
        block_on(crate::call_builtin_async_in_context(runtime, name, args))
            .map(|value| value.value().clone())
    }

    #[test]
    fn finite_sessions_count_and_extract_general_regular_expressions() {
        let (ledger, runtime) = finite(8 << 20);
        finite_count_and_extract_cases(&runtime);
        assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    }

    fn finite_count_and_extract_cases(runtime: &RuntimeContext) {
        let runtime = runtime.clone();
        let subjects = Value::StringArray(
            StringArray::new(
                vec!["A1 b22 C333".into(), "x9y".into(), "none".into()],
                vec![1, 3],
            )
            .unwrap(),
        );
        let regexp = call(&runtime, "regexpPattern", &[Value::from(r"[a-z]\d+")]).unwrap();
        let ignore = [Value::from("IgnoreCase"), Value::Bool(true)];
        let counted = call(&runtime, "count", &[subjects.clone(), regexp.clone()]).unwrap();
        let Value::Tensor(counted) = counted else {
            panic!("array count")
        };
        assert_eq!(counted.as_f64_slice().unwrap(), &[1.0, 1.0, 0.0]);
        let mut args = vec![subjects.clone(), regexp.clone()];
        args.extend(ignore.iter().cloned());
        let Value::Tensor(counted) = call(&runtime, "count", &args).unwrap() else {
            panic!("array count")
        };
        assert_eq!(counted.as_f64_slice().unwrap(), &[3.0, 1.0, 0.0]);

        // Composition with a typed Pattern and a lettersPattern-style regex
        // source also runs in the finite session.
        let letters = call(&runtime, "lettersPattern", &[]).unwrap();
        let digits = call(&runtime, "digitsPattern", &[]).unwrap();
        let composed = block_on(
            crate::object::dispatch::call_rhs_object_operator_method_ordered_in_context(
                &runtime, letters, digits, "plus",
            ),
        )
        .expect("finite Pattern composition");
        let Value::Tensor(counted) = call(
            &runtime,
            "count",
            &[subjects.clone(), composed.value().clone()],
        )
        .unwrap() else {
            panic!("array count")
        };
        assert_eq!(counted.as_f64_slice().unwrap(), &[3.0, 1.0, 0.0]);

        let one = Value::from("A1 b22 C333");
        let Value::String(found) = call(&runtime, "extract", &[one, regexp.clone()]).unwrap()
        else {
            panic!("one string match")
        };
        assert_eq!(found.as_str(), Some("b22"));
        let Value::StringArray(found) = call(
            &runtime,
            "extract",
            &[Value::from("x9y q1"), composed.value().clone()],
        )
        .unwrap() else {
            panic!("string matches")
        };
        assert_eq!(
            found
                .data()
                .iter()
                .map(|text| text.as_str())
                .collect::<Vec<_>>(),
            [Some("x9"), Some("q1")]
        );
    }

    #[test]
    fn finite_regex_admission_denial_reports_an_allocation_failure() {
        let (ledger, runtime) = finite(64 * 1024);
        let regexp = call(&runtime, "regexpPattern", &[Value::from(r"[a-z]\d+")]).unwrap();
        let error = call(&runtime, "count", &[Value::from("a1"), regexp])
            .expect_err("the scratch peak exceeds the session");
        assert_eq!(error.identifier(), Some("RunMat:count:AllocationFailed"));
        assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    }
}
