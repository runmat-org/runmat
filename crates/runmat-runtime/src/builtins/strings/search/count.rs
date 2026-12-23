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
        return Ok(f64::NAN);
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
mod tests;
