//! Actual enum method entries, retaining original class/context/cancellation.
use super::*;
#[derive(Clone, Copy)]
enum Operation {
    Number,
    Text,
    Equal,
    NotEqual,
}
async fn execute(
    runtime: Option<RuntimeContext>,
    args: crate::call::BuiltinArguments,
    entry: &runmat_builtins::BuiltinCatalogEntry,
    operation: Operation,
) -> BuiltinResult<RootedValue> {
    crate::output_count::validate_bounded_outputs_in(
        entry.descriptor,
        &runmat_builtins::OPTIMPROBLEM_ERROR_INVALID_INPUT,
        entry.identity.name,
        runtime.as_ref(),
    )?;
    let policy = Policy {
        identity: entry.identity,
        invalid: &runmat_builtins::OPTIMPROBLEM_ERROR_INVALID_INPUT,
    };
    let cooperation = policy.cooperation(runtime.as_ref()).await?;
    let count = if matches!(operation, Operation::Equal | Operation::NotEqual) {
        2
    } else {
        1
    };
    if args.len() != count {
        return Err(policy.invalid("invalid termination method arity"));
    }
    let _roots = policy.roots(args.iter(), cooperation.runtime())?;
    if matches!(operation, Operation::Equal | Operation::NotEqual) {
        let value = compare(&args[0], &args[1], policy, cooperation.runtime(), operation)?;
        return RootedValue::in_optional_context(value, cooperation.runtime());
    }
    let first = super::super::exitflag::read(&args[0], policy, cooperation.runtime())?;
    let value = match operation {
        Operation::Number => Value::Num(f64::from(first.numeric())),
        Operation::Text => Value::string(crate::call::argument_text::copy_str(
            first.name(),
            cooperation.runtime(),
        )?),
        Operation::Equal | Operation::NotEqual => unreachable!("compared above"),
    };
    RootedValue::in_optional_context(value, cooperation.runtime())
}
fn character_vector(chars: &runmat_value::CharArray) -> Option<String> {
    if chars.data().is_empty() {
        return Some(String::new());
    }
    chars.row_string()
}
/// Member names a text operand gives, with its shape: a character vector or
/// string scalar names one member; string arrays and cell arrays of character
/// vectors compare element by element. Missing strings name no member.
fn text_names(value: &Value) -> Option<(Vec<Option<String>>, Vec<usize>)> {
    match value {
        Value::CharArray(chars) => Some((vec![Some(character_vector(chars)?)], vec![1, 1])),
        Value::String(text) => Some((vec![text.as_str().map(str::to_string)], vec![1, 1])),
        Value::StringArray(strings) => Some((
            strings
                .data()
                .iter()
                .map(|text| text.as_str().map(str::to_string))
                .collect(),
            strings.shape().to_vec(),
        )),
        Value::Cell(cells) => Some((
            cells
                .iter_column_major()
                .map(|element| match element {
                    Value::CharArray(chars) => character_vector(chars).map(Some),
                    _ => None,
                })
                .collect::<Option<Vec<_>>>()?,
            cells.shape().to_vec(),
        )),
        _ => None,
    }
}
/// `eq`/`ne` of termination values: two members compare by identity, and a
/// member equals a character vector or string that names it, as for every
/// enumeration (https://www.mathworks.com/help/matlab/matlab_oop/operations-on-enumerations.html).
fn compare(
    lhs: &Value,
    rhs: &Value,
    policy: Policy,
    runtime: Option<&RuntimeContext>,
    operation: Operation,
) -> BuiltinResult<Value> {
    let equal = matches!(operation, Operation::Equal);
    let member_and_text = |member: &Value, text: &Value| -> BuiltinResult<Option<Value>> {
        let Some((names, shape)) = text_names(text) else {
            return Ok(None);
        };
        let flag = super::super::exitflag::read(member, policy, runtime)?;
        let hits: Vec<u8> = names
            .iter()
            .map(|name| u8::from((name.as_deref() == Some(flag.name())) == equal))
            .collect();
        if hits.len() == 1 && shape.iter().all(|&extent| extent == 1) {
            return Ok(Some(Value::Bool(hits[0] != 0)));
        }
        runmat_value::LogicalArray::new(hits, shape)
            .map(|array| Some(Value::LogicalArray(array)))
            .map_err(|_| policy.invalid("invalid termination comparison"))
    };
    if let Some(value) = member_and_text(lhs, rhs)? {
        return Ok(value);
    }
    if let Some(value) = member_and_text(rhs, lhs)? {
        return Ok(value);
    }
    let first = super::super::exitflag::read(lhs, policy, runtime)?;
    let second = super::super::exitflag::read(rhs, policy, runtime)?;
    Ok(Value::Bool((first == second) == equal))
}
#[runmat_macros::runtime_builtin(
    name = "optim.problemdef.OptimizationExitflag.double",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::optim::optimmodel::bindings::exitflag"
)]
async fn number(
    runtime: Option<RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    execute(
        runtime,
        args,
        &runmat_builtins::OPTIMEXITFLAG_DOUBLE_CATALOG_ENTRY,
        Operation::Number,
    )
    .await
}
#[runmat_macros::runtime_builtin(
    name = "optim.problemdef.OptimizationExitflag.string",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::optim::optimmodel::bindings::exitflag"
)]
async fn text(
    runtime: Option<RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    execute(
        runtime,
        args,
        &runmat_builtins::OPTIMEXITFLAG_STRING_CATALOG_ENTRY,
        Operation::Text,
    )
    .await
}
#[runmat_macros::runtime_builtin(
    name = "optim.problemdef.OptimizationExitflag.eq",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::optim::optimmodel::bindings::exitflag"
)]
async fn equal(
    runtime: Option<RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    execute(
        runtime,
        args,
        &runmat_builtins::OPTIMEXITFLAG_EQ_CATALOG_ENTRY,
        Operation::Equal,
    )
    .await
}
#[runmat_macros::runtime_builtin(
    name = "optim.problemdef.OptimizationExitflag.ne",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::optim::optimmodel::bindings::exitflag"
)]
async fn not_equal(
    runtime: Option<RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    execute(
        runtime,
        args,
        &runmat_builtins::OPTIMEXITFLAG_NE_CATALOG_ENTRY,
        Operation::NotEqual,
    )
    .await
}
