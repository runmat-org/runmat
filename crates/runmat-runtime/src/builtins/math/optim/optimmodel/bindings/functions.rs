//! Numerical method bindings grouped by their actual mathematical domains.
pub(crate) mod concatenate;
pub(crate) mod elementary;
pub(crate) mod hyperbolic;
pub(crate) mod reductions;

use super::*;

async fn elementwise(
    entry: &'static runmat_builtins::BuiltinCatalogEntry,
    runtime: Option<RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    use runmat_builtins::OptimizationOperand as Operand;
    validate(entry, runtime.as_ref())?;
    let policy = policy(entry);
    let args = args.view();
    let operand = match args.iter().next() {
        None => Operand::Unknown,
        Some(Value::Num(_) | Value::Int(_) | Value::Tensor(_)) => Operand::RealNumeric,
        Some(Value::SparseTensor(value))
            if value.numeric_dtype().is_some() && !value.is_complex() =>
        {
            Operand::RealNumeric
        }
        Some(Value::Object(value)) => Operand::Object(value.class_name()),
        _ => Operand::Unsupported,
    };
    let function = operand
        .elementwise_function(entry, args.len())
        .map_err(|message| policy.invalid(message))?;
    let mut cooperation = policy.cooperation(runtime.as_ref()).await?;
    super::super::functions::builtin(
        function,
        args.len(),
        super::super::functions::FunctionRole::Ordinary,
        args,
        policy,
        &mut cooperation,
    )
    .await
}
