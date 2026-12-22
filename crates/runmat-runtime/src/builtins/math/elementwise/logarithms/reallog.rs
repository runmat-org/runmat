//! Validate the real logarithm domain before evaluating any table column.
use super::operation::LogarithmOperation;
use crate::context::RuntimeContext;
use crate::execution::{RootedValue, RootedValueLease};
use crate::BuiltinResult;
use runmat_value::Value;

async fn validate(input: &Value) -> BuiltinResult<()> {
    let host;
    let value = if matches!(input, Value::GpuTensor(_)) {
        host = crate::gather_if_needed_async(input).await?;
        &host
    } else {
        input
    };
    let negative = match value {
        Value::Num(x) => *x < 0.,
        Value::Tensor(t) if t.integer_storage().is_none() => {
            t.as_f64_slice().is_some_and(|v| v.iter().any(|&x| x < 0.))
                || t.as_f32_slice().is_some_and(|v| v.iter().any(|&x| x < 0.))
        }
        Value::SparseTensor(t)
            if !t.is_logical() && !t.is_complex() && t.integer_storage().is_none() =>
        {
            t.as_f64_slice().is_some_and(|v| v.iter().any(|&x| x < 0.))
                || t.as_f32_slice().is_some_and(|v| v.iter().any(|&x| x < 0.))
        }
        _ => return Err(error("expected real single or double input")),
    };
    if negative {
        return Err(error("input contains a negative value"));
    }
    Ok(())
}

fn error(message: &str) -> crate::RuntimeError {
    crate::build_runtime_error(format!("reallog: {message}"))
        .with_builtin("reallog")
        .with_identifier("RunMat:reallog:InvalidInput")
        .build()
}

#[runmat_macros::runtime_builtin(
    name = "reallog",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::elementwise::logarithms::reallog"
)]
pub(super) async fn reallog_builtin(
    runtime: Option<RuntimeContext>,
    value: Value,
) -> BuiltinResult<RootedValue> {
    let _input = RootedValueLease::for_values(std::iter::once(&value))
        .map_err(|e| e.into_runtime_error())?;
    crate::output_count::validate_fixed_outputs(
        &runmat_builtins::REALLOG_DESCRIPTOR,
        &runmat_builtins::REALLOG_ERRORS[1],
        "reallog",
    )?;
    match &value {
        Value::Object(obj) if crate::builtins::table::is_tabular_object(obj) => {
            let vars =
                crate::builtins::table::table_variables(obj).map_err(|e| error(e.message()))?;
            for (_, column) in &vars.fields {
                validate(column).await?;
            }
        }
        v => validate(v).await?,
    }
    super::engine::execute(runtime.as_ref(), LogarithmOperation::Natural, value).await
}
