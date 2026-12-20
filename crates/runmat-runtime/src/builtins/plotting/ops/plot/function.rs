//! Real function and parametric curve sampling for fplot.
use super::*;
use crate::builtins::common::{
    mapped_callable::{split_outputs, CallableCallError, MappedCallable},
    tensor::scalar_f64_from_host_value,
    validation::value_text_scalar_string,
};
use crate::call::BuiltinArguments;
use crate::context::RuntimeContext;

fn invalid(message: impl std::fmt::Display) -> RuntimeError {
    build_runtime_error(format!("fplot: {message}"))
        .with_builtin("fplot")
        .with_identifier("RunMat:fplot:InvalidInput")
        .build()
}
fn handle(value: &Value) -> bool {
    matches!(
        value,
        Value::Closure(_)
            | Value::FunctionHandle(_)
            | Value::BoundFunctionHandle(_)
            | Value::ExternalFunctionHandle(_)
    )
}
async fn sample(
    runtime: Option<&RuntimeContext>,
    f: &MappedCallable,
    t: &Value,
    n: usize,
) -> BuiltinResult<Vec<f64>> {
    let args = BuiltinArguments::from_borrowed(std::slice::from_ref(t), runtime)?;
    let result = f
        .invoke_retained(runtime, args, 1)
        .await
        .map_err(|e| match e {
            CallableCallError::Runtime(error) => error,
            CallableCallError::UndefinedExternal { identity } => {
                invalid(crate::call::identity::undefined_callable_message(&identity))
            }
            CallableCallError::SemanticUnavailable { function, .. } => {
                invalid(format!("unavailable function {function}"))
            }
        })?;
    let out = split_outputs(result, 1)?.ok_or_else(|| invalid("expected one function result"))?;
    let y = crate::gather_if_needed_async(out[0].value()).await?;
    match y {
        Value::Tensor(v) if v.len() == n && v.shape().iter().filter(|&&x| x > 1).count() == 1 => {
            Ok(v.materialize_f64())
        }
        other => scalar_f64_from_host_value(&other)
            .map_err(invalid)?
            .map(|x| vec![x; n])
            .ok_or_else(|| invalid("expected one real value per sample")),
    }
}
#[runtime_builtin(
    name = "fplot",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::plot::function"
)]
pub async fn fplot_builtin(
    runtime: Option<RuntimeContext>,
    args: BuiltinArguments,
) -> BuiltinResult<Value> {
    let runtime = runtime.as_ref();
    let count = crate::output_count::current_output_count_in(runtime).unwrap_or(1);
    if count > 2 || args.is_empty() {
        return Err(invalid("expected a function and at most two outputs"));
    }
    let mut args = args.iter().peekable();
    let mut render = Vec::new();
    if matches!(args.peek(), Some(Value::Num(_) | Value::Tensor(_))) {
        render.push(args.next().unwrap().clone());
    }
    let parse = |v: &Value| {
        MappedCallable::parse(v.clone()).map_err(|_| invalid("expected function handle"))
    };
    let first = parse(args.next().ok_or_else(|| invalid("missing function"))?)?;
    let second = args.next_if(|v| handle(v)).map(parse).transpose()?;
    let (lo, hi) =
        if let Some(Value::Tensor(limits)) = args.next_if(|v| matches!(v, Value::Tensor(_))) {
            let limits = limits.materialize_f64();
            match limits.as_slice() {
                [a, b] if a.is_finite() && b.is_finite() && a < b => (*a, *b),
                _ => return Err(invalid("expected two increasing finite endpoints")),
            }
        } else {
            (-5., 5.)
        };
    let mut n = 23usize;
    let mut style = Vec::new();
    while let Some(v) = args.next() {
        if value_text_scalar_string(v).is_some_and(|s| s.eq_ignore_ascii_case("MeshDensity")) {
            let x = scalar_f64_from_host_value(
                args.next().ok_or_else(|| invalid("missing MeshDensity"))?,
            )
            .map_err(invalid)?
            .unwrap_or(f64::NAN);
            if !(2.0..=1_000_000.0).contains(&x) || x.fract() != 0. {
                return Err(invalid("expected integer MeshDensity in [2,1000000]"));
            }
            n = x as usize;
        } else {
            style.push(v.clone());
        }
    }
    crate::context::host_allocation::require_unbounded_workspace(
        runtime,
        "fplot",
        "curve sampling requires host storage",
    )?;
    let grid = (0..n)
        .map(|i| {
            let w = i as f64 / (n - 1) as f64;
            (1. - w) * lo + w * hi
        })
        .collect::<Vec<_>>();
    let row = |v| {
        Tensor::new(v, vec![1, n])
            .map(Value::Tensor)
            .map_err(invalid)
    };
    let t = row(grid)?;
    let curve = row(sample(runtime, &first, &t, n).await?)?;
    let (x, y) = if let Some(other) = second {
        (curve, row(sample(runtime, &other, &t, n).await?)?)
    } else {
        (t, curve)
    };
    if count == 2 {
        return Ok(Value::output_list(vec![x, y]));
    }
    render.extend([x, y]);
    render.extend(style);
    let args = BuiltinArguments::from_borrowed(&render, runtime)?;
    Box::pin(plot_handles_with_runtime(runtime, args))
        .await
        .map(line_handles_value)
}
