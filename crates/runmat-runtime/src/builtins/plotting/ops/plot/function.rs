//! Real function and parametric curve sampling for fplot and fplot3.
use super::*;
use crate::builtins::common::{
    mapped_callable::{split_outputs, CallableCallError, MappedCallable},
    tensor::scalar_f64_from_host_value,
    validation::value_text_scalar_string,
};
use crate::call::BuiltinArguments;
use crate::context::RuntimeContext;

fn invalid(name: &'static str, message: impl std::fmt::Display) -> RuntimeError {
    build_runtime_error(format!("{name}: {message}"))
        .with_builtin(name)
        .with_identifier(format!("RunMat:{name}:InvalidInput"))
        .build()
}
fn handle(value: &Value) -> bool {
    matches!(
        value,
        Value::Closure(_)
            | Value::FunctionHandle(_)
            | Value::ScopedFunctionHandle(_)
            | Value::BoundFunctionHandle(_)
            | Value::ExternalFunctionHandle(_)
    )
}
async fn sample(
    name: &'static str,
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
            CallableCallError::UndefinedExternal { identity } => invalid(
                name,
                crate::call::identity::undefined_callable_message(&identity),
            ),
            CallableCallError::SemanticUnavailable { function, .. } => {
                invalid(name, format!("unavailable function {function}"))
            }
        })?;
    let out =
        split_outputs(result, 1)?.ok_or_else(|| invalid(name, "expected one function result"))?;
    let y = crate::gather_if_needed_async(out[0].value()).await?;
    match y {
        Value::Tensor(v) if v.len() == n && v.shape().iter().filter(|&&x| x > 1).count() == 1 => {
            Ok(v.materialize_f64())
        }
        other => scalar_f64_from_host_value(&other)
            .map_err(|e| invalid(name, e))?
            .map(|x| vec![x; n])
            .ok_or_else(|| invalid(name, "expected one real value per sample")),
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
    plot_curve("fplot", runtime.as_ref(), args).await
}

#[runtime_builtin(
    name = "fplot3",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::plot::function"
)]
pub async fn fplot3_builtin(
    runtime: Option<RuntimeContext>,
    args: BuiltinArguments,
) -> BuiltinResult<Value> {
    plot_curve("fplot3", runtime.as_ref(), args).await
}

async fn plot_curve(
    name: &'static str,
    runtime: Option<&RuntimeContext>,
    args: BuiltinArguments,
) -> BuiltinResult<Value> {
    let spatial = name == "fplot3";
    let count = crate::output_count::current_output_count_in(runtime).unwrap_or(1);
    if spatial && (args.len() < 3 || count > 1) {
        return Err(invalid(
            name,
            "expected three functions and at most one output",
        ));
    }
    if count > 2 || args.is_empty() {
        return Err(invalid(name, "expected a function and at most two outputs"));
    }
    let (target, data) =
        crate::builtins::plotting::op_common::split_leading_axes_arguments(args.fork(), name)?;
    let mut render = Vec::new();
    if target.is_some() {
        render.push(args[0].clone());
    }
    let mut args = data.iter().peekable();
    let parse = |v: &Value| {
        MappedCallable::parse(v.clone()).map_err(|_| invalid(name, "expected function handle"))
    };
    let mut functions = Vec::with_capacity(3);
    if spatial {
        for _ in 0..3 {
            let f = args
                .next_if(|v| handle(v))
                .ok_or_else(|| invalid(name, "expected three function handles"))?;
            functions.push(parse(f)?);
        }
    } else {
        functions.push(parse(
            args.next()
                .ok_or_else(|| invalid(name, "missing function"))?,
        )?);
        if let Some(f) = args.next_if(|v| handle(v)) {
            functions.push(parse(f)?);
        }
    }
    if args.peek().is_some_and(|value| handle(value)) {
        return Err(invalid(name, "too many function handles"));
    }
    let (lo, hi) =
        if let Some(Value::Tensor(limits)) = args.next_if(|v| matches!(v, Value::Tensor(_))) {
            let limits = limits.materialize_f64();
            match limits.as_slice() {
                [a, b] if a.is_finite() && b.is_finite() && a < b => (*a, *b),
                _ => return Err(invalid(name, "expected two increasing finite endpoints")),
            }
        } else {
            (-5., 5.)
        };
    let mut n = 23usize;
    let mut style = Vec::new();
    while let Some(v) = args.next() {
        let key = value_text_scalar_string(v)
            .ok_or_else(|| invalid(name, "expected a line specification or property name"))?;
        if key.eq_ignore_ascii_case("MeshDensity") {
            let x = scalar_f64_from_host_value(
                args.next()
                    .ok_or_else(|| invalid(name, "missing MeshDensity"))?,
            )
            .map_err(|e| invalid(name, e))?
            .unwrap_or(f64::NAN);
            if !(2.0..=1_000_000.0).contains(&x) || x.fract() != 0. {
                return Err(invalid(name, "expected integer MeshDensity in [2,1000000]"));
            }
            n = x as usize;
        } else {
            style.push(v.clone());
            if looks_like_plot_option_name(&key) {
                style.push(
                    args.next()
                        .ok_or_else(|| invalid(name, "missing property value"))?
                        .clone(),
                );
            }
        }
    }
    crate::context::host_allocation::require_unbounded_workspace(
        runtime,
        name,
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
            .map_err(|e| invalid(name, e))
    };
    let t = row(grid)?;
    let mut coordinates = Vec::with_capacity(3);
    if functions.len() == 1 {
        coordinates.push(t.clone());
    }
    for f in &functions {
        coordinates.push(row(sample(name, runtime, f, &t, n).await?)?);
    }
    if count == 2 {
        return Ok(Value::output_list(coordinates));
    }
    render.extend(coordinates);
    render.extend(style);
    let args = BuiltinArguments::from_borrowed(&render, runtime)?;
    if spatial {
        return Box::pin(crate::builtins::plotting::plot3::plot3_builtin(
            runtime.cloned(),
            args,
        ))
        .await;
    }
    Box::pin(plot_handles_with_runtime(runtime, args))
        .await
        .map(line_handles_value)
}
