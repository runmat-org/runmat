//! Golub-Kahan bidiagonalization with right preconditioning. The recurrence
//! keeps the search direction in the original solution coordinates.
use super::least_norm::{dims, entries, output, workspace};
use crate::builtins::math::linalg::ops::{
    callable_linear_operator::SemanticResolver, sparse_factor::SparseCompleteQr,
};
use crate::call::descriptor::RepeatableCallable;
use crate::execution::RootedValues;
use crate::{context::RuntimeContext, BuiltinResult, RuntimeError};
use num_complex::Complex64 as C;
use runmat_value::{CharArray, SparseTensor, Value};

fn error(reason: impl std::fmt::Display) -> RuntimeError {
    crate::build_runtime_error(format!("lsqr: {reason}"))
        .with_builtin("lsqr")
        .with_identifier("RunMat:lsqr:InvalidInput")
        .build()
}
fn norm(x: &[C]) -> f64 {
    x.iter().fold(0f64, |s, v| s.hypot(v.norm()))
}
fn normalize(x: &mut [C]) -> f64 {
    let n = norm(x);
    if n > 0. {
        for v in x {
            *v /= n;
        }
    }
    n
}
fn collect(v: &Value) -> BuiltinResult<Vec<C>> {
    let (rows, cols, _) = dims(v).map_err(|_| error("expected a floating point column"))?;
    if cols != 1 {
        return Err(error("expected column vector"));
    }
    let mut x = workspace(rows, 1)?;
    entries(v, rows, |i, _, z| x[i] = z).map_err(|_| error("expected a finite column"))?;
    Ok(x)
}
fn column(v: Vec<C>, single: bool) -> BuiltinResult<Value> {
    let complex = v.iter().any(|x| x.im != 0.);
    let n = v.len();
    output(v, vec![n, 1], single, complex)
}
enum Operator {
    Product {
        m: usize,
        n: usize,
        values: Vec<(usize, usize, C)>,
    },
    Inverse(usize, Box<SparseCompleteQr<faer::c64>>),
    Callback(Box<RepeatableCallable>),
}
impl Operator {
    async fn select(runtime: &RuntimeContext, v: &Value, inverse: bool) -> BuiltinResult<Self> {
        if matches!(
            v,
            Value::ScopedFunctionHandle(_)
                | Value::FunctionHandle(_)
                | Value::ExternalFunctionHandle(_)
                | Value::MethodFunctionHandle(_)
                | Value::BoundFunctionHandle(_)
                | Value::Closure(_)
        ) {
            return Ok(Self::Callback(Box::new(RepeatableCallable::select(
                runtime,
                v.clone(),
                &SemanticResolver,
            )?)));
        }
        let (m, n, _) = dims(v).map_err(|_| error("expected matrix or function handle"))?;
        if inverse {
            if m != n {
                return Err(error("preconditioner must be square"));
            }
            let mut ptr = vec![0; n + 1];
            let mut rows = vec![];
            let mut data = vec![];
            entries(v, m, |i, j, x| {
                ptr[j + 1] += 1;
                rows.push(i);
                data.push((x.re, x.im));
            })
            .map_err(error)?;
            for j in 0..n {
                ptr[j + 1] += ptr[j];
            }
            let a = SparseTensor::new_complex(n, n, ptr, rows, data).map_err(error)?;
            return Ok(Self::Inverse(
                n,
                Box::new(SparseCompleteQr::factor(&a, runtime).await.map_err(error)?),
            ));
        }
        let mut values = vec![];
        entries(v, m, |i, j, x| values.push((i, j, x))).map_err(error)?;
        Ok(Self::Product { m, n, values })
    }
    async fn apply(
        &self,
        runtime: &RuntimeContext,
        x: &[C],
        adj: bool,
        single: bool,
    ) -> BuiltinResult<Vec<C>> {
        match self {
            Self::Product { m, n, values } => {
                let (len, out) = if adj { (*m, *n) } else { (*n, *m) };
                if x.len() != len {
                    return Err(error("operator dimensions disagree"));
                }
                let mut y = workspace(out, 1)?;
                for &(i, j, z) in values {
                    if adj {
                        y[j] += z.conj() * x[i];
                    } else {
                        y[i] += z * x[j];
                    }
                }
                Ok(y)
            }
            Self::Inverse(n, factor) => {
                if x.len() != *n {
                    return Err(error("preconditioner dimensions disagree"));
                }
                let mut y = workspace(*n, 1)?;
                factor
                    .solve_optional_with_output(
                        x,
                        1,
                        adj,
                        Some(runtime),
                        |v| v,
                        |i, z| {
                            y[i] = z;
                            Ok(())
                        },
                    )
                    .await
                    .map_err(error)?;
                Ok(y)
            }
            Self::Callback(f) => {
                let flag = if adj { "transp" } else { "notransp" };
                let args = RootedValues::new(vec![
                    column(x.to_vec(), single)?,
                    Value::CharArray(CharArray::new_row(flag)),
                ])
                .map_err(|e| e.into_runtime_error())?;
                let out = f.invoke_rooted(runtime, args, 1).await?;
                let [v] = out.value().as_slice() else {
                    return Err(error("operator must return a column"));
                };
                collect(&crate::gather_if_needed_async(v).await?)
            }
        }
    }
}

struct System<'a> {
    runtime: &'a RuntimeContext,
    a: Operator,
    pre: Vec<Operator>,
    single: bool,
}
impl System<'_> {
    async fn precondition(&self, x: &[C], adj: bool) -> BuiltinResult<Vec<C>> {
        let mut y = x.to_vec();
        for i in 0..self.pre.len() {
            let op = &self.pre[if adj { self.pre.len() - 1 - i } else { i }];
            y = op.apply(self.runtime, &y, adj, self.single).await?;
            if y.len() != x.len() {
                return Err(error("preconditioner changed vector size"));
            }
        }
        Ok(y)
    }
    async fn product(&self, x: &[C], adj: bool) -> BuiltinResult<Vec<C>> {
        let y = self.a.apply(self.runtime, x, adj, self.single).await?;
        if adj {
            self.precondition(&y, true).await
        } else {
            Ok(y)
        }
    }
    async fn residual(&self, x: &[C], b: &[C]) -> BuiltinResult<Vec<C>> {
        let mut r = self.product(x, false).await?;
        if r.len() != b.len() {
            return Err(error("right-hand side dimensions disagree"));
        }
        for (v, &rhs) in r.iter_mut().zip(b) {
            *v = rhs - *v;
        }
        Ok(r)
    }
}

struct Iteration {
    x: Vec<C>,
    flag: u8,
    rel: f64,
    iteration: usize,
    res: Vec<f64>,
    ls: Vec<f64>,
}
async fn iterate(
    sys: &System<'_>,
    b: &[C],
    initial: Option<Vec<C>>,
    tol: f64,
    limit: usize,
) -> BuiltinResult<Iteration> {
    let bn = norm(b);
    let mut u = match &initial {
        Some(x) if bn != 0. => sys.residual(x, b).await?,
        _ => b.to_vec(),
    };
    let mut beta = normalize(&mut u);
    let mut v = sys.product(&u, true).await?;
    let n = v.len();
    let mut x = initial.unwrap_or_else(|| vec![C::default(); n]);
    if x.len() != n {
        return Err(error("initial guess has wrong length"));
    }
    if bn == 0. {
        x.fill(C::default());
    }
    let mut answer = Iteration {
        x: x.clone(),
        flag: 1,
        rel: if bn == 0. { 0. } else { beta / bn },
        iteration: 0,
        res: vec![beta],
        ls: vec![],
    };
    if sys
        .pre
        .iter()
        .any(|p| matches!(p,Operator::Inverse(size,f) if f.rank()<*size))
    {
        answer.flag = 2;
        return Ok(answer);
    }
    let mut alpha = normalize(&mut v);
    if answer.rel <= tol || alpha == 0. {
        answer.flag = 0;
        return Ok(answer);
    }
    let mut direction = vec![C::default(); n];
    let (mut rho_bar, mut phi_bar, mut weight, mut anorm) = (alpha, beta, 0f64, 0f64);
    for iter in 1..=limit {
        if sys.runtime.is_cancelled() {
            return Err(error("iteration cancelled"));
        }
        let z = sys.precondition(&v, false).await?;
        let mut next = sys.product(&z, false).await?;
        if next.len() != u.len() {
            return Err(error("operator changed row count"));
        }
        for (a, y) in next.iter_mut().zip(&u) {
            *a -= *y * alpha;
        }
        u = next;
        beta = normalize(&mut u);
        anorm = anorm.hypot(alpha).hypot(beta);
        let mut next = sys.product(&u, true).await?;
        if next.len() != n {
            return Err(error("operator changed column count"));
        }
        for (a, y) in next.iter_mut().zip(&v) {
            *a -= *y * beta;
        }
        v = next;
        alpha = normalize(&mut v);
        let rho = rho_bar.hypot(beta);
        if !rho.is_finite() || rho == 0. || !alpha.is_finite() {
            answer.flag = 4;
            break;
        }
        let (c, s) = (rho_bar / rho, beta / rho);
        let phi = c * phi_bar;
        phi_bar *= s;
        rho_bar = -c * alpha;
        let mut unchanged = true;
        for j in 0..n {
            direction[j] = z[j] - direction[j] * weight;
            let previous = x[j];
            x[j] += direction[j] * (phi / rho);
            unchanged &= previous == x[j];
        }
        weight = s * alpha / rho;
        // Evaluate the actual residual, including any initial offset, so
        // history and the best returned iterate refer to the same system.
        let residual = norm(&sys.residual(&x, b).await?);
        let rel = residual / bn;
        let ls = if residual == 0. {
            0.
        } else {
            (alpha * c).abs() / anorm * (phi_bar.abs() / residual)
        };
        answer.res.push(residual);
        answer.ls.push(ls);
        let converged = rel <= tol || ls <= tol;
        if !rel.is_finite() || !ls.is_finite() {
            answer.flag = 4;
            break;
        }
        if rel < answer.rel || converged {
            answer.rel = rel;
            answer.x.clone_from(&x);
            answer.iteration = iter;
        }
        if converged {
            answer.flag = 0;
            break;
        }
        if unchanged {
            answer.flag = 3;
            break;
        }
    }
    Ok(answer)
}

#[runmat_macros::runtime_builtin(
    name = "lsqr",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::linalg::solve::lsqr"
)]
async fn lsqr_builtin(
    runtime: Option<RuntimeContext>,
    a: Value,
    b: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let count = crate::output_count::current_output_count().unwrap_or(1);
    if count > 6 || rest.len() > 5 {
        return Err(error("invalid argument count"));
    }
    crate::context::host_allocation::require_unbounded_workspace(
        runtime.as_ref(),
        "lsqr",
        "iterative least squares requires host storage",
    )?;
    let runtime = runtime
        .as_ref()
        .ok_or_else(|| error("missing execution context"))?;
    let a = crate::gather_if_needed_async(&a).await?;
    let b = crate::gather_if_needed_async(&b).await?;
    let mut args = vec![];
    for v in rest.iter() {
        args.push(crate::gather_if_needed_async(v).await?);
    }
    let opt = |i: usize| {
        args.get(i)
            .filter(|v| !matches!(v,Value::Tensor(t) if t.shape().contains(&0)))
    };
    let single = [Some(&a), Some(&b), opt(0), opt(2), opt(3), opt(4)]
        .into_iter()
        .flatten()
        .any(|v| dims(v).is_ok_and(|(_, _, single)| single));
    let b = collect(&b)?;
    let positive = |v: &Value| {
        crate::builtins::common::tensor::scalar_f64_from_host_value(v)
            .map_err(error)?
            .filter(|x| x.is_finite() && *x > 0.)
            .ok_or_else(|| error("expected positive finite scalar"))
    };
    let tol = opt(0)
        .map(positive)
        .transpose()?
        .unwrap_or(if single { 1e-3 } else { 1e-6 });
    let maxit = opt(1)
        .map(positive)
        .transpose()?
        .unwrap_or(b.len().min(20) as f64);
    if maxit.fract() != 0. {
        return Err(error("expected integer iteration limit"));
    }
    let mut pre = vec![];
    for v in [opt(2), opt(3)].into_iter().flatten() {
        pre.push(Operator::select(runtime, v, true).await?);
    }
    let sys = System {
        runtime,
        a: Operator::select(runtime, &a, false).await?,
        pre,
        single,
    };
    let result = iterate(
        &sys,
        &b,
        opt(4).map(collect).transpose()?,
        tol,
        maxit as usize,
    )
    .await?;
    if count <= 1 {
        crate::console::record_console_line(
            crate::console::ConsoleStream::Stdout,
            format!(
                "lsqr {} at iteration {} with relative residual {:.6e} (flag {})",
                if result.flag == 0 {
                    "converged"
                } else {
                    "stopped"
                },
                result.iteration,
                result.rel,
                result.flag
            ),
        )?;
        return column(result.x, single);
    }
    let mut out = vec![column(result.x, single)?, Value::Num(result.flag as f64)];
    if count >= 3 {
        out.push(Value::Num(result.rel));
    }
    if count >= 4 {
        out.push(Value::Num(result.iteration as f64));
    }
    if count >= 5 {
        out.push(column(
            result.res.into_iter().map(|x| C::new(x, 0.)).collect(),
            single,
        )?);
    }
    if count >= 6 {
        out.push(column(
            result.ls.into_iter().map(|x| C::new(x, 0.)).collect(),
            single,
        )?);
    }
    Ok(Value::output_list(out))
}
