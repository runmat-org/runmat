use super::*;

fn validate(name: &str, values: &[&Value]) -> BuiltinResult<()> {
    if crate::output_count::current_output_count().unwrap_or(1) > 1 {
        return Err(normal_error(
            name,
            format!("{name}: expected at most one output"),
        ));
    }
    if values
        .iter()
        .any(|x| is_typed_integer_value(x) || is_logical_value(x))
    {
        return Err(normal_error(
            name,
            format!("{name}: expected single or double inputs"),
        ));
    }
    numeric_inputs(name, values, NumericShapePolicy::SameSizeOrScalar)
}

#[runtime_builtin(
    name = "chi2inv",
    binding_variant = "default",
    builtin_path = "crate::builtins::stats::summary::distributions::probabilities"
)]
pub(crate) async fn chi2inv_builtin(
    p: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    if rest.len() != 1 {
        return Err(normal_error("chi2inv", "chi2inv: expected p and nu"));
    }
    validate("chi2inv", &[&p, &rest[0]])?;
    let out = NormalOutputPlan::inspect("chi2inv", &p, rest.view())?;
    let args = t_args("chi2inv", p, rest).await?;
    let data = args
        .x
        .into_iter()
        .zip(args.nu)
        .map(|(p, n)| chi2inv_scalar(p, n))
        .collect();
    out.finish("chi2inv", args.shape, data)
}

#[runtime_builtin(
    name = "fcdf",
    binding_variant = "default",
    builtin_path = "crate::builtins::stats::summary::distributions::probabilities"
)]
pub(crate) async fn fcdf_builtin(
    x: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    evaluate("fcdf", x, rest).await
}

#[runtime_builtin(
    name = "betainc",
    binding_variant = "default",
    builtin_path = "crate::builtins::stats::summary::distributions::probabilities"
)]
pub(crate) async fn betainc_builtin(
    x: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    evaluate("betainc", x, rest).await
}

#[runtime_builtin(
    name = "betaincinv",
    binding_variant = "default",
    builtin_path = "crate::builtins::stats::summary::distributions::probabilities"
)]
pub(crate) async fn betaincinv_builtin(
    x: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    evaluate("betaincinv", x, rest).await
}

async fn evaluate(
    name: &str,
    x: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let beta = matches!(name, "betainc" | "betaincinv");
    let (rest, tail) = if beta
        && rest.len() == 3
        && crate::builtins::common::random_args::keyword_of(&rest[2])?
            .is_some_and(|s| s.eq_ignore_ascii_case("lower"))
    {
        (rest.into_range(..2)?, DistributionTail::Lower)
    } else {
        split_upper_tail(rest)?
    };
    if rest.len() != 2 {
        return Err(normal_error(
            name,
            format!("{name}: expected three numeric inputs and an optional tail"),
        ));
    }
    validate(name, &[&x, &rest[0], &rest[1]])?;
    let out = NormalOutputPlan::inspect(name, &x, rest.view())?;
    let args = three_args(name, x, rest, None).await?;
    let upper = tail == DistributionTail::Upper;
    let mut data = Vec::with_capacity(args.x.len());
    for ((x, a), b) in args.x.into_iter().zip(args.a).zip(args.b) {
        data.push(if beta {
            if a < 0. || b < 0. || !(x.is_nan() || (0.0..=1.0).contains(&x)) {
                return Err(normal_error(
                    name,
                    format!("{name}: the first input must be in [0,1] and both shape parameters must be nonnegative"),
                ));
            }
            if name == "betaincinv" {
                distribution_math::inverse_beta(x, a, b, upper)
            } else {
                beta_tail(x, a, b, upper)
            }
        } else {
            f_tail(x, a, b, upper)
        });
    }
    out.finish(name, args.shape, data)
}

fn beta_tail(x: f64, a: f64, b: f64, upper: bool) -> f64 {
    if x.is_nan() || a.is_nan() || b.is_nan() || (a == 0. && b == 0.) {
        return f64::NAN;
    }
    if x == 0. || x == 1. || a == 0. || b == 0. {
        let lower = x == 1. || (x > 0. && a == 0.);
        return if lower != upper { 1. } else { 0. };
    }
    if upper {
        distribution_math::regularized_beta_from_log_x((-x).ln_1p(), b, a)
    } else {
        distribution_math::regularized_beta(x, a, b)
    }
}

fn f_tail(x: f64, a: f64, b: f64, upper: bool) -> f64 {
    if x.is_nan() || !(a > 0. && b > 0.) {
        return f64::NAN;
    }
    if x <= 0. {
        return if upper { 1. } else { 0. };
    }
    if x.is_infinite() {
        return if upper { 0. } else { 1. };
    }
    if a.is_infinite() && b.is_infinite() {
        if x == 1. {
            return 0.5;
        }
        return if (x > 1.) != upper { 1. } else { 0. };
    }
    if b.is_infinite() {
        return chi2cdf_scalar(
            a * x,
            a,
            if upper {
                DistributionTail::Upper
            } else {
                DistributionTail::Lower
            },
        );
    }
    if a.is_infinite() {
        return chi2cdf_scalar(
            b / x,
            b,
            if upper {
                DistributionTail::Lower
            } else {
                DistributionTail::Upper
            },
        );
    }
    // Form the smaller beta argument directly, even when a*x would overflow.
    let t = a.ln() + x.ln() - b.ln();
    let small = -t.abs() - (-t.abs()).exp().ln_1p();
    let (p, q) = if t > 0. { (b, a) } else { (a, b) };
    let probability = distribution_math::regularized_beta_from_log_x(small, p / 2., q / 2.);
    if upper == (t > 0.) {
        probability
    } else {
        1. - probability
    }
}
