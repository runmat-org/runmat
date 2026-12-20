use super::*;
use crate::builtins::common::validation::value_text_scalar_string;
use crate::BuiltinResult;
fn invalid(msg: impl std::fmt::Display) -> crate::RuntimeError {
    build_runtime_error(format!("uniquetol: {msg}"))
        .with_builtin("uniquetol")
        .with_identifier("RunMat:uniquetol:InvalidInput")
        .build()
}
fn column(v: Vec<f64>) -> BuiltinResult<Value> {
    let n = v.len();
    Tensor::new(v, vec![n, 1])
        .map(tensor::tensor_into_value)
        .map_err(invalid)
}
#[derive(Default)]
struct Options {
    rows: bool,
    highest: bool,
    all: bool,
    range: bool,
    scale: Option<Vec<f64>>,
    tol: f64,
}
impl Options {
    fn parse(args: &BuiltinArguments, single: bool) -> BuiltinResult<Self> {
        let mut opts = Self {
            tol: if single { 1e-6 } else { 1e-12 },
            ..Self::default()
        };
        let mut i = 0;
        if let Some(v) = args
            .get(0)
            .filter(|v| value_text_scalar_string(v).is_none())
        {
            opts.tol = tensor::scalar_f64_from_host_value(v)
                .map_err(invalid)?
                .filter(|t| t.is_finite() && *t > 0.)
                .ok_or_else(|| invalid("expected a positive tolerance"))?;
            i += 1;
        }
        if let Some(k) = args.get(i).and_then(value_text_scalar_string) {
            if k.eq_ignore_ascii_case("lowest") || k.eq_ignore_ascii_case("highest") {
                opts.highest = k.eq_ignore_ascii_case("highest");
                i += 1;
            }
        }
        while i < args.len() {
            let key = value_text_scalar_string(&args[i])
                .ok_or_else(|| invalid("expected an option name"))?;
            let v = args
                .get(i + 1)
                .ok_or_else(|| invalid("missing option value"))?;
            let flag = || parse_logical_option(v).map_err(|_| invalid("expected a logical scalar"));
            match key.to_ascii_lowercase().as_str() {
                "byrows" => opts.rows = flag()?,
                "outputallindices" => opts.all = flag()?,
                "preserverange" => opts.range = flag()?,
                "datascale" => {
                    opts.scale = Some(match v {
                        Value::Num(x) => vec![*x],
                        Value::Tensor(t)
                            if t.integer_storage().is_none()
                                && t.shape().iter().filter(|d| **d > 1).count() <= 1 =>
                        {
                            t.materialize_f64()
                        }
                        _ => return Err(invalid("expected a numeric scale vector")),
                    })
                }
                _ => return Err(invalid(format!("unknown option {key}"))),
            }
            i += 2;
        }
        Ok(opts)
    }
}

#[runtime_builtin(
    name = "uniquetol",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::array::sorting_sets::unique::tolerance"
)]
async fn uniquetol_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    input: Value,
    args: BuiltinArguments,
) -> BuiltinResult<Value> {
    let count = crate::output_count::current_output_count()
        .unwrap_or(1)
        .max(1);
    if count > 3 {
        return Err(invalid("at most three outputs"));
    }
    crate::context::host_allocation::require_unbounded_workspace(
        runtime.as_ref(),
        "uniquetol",
        "sorting requires host storage",
    )?;
    let t = match crate::gather_if_needed_async(&input).await? {
        Value::Num(x) => Tensor::new(vec![x], vec![1, 1]).map_err(invalid)?,
        Value::Tensor(t) if t.integer_storage().is_none() => t,
        _ => return Err(invalid("expected dense real single or double data")),
    };
    let single = t.numeric_dtype() == runmat_value::NumericDType::F32;
    let opts = Options::parse(&args, single)?;
    let data = tensor::tensor_values_f64_cow(&t);
    let (n, width) = if opts.rows {
        match t.shape() {
            [m, k] => (*m, *k),
            _ => return Err(invalid("ByRows requires a matrix")),
        }
    } else {
        (data.len(), 1)
    };
    let at = |i: usize, j: usize| data[i + j * n];
    let mut radius = match opts.scale {
        Some(mut scales) => {
            if scales.iter().any(|s| s.is_nan() || *s < 0.) {
                return Err(invalid("expected nonnegative scales"));
            }
            if scales.len() == 1 {
                scales.resize(width, scales[0]);
            }
            if scales.len() != width {
                return Err(invalid("expected one scale or one per column"));
            }
            scales
        }
        None => (0..width)
            .map(|j| {
                (0..n)
                    .map(|i| at(i, j).abs())
                    .filter(|v| v.is_finite())
                    .fold(0., f64::max)
            })
            .collect(),
    };
    for r in &mut radius {
        *r *= opts.tol
    }
    let near = |i: usize, k: usize, j: usize| {
        let a = at(i, j);
        let b = at(k, j);
        radius[j].is_infinite() || a == b || (a - b).abs() <= radius[j]
    };
    let mut order: Vec<_> = (0..n).collect();
    order.sort_by(|&i, &k| {
        for j in 0..width {
            let a = at(i, j);
            let b = at(k, j);
            if a == b || a.is_nan() && b.is_nan() {
                continue;
            }
            let cmp = a.is_nan().cmp(&b.is_nan()).then_with(|| a.total_cmp(&b));
            return if opts.highest { cmp.reverse() } else { cmp };
        }
        Ordering::Equal
    });
    let mut reps = Vec::<usize>::new();
    let mut inverse = vec![0usize; n];
    let mut groups = Vec::<Vec<f64>>::new();
    let mut first = 0;
    // In sorted order representatives beyond the first column tolerance
    // cannot match this or any later finite row.
    for (pos, &i) in order.iter().enumerate() {
        while first < reps.len() && width > 0 && !near(i, reps[first], 0) {
            first += 1
        }
        let matched = reps
            .iter()
            .enumerate()
            .skip(first)
            .find(|&(_, &r)| {
                (1..width).all(|j| near(i, r, j))
                    && (!opts.range || pos + 1 != n || (0..width).all(|j| at(i, j) == at(r, j)))
            })
            .map(|(k, _)| k);
        inverse[i] = matched.unwrap_or_else(|| {
            reps.push(i);
            reps.len() - 1
        });
    }
    // Tolerance neighbourhoods may overlap, including representatives
    // selected after an element was assigned its inverse index.
    if opts.all && count >= 2 {
        let mut start = 0;
        for &r in &reps {
            while start < n && width > 0 && order[start] != r && !near(order[start], r, 0) {
                start += 1;
            }
            let mut g = Vec::new();
            for &i in &order[start..] {
                if i != r && width > 0 && !near(i, r, 0) {
                    break;
                }
                if i == r || (1..width).all(|j| near(i, r, j)) {
                    g.push((i + 1) as f64);
                }
            }
            groups.push(g);
        }
    }
    if opts.highest {
        reps.reverse();
        groups.reverse();
    }
    let shape = if opts.rows {
        vec![reps.len(), width]
    } else {
        unique_element_values_shape(t.shape(), reps.len())
    };
    let mut values = Vec::with_capacity(reps.len() * width);
    for j in 0..width {
        values.extend(reps.iter().map(|&i| at(i, j)))
    }
    let result = if single {
        Tensor::from_f32(values.into_iter().map(|x| x as f32).collect(), shape)
    } else {
        Tensor::new(values, shape)
    }
    .map(tensor::tensor_into_value)
    .map_err(invalid)?;
    if count == 1 {
        return Ok(result);
    }
    let ia = if opts.all {
        let cells = groups
            .into_iter()
            .map(|mut g| {
                g.sort_by(f64::total_cmp);
                column(g)
            })
            .collect::<BuiltinResult<Vec<_>>>()?;
        Value::Cell(CellArray::from_column_major(cells, vec![reps.len(), 1]).map_err(invalid)?)
    } else {
        column(reps.iter().map(|&i| (i + 1) as f64).collect())?
    };
    let mut out = vec![result, ia];
    if count == 3 {
        out.push(column(
            inverse
                .into_iter()
                .map(|k| {
                    if opts.highest {
                        (reps.len() - k) as f64
                    } else {
                        (k + 1) as f64
                    }
                })
                .collect(),
        )?)
    }
    Ok(Value::output_list(out))
}
