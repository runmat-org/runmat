//! `fixed.interp1`, `fixed.interp2`, `fixed.interp3` and `fixed.interpn`:
//! lookup-table interpolation with one data type for every input.
//!
//! All four evaluate through the N-D gridded engine that `griddedInterpolant`
//! uses (`evaluate_grid`): `fixed.interp1` on a 1-D grid with the columns of
//! `v` as value sets, `fixed.interp2` and `fixed.interp3` on meshgrid data
//! (rows are y, columns x, pages z, so the engine's grid is `[y, x, z]`), and
//! `fixed.interpn` on ndgrid data with any trailing value-set dimensions.
//! Complex sample values are interpolated as separate real and imaginary
//! parts. Query points outside the grid take `extrapval` (NaN by default); a
//! nonzero `extrapval` outside the range of the sample values is clamped to
//! the nearer of their minimum and maximum.
//!
//! Inputs must all be single or all double. Half inputs reach this owner
//! through the half emulation owner (`HalfEmulation::SameClass`), which
//! rejects a non-half numeric operand, widens the half operands exactly and
//! rounds the result once to half. RunMat has no `fi` class.

use runmat_value::{ComplexTensor, NumericDType, Tensor, Value};

use super::gridded_interpolant::{evaluate_grid, GridMethod, GridQueries};
use crate::BuiltinResult;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Form {
    One,
    Two,
    Three,
    N,
}

impl Form {
    fn name(self) -> &'static str {
        match self {
            Self::One => "fixed.interp1",
            Self::Two => "fixed.interp2",
            Self::Three => "fixed.interp3",
            Self::N => "fixed.interpn",
        }
    }
}

fn error(form: Form, kind: &str, message: impl AsRef<str>) -> crate::RuntimeError {
    let name = form.name();
    crate::build_runtime_error(format!("{name}: {}", message.as_ref()))
        .with_builtin(name)
        .with_identifier(format!("RunMat:{name}:{kind}"))
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}

/// One numeric operand on the host: real and (optional) imaginary parts in
/// double, its shape, and whether its class is single.
struct Array {
    re: Vec<f64>,
    im: Option<Vec<f64>>,
    shape: Vec<usize>,
    single: bool,
}

impl Array {
    fn len(&self) -> usize {
        self.re.len()
    }

    fn is_vector(&self) -> bool {
        self.shape.iter().filter(|&&dim| dim != 1).count() <= 1
    }

    fn real(self, form: Form, what: &str) -> BuiltinResult<Vec<f64>> {
        if self
            .im
            .as_ref()
            .is_some_and(|im| im.iter().any(|&v| v != 0.0))
        {
            return Err(error(form, "InvalidInput", format!("{what} must be real")));
        }
        Ok(self.re)
    }

    /// The shape with trailing singleton dimensions removed (at least two).
    fn trimmed_shape(&self) -> Vec<usize> {
        let mut shape = self.shape.clone();
        while shape.len() > 2 && shape.last() == Some(&1) {
            shape.pop();
        }
        while shape.len() < 2 {
            shape.push(1);
        }
        shape
    }
}

async fn array(form: Form, value: Value, what: &str) -> BuiltinResult<Array> {
    let value = match value {
        Value::GpuTensor(_) => crate::dispatcher::gather_if_needed_async(&value).await?,
        other => other,
    };
    let bad = || {
        error(
            form,
            "InvalidInput",
            format!("{what} must be a single, double or half array"),
        )
    };
    match value {
        Value::Num(x) => Ok(Array {
            re: vec![x],
            im: None,
            shape: vec![1, 1],
            single: false,
        }),
        Value::Complex(re, im) => Ok(Array {
            re: vec![re],
            im: Some(vec![im]),
            shape: vec![1, 1],
            single: false,
        }),
        Value::Tensor(tensor) => {
            let single = match tensor.numeric_dtype() {
                NumericDType::F64 => false,
                NumericDType::F32 => true,
                _ => return Err(bad()),
            };
            Ok(Array {
                re: tensor.materialize_f64(),
                im: None,
                shape: tensor.shape().to_vec(),
                single,
            })
        }
        Value::ComplexTensor(tensor) => {
            let single = match tensor.numeric_dtype() {
                NumericDType::F64 => false,
                NumericDType::F32 => true,
                _ => return Err(bad()),
            };
            let (re, im) = tensor.materialize_f64().into_iter().unzip();
            Ok(Array {
                re,
                im: Some(im),
                shape: tensor.shape().to_vec(),
                single,
            })
        }
        _ => Err(bad()),
    }
}

fn text(value: &Value) -> Option<String> {
    match value {
        Value::String(_) | Value::CharArray(_) | Value::StringArray(_) => {
            crate::builtins::common::tensor::value_to_string(value)
        }
        _ => None,
    }
}

/// Parsed call: numeric data operands, the method and `extrapval`.
struct Call {
    data: Vec<Array>,
    method: GridMethod,
    extrapval: Option<Array>,
    single: bool,
}

async fn parse_call(form: Form, args: Vec<Value>) -> BuiltinResult<Call> {
    let method_at = args.iter().position(|value| text(value).is_some());
    let (data_values, tail) = match method_at {
        Some(at) => {
            let mut args = args;
            let tail = args.split_off(at);
            (args, tail)
        }
        None => (args, Vec::new()),
    };
    let mut method = GridMethod::Linear;
    let mut extrapval = None;
    let mut tail = tail.into_iter();
    if let Some(name) = tail.next() {
        let name = text(&name).unwrap_or_default().to_ascii_lowercase();
        method = match (name.as_str(), form) {
            ("linear", _) => GridMethod::Linear,
            ("nearest", _) => GridMethod::Nearest,
            ("next", Form::One) => GridMethod::Next,
            ("previous", Form::One) => GridMethod::Previous,
            _ => {
                let allowed = if form == Form::One {
                    "\"linear\", \"nearest\", \"next\" or \"previous\""
                } else {
                    "\"linear\" or \"nearest\""
                };
                return Err(error(
                    form,
                    "InvalidMethod",
                    format!("method must be {allowed}; got \"{name}\""),
                ));
            }
        };
        if let Some(value) = tail.next() {
            if text(&value).is_some() {
                return Err(error(
                    form,
                    "InvalidInput",
                    "extrapval must be a numeric scalar",
                ));
            }
            let value = array(form, value, "extrapval").await?;
            if value.len() != 1 {
                return Err(error(form, "InvalidInput", "extrapval must be a scalar"));
            }
            extrapval = Some(value);
        }
        if tail.next().is_some() {
            return Err(error(form, "InvalidInput", "too many input arguments"));
        }
    }
    let mut data = Vec::with_capacity(data_values.len());
    for (index, value) in data_values.into_iter().enumerate() {
        data.push(array(form, value, &format!("input {}", index + 1)).await?);
    }
    let single = data.first().is_some_and(|first| first.single);
    if data
        .iter()
        .chain(extrapval.iter())
        .any(|operand| operand.single != single)
    {
        return Err(error(
            form,
            "ClassMismatch",
            "the sample points, sample values, query points and extrapval must all be the same data type",
        ));
    }
    Ok(Call {
        data,
        method,
        extrapval,
        single,
    })
}

/// A strictly increasing real grid vector of the expected length.
fn grid_vector(
    form: Form,
    values: Vec<f64>,
    expected: usize,
    what: &str,
) -> BuiltinResult<Vec<f64>> {
    if values.len() != expected {
        return Err(error(
            form,
            "InvalidInput",
            format!(
                "{what} has {} points; the sample values need {expected}",
                values.len()
            ),
        ));
    }
    if values.len() < 2 {
        return Err(error(
            form,
            "InvalidInput",
            "each dimension needs at least two sample points",
        ));
    }
    if values.iter().any(|v| !v.is_finite()) || values.windows(2).any(|w| w[1] <= w[0]) {
        return Err(error(
            form,
            "InvalidInput",
            format!("{what} must be strictly monotonically increasing"),
        ));
    }
    Ok(values)
}

/// Grid vector `axis` of an array of sample-point coordinates: a vector, or a
/// full grid of size `grid_shape` whose values vary only along `axis`.
fn axis_from(
    form: Form,
    operand: Array,
    grid_shape: &[usize],
    axis: usize,
    what: &str,
) -> BuiltinResult<Vec<f64>> {
    let expected = grid_shape[axis];
    if operand.is_vector() {
        let values = operand.real(form, what)?;
        return grid_vector(form, values, expected, what);
    }
    let mut shape = operand.shape.clone();
    while shape.len() > grid_shape.len() && shape.last() == Some(&1) {
        shape.pop();
    }
    let mut full = grid_shape.to_vec();
    while full.len() < shape.len() {
        full.push(1);
    }
    if shape != full {
        return Err(error(
            form,
            "InvalidInput",
            format!("{what} must be a grid vector or a full grid the size of the sample values"),
        ));
    }
    let values = operand.real(form, what)?;
    let stride: usize = grid_shape[..axis].iter().product();
    let vector: Vec<f64> = (0..expected).map(|i| values[i * stride]).collect();
    for (linear, value) in values.iter().enumerate() {
        let index = (linear / stride) % expected;
        if *value != vector[index] {
            return Err(error(
                form,
                "InvalidInput",
                format!(
                    "{what} must be a full grid in {} format",
                    if form == Form::N {
                        "ndgrid"
                    } else {
                        "meshgrid"
                    }
                ),
            ));
        }
    }
    grid_vector(form, vector, expected, what)
}

/// Query operands in engine order: scattered points (same shape) or, for
/// vectors of differing shapes, the full grid they span.
fn queries(form: Form, operands: Vec<Array>) -> BuiltinResult<(GridQueries, Vec<usize>)> {
    let shapes: Vec<Vec<usize>> = operands.iter().map(|op| op.shape.clone()).collect();
    let all_vectors = operands.iter().all(Array::is_vector);
    let same = shapes.windows(2).all(|w| w[0] == w[1]);
    let mut columns = Vec::with_capacity(operands.len());
    for (index, operand) in operands.into_iter().enumerate() {
        columns.push(operand.real(form, &format!("query input {}", index + 1))?);
    }
    if operands_grid(all_vectors, same, columns.len()) {
        let shape = columns.iter().map(Vec::len).collect();
        return Ok((GridQueries::Vectors(columns), shape));
    }
    if !same {
        return Err(error(
            form,
            "InvalidInput",
            "query points must be arrays of the same size, or grid vectors",
        ));
    }
    let count = columns.first().map_or(0, Vec::len);
    let points = (0..count)
        .map(|i| columns.iter().map(|column| column[i]).collect())
        .collect();
    Ok((GridQueries::Points(points), shapes[0].clone()))
}

fn operands_grid(all_vectors: bool, same: bool, count: usize) -> bool {
    count > 1 && all_vectors && !same
}

/// `extrapval`: NaN by default; a nonzero value outside the range of the
/// sample values is clamped to the nearer of their minimum and maximum
/// (real and imaginary parts against their own ranges).
fn outside_values(extrapval: Option<&Array>, values: &Array) -> (f64, f64) {
    let Some(extrapval) = extrapval else {
        return (f64::NAN, f64::NAN);
    };
    let re = extrapval.re[0];
    let im = extrapval.im.as_ref().map_or(0.0, |im| im[0]);
    if re == 0.0 && im == 0.0 {
        return (0.0, 0.0);
    }
    let clamp = |value: f64, data: &[f64]| {
        let (lo, hi) = data
            .iter()
            .filter(|v| !v.is_nan())
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &v| {
                (lo.min(v), hi.max(v))
            });
        if lo > hi || value.is_nan() {
            value
        } else {
            value.clamp(lo, hi)
        }
    };
    let re = clamp(re, &values.re);
    let im = match &values.im {
        Some(data) => clamp(im, data),
        None => clamp(im, &[0.0]),
    };
    (re, im)
}

/// Evaluate the real and imaginary parts of `values` on `grid`.
fn evaluate(
    form: Form,
    grid: Vec<Vec<f64>>,
    values: Array,
    value_shape: Vec<usize>,
    method: GridMethod,
    queries: GridQueries,
    outside: (f64, f64),
) -> BuiltinResult<(Vec<f64>, Option<Vec<f64>>)> {
    let internal = |detail: String| error(form, "InvalidInput", detail);
    let (queries_re, queries_im) = match (&values.im, queries) {
        (Some(_), GridQueries::Points(points)) => (
            GridQueries::Points(points.clone()),
            Some(GridQueries::Points(points)),
        ),
        (Some(_), GridQueries::Vectors(vectors)) => (
            GridQueries::Vectors(vectors.clone()),
            Some(GridQueries::Vectors(vectors)),
        ),
        (None, queries) => (queries, None),
    };
    let re_tensor = Tensor::new(values.re, value_shape.clone()).map_err(internal)?;
    let re = evaluate_grid(grid.clone(), re_tensor, method, queries_re, outside.0)?;
    let im = match (values.im, queries_im) {
        (Some(im), Some(queries)) => {
            let tensor = Tensor::new(im, value_shape).map_err(internal)?;
            Some(evaluate_grid(grid, tensor, method, queries, outside.1)?)
        }
        _ => None,
    };
    Ok((re, im))
}

fn output(
    form: Form,
    re: Vec<f64>,
    im: Option<Vec<f64>>,
    shape: Vec<usize>,
    single: bool,
) -> BuiltinResult<Value> {
    let internal = |detail: String| error(form, "InvalidInput", detail);
    let dtype = if single {
        NumericDType::F32
    } else {
        NumericDType::F64
    };
    match im {
        Some(im) => {
            if re.len() == 1 && !single {
                return Ok(Value::Complex(re[0], im[0]));
            }
            let data = re.into_iter().zip(im).collect();
            Ok(Value::ComplexTensor(
                ComplexTensor::from_f64_values_with_dtype(data, shape, dtype).map_err(internal)?,
            ))
        }
        None => {
            if re.len() == 1 && !single {
                return Ok(Value::Num(re[0]));
            }
            let tensor = if single {
                Tensor::from_f32(re.into_iter().map(|v| v as f32).collect(), shape)
            } else {
                Tensor::new(re, shape)
            }
            .map_err(internal)?;
            Ok(Value::Tensor(tensor))
        }
    }
}

fn check_outputs(form: Form) -> BuiltinResult<()> {
    if matches!(crate::output_count::current_output_count(), Some(count) if count > 1) {
        return Err(error(form, "TooManyOutputs", "only one output is defined"));
    }
    Ok(())
}

async fn interp1(args: Vec<Value>) -> BuiltinResult<Value> {
    let form = Form::One;
    check_outputs(form)?;
    let call = parse_call(form, args).await?;
    let mut data = call.data.into_iter();
    let (x, v, xq) = match data.len() {
        2 => (None, data.next().unwrap(), data.next().unwrap()),
        3 => (data.next(), data.next().unwrap(), data.next().unwrap()),
        _ => {
            return Err(error(
                form,
                "InvalidInput",
                "expected fixed.interp1(x,v,xq) or fixed.interp1(v,xq), optionally followed by method and extrapval",
            ))
        }
    };
    let (n, sets_shape) = if v.is_vector() {
        (v.len(), Vec::new())
    } else {
        let shape = v.trimmed_shape();
        (shape[0], shape[1..].to_vec())
    };
    let grid = match x {
        Some(x) => {
            if !x.is_vector() {
                return Err(error(form, "InvalidInput", "x must be a vector"));
            }
            let values = x.real(form, "x")?;
            grid_vector(form, values, n, "x")?
        }
        None => grid_vector(form, (1..=n).map(|i| i as f64).collect(), n, "v")?,
    };
    let outside = outside_values(call.extrapval.as_ref(), &v);
    let mut out_shape = if !sets_shape.is_empty() && xq.is_vector() {
        vec![xq.len()]
    } else {
        xq.shape.clone()
    };
    let points = xq.real(form, "xq")?.into_iter().map(|q| vec![q]).collect();
    let mut value_shape = vec![n];
    value_shape.extend(&sets_shape);
    out_shape.extend(sets_shape);
    if out_shape.len() < 2 {
        out_shape.push(1);
    }
    let (re, im) = evaluate(
        form,
        vec![grid],
        v,
        value_shape,
        call.method,
        GridQueries::Points(points),
        outside,
    )?;
    output(form, re, im, out_shape, call.single)
}

/// `fixed.interp2` and `fixed.interp3` on meshgrid data.
async fn interp_meshgrid(form: Form, args: Vec<Value>) -> BuiltinResult<Value> {
    check_outputs(form)?;
    let dims = if form == Form::Two { 2 } else { 3 };
    let call = parse_call(form, args).await?;
    let count = call.data.len();
    let usage = || {
        error(
            form,
            "InvalidInput",
            if form == Form::Two {
                "expected fixed.interp2(X,Y,V,Xq,Yq) or fixed.interp2(V,Xq,Yq), optionally followed by method and extrapval"
            } else {
                "expected fixed.interp3(X,Y,Z,V,Xq,Yq,Zq) or fixed.interp3(V,Xq,Yq,Zq), optionally followed by method and extrapval"
            },
        )
    };
    let mut data = call.data;
    let (coords, v, query) = if count == 2 * dims + 1 {
        let query = data.split_off(dims + 1);
        let v = data.pop().unwrap();
        (Some(data), v, query)
    } else if count == dims + 1 {
        let query = data.split_off(1);
        (None, data.pop().unwrap(), query)
    } else {
        return Err(usage());
    };
    let mut shape = v.shape.clone();
    while shape.len() > dims && shape.last() == Some(&1) {
        shape.pop();
    }
    if shape.len() > dims {
        return Err(error(
            form,
            "InvalidInput",
            format!("V must be a {dims}-D array"),
        ));
    }
    shape.resize(dims, 1);
    // Engine order: rows (y), columns (x), pages (z).
    let names = ["X", "Y", "Z"];
    let axis_of = [1usize, 0, 2];
    let mut grid = vec![Vec::new(); dims];
    match coords {
        Some(coords) => {
            for (k, operand) in coords.into_iter().enumerate() {
                let axis = axis_of[k];
                grid[axis] = axis_from(form, operand, &shape, axis, names[k])?;
            }
        }
        None => {
            for axis in 0..dims {
                let n = shape[axis];
                grid[axis] = grid_vector(form, (1..=n).map(|i| i as f64).collect(), n, "V")?;
            }
        }
    }
    // Queries arrive as (Xq, Yq[, Zq]); the engine takes (Yq, Xq[, Zq]).
    let mut query = query;
    query.swap(0, 1);
    let (queries, out_shape) = queries(form, query)?;
    let outside = outside_values(call.extrapval.as_ref(), &v);
    let (re, im) = evaluate(form, grid, v, shape, call.method, queries, outside)?;
    output(form, re, im, out_shape, call.single)
}

async fn interpn(args: Vec<Value>) -> BuiltinResult<Value> {
    let form = Form::N;
    check_outputs(form)?;
    let call = parse_call(form, args).await?;
    let count = call.data.len();
    if count == 0 {
        return Err(error(
            form,
            "InvalidInput",
            "expected fixed.interpn(X1,...,Xn,V,Xq1,...,Xqn), fixed.interpn(V,Xq1,...,Xqn) or fixed.interpn(V)",
        ));
    }
    let mut data = call.data;
    // Full form when the middle operand is V for the leading grid inputs.
    let full_n = (count >= 3 && count % 2 == 1).then_some((count - 1) / 2);
    let full = full_n.is_some_and(|n| {
        let v = &data[n];
        let shape = grid_shape(v, n);
        data[..n].iter().enumerate().all(|(axis, x)| {
            if x.is_vector() {
                x.len() == shape[axis]
            } else {
                let mut xs = x.shape.clone();
                while xs.len() > n && xs.last() == Some(&1) {
                    xs.pop();
                }
                let mut gs = shape.clone();
                gs.resize(xs.len().max(n), 1);
                xs.resize(gs.len(), 1);
                xs == gs
            }
        })
    });
    let n = if full {
        full_n.unwrap()
    } else if count == 1 {
        refine_rank(&data[0])
    } else {
        count - 1
    };
    let (coords, v, query) = if full {
        let query = data.split_off(n + 1);
        let v = data.pop().unwrap();
        (Some(data), v, query)
    } else {
        let query = data.split_off(1);
        (None, data.pop().unwrap(), query)
    };
    let shape = grid_shape(&v, n);
    let mut value_shape = shape.clone();
    let mut sets = if n == 1 && v.is_vector() {
        Vec::new()
    } else {
        let mut full_shape = v.shape.clone();
        while full_shape.len() > n && full_shape.last() == Some(&1) {
            full_shape.pop();
        }
        full_shape
            .get(n..)
            .map(<[usize]>::to_vec)
            .unwrap_or_default()
    };
    value_shape.extend(&sets);
    let mut grid = Vec::with_capacity(n);
    match coords {
        Some(coords) => {
            for (axis, operand) in coords.into_iter().enumerate() {
                grid.push(axis_from(
                    form,
                    operand,
                    &shape,
                    axis,
                    &format!("X{}", axis + 1),
                )?);
            }
        }
        None => {
            for &len in &shape {
                grid.push(grid_vector(
                    form,
                    (1..=len).map(|i| i as f64).collect(),
                    len,
                    "V",
                )?);
            }
        }
    }
    let (queries, mut out_shape) = if query.is_empty() {
        // fixed.interpn(V): one refinement, 2*(size(V,i)-1)+1 points.
        let vectors: Vec<Vec<f64>> = shape
            .iter()
            .map(|&len| (0..2 * len - 1).map(|i| 1.0 + 0.5 * i as f64).collect())
            .collect();
        let mut out: Vec<usize> = vectors.iter().map(Vec::len).collect();
        if n == 1 {
            out = if v.shape.first() == Some(&1) {
                vec![1, out[0]]
            } else {
                vec![out[0], 1]
            };
        }
        (GridQueries::Vectors(vectors), out)
    } else if query.len() != n {
        return Err(error(
            form,
            "InvalidInput",
            format!("expected {n} query inputs, got {}", query.len()),
        ));
    } else {
        queries(form, query)?
    };
    if !sets.is_empty() {
        if n == 1 && out_shape.iter().filter(|&&d| d != 1).count() <= 1 {
            out_shape = vec![out_shape.iter().product()];
        }
        out_shape.append(&mut sets);
    }
    if out_shape.len() < 2 {
        out_shape.push(1);
    }
    let outside = outside_values(call.extrapval.as_ref(), &v);
    let (re, im) = evaluate(form, grid, v, value_shape, call.method, queries, outside)?;
    output(form, re, im, out_shape, call.single)
}

/// Grid sizes of the first `n` dimensions of V (a vector counts as 1-D).
fn grid_shape(v: &Array, n: usize) -> Vec<usize> {
    if n == 1 && v.is_vector() {
        return vec![v.len()];
    }
    let mut shape = v.shape.clone();
    shape.resize(shape.len().max(n), 1);
    shape.truncate(n);
    shape
}

/// Rank of V for `fixed.interpn(V)`: 1 for a vector, else ndims(V).
fn refine_rank(v: &Array) -> usize {
    if v.is_vector() {
        1
    } else {
        v.trimmed_shape().len()
    }
}

#[runmat_macros::runtime_builtin(
    name = "fixed.interp1",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::interpolation::fixed_interp"
)]
async fn fixed_interp1_builtin(args: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    interp1(args.into_iter().collect()).await
}

#[runmat_macros::runtime_builtin(
    name = "fixed.interp2",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::interpolation::fixed_interp"
)]
async fn fixed_interp2_builtin(args: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    interp_meshgrid(Form::Two, args.into_iter().collect()).await
}

#[runmat_macros::runtime_builtin(
    name = "fixed.interp3",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::interpolation::fixed_interp"
)]
async fn fixed_interp3_builtin(args: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    interp_meshgrid(Form::Three, args.into_iter().collect()).await
}

#[runmat_macros::runtime_builtin(
    name = "fixed.interpn",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::interpolation::fixed_interp"
)]
async fn fixed_interpn_builtin(args: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    interpn(args.into_iter().collect()).await
}

#[cfg(test)]
#[path = "fixed_interp_tests.rs"]
mod tests;
