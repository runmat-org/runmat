//! `validateattributes`: class and attribute checks with MATLAB messages and
//! identifiers (www.mathworks.com/help/matlab/ref/validateattributes.html).
use super::{BuiltinResult, Value};
use crate::builtins::common::tensor;
use runmat_builtins::{
    VALIDATE_ATTRIBUTES_CATALOG_ENTRY, VALIDATE_ATTRIBUTES_ERROR_OUTPUTS,
    VALIDATE_ATTRIBUTES_ERROR_USAGE,
};
use std::cmp::Ordering;

const NAME: &str = "validateattributes";
const NUMERIC_CLASSES: &[&str] = &[
    "double", "single", "uint8", "uint16", "uint32", "uint64", "int8", "int16", "int32", "int64",
];

#[runmat_macros::runtime_builtin(
    name = "validateattributes",
    binding_variant = "default",
    builtin_path = "crate::builtins::common::validation::validate_attributes"
)]
async fn builtin(args: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    evaluate(args).await
}

fn usage(message: impl Into<String>) -> crate::RuntimeError {
    crate::build_runtime_error(format!("{NAME}: {}", message.into()))
        .with_builtin(NAME)
        .with_identifier(
            VALIDATE_ATTRIBUTES_ERROR_USAGE
                .identifier
                .expect("usage identifier"),
        )
        .build()
}

#[derive(Debug, Clone, PartialEq)]
enum Attribute {
    TwoD,
    ThreeD,
    Column,
    Row,
    Scalar,
    ScalarText,
    Vector,
    Size(Vec<f64>),
    Numel(f64),
    Ncols(f64),
    Nrows(f64),
    Ndims(f64),
    Square,
    Diag,
    Nonempty,
    Nonsparse,
    Greater(f64),
    GreaterEqual(f64),
    Less(f64),
    LessEqual(f64),
    Finite,
    NonNan,
    Binary,
    Even,
    Odd,
    Integer,
    Real,
    Nonnegative,
    Nonzero,
    Positive,
    Decreasing,
    Increasing,
    Nondecreasing,
    Nonincreasing,
}

/// The caller description used in messages and identifiers.
#[derive(Debug, Default)]
struct Context {
    func_name: Option<String>,
    var_name: Option<String>,
    arg_index: Option<usize>,
}

impl Context {
    fn subject(&self) -> String {
        match (self.arg_index, self.var_name.as_deref()) {
            (None, None) => "input".to_string(),
            (Some(index), None) => format!("input number {index}"),
            (None, Some(name)) => name.to_string(),
            (Some(index), Some(name)) => format!("input number {index}, {name},"),
        }
    }

    fn error(&self, key: &str, message: String) -> crate::RuntimeError {
        let identifier = match self.func_name.as_deref() {
            Some(func) => format!("MATLAB:{func}:{key}"),
            None => format!("MATLAB:{key}"),
        };
        crate::build_runtime_error(message)
            .with_builtin(NAME)
            .with_identifier(identifier)
            .build()
    }

    fn expected(&self, key: &str, phrase: &str) -> crate::RuntimeError {
        self.error(key, format!("Expected {} to be {phrase}.", self.subject()))
    }
}

pub(super) async fn evaluate(args: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    super::admission::inputs(
        &VALIDATE_ATTRIBUTES_CATALOG_ENTRY,
        &VALIDATE_ATTRIBUTES_ERROR_OUTPUTS,
        args.view(),
    )?;
    let view = args.view();
    let inputs: Vec<&Value> = view.iter().collect();
    if inputs.len() < 3 {
        return Err(usage("not enough input arguments"));
    }
    let classes = class_list(inputs[1])?;
    let attributes = parse_attributes(inputs[2])?;
    let context = parse_context(&inputs[3..])?;
    let value = crate::dispatcher::gather_if_needed_async(inputs[0]).await?;
    check_class(&value, &classes, &context)?;
    let dims = visible_dims(&value).await?;
    for attribute in &attributes {
        check_attribute(&value, &dims, attribute, &context)?;
    }
    super::pass()
}

fn text_list(value: &Value, what: &str) -> BuiltinResult<Vec<String>> {
    match value {
        Value::CharArray(chars) if chars.data().is_empty() => Ok(Vec::new()),
        Value::Cell(cell) if cell.data().is_empty() => Ok(Vec::new()),
        Value::StringArray(strings) if strings.data().is_empty() => Ok(Vec::new()),
        _ => super::value_texts(value)
            .map(|texts| texts.into_iter().map(|text| text.into_owned()).collect())
            .map_err(|_| {
                usage(format!(
                    "{what} must be a character vector, a cell array of character vectors or a string array"
                ))
            }),
    }
}

fn class_list(value: &Value) -> BuiltinResult<Vec<String>> {
    if let Value::Cell(cell) = value {
        if !cell.data().iter().all(|entry| {
            matches!(entry, Value::CharArray(_)) && super::text::value_is_text_scalar(entry)
        }) {
            return Err(crate::build_runtime_error(
                "Class lists in cells must contain character vectors.",
            )
            .with_builtin(NAME)
            .with_identifier("MATLAB:validateattributes:badClassList")
            .build());
        }
    }
    text_list(value, "classes")
}

fn scalar_number(value: &Value) -> Option<f64> {
    match value {
        Value::Num(v) => Some(*v),
        Value::Int(v) => Some(v.to_f64()),
        Value::Bool(v) => Some(f64::from(u8::from(*v))),
        Value::Tensor(t) if tensor::tensor_element_len(t) == 1 => {
            Some(tensor::tensor_value_f64(t, 0))
        }
        Value::LogicalArray(a) if a.data.len() == 1 => Some(f64::from(a.data[0] != 0)),
        _ => None,
    }
}

/// A row or column vector of numbers (the 'size' operand).
fn number_vector(value: &Value) -> Option<Vec<f64>> {
    match value {
        Value::Tensor(t) => {
            let shape = t.shape();
            let is_vector = shape.len() <= 2 && shape.iter().filter(|d| **d != 1).count() <= 1;
            is_vector.then(|| tensor::tensor_values_f64(t))
        }
        other => scalar_number(other).map(|v| vec![v]),
    }
}

fn attribute_entries(value: &Value) -> BuiltinResult<Vec<Value>> {
    match value {
        Value::Cell(cell) => Ok(cell
            .data()
            .iter()
            .map(|entry| {
                let entry: &Value = entry;
                entry.clone()
            })
            .collect()),
        Value::StringArray(_) | Value::String(_) | Value::CharArray(_) => {
            Ok(text_list(value, "attributes")?
                .into_iter()
                .map(|text| Value::String(text.into()))
                .collect())
        }
        _ => Err(usage("attributes must be a cell array or a string array")),
    }
}

fn parse_attributes(value: &Value) -> BuiltinResult<Vec<Attribute>> {
    let entries = attribute_entries(value)?;
    let mut out = Vec::new();
    let mut index = 0;
    while index < entries.len() {
        let name = super::value_texts(&entries[index])
            .ok()
            .filter(|texts| texts.len() == 1)
            .map(|texts| texts[0].to_string())
            .ok_or_else(|| {
                usage(format!(
                    "attribute {} must be a character vector or string scalar",
                    index + 1
                ))
            })?;
        index += 1;
        let mut operand = |kind: &str| -> BuiltinResult<Value> {
            let value = entries
                .get(index)
                .cloned()
                .ok_or_else(|| usage(format!("the '{name}' attribute requires {kind} after it")))?;
            index += 1;
            Ok(value)
        };
        let lower = name.to_ascii_lowercase();
        let count = |value: Value, name: &str| -> BuiltinResult<f64> {
            scalar_number(&value)
                .filter(|v| *v >= 0.0 && v.fract() == 0.0)
                .ok_or_else(|| {
                    usage(format!(
                        "the '{name}' attribute requires a nonnegative integer value"
                    ))
                })
        };
        let bound = |value: Value, name: &str| -> BuiltinResult<f64> {
            scalar_number(&value).ok_or_else(|| {
                usage(format!(
                    "the '{name}' attribute requires a real numeric scalar value"
                ))
            })
        };
        let attribute = match lower.as_str() {
            "2d" => Attribute::TwoD,
            "3d" => Attribute::ThreeD,
            "column" => Attribute::Column,
            "row" => Attribute::Row,
            "scalar" => Attribute::Scalar,
            "scalartext" => Attribute::ScalarText,
            "vector" => Attribute::Vector,
            "size" => {
                let dims = operand("a size vector")?;
                let dims = number_vector(&dims)
                    .filter(|dims| {
                        dims.iter()
                            .all(|d| d.is_nan() || (*d >= 0.0 && d.fract() == 0.0))
                    })
                    .ok_or_else(|| {
                        usage(
                            "the 'size' attribute requires a vector of nonnegative integers or NaN",
                        )
                    })?;
                Attribute::Size(dims)
            }
            "numel" => Attribute::Numel(count(operand("a value")?, "numel")?),
            "ncols" => Attribute::Ncols(count(operand("a value")?, "ncols")?),
            "nrows" => Attribute::Nrows(count(operand("a value")?, "nrows")?),
            "ndims" => Attribute::Ndims(count(operand("a value")?, "ndims")?),
            "square" => Attribute::Square,
            "diag" => Attribute::Diag,
            "nonempty" => Attribute::Nonempty,
            "nonsparse" => Attribute::Nonsparse,
            ">" => Attribute::Greater(bound(operand("a value")?, ">")?),
            ">=" => Attribute::GreaterEqual(bound(operand("a value")?, ">=")?),
            "<" => Attribute::Less(bound(operand("a value")?, "<")?),
            "<=" => Attribute::LessEqual(bound(operand("a value")?, "<=")?),
            "finite" => Attribute::Finite,
            "nonnan" => Attribute::NonNan,
            "binary" => Attribute::Binary,
            "even" => Attribute::Even,
            "odd" => Attribute::Odd,
            "integer" => Attribute::Integer,
            "real" => Attribute::Real,
            "nonnegative" => Attribute::Nonnegative,
            "nonzero" => Attribute::Nonzero,
            "positive" => Attribute::Positive,
            "decreasing" => Attribute::Decreasing,
            "increasing" => Attribute::Increasing,
            "nondecreasing" => Attribute::Nondecreasing,
            "nonincreasing" => Attribute::Nonincreasing,
            _ => return Err(usage(format!("'{name}' is not a valid attribute"))),
        };
        out.push(attribute);
    }
    Ok(out)
}

/// funcName/varName text: '' and <missing> are ignored.
fn optional_name(value: &Value, what: &str) -> BuiltinResult<Option<String>> {
    match value {
        Value::String(s) if s.as_str().is_none() => Ok(None),
        Value::CharArray(chars) if chars.data().is_empty() => Ok(None),
        Value::String(_) | Value::CharArray(_) => {
            let texts = super::value_texts(value).map_err(|_| {
                usage(format!(
                    "{what} must be a character vector or string scalar"
                ))
            })?;
            Ok(texts
                .first()
                .map(|text| text.to_string())
                .filter(|text| !text.is_empty()))
        }
        Value::StringArray(strings) if strings.data().len() == 1 => {
            optional_name(&Value::String(strings.data()[0].clone()), what)
        }
        _ => Err(usage(format!(
            "{what} must be a character vector or string scalar"
        ))),
    }
}

fn arg_index(value: &Value) -> BuiltinResult<usize> {
    scalar_number(value)
        .filter(|v| *v >= 1.0 && v.fract() == 0.0 && v.is_finite())
        .map(|v| v as usize)
        .ok_or_else(|| usage("argIndex must be a positive integer"))
}

fn parse_context(rest: &[&Value]) -> BuiltinResult<Context> {
    let mut context = Context::default();
    match rest {
        [] => {}
        [single] => {
            if matches!(
                single,
                Value::String(_) | Value::CharArray(_) | Value::StringArray(_)
            ) {
                context.func_name = optional_name(single, "funcName")?;
            } else {
                context.arg_index = Some(arg_index(single)?);
            }
        }
        [func, var, tail @ ..] => {
            context.func_name = optional_name(func, "funcName")?;
            context.var_name = optional_name(var, "varName")?;
            if let Some(index) = tail.first() {
                context.arg_index = Some(arg_index(index)?);
            }
        }
    }
    Ok(context)
}

fn class_matches(value: &Value, name: &str) -> bool {
    if name == "numeric" {
        return super::value_is_numeric(value);
    }
    super::value_underlying_type_matches(value, vec![name.to_string()]).unwrap_or(false)
        || super::value_matches_class(value, name)
}

fn check_class(value: &Value, classes: &[String], context: &Context) -> BuiltinResult<()> {
    if classes.is_empty() || classes.iter().any(|name| class_matches(value, name)) {
        return Ok(());
    }
    let mut listed: Vec<&str> = Vec::new();
    for name in classes {
        if name == "numeric" {
            listed.extend(NUMERIC_CLASSES.iter().copied());
        } else {
            listed.push(name.as_str());
        }
    }
    if crate::context::legacy::error_namespace().as_deref() == Some("MATLAB") {
        return Err(context.error(
            "invalidType",
            format!(
                "Expected {} to be one of these types:\n\n{}",
                context.subject(),
                listed.join(", ")
            ),
        ));
    }
    let actual = crate::builtins::introspection::class_identity::class_name_for_value(value);
    Err(context.error(
        "invalidType",
        format!(
            "Expected {} to be one of these types:\n\n{}\n\nInstead its type was {actual}.",
            context.subject(),
            listed.join(", ")
        ),
    ))
}

async fn visible_dims(value: &Value) -> BuiltinResult<Vec<usize>> {
    let mut dims = crate::builtins::common::shape::value_dimensions(value).await?;
    while dims.len() > 2 && dims.last() == Some(&1) {
        dims.pop();
    }
    while dims.len() < 2 {
        dims.push(1);
    }
    Ok(dims)
}

/// Element values in column-major order: exact integers, or real/imaginary
/// float pairs. Text, cells, structs and other objects have none.
enum Elements {
    Int(Vec<i128>),
    Float(Vec<(f64, f64)>),
}

fn integer_vec(storage: &runmat_value::IntegerStorage) -> Vec<i128> {
    (0..storage.len())
        .filter_map(|index| storage.value_at(index))
        .map(|value| value.to_i128())
        .collect()
}

fn elements(value: &Value) -> Option<Elements> {
    let real = |values: Vec<f64>| Elements::Float(values.into_iter().map(|v| (v, 0.0)).collect());
    Some(match value {
        Value::Int(v) => Elements::Int(vec![v.to_i128()]),
        Value::Num(v) => real(vec![*v]),
        Value::Bool(v) => real(vec![f64::from(u8::from(*v))]),
        Value::Complex(re, im) => Elements::Float(vec![(*re, *im)]),
        Value::LogicalArray(a) => real(a.data.iter().map(|v| f64::from(*v != 0)).collect()),
        Value::CharArray(c) => real(
            c.iter_column_major()
                .map(|unit| f64::from(u16::from(unit)))
                .collect(),
        ),
        Value::Tensor(t) => match t.integer_storage() {
            Some(storage) => Elements::Int(integer_vec(storage)),
            None => real(tensor::tensor_values_f64(t)),
        },
        Value::ComplexTensor(t) => Elements::Float(t.materialize_f64()),
        Value::SparseTensor(t) => {
            if t.integer_storage().is_some() {
                let mut out = Vec::with_capacity(t.rows * t.cols);
                for col in 0..t.cols {
                    for row in 0..t.rows {
                        out.push(t.integer_at(row, col).map_or(0, |v| v.to_i128()));
                    }
                }
                Elements::Int(out)
            } else if t.is_complex() {
                Elements::Float(t.to_dense_complex().ok()?.materialize_f64())
            } else {
                real(tensor::tensor_values_f64(&t.to_dense().ok()?))
            }
        }
        Value::Object(object) => {
            let half = object.half_array()?;
            if let Some(values) = half.as_real_slice() {
                real(values.iter().map(|v| v.to_f64()).collect())
            } else {
                Elements::Float(
                    half.as_complex_slice()?
                        .iter()
                        .map(|v| (v.0.to_f64(), v.1.to_f64()))
                        .collect(),
                )
            }
        }
        _ => return None,
    })
}

/// Exact comparison of an integer with a binary64 bound.
fn compare_int(value: i128, bound: f64) -> Option<Ordering> {
    if bound.is_nan() {
        return None;
    }
    if bound >= 1.7e38 {
        return Some(Ordering::Less);
    }
    if bound <= -1.7e38 {
        return Some(Ordering::Greater);
    }
    let floor = bound.floor();
    match value.cmp(&(floor as i128)) {
        Ordering::Equal if bound > floor => Some(Ordering::Less),
        other => Some(other),
    }
}

/// Every element is real and satisfies the predicate on its ordering against
/// a bound, or on its value.
fn all_real(
    elements: &Option<Elements>,
    int_pred: impl Fn(i128) -> bool,
    float_pred: impl Fn(f64) -> bool,
) -> bool {
    match elements {
        Some(Elements::Int(values)) => values.iter().all(|v| int_pred(*v)),
        Some(Elements::Float(values)) => {
            values.iter().all(|(re, im)| *im == 0.0 && float_pred(*re))
        }
        None => false,
    }
}

fn bound_check(elements: &Option<Elements>, bound: f64, accept: impl Fn(Ordering) -> bool) -> bool {
    all_real(
        elements,
        |v| compare_int(v, bound).is_some_and(&accept),
        |v| v.partial_cmp(&bound).is_some_and(&accept),
    )
}

fn format_number(value: f64) -> String {
    if value.is_nan() {
        "NaN".to_string()
    } else if value.is_infinite() {
        if value > 0.0 { "Inf" } else { "-Inf" }.to_string()
    } else if value.fract() == 0.0 && value.abs() < 1e15 {
        format!("{}", value as i64)
    } else {
        format!("{value}")
    }
}

fn format_dims(dims: &[String]) -> String {
    dims.join("x")
}

/// Consecutive pairs along a vector, or down each column of a matrix.
fn monotonic(
    elements: &Option<Elements>,
    dims: &[usize],
    accept: impl Fn(Ordering) -> bool,
) -> bool {
    let rows = if dims.len() == 2 && dims[0] == 1 {
        dims[1]
    } else {
        dims[0]
    };
    if rows == 0 {
        return true;
    }
    let pairs_ok = |len: usize, cmp: &dyn Fn(usize, usize) -> Option<Ordering>| {
        (0..len).all(|i| {
            let row = i % rows;
            row == 0 || cmp(i - 1, i).is_some_and(|ord| accept(ord))
        })
    };
    match elements {
        Some(Elements::Int(values)) => {
            pairs_ok(values.len(), &|a, b| Some(values[b].cmp(&values[a])))
        }
        Some(Elements::Float(values)) => {
            values.iter().all(|(re, im)| *im == 0.0 && !re.is_nan())
                && pairs_ok(values.len(), &|a, b| values[b].0.partial_cmp(&values[a].0))
        }
        None => false,
    }
}

fn is_diagonal(elements: &Option<Elements>, dims: &[usize]) -> bool {
    if dims.len() != 2 {
        return false;
    }
    let rows = dims[0];
    let zero_off_diagonal = |len: usize, is_zero: &dyn Fn(usize) -> bool| {
        (0..len).all(|i| (rows > 0 && i % rows == i / rows) || is_zero(i))
    };
    match elements {
        Some(Elements::Int(values)) => zero_off_diagonal(values.len(), &|i| values[i] == 0),
        Some(Elements::Float(values)) => {
            zero_off_diagonal(values.len(), &|i| values[i].0 == 0.0 && values[i].1 == 0.0)
        }
        None => false,
    }
}

fn is_scalar_text(value: &Value) -> bool {
    match value {
        Value::String(_) => true,
        Value::StringArray(strings) => strings.data().len() == 1,
        Value::CharArray(chars) => {
            let shape = chars.shape();
            (shape.len() == 2 && shape[0] == 1) || chars.data().is_empty() && shape.len() == 2
        }
        _ => false,
    }
}

fn check_attribute(
    value: &Value,
    dims: &[usize],
    attribute: &Attribute,
    context: &Context,
) -> BuiltinResult<()> {
    let two_d = dims.len() == 2;
    let numel: usize = dims.iter().product();
    let values = || elements(value);
    let (ok, key, phrase): (bool, &str, String) = match attribute {
        Attribute::TwoD => (two_d, "expected2D", "two-dimensional".into()),
        Attribute::ThreeD => (dims.len() <= 3, "expected3D", "three-dimensional".into()),
        Attribute::Column => (
            two_d && dims[1] == 1,
            "expectedColumn",
            "a column vector".into(),
        ),
        Attribute::Row => (two_d && dims[0] == 1, "expectedRow", "a row vector".into()),
        Attribute::Scalar => (
            dims.iter().all(|d| *d == 1),
            "expectedScalar",
            "a scalar".into(),
        ),
        Attribute::ScalarText => (
            is_scalar_text(value),
            "expectedScalartext",
            "a character vector or string scalar".into(),
        ),
        Attribute::Vector => (
            two_d && (dims[0] == 1 || dims[1] == 1),
            "expectedVector",
            "a vector".into(),
        ),
        Attribute::Size(expected) => {
            let len = expected.len().max(dims.len());
            let matches = (0..len).all(|i| {
                let want = expected.get(i).copied().unwrap_or(1.0);
                let have = dims.get(i).copied().unwrap_or(1);
                want.is_nan() || want == have as f64
            });
            if matches {
                return Ok(());
            }
            let matlab = crate::context::legacy::error_namespace().as_deref() == Some("MATLAB");
            let mut wildcards = 'M'..='Z';
            let want: Vec<String> = expected
                .iter()
                .map(|d| {
                    if d.is_nan() {
                        if matlab {
                            wildcards.next().unwrap_or('N').to_string()
                        } else {
                            "N".to_string()
                        }
                    } else {
                        format_number(*d)
                    }
                })
                .collect();
            let have: Vec<String> = dims.iter().map(|d| d.to_string()).collect();
            return Err(context.error(
                "incorrectSize",
                format!(
                    "Expected {} to be of size {}{} {}.",
                    context.subject(),
                    format_dims(&want),
                    if matlab {
                        ", but it is of size"
                    } else {
                        " when it is actually size"
                    },
                    format_dims(&have)
                ),
            ));
        }
        Attribute::Numel(n) => (
            numel as f64 == *n,
            "incorrectNumel",
            format!(
                "an array with number of elements equal to {}",
                format_number(*n)
            ),
        ),
        Attribute::Ncols(n) => (
            dims[1] as f64 == *n,
            "incorrectNumcols",
            format!(
                "an array with number of columns equal to {}",
                format_number(*n)
            ),
        ),
        Attribute::Nrows(n) => (
            dims[0] as f64 == *n,
            "incorrectNumrows",
            format!(
                "an array with number of rows equal to {}",
                format_number(*n)
            ),
        ),
        Attribute::Ndims(n) => (
            dims.len() as f64 == *n,
            "incorrectNumdims",
            format!(
                "an array with number of dimensions equal to {}",
                format_number(*n)
            ),
        ),
        Attribute::Square => (
            two_d && dims[0] == dims[1],
            "expectedSquare",
            "a square matrix".into(),
        ),
        Attribute::Diag => (
            is_diagonal(&values(), dims),
            "expectedDiag",
            "diagonal".into(),
        ),
        Attribute::Nonempty => (!dims.contains(&0), "expectedNonempty", "nonempty".into()),
        Attribute::Nonsparse => (
            !matches!(value, Value::SparseTensor(_)),
            "expectedNonsparse",
            "nonsparse".into(),
        ),
        Attribute::Greater(n) => (
            bound_check(&values(), *n, |o| o == Ordering::Greater),
            "notGreater",
            format!("an array with all of the values > {}", format_number(*n)),
        ),
        Attribute::GreaterEqual(n) => (
            bound_check(&values(), *n, |o| o != Ordering::Less),
            "notGreaterEqual",
            format!("an array with all of the values >= {}", format_number(*n)),
        ),
        Attribute::Less(n) => (
            bound_check(&values(), *n, |o| o == Ordering::Less),
            "notLess",
            format!("an array with all of the values < {}", format_number(*n)),
        ),
        Attribute::LessEqual(n) => (
            bound_check(&values(), *n, |o| o != Ordering::Greater),
            "notLessEqual",
            format!("an array with all of the values <= {}", format_number(*n)),
        ),
        Attribute::Finite => (
            match values() {
                Some(Elements::Int(_)) => true,
                Some(Elements::Float(v)) => {
                    v.iter().all(|(re, im)| re.is_finite() && im.is_finite())
                }
                None => false,
            },
            "expectedFinite",
            "finite".into(),
        ),
        Attribute::NonNan => (
            match values() {
                Some(Elements::Int(_)) => true,
                Some(Elements::Float(v)) => v.iter().all(|(re, im)| !re.is_nan() && !im.is_nan()),
                None => false,
            },
            "expectedNonNaN",
            "non-NaN".into(),
        ),
        Attribute::Binary => (
            all_real(&values(), |v| v == 0 || v == 1, |v| v == 0.0 || v == 1.0),
            "expectedBinary",
            "binary".into(),
        ),
        Attribute::Even => (
            all_real(
                &values(),
                |v| v % 2 == 0,
                |v| v.is_finite() && v % 2.0 == 0.0,
            ),
            "expectedEven",
            "even".into(),
        ),
        Attribute::Odd => (
            all_real(
                &values(),
                |v| v % 2 != 0,
                |v| v.is_finite() && v.fract() == 0.0 && v % 2.0 != 0.0,
            ),
            "expectedOdd",
            "odd".into(),
        ),
        Attribute::Integer => (
            all_real(&values(), |_| true, |v| v.is_finite() && v.fract() == 0.0),
            "expectedInteger",
            "integer-valued".into(),
        ),
        Attribute::Real => (
            match value {
                Value::Object(object) if object.half_array().is_some() => {
                    object.half_array().is_some_and(|half| half.is_real())
                }
                _ => values().is_some() && super::value_is_real(value),
            },
            "expectedReal",
            "real".into(),
        ),
        Attribute::Nonnegative => (
            all_real(&values(), |v| v >= 0, |v| v >= 0.0),
            "expectedNonnegative",
            "nonnegative".into(),
        ),
        Attribute::Nonzero => (
            match values() {
                Some(Elements::Int(v)) => v.iter().all(|v| *v != 0),
                Some(Elements::Float(v)) => v.iter().all(|(re, im)| *re != 0.0 || *im != 0.0),
                None => false,
            },
            "expectedNonzero",
            "nonzero".into(),
        ),
        Attribute::Positive => (
            all_real(&values(), |v| v > 0, |v| v > 0.0),
            "expectedPositive",
            "positive".into(),
        ),
        Attribute::Decreasing => (
            monotonic(&values(), dims, |o| o == Ordering::Less),
            "expectedDecreasing",
            "strictly decreasing".into(),
        ),
        Attribute::Increasing => (
            monotonic(&values(), dims, |o| o == Ordering::Greater),
            "expectedIncreasing",
            "strictly increasing".into(),
        ),
        Attribute::Nondecreasing => (
            monotonic(&values(), dims, |o| o != Ordering::Less),
            "expectedNondecreasing",
            "nondecreasing".into(),
        ),
        Attribute::Nonincreasing => (
            monotonic(&values(), dims, |o| o != Ordering::Greater),
            "expectedNonincreasing",
            "nonincreasing".into(),
        ),
    };
    if ok {
        Ok(())
    } else {
        Err(context.expected(key, &phrase))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compare_int_is_exact_near_bounds() {
        assert_eq!(compare_int(3, 2.5), Some(Ordering::Greater));
        assert_eq!(compare_int(2, 2.5), Some(Ordering::Less));
        assert_eq!(compare_int(2, 2.0), Some(Ordering::Equal));
        assert_eq!(compare_int(-3, -2.5), Some(Ordering::Less));
        assert_eq!(
            compare_int(i64::MAX as i128, 9.223372036854776e18),
            Some(Ordering::Less)
        );
        assert_eq!(compare_int(0, f64::NAN), None);
    }

    #[test]
    fn subject_forms_follow_the_reference_page() {
        let mut context = Context::default();
        assert_eq!(context.subject(), "input");
        context.arg_index = Some(2);
        assert_eq!(context.subject(), "input number 2");
        context.var_name = Some("Shape".into());
        assert_eq!(context.subject(), "input number 2, Shape,");
        context.arg_index = None;
        assert_eq!(context.subject(), "Shape");
    }
}
